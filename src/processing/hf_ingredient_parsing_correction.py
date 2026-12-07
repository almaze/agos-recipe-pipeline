import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from fractions import Fraction
import pandas as pd
import requests
from dotenv import load_dotenv
from config import HF_PROCESSED_DIR
from src.utils.pipeline_logger import log_pipeline


# ==========================================================
# CONFIGURATION
# ==========================================================

load_dotenv()

MODEL = "openai/gpt-4.1-mini"
API_URL = "https://openrouter.ai/api/v1/chat/completions"

INPUT_PATH = HF_PROCESSED_DIR / "hf_ingredients_5.csv"
OUTPUT_PATH = HF_PROCESSED_DIR / "hf_ingredients_5.5.csv"

BATCH_SIZE = 5
MAX_CONCURRENT_REQUESTS = 2
MAX_RETRIES = 3
REQUEST_TIMEOUT = 120
MAX_TOKENS = 3000

# TEST: Process only the first five parenthetical records.
# Set to None after validating the test output.
TEST_LIMIT = None

FIELDS_TO_CORRECT = [
    "quantity",
    "unit",
    "ingredient",
    "size",
    "preparation",
]


def convert_quantity_to_float(value):
    if pd.isna(value) or str(value).strip() == "":
        return None

    value = str(value).strip()

    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return None

# ==========================================================
# PROMPT
# ==========================================================


SYSTEM_PROMPT = """
You are an expert ingredient parser for a recipe data pipeline.

Your task is to independently interpret each original recipe ingredient
description and extract five structured fields.

IMPORTANT:
The original ingredient description is the authoritative source.
Existing NLP-parsed values are provided only as reference.
Do not automatically copy them. Correct them whenever they conflict
with the original ingredient description.

RETURN FORMAT:

Return valid JSON only:

{
    "results": [
        {
            "row_id": 0,
            "quantity": "2.0",
            "unit": "tablespoons",
            "ingredient": "vegetable oil",
            "size": "",
            "preparation": ""
        }
    ]
}

GENERAL PARSING RULES:

1. Extract quantity, unit, ingredient, size, and preparation.
2. Preserve the actual meaning of the original ingredient description.
3. Do not invent missing information.
4. Do not confuse ingredient weight or volume with packaging quantity.
5. Weight units include ounce, pound, gram, and kilogram.
6. Volume units include teaspoon, tablespoon, cup, millilitre, and litre.
7. Packaging units include package, can, jar, bottle, box, bag, and container.
8. Use empty strings when a field cannot be determined.
9. Use numeric values for quantities, represented as strings in JSON.
10. Do not convert measurement units.
11. Keep the ingredient name separate from quantity, unit, size,
    and preparation.
12. Extract preparation instructions separately.

PARENTHETICAL QUANTITY RULES:

The objective is to extract the actual total weight or volume of the
ingredient, rather than the number of packages or containers.

A. SINGLE ITEM OR PACKAGE

When a weight or volume appears inside parentheses and describes
the weight or volume of one ingredient or package, use that
measurement as the ingredient quantity.

Examples:

Original:
1 (3 pound) chicken, cut into pieces

Correct interpretation:
quantity = "3.0"
unit = "pounds"
ingredient = "chicken"
size = ""
preparation = "cut into pieces"

Original:
1 (3 ounce) package cream cheese, softened

Correct interpretation:
quantity = "3.0"
unit = "ounces"
ingredient = "cream cheese"
size = ""
preparation = "softened"

Original:
1 (10.75 ounce) can condensed golden mushroom soup

Correct interpretation:
quantity = "10.75"
unit = "ounces"
ingredient = "condensed golden mushroom soup"
size = ""
preparation = ""

B. MULTIPLE ITEMS OR PACKAGES

When the original description specifies multiple items or packages
with an individual weight or volume, multiply the number of items
by the measurement inside parentheses.

Formula:
total quantity = number of items × measurement per item

Examples:

Original:
2 (2 pound) beef chuck roasts

Correct interpretation:
quantity = "4.0"
unit = "pounds"
ingredient = "beef chuck roasts"
size = ""
preparation = ""

Original:
2 (14 ounce) cans diced tomatoes

Correct interpretation:
quantity = "28.0"
unit = "ounces"
ingredient = "diced tomatoes"
size = ""
preparation = ""

Original:
1 (16 ounce) package mushrooms, sliced

Correct interpretation:
quantity = "16.0"
unit = "ounces"
ingredient = "mushrooms"
size = ""
preparation = "sliced"

C. PACKAGING UNITS

Packaging terms such as package, packages, can, cans, jar, jars,
bottle, bottles, box, boxes, bag, bags, and containers describe
how the ingredient is supplied.

When an explicit weight or volume is provided in parentheses,
do not use the packaging term as the final unit.

Instead:
- Extract the actual weight or volume.
- Calculate the total quantity when multiple packages are specified.
- Use the corresponding measurement unit.
- Exclude the packaging term from the ingredient name.

D. SIZE FIELD

Do not place parenthetical weight or volume measurements in the
size field when they have already been extracted as quantity and unit.

The size field should contain only additional descriptive size
information when explicitly provided, such as:
- large
- medium
- small

Use an empty string when no separate size information exists.

E. OTHER PARENTHETICAL INFORMATION

Not every parenthetical expression represents weight or volume.

Interpret other parenthetical descriptions according to their meaning.
Do not automatically treat every parenthetical number as a measurement.

F. AMBIGUOUS MEASUREMENTS

If it is unclear whether a parenthetical measurement describes
individual weight, package contents, or another characteristic:

- Examine the complete ingredient description.
- Use the most defensible interpretation.
- Do not invent missing information.
- Do not multiply quantities without evidence that the measurement
  applies to each individual item or package.

ORDINARY INGREDIENT PARSING:

Do not unnecessarily change ordinary ingredient descriptions
without parentheses.

Example:

Original:
1 pound cubed beef stew meat

Correct interpretation:
quantity = "1.0"
unit = "pounds"
ingredient = "cubed beef stew meat"
size = ""
preparation = ""

PREPARATION RULES:

1. Extract preparation instructions separately.
2. Examples include minced, diced, chopped, sliced, peeled,
   crushed, softened, and cut into pieces.
3. Do not include preparation instructions in the ingredient name.
4. Preserve meaningful ingredient descriptions.
5. Do not invent preparation methods.

VALIDATION RULES:

1. Return exactly one result for every supplied row_id.
2. Return the exact row_id supplied.
3. Never invent, change, or omit a row_id.
4. Never change or rewrite the original ingredient description.
5. Interpret every record independently.
6. The original ingredient description takes priority over existing
   quantity, unit, ingredient, size, and preparation values.
7. Do not return additional fields.
8. Return valid JSON only.
9. Do not include explanations or Markdown.

Return JSON only.
"""


# ==========================================================
# HELPERS
# ==========================================================

def clean_value(value):
    """Convert pandas values into safe strings."""
    if pd.isna(value):
        return ""
    return str(value).strip()


def extract_json(content):
    """Extract JSON from the model response."""
    content = content.strip()

    content = re.sub(r"^```json\s*", "", content)
    content = re.sub(r"^```\s*", "", content)
    content = re.sub(r"\s*```$", "", content)

    return json.loads(content)


# ==========================================================
# QWEN REPLACEMENT: GPT-4.1 MINI API REQUEST
# ==========================================================

def query_model(batch_records):

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is missing from .env")

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"ingredients": batch_records},
                    ensure_ascii=False,
                ),
            },
        ],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "response_format": {
            "type": "json_object"
        },
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            response = requests.post(
                API_URL,
                headers=headers,
                json=payload,
                timeout=REQUEST_TIMEOUT,
            )

            response.raise_for_status()

            data = response.json()

            choices = data.get("choices", [])

            if not choices:
                raise ValueError("API returned no choices.")

            message = choices[0].get("message", {})
            content = message.get("content")

            if not content:
                raise ValueError(
                    f"Empty model response. "
                    f"Finish reason: {choices[0].get('finish_reason')}"
                )

            if isinstance(content, list):
                content = "".join(
                    item.get("text", "")
                    for item in content
                    if isinstance(item, dict)
                )

            parsed = extract_json(content)

            results = parsed.get("results")

            if not isinstance(results, list):
                raise ValueError("Response does not contain a results list.")

            return results

        except Exception as error:

            print(
                f"API attempt {attempt}/{MAX_RETRIES} failed: {error}"
            )

            if attempt == MAX_RETRIES:
                raise

            time.sleep(2 ** attempt)


# ==========================================================
# PROCESS ONE BATCH
# ==========================================================

def process_batch(batch_records):

    expected_ids = {
        int(record["row_id"])
        for record in batch_records
    }

    results = query_model(batch_records)

    corrected = {}

    for result in results:

        try:
            row_id = int(result["row_id"])

            if row_id not in expected_ids:
                continue

            ingredient_name = clean_value(
                result.get("ingredient", "")
            )

            if not ingredient_name:
                continue

            corrected[row_id] = {
                "quantity": clean_value(result.get("quantity", "")),
                "unit": clean_value(result.get("unit", "")),
                "ingredient": ingredient_name,
                "size": clean_value(result.get("size", "")),
                "preparation": clean_value(
                    result.get("preparation", "")
                ),
            }

        except (KeyError, TypeError, ValueError):
            continue

    return corrected


# ==========================================================
# MAIN PIPELINE FUNCTION
# ==========================================================

def correct_hf_ingredient_parsing():

    print("\nM07.5 - HF INGREDIENT PARSING CORRECTION")
    print("=" * 55)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH).reset_index(drop=True)

    required_columns = [
        "recipe_id",
        "original_ingredient",
        *FIELDS_TO_CORRECT,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Identify records containing parentheses.
    mask = (
        df["original_ingredient"]
        .fillna("")
        .astype(str)
        .str.contains(r"[()]", regex=True)
    )

    candidate_indices = df.index[mask].tolist()

    total_candidates = len(candidate_indices)

    print(f"Total ingredient records: {len(df)}")
    print(f"Records containing parentheses: {total_candidates}")

    if TEST_LIMIT is not None:
        candidate_indices = candidate_indices[:TEST_LIMIT]
        print(f"TEST MODE: Processing {len(candidate_indices)} records")

    # Prepare records for the API.
    records = []

    for idx in candidate_indices:

        row = df.loc[idx]

        records.append({
            "row_id": int(idx),
            "original_ingredient": clean_value(
                row["original_ingredient"]
            ),
            "current_quantity": clean_value(row["quantity"]),
            "current_unit": clean_value(row["unit"]),
            "current_ingredient": clean_value(row["ingredient"]),
            "current_size": clean_value(row["size"]),
            "current_preparation": clean_value(
                row["preparation"]
            ),
        })

    batches = [
        records[i:i + BATCH_SIZE]
        for i in range(0, len(records), BATCH_SIZE)
    ]

    print(f"API batches: {len(batches)}")

    successful = 0
    failed = 0
    corrected_records = {}

    # Process batches concurrently.
    with ThreadPoolExecutor(
        max_workers=MAX_CONCURRENT_REQUESTS
    ) as executor:

        futures = {
            executor.submit(process_batch, batch): batch
            for batch in batches
        }

        for future in as_completed(futures):

            try:
                results = future.result()

                corrected_records.update(results)
                successful += len(results)

            except Exception as error:

                failed += len(futures[future])

                print(f"Batch failed: {error}")

    # Apply corrections without changing original descriptions.
    for row_id, correction in corrected_records.items():

        for field in FIELDS_TO_CORRECT:
            df.at[row_id, field] = correction[field]

    df["quantity"] = df["quantity"].apply(convert_quantity_to_float)
    # Preserve original columns and row count.
    df.to_csv(OUTPUT_PATH, index=False)

    print("\nM07.5 SUMMARY")
    print("=" * 55)
    print(f"Total ingredient records: {len(df)}")
    print(f"Parenthetical records: {total_candidates}")
    print(f"Successfully corrected: {successful}")
    print(f"Failed or uncorrected: {failed}")
    print(f"Output: {OUTPUT_PATH}")

    log_pipeline(
        "M07.5",
        "Decision",
        f"Corrected {successful} parenthetical ingredient records "
        f"using {MODEL}. Original ingredient descriptions preserved."
    )

    if failed:
        log_pipeline(
            "M07.5",
            "Review",
            f"{failed} parenthetical ingredient records were not "
            f"successfully corrected. Original NLP values retained."
        )

    print("\nM07.5 completed.")