
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from dotenv import load_dotenv

from config import PROJECT_ROOT, PROCESSED_DATA_DIR
from src.utils.pipeline_logger import log_pipeline


# ==========================================================
# CONFIGURATION
# ==========================================================

load_dotenv(PROJECT_ROOT / ".env")

MODEL = "openai/gpt-4.1-mini"
API_URL = "https://openrouter.ai/api/v1/chat/completions"

ORA_DIR = PROCESSED_DATA_DIR / "ora"

INPUT_PATH = ORA_DIR / "ora_python_ingredients_12.csv"
OUTPUT_PATH = ORA_DIR / "ora_ingredients_13.csv"

BATCH_SIZE = 5
MAX_CONCURRENT_REQUESTS = 2
MAX_RETRIES = 3
REQUEST_TIMEOUT = 120
MAX_TOKENS = 3000

# None processes all LLM-required records.
TEST_LIMIT = None

FIELDS_TO_CORRECT = [
    "quantity",
    "unit",
    "ingredient",
    "size",
    "preparation",
]


# ==========================================================
# SYSTEM PROMPT
# ==========================================================

SYSTEM_PROMPT = """
You are an expert ingredient parser for a recipe data pipeline.

Your task is to correct ingredient parsing and determine whether
one original ingredient description represents one ingredient
or multiple independent ingredients.

The original ingredient description is authoritative.
Existing NLP-parsed values are provided only as reference.
Correct them whenever they conflict with the original description.

You may return MORE THAN ONE ingredient record for an original
ingredient description when it contains multiple independent
ingredients.

You must return exactly one source result for every supplied row_id.

==================================================
RETURN FORMAT
==================================================

Return valid JSON only, using this structure:

{
    "results": [
        {
            "row_id": 0,
            "ingredients": [
                {
                    "quantity": "",
                    "unit": "",
                    "ingredient": "salt",
                    "size": "",
                    "preparation": "to taste"
                },
                {
                    "quantity": "",
                    "unit": "",
                    "ingredient": "pepper",
                    "size": "",
                    "preparation": "to taste"
                }
            ]
        }
    ]
}

Each source row_id must appear exactly once in the results list.

The ingredients list may contain:
- One item when the source describes one ingredient.
- Multiple items when the source describes multiple independent
  ingredients joined together.
- Exactly one selected item when the source describes alternatives
  joined by "or".

==================================================
1. SPLIT INDEPENDENT INGREDIENTS
==================================================

When two or more independent ingredients are joined by "and",
create a separate ingredient object for each independent ingredient.

Examples:

salt and pepper to taste:
- salt, preparation: to taste
- pepper, preparation: to taste

butter and salt to taste:
- butter, preparation: to taste
- salt, preparation: to taste

bread and butter:
- bread
- butter

Do not retain "and" between independent ingredients.

IMPORTANT:
Do not split a phrase merely because it contains the word "and".
Determine whether the words describe independent ingredients.

==================================================
2. HANDLE ALTERNATIVES USING "OR"
==================================================

When the original ingredient description gives alternatives joined
by "or", select ONE alternative.

Never create separate ingredient records for alternatives.

Selection rules:

1. Consider the existing parsed ingredient and original wording.
2. Consider recipe context when supplied.
3. Prefer the alternative most appropriate and identifiable.
4. If there is no defensible basis for preferring one alternative,
   select the FIRST alternative in the original description.
5. Do not return both alternatives.
6. Do not retain "or" in the ingredient name.

==================================================
3. DO NOT SPLIT COMPOUND NAMES OR DESCRIPTIONS
==================================================

Do not split compound ingredient names or descriptive phrases
merely because they contain commas or conjunctions.

Examples that must remain ONE ingredient:

rich, short biscuit dough
macaroni and cheese
salted butter
sweet and sour sauce

For:

black pepper, freshly ground

Ingredient: black pepper
Preparation: freshly ground

A comma does not automatically mean a new ingredient exists.

==================================================
4. QUANTITY AND UNIT RULES
==================================================

Extract quantity, unit, ingredient, size, and preparation.

1. Do not invent missing information.
2. Do not convert measurement units.
3. Weight units include ounce, pound, gram, and kilogram.
4. Volume units include teaspoon, tablespoon, cup, millilitre,
   and litre.
5. Packaging units include package, can, jar, bottle, box, bag,
   and container.
6. Use empty strings when a field cannot be determined.
7. Represent quantities as strings in JSON.
8. Preserve textual quantity expressions, including:
   few, a few, half, a half, quarter, a quarter, dozen,
   a dozen, and a little.
9. Do not convert these expressions into numerical values.
10. Do not discard quantity expressions simply because they
    cannot be represented as ordinary numbers.

When an ingredient is split into multiple independent ingredients:

- Assign the quantity to each ingredient only when the original
  wording makes clear that it applies to each.
- Do not invent quantities for individual ingredients.
- If a shared quantity clearly applies to all ingredients,
  preserve it for each applicable ingredient.
- Apply shared preparation instructions to each ingredient
  only when they genuinely apply to all of them.

==================================================
5. PARENTHETICAL QUANTITY RULES
==================================================

The objective is to extract actual total weight or volume,
rather than the number of packages or containers.

A. SINGLE ITEM OR PACKAGE

Original:
1 (3 pound) chicken, cut into pieces

Correct:
quantity = "3"
unit = "pounds"
ingredient = "chicken"
size = ""
preparation = "cut into pieces"

Original:
1 (3 ounce) package cream cheese, softened

Correct:
quantity = "3"
unit = "ounces"
ingredient = "cream cheese"
size = ""
preparation = "softened"

Original:
1 (10.75 ounce) can condensed golden mushroom soup

Correct:
quantity = "10.75"
unit = "ounces"
ingredient = "condensed golden mushroom soup"
size = ""
preparation = ""

B. MULTIPLE ITEMS OR PACKAGES

When multiple packages have individual weights or volumes,
multiply the number of packages by the individual measurement.

Original:
2 (14 ounce) cans diced tomatoes

Correct:
quantity = "28"
unit = "ounces"
ingredient = "diced tomatoes"

C. PACKAGING UNITS

When an explicit weight or volume is provided in parentheses,
use the actual measurement unit rather than the packaging unit.

D. SIZE FIELD

The size field should contain only additional descriptive size
information such as large, medium, or small.

Do not put extracted weight or volume measurements in size.

E. OTHER PARENTHETICAL INFORMATION

Not every parenthetical expression represents a measurement.
Interpret it according to its actual meaning.

==================================================
6. PREPARATION RULES
==================================================

Extract preparation instructions separately.

Examples:
- minced
- diced
- chopped
- sliced
- peeled
- crushed
- softened
- cut into pieces
- freshly ground
- to taste

Do not include preparation instructions in ingredient names.

==================================================
7. VALIDATION RULES
==================================================

1. Return exactly one source result for each supplied row_id.
2. Return each supplied row_id exactly once.
3. Never invent, change, or omit a row_id.
4. Each source result must contain a non-empty ingredients list.
5. Every ingredient object must contain exactly these fields:
   quantity, unit, ingredient, size, preparation.
6. Every ingredient must have a non-empty ingredient name.
7. Do not return additional fields.
8. Do not change the original ingredient description.
9. Interpret every source record independently.
10. Return valid JSON only.
11. Do not include explanations or Markdown.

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
# API REQUEST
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
                    "Empty model response. "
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
                raise ValueError(
                    "Response does not contain a results list."
                )

            return results

        except Exception as error:

            print(
                f"API attempt {attempt}/{MAX_RETRIES} failed: {error}"
            )

            if attempt == MAX_RETRIES:
                raise

            time.sleep(2 ** attempt)


# ==========================================================
# PROCESS AND VALIDATE ONE BATCH
# ==========================================================

def process_batch(batch_records):
    """
    Validate each source record independently.

    A bad ingredient response affects only its own source record.
    """

    expected_ids = {
        int(record["row_id"])
        for record in batch_records
    }

    results = query_model(batch_records)

    returned_ids = {}

    corrected = {}
    failed_ids = set()
    errors = {}

    # Collect returned source results.
    for result in results:

        if not isinstance(result, dict):
            continue

        try:
            row_id = int(result["row_id"])
        except (KeyError, TypeError, ValueError):
            continue

        if row_id not in expected_ids:
            print(f"WARNING: Unexpected row_id returned: {row_id}")
            continue

        returned_ids.setdefault(row_id, []).append(result)

    # Validate each expected source record independently.
    for row_id in expected_ids:

        row_results = returned_ids.get(row_id, [])

        if not row_results:
            failed_ids.add(row_id)
            errors[row_id] = "Missing source result"
            continue

        if len(row_results) > 1:
            failed_ids.add(row_id)
            errors[row_id] = "Duplicate source result"
            continue

        result = row_results[0]
        ingredients = result.get("ingredients")

        if not isinstance(ingredients, list) or not ingredients:
            failed_ids.add(row_id)
            errors[row_id] = "Missing or empty ingredients list"
            continue

        validated_ingredients = []
        invalid_record = False

        for item in ingredients:

            if not isinstance(item, dict):
                invalid_record = True
                errors[row_id] = "Invalid ingredient object"
                break

            ingredient_name = clean_value(
                item.get("ingredient", "")
            )

            if not ingredient_name:
                invalid_record = True
                errors[row_id] = "Empty ingredient name"
                break

            validated_ingredients.append({
                "quantity": clean_value(item.get("quantity", "")),
                "unit": clean_value(item.get("unit", "")),
                "ingredient": ingredient_name,
                "size": clean_value(item.get("size", "")),
                "preparation": clean_value(
                    item.get("preparation", "")
                ),
            })

        if invalid_record:
            failed_ids.add(row_id)
            continue

        corrected[row_id] = validated_ingredients

    return corrected, failed_ids, errors


# ==========================================================
# BUILD EXPANDED OUTPUT
# ==========================================================

def build_output_dataframe(df, corrected_records, failed_ids):
    """
    Expand successfully corrected source records.

    Unselected and failed records retain their M12 values.
    Original ingredient descriptions are preserved.
    """

    output_records = []

    for row_id, row in df.iterrows():

        original_record = row.to_dict()

        if row_id in corrected_records:

            for corrected in corrected_records[row_id]:

                new_record = original_record.copy()

                for field in FIELDS_TO_CORRECT:
                    new_record[field] = corrected[field]

                new_record["llm_status"] = "COMPLETED"
                new_record["_source_row_id"] = row_id

                output_records.append(new_record)

        else:

            new_record = original_record.copy()
            new_record["_source_row_id"] = row_id

            if row_id in failed_ids:
                new_record["llm_status"] = "FAILED"

            elif (
                str(row.get("llm_required", "")).strip().casefold()
                == "yes"
            ):
                new_record["llm_status"] = "PENDING"

            else:
                new_record["llm_status"] = "NOT_REQUIRED"

            output_records.append(new_record)

    output_df = pd.DataFrame(output_records)

    # Validate original ingredient descriptions.
    expected_descriptions = df["original_ingredient"]

    for _, row in output_df.iterrows():

        source_id = int(row["_source_row_id"])

        expected = expected_descriptions.loc[source_id]
        actual = row["original_ingredient"]

        if pd.isna(expected) and pd.isna(actual):
            continue

        if str(expected) != str(actual):
            raise ValueError(
                f"Original ingredient changed for source row {source_id}."
            )

    # Remove temporary validation column.
    output_df.drop(columns=["_source_row_id"], inplace=True)

    # Reassign ingredient indexes after expansion.
    output_df["ingredient_index"] = (
        output_df.groupby("recipe_id", sort=False)
        .cumcount()
        .add(1)
    )

    return output_df


# ==========================================================
# MAIN PIPELINE FUNCTION
# ==========================================================

def correct_ora_ingredient_parsing():

    print("\nM13 - ORA INGREDIENT LLM CORRECTION")
    print("=" * 60)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH).reset_index(drop=True)

    required_columns = [
        "recipe_id",
        "ingredient_index",
        "original_ingredient",
        *FIELDS_TO_CORRECT,
        "llm_required",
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

    original_row_count = len(df)

    original_descriptions = df["original_ingredient"].copy()

    # ------------------------------------------------------
    # SELECT ONLY RECORDS MARKED YES
    # ------------------------------------------------------

    mask = (
        df["llm_required"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
        .eq("yes")
    )

    candidate_indices = df.index[mask].tolist()

    total_candidates = len(candidate_indices)

    print(f"Total M12 ingredient records: {original_row_count}")
    print(f"LLM-required records: {total_candidates}")

    if TEST_LIMIT is not None:

        candidate_indices = candidate_indices[:TEST_LIMIT]

        print(
            f"TEST MODE: Processing {len(candidate_indices)} "
            "LLM-required records."
        )

    # ------------------------------------------------------
    # PREPARE API RECORDS
    # ------------------------------------------------------

    records = []

    for idx in candidate_indices:

        row = df.loc[idx]

        # Final safeguard: only Yes records can enter batches.
        if (
            str(row["llm_required"]).strip().casefold()
            != "yes"
        ):
            raise ValueError(
                f"Invalid LLM candidate at row {idx}: "
                "llm_required is not Yes."
            )

        records.append({
            "row_id": int(idx),
            "recipe_id": clean_value(row["recipe_id"]),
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

    # Create batches only from verified Yes records.
    batches = [
        records[i:i + BATCH_SIZE]
        for i in range(0, len(records), BATCH_SIZE)
    ]

    print(f"API batches: {len(batches)}")

    corrected_records = {}
    failed_ids = set()
    failure_errors = {}

    # ------------------------------------------------------
    # PROCESS BATCHES CONCURRENTLY
    # ------------------------------------------------------

    with ThreadPoolExecutor(
        max_workers=MAX_CONCURRENT_REQUESTS
    ) as executor:

        futures = {
            executor.submit(process_batch, batch): batch
            for batch in batches
        }

        for future in as_completed(futures):

            batch = futures[future]

            try:

                results, batch_failed_ids, batch_errors = (
                    future.result()
                )

                corrected_records.update(results)
                failed_ids.update(batch_failed_ids)
                failure_errors.update(batch_errors)

                print(
                    f"Batch completed: {len(results)} successful "
                    "source records, "
                    f"{sum(len(items) for items in results.values())} "
                    "output ingredient records, "
                    f"{len(batch_failed_ids)} failed source records."
                )

            except Exception as error:

                # API-level failure after all retries.
                # All records in this batch remain failed because
                # no usable batch response was obtained.
                batch_ids = {
                    int(record["row_id"])
                    for record in batch
                }

                failed_ids.update(batch_ids)

                for row_id in batch_ids:
                    failure_errors[row_id] = str(error)

                print(
                    f"Batch request failed for source rows "
                    f"{sorted(batch_ids)}: {error}"
                )

    # ------------------------------------------------------
    # BUILD COMPLETE OUTPUT
    # ------------------------------------------------------

    output_df = build_output_dataframe(
        df,
        corrected_records,
        failed_ids,
    )

    # Validate output structure.
    if output_df.empty and original_row_count > 0:
        raise ValueError(
            "M13 unexpectedly produced an empty output."
        )

    if output_df["recipe_id"].isna().any():
        raise ValueError("Output contains missing recipe IDs.")

    # Verify that all original descriptions remain unchanged.
    if len(output_df) < original_row_count:
        raise ValueError(
            "M13 output contains fewer rows than the original input."
        )

    # ------------------------------------------------------
    # IDENTIFY MISSING INGREDIENT NAMES
    # ------------------------------------------------------

    missing_ingredient_mask = (
        output_df["ingredient"].isna()
        | output_df["ingredient"].astype(str).str.strip().eq("")
    )

    missing_ingredients = output_df.loc[
        missing_ingredient_mask,
        [
            "recipe_id",
            "ingredient_index",
            "original_ingredient",
            "ingredient",
            "llm_required",
            "llm_status",
        ],
    ]

    if not missing_ingredients.empty:

        print("\nWARNING: Missing ingredient names detected.")
        print(
            f"Records requiring review: {len(missing_ingredients)}"
        )

        print(missing_ingredients.to_string(index=False))

        log_pipeline(
            "M13",
            "Review",
            f"{len(missing_ingredients)} output ingredient records "
            "have missing ingredient names and require review."
        )

    # ------------------------------------------------------
    # REPORT FAILED SOURCE RECORDS
    # ------------------------------------------------------

    if failure_errors:

        print("\nFAILED SOURCE RECORD DETAILS")

        for row_id, error in sorted(failure_errors.items()):
            print(f"Row {row_id}: {error}")

    # ------------------------------------------------------
    # SAVE OUTPUT
    # ------------------------------------------------------

    output_df.to_csv(OUTPUT_PATH, index=False)

    # ------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------

    successful_source_rows = len(corrected_records)

    successful_output_rows = sum(
        len(items)
        for items in corrected_records.values()
    )

    failed_source_rows = len(failed_ids)

    pending_mask = output_df["llm_status"].eq("PENDING")
    not_required_mask = output_df["llm_status"].eq("NOT_REQUIRED")

    pending_records = int(pending_mask.sum())
    not_required_records = int(not_required_mask.sum())

    print("\nM13 SUMMARY")
    print("=" * 60)
    print(f"Original M12 records: {original_row_count}")
    print(f"LLM-required records: {total_candidates}")
    print(
        f"Successfully processed source records: "
        f"{successful_source_rows}"
    )
    print(
        f"Ingredient rows generated by LLM: "
        f"{successful_output_rows}"
    )
    print(f"Failed source records: {failed_source_rows}")
    print(f"Pending LLM records: {pending_records}")
    print(f"Records not requiring LLM: {not_required_records}")
    print(f"Final M13 ingredient records: {len(output_df)}")
    print(f"Output: {OUTPUT_PATH}")

    log_pipeline(
        "M13",
        "Decision",
        f"Processed {successful_source_rows} of "
        f"{len(candidate_indices)} selected ORA ingredient records "
        f"using {MODEL}. Generated {successful_output_rows} "
        "ingredient rows. Original ingredient descriptions preserved."
    )

    if failed_source_rows:

        log_pipeline(
            "M13",
            "Review",
            f"{failed_source_rows} selected ORA ingredient records "
            "failed LLM processing. Their original M12 records "
            "were retained and marked FAILED."
        )

    if pending_records:

        log_pipeline(
            "M13",
            "Review",
            f"{pending_records} LLM-required records remain pending."
        )

    print("\nM13 completed.")
