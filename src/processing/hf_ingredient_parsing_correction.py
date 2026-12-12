import json
import os
import re
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction

import pandas as pd
import requests

from dotenv import load_dotenv
from config import HF_PROCESSED_DIR
from src.utils.pipeline_logger import log_pipeline


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")

API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "openai/gpt-4.1-mini"

INPUT_FILE = HF_PROCESSED_DIR / "hf_ingredients_4.csv"
OUTPUT_FILE = HF_PROCESSED_DIR / "hf_ingredients_5.csv"
CHECKPOINT_FILE = HF_PROCESSED_DIR / "hf_ingredients_5_checkpoint.csv"

BATCH_SIZE = 5
MAX_CONCURRENT_REQUESTS = 2
MAX_RETRIES = 3
REQUEST_TIMEOUT = 120
MAX_TOKENS = 3000

FIELDS_TO_CORRECT = [
    "quantity",
    "unit",
    "ingredient",
    "size",
    "preparation",
]

CHECKPOINT_COLUMNS = [
    "row_id",
    *FIELDS_TO_CORRECT,
]


# --------------------------------------------------
# QUANTITY CONVERSION
# --------------------------------------------------

def convert_quantity_to_float(value):
    """
    Convert fractions and numeric strings to float.
    Leave empty or unrecognised values unchanged.
    """

    if pd.isna(value) or str(value).strip() == "":
        return ""

    if isinstance(value, (int, float)):
        return float(value)

    value = str(value).strip()

    try:
        # Handle mixed fractions, e.g. "1 1/2".
        mixed_fraction = re.fullmatch(r"(-?\d+)\s+(\d+/\d+)", value)

        if mixed_fraction:
            whole = int(mixed_fraction.group(1))
            fraction = Fraction(mixed_fraction.group(2))

            if whole < 0:
                return float(whole - fraction)

            return float(whole + fraction)

        return float(Fraction(value))

    except (ValueError, ZeroDivisionError):
        try:
            return float(value)
        except ValueError:
            return value


# --------------------------------------------------
# PROMPT
# --------------------------------------------------

def build_prompt(records):

    return f"""
You are correcting ingredient parsing results.

For each record, independently interpret the original ingredient
description and return corrected values for these five fields:

- quantity
- unit
- ingredient
- size
- preparation

The original_ingredient field is the authoritative source.
Do not rely on the existing parsed values when they conflict
with the original ingredient description.

IMPORTANT RULES:

1. Correct the quantity and unit using the actual ingredient
   quantity described in original_ingredient.

2. When an ingredient is described using a package, can, or
   another container with an explicit weight or volume in
   parentheses, use the total quantity.

   Examples:
   - "1 (3 pound) chicken"
     quantity = 3, unit = "pounds", ingredient = "chicken"

   - "1 (3 ounce) package cream cheese"
     quantity = 3, unit = "ounces", ingredient = "cream cheese"

   - "2 (14 ounce) cans diced tomatoes"
     quantity = 28, unit = "ounces", ingredient = "diced tomatoes"

   - "1 (16 ounce) package mushrooms, sliced"
     quantity = 16, unit = "ounces", ingredient = "mushrooms",
     preparation = "sliced"

3. Do not use packaging terms such as "package", "can", or
   "container" as the final unit when the parenthetical text
   provides the actual weight or volume.

4. Calculate the total quantity when multiple packages or
   containers have an explicit per-package weight or volume.

5. Do not convert units. Preserve the unit used in the source.

6. Keep size information separate from the ingredient name.
   For example, "large" or "small" may be a size descriptor.

7. Extract preparation instructions separately from the
   ingredient name. Examples include "chopped", "sliced",
   "diced", and "minced".

8. Do not invent missing quantities, units, sizes, or
   preparation instructions. Use an empty string when a
   field cannot be determined.

9. Preserve the ingredient's actual identity and wording.
   Do not replace it with a different ingredient.

10. Return exactly one result for every input row.
    Preserve each row_id exactly as supplied.

Return valid JSON only, using this structure:

{{
  "results": [
    {{
      "row_id": 0,
      "quantity": "3",
      "unit": "pounds",
      "ingredient": "chicken",
      "size": "",
      "preparation": ""
    }}
  ]
}}

INPUT RECORDS:

{json.dumps(records, ensure_ascii=False, indent=2)}
"""


# --------------------------------------------------
# API REQUEST
# --------------------------------------------------

def query_model(records):

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": build_prompt(records),
            }
        ],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "response_format": {
            "type": "json_object",
        },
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

            response_data = response.json()
            content = response_data["choices"][0]["message"]["content"]

            if not content:
                raise ValueError("The API returned an empty response.")

            return json.loads(content)

        except Exception as error:

            print(
                f"API request attempt {attempt}/{MAX_RETRIES} failed: "
                f"{error}"
            )

            if attempt == MAX_RETRIES:
                raise

            time.sleep(2 ** attempt)


# --------------------------------------------------
# RESPONSE VALIDATION
# --------------------------------------------------

def validate_batch_response(response_data, submitted_records):
    """
    Require exactly one valid response for every submitted row.
    Reject missing, duplicate, unexpected, or malformed records.
    """

    if not isinstance(response_data, dict):
        raise ValueError("Response must be a JSON object.")

    results = response_data.get("results")

    if not isinstance(results, list):
        raise ValueError("Response does not contain a valid results list.")

    expected_ids = {
        int(record["row_id"])
        for record in submitted_records
    }

    returned_ids = []

    for result in results:

        if not isinstance(result, dict):
            raise ValueError("A result is not a JSON object.")

        required_keys = {"row_id", *FIELDS_TO_CORRECT}

        if not required_keys.issubset(result.keys()):
            raise ValueError(
                f"Result is missing required fields: "
                f"{required_keys - set(result.keys())}"
            )

        try:
            row_id = int(result["row_id"])
        except (TypeError, ValueError):
            raise ValueError("A result contains an invalid row_id.")

        returned_ids.append(row_id)

        for field in FIELDS_TO_CORRECT:

            value = result[field]

            if value is None or isinstance(value, (dict, list, bool)):
                raise ValueError(
                    f"Invalid value for {field} in row {row_id}."
                )

            result[field] = str(value).strip()

        if not result["ingredient"]:
            raise ValueError(
                f"Ingredient is empty for row {row_id}."
            )

    if len(returned_ids) != len(set(returned_ids)):
        raise ValueError("Duplicate row_ids returned by the API.")

    returned_id_set = set(returned_ids)

    if returned_id_set != expected_ids:

        missing_ids = expected_ids - returned_id_set
        unexpected_ids = returned_id_set - expected_ids

        raise ValueError(
            f"Incomplete batch response. "
            f"Missing IDs: {sorted(missing_ids)}; "
            f"unexpected IDs: {sorted(unexpected_ids)}"
        )

    if len(results) != len(submitted_records):
        raise ValueError(
            "The number of returned records does not match "
            "the number of submitted records."
        )

    return results


# --------------------------------------------------
# BATCH PROCESSING
# --------------------------------------------------

def process_batch(batch):

    response_data = query_model(batch)

    corrections = validate_batch_response(
        response_data,
        batch,
    )

    return corrections


# --------------------------------------------------
# CHECKPOINT
# --------------------------------------------------

def load_checkpoint():

    if not CHECKPOINT_FILE.exists():
        return {}

    checkpoint_df = pd.read_csv(
        CHECKPOINT_FILE,
        encoding="utf-8-sig",
    )

    if not set(CHECKPOINT_COLUMNS).issubset(checkpoint_df.columns):
        raise ValueError(
            "Checkpoint file is missing required columns."
        )

    if checkpoint_df["row_id"].duplicated().any():
        raise ValueError(
            "Checkpoint contains duplicate row IDs."
        )

    checkpoint = {}

    for _, row in checkpoint_df.iterrows():

        row_id = int(row["row_id"])

        correction = {
            field: str(row[field]).strip()
            if pd.notna(row[field])
            else ""
            for field in FIELDS_TO_CORRECT
        }

        if not correction["ingredient"]:
            raise ValueError(
                f"Checkpoint contains an invalid correction "
                f"for row {row_id}."
            )

        checkpoint[row_id] = correction

    return checkpoint


def save_checkpoint(corrections):

    if not corrections:
        return

    rows = []

    for row_id, correction in sorted(corrections.items()):

        rows.append({
            "row_id": row_id,
            **correction,
        })

    checkpoint_df = pd.DataFrame(
        rows,
        columns=CHECKPOINT_COLUMNS,
    )

    CHECKPOINT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_file = CHECKPOINT_FILE.with_name(
        CHECKPOINT_FILE.stem + ".tmp.csv"
    )

    checkpoint_df.to_csv(
        temporary_file,
        index=False,
        encoding="utf-8-sig",
    )

    temporary_file.replace(CHECKPOINT_FILE)


# --------------------------------------------------
# MAIN MILESTONE
# --------------------------------------------------

def correct_hf_ingredient_parsing():

    print("\nStarting M07.5 - HF Ingredient Parsing Correction")

    # ----------------------------------------------
    # PRE-VALIDATION
    # ----------------------------------------------

    if not API_KEY:
        raise EnvironmentError(
            "OPENROUTER_API_KEY is missing from the environment."
        )

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig",
    )

    required_columns = {
        "recipe_id",
        "original_ingredient",
        *FIELDS_TO_CORRECT,
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Input file is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if not df.index.is_unique:
        raise ValueError(
            "Input dataframe index must be unique for checkpointing."
        )

    # ----------------------------------------------
    # IDENTIFY PARENTHETICAL INGREDIENTS
    # ----------------------------------------------

    mask = df["original_ingredient"].str.contains(
        r"\(",
        na=False,
        regex=True,
    )

    eligible_df = df.loc[mask].copy()

    eligible_records = []

    for row_id, row in eligible_df.iterrows():

        eligible_records.append({
            "row_id": int(row_id),
            "original_ingredient": str(row["original_ingredient"]),
            "quantity": row["quantity"],
            "unit": row["unit"],
            "ingredient": row["ingredient"],
            "size": row["size"],
            "preparation": row["preparation"],
        })

    total_eligible = len(eligible_records)

    print(f"Total input ingredients: {len(df)}")
    print(f"Parenthetical ingredients: {total_eligible}")

    # ----------------------------------------------
    # LOAD CHECKPOINT
    # ----------------------------------------------

    corrections = load_checkpoint()

    eligible_ids = {
        int(record["row_id"])
        for record in eligible_records
    }

    unexpected_checkpoint_ids = set(corrections) - eligible_ids

    if unexpected_checkpoint_ids:
        raise ValueError(
            "Checkpoint contains row IDs that are not eligible "
            f"in the current input file: "
            f"{sorted(unexpected_checkpoint_ids)}"
        )

    completed_ids = set(corrections)

    remaining_records = [
        record
        for record in eligible_records
        if int(record["row_id"]) not in completed_ids
    ]

    print(f"Previously corrected: {len(completed_ids)}")
    print(f"Remaining to process: {len(remaining_records)}")

    # ----------------------------------------------
    # CREATE BATCHES
    # ----------------------------------------------

    batches = [
        remaining_records[i:i + BATCH_SIZE]
        for i in range(0, len(remaining_records), BATCH_SIZE)
    ]

    print(f"Remaining batches: {len(batches)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Concurrent requests: {MAX_CONCURRENT_REQUESTS}")

    failed_batches = []

    # ----------------------------------------------
    # PROCESS CONCURRENTLY
    # ----------------------------------------------

    with ThreadPoolExecutor(
        max_workers=MAX_CONCURRENT_REQUESTS
    ) as executor:

        future_to_batch = {
            executor.submit(process_batch, batch): batch
            for batch in batches
        }

        for future in as_completed(future_to_batch):

            batch = future_to_batch[future]

            try:

                batch_corrections = future.result()

                for correction in batch_corrections:

                    row_id = int(correction["row_id"])

                    corrections[row_id] = {
                        field: correction[field]
                        for field in FIELDS_TO_CORRECT
                    }

                # Save every successfully completed batch.
                save_checkpoint(corrections)

                print(
                    f"Batch completed: "
                    f"{len(batch_corrections)} corrections. "
                    f"Checkpoint saved."
                )

            except Exception as error:

                failed_ids = [
                    int(record["row_id"])
                    for record in batch
                ]

                failed_batches.append({
                    "row_ids": failed_ids,
                    "error": str(error),
                })

                print(
                    f"Batch failed for row IDs {failed_ids}: {error}"
                )

    # ----------------------------------------------
    # VALIDATE COMPLETION
    # ----------------------------------------------

    corrected_ids = set(corrections)

    uncorrected_ids = eligible_ids - corrected_ids

    successful_corrections = len(
        eligible_ids & corrected_ids
    )

    print("\nM07.5 Processing Summary")
    print("------------------------")
    print(f"Eligible records: {total_eligible}")
    print(f"Successful corrections: {successful_corrections}")
    print(f"Failed batches: {len(failed_batches)}")
    print(f"Uncorrected records: {len(uncorrected_ids)}")

    # Do not create the final output if any eligible
    # record remains uncorrected. The checkpoint is retained.
    if uncorrected_ids:

        log_pipeline(
            "M07.5",
            "Review",
            (
                f"Ingredient parsing correction incomplete. "
                f"Eligible: {total_eligible}; "
                f"corrected: {successful_corrections}; "
                f"failed batches: {len(failed_batches)}; "
                f"uncorrected: {len(uncorrected_ids)}. "
                f"Checkpoint saved for continuation."
            ),
        )

        raise RuntimeError(
            "M07.5 incomplete. "
            f"{len(uncorrected_ids)} records remain uncorrected. "
            "Rerun the milestone to continue from the checkpoint."
        )

    # ----------------------------------------------
    # APPLY CORRECTIONS
    # ----------------------------------------------

    corrected_df = df.copy()
    # Allow numeric quantities to be assigned to the column.
    corrected_df["quantity"] = corrected_df["quantity"].astype(object)
    for row_id, correction in corrections.items():

        for field in FIELDS_TO_CORRECT:
            corrected_df.at[row_id, field] = correction[field]

        corrected_df.at[row_id, "quantity"] = (
            convert_quantity_to_float(
                corrected_df.at[row_id, "quantity"]
            )
        )

    # ----------------------------------------------
    # FINAL VALIDATION
    # ----------------------------------------------

    if len(corrected_df) != len(df):
        raise ValueError(
            "Validation failed: input and output row counts differ."
        )

    if list(corrected_df.columns) != list(df.columns):
        raise ValueError(
            "Validation failed: output columns have changed."
        )

    if not corrected_df["original_ingredient"].equals(
        df["original_ingredient"]
    ):
        raise ValueError(
            "Validation failed: original_ingredient was modified."
        )

    # Validate corrected fields only for eligible records.
    if corrected_df.loc[
        eligible_df.index,
        FIELDS_TO_CORRECT
    ].isna().any().any():
        raise ValueError(
            "Validation failed: corrected records contain null values."
        )

    # ----------------------------------------------
    # SAVE FINAL OUTPUT
    # ----------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    corrected_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"\nOutput saved: {OUTPUT_FILE}")

    log_pipeline(
        "M07.5",
        "Decision",
        (
            f"Ingredient parsing correction completed. "
            f"Eligible: {total_eligible}; "
            f"successfully corrected: {successful_corrections}; "
            f"failed batches: {len(failed_batches)}; "
            f"uncorrected: 0. "
            f"Output: {OUTPUT_FILE.name}."
        ),
    )

    print("M07.5 completed successfully.")