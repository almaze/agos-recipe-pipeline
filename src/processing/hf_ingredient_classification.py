
import os
import time
import hashlib
import json
import requests
import pandas as pd

from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

from config import HF_PROCESSED_DIR, PROJECT_ROOT
from src.utils.pipeline_logger import log_pipeline


# ============================================================
# CONFIGURATION
# ============================================================

MILESTONE = "HF Ingredient Classification"

MODEL_NAME = "typesafe/jev-1.14"
API_URL = "https://openrouter.ai/api/alpha/decisions"

INPUT_FILE = HF_PROCESSED_DIR / "hf_ingredients_5.csv"
RECIPE_FILE = HF_PROCESSED_DIR / "hf_recipes_4.csv"
OUTPUT_FILE = HF_PROCESSED_DIR / "hf_ingredients_6.csv"
CHECKPOINT_FILE = HF_PROCESSED_DIR / "hf_ingredients_6_checkpoint.csv"

BATCH_SIZE = 5
MAX_CONCURRENT_REQUESTS = 3
MAX_RETRIES = 3
REQUEST_TIMEOUT = 120

CHECKPOINT_COLUMNS = [
    "row_position",
    "source_row_hash",
    "is_substitutable",
    "is_omittable",
    "classification_status"
]

load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("OPENROUTER_API_KEY")


# ============================================================
# CLASSIFICATION QUESTIONS
# ============================================================

def build_questions(batch):

    questions = {}

    for item in batch:

        key = item["question_key"]

        questions[f"{key}_substitutable"] = {
            "type": "choice",
            "instructions": (
                "Determine whether this specific ingredient can be "
                "replaced by a credible, conventional culinary "
                "alternative in this exact recipe. Be conservative. "
                "Answer Yes only when a suitable alternative can "
                "perform substantially the same culinary role while "
                "preserving the dish's essential identity, characteristic "
                "flavour, texture, and intended result. Do not suggest "
                "hypothetical, speculative, or merely possible alternatives. "
                "Do not treat every ingredient as substitutable simply "
                "because another ingredient could physically replace it. "
                "Do not classify a central ingredient as substitutable "
                "when replacing it would fundamentally change the dish. "
                "Use the full recipe context, including cuisine, recipe "
                "name, and other ingredients. Evaluate this decision "
                "independently of omissibility."
            ),
            "criteria": {
                "Yes": (
                    "A credible and commonly accepted culinary alternative "
                    "exists for this ingredient in this particular recipe. "
                    "The alternative performs substantially the same "
                    "function and preserves the dish's essential identity "
                    "and intended result. Examples may include white pepper "
                    "for black pepper, or a suitable alternative cooking "
                    "oil for another neutral cooking oil, when appropriate "
                    "to the recipe."
                ),
                "No": (
                    "No sufficiently equivalent and credible alternative "
                    "can be identified for this ingredient in this recipe, "
                    "or replacing it would materially change the dish's "
                    "identity, defining flavour, texture, structure, or "
                    "intended result. Do not answer Yes based on a "
                    "theoretical possibility, an unrelated ingredient, "
                    "or a replacement that changes the dish fundamentally."
                )
            }
        }

        questions[f"{key}_omittable"] = {
            "type": "choice",
            "instructions": (
                "Determine whether this specific ingredient can be removed "
                "completely, without replacement, from this exact recipe "
                "while preserving the dish's essential identity and "
                "intended culinary result. Be conservative and consider "
                "the ingredient's actual function and importance in the "
                "complete recipe. An ingredient being used in a small "
                "quantity does not automatically make it omittable. "
                "Evaluate this decision independently of substitutability."
            ),
            "criteria": {
                "Yes": (
                    "The ingredient can be removed entirely without "
                    "materially changing the dish's essential identity, "
                    "defining flavour, texture, structure, or intended "
                    "result. Its contribution is optional or non-essential "
                    "in this particular recipe."
                ),
                "No": (
                    "Removing the ingredient entirely would materially "
                    "compromise the dish's essential identity, defining "
                    "flavour, texture, structure, or intended result. "
                    "The ingredient performs an essential function in "
                    "this particular recipe."
                )
            }
        }

    return questions


# ============================================================
# RECIPE AND INGREDIENT CONTEXT
# ============================================================

def clean_value(value):

    if pd.isna(value):
        return ""

    return str(value).strip()


def build_recipe_lookup(recipes_df):

    recipe_lookup = {}

    context_columns = [
        "url",
        "title",
        "description",
        "category",
        "cuisine",
        "meal_type",
        "ingredients",
        "directions"
    ]

    for _, recipe in recipes_df.iterrows():

        recipe_id = int(recipe["recipe_id"])

        recipe_context = {
            column: clean_value(recipe[column])
            for column in context_columns
            if column in recipes_df.columns
        }

        recipe_lookup[recipe_id] = recipe_context

    return recipe_lookup


# ============================================================
# INPUT ROW IDENTIFICATION
# ============================================================

def get_source_row_hash(row, source_columns):

    values = [
        clean_value(row[column])
        for column in source_columns
    ]

    serialized = json.dumps(
        values,
        ensure_ascii=False,
        separators=(",", ":")
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


# ============================================================
# CHECKPOINT MANAGEMENT
# ============================================================

def save_checkpoint(checkpoint_data):

    CHECKPOINT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_df = pd.DataFrame(
        checkpoint_data.values(),
        columns=CHECKPOINT_COLUMNS
    )

    checkpoint_df = checkpoint_df.sort_values(
        "row_position"
    )

    temporary_file = CHECKPOINT_FILE.with_name(
        CHECKPOINT_FILE.stem + ".tmp.csv"
    )

    checkpoint_df.to_csv(
        temporary_file,
        index=False,
        encoding="utf-8-sig"
    )

    temporary_file.replace(CHECKPOINT_FILE)


def load_checkpoint(total_rows, source_hashes, source_columns):

    checkpoint_data = {}

    # --------------------------------------------------------
    # LOAD EXISTING CHECKPOINT
    # --------------------------------------------------------

    if CHECKPOINT_FILE.exists():

        print("\nLoading existing checkpoint...")

        checkpoint_df = pd.read_csv(
            CHECKPOINT_FILE,
            encoding="utf-8-sig"
        )

        if list(checkpoint_df.columns) != CHECKPOINT_COLUMNS:
            raise ValueError(
                "Checkpoint has an unexpected structure. "
                "Do not reuse it without inspecting the file."
            )

        checkpoint_df["row_position"] = pd.to_numeric(
            checkpoint_df["row_position"],
            errors="coerce"
        )

        if checkpoint_df["row_position"].isna().any():
            raise ValueError(
                "Checkpoint contains invalid row positions."
            )

        checkpoint_df["row_position"] = (
            checkpoint_df["row_position"].astype(int)
        )

        if checkpoint_df["row_position"].duplicated().any():
            raise ValueError(
                "Checkpoint contains duplicate row positions."
            )

        for _, row in checkpoint_df.iterrows():

            position = int(row["row_position"])

            if position < 0 or position >= total_rows:
                raise ValueError(
                    f"Checkpoint row position {position} "
                    "is outside the current input."
                )

            if row["source_row_hash"] != source_hashes[position]:
                raise ValueError(
                    f"Checkpoint row {position} does not match "
                    "the current input ingredient. The input may "
                    "have changed since the checkpoint was created."
                )

            substitutable = clean_value(
                row["is_substitutable"]
            )

            omittable = clean_value(
                row["is_omittable"]
            )

            status = clean_value(
                row["classification_status"]
            )

            if (
                substitutable not in ("Yes", "No")
                or omittable not in ("Yes", "No")
                or status != "COMPLETED"
            ):
                raise ValueError(
                    f"Invalid classification data in checkpoint "
                    f"for row {position}."
                )

            checkpoint_data[position] = {
                "row_position": position,
                "source_row_hash": source_hashes[position],
                "is_substitutable": substitutable,
                "is_omittable": omittable,
                "classification_status": "COMPLETED"
            }

        print(
            f"Recovered {len(checkpoint_data)} "
            "completed classifications from checkpoint."
        )

    # --------------------------------------------------------
    # RECOVER FROM EXISTING OUTPUT IF NO CHECKPOINT EXISTS
    # --------------------------------------------------------

    elif OUTPUT_FILE.exists():

        print(
            "\nNo checkpoint found. Checking existing output "
            "for recoverable classifications..."
        )

        previous_df = pd.read_csv(
            OUTPUT_FILE,
            encoding="utf-8-sig"
        )

        if len(previous_df) != total_rows:
            print(
                "Existing output has a different row count. "
                "It will not be used for recovery."
            )

        elif not all(
            column in previous_df.columns
            for column in [
                "is_substitutable",
                "is_omittable",
                "classification_status"
            ]
        ):
            print(
                "Existing output does not contain the required "
                "classification columns. It will not be used."
            )

        elif not all(
            column in previous_df.columns
            for column in source_columns
        ):
            print(
                "Existing output is missing original input "
                "columns. It will not be used."
            )

        else:

            previous_hashes = [
                get_source_row_hash(row, source_columns)
                for _, row in previous_df.iterrows()
            ]

            if previous_hashes != source_hashes:

                print(
                    "Existing output does not match the current "
                    "input rows. It will not be used."
                )

            else:

                for position, row in previous_df.iterrows():

                    substitutable = clean_value(
                        row["is_substitutable"]
                    )

                    omittable = clean_value(
                        row["is_omittable"]
                    )

                    status = clean_value(
                        row["classification_status"]
                    )

                    if (
                        status == "COMPLETED"
                        and substitutable in ("Yes", "No")
                        and omittable in ("Yes", "No")
                    ):

                        checkpoint_data[position] = {
                            "row_position": position,
                            "source_row_hash": source_hashes[position],
                            "is_substitutable": substitutable,
                            "is_omittable": omittable,
                            "classification_status": "COMPLETED"
                        }

                if checkpoint_data:

                    save_checkpoint(checkpoint_data)

                    print(
                        f"Recovered {len(checkpoint_data)} "
                        "completed classifications from existing output."
                    )

    return checkpoint_data


# ============================================================
# JEV RESPONSE VALIDATION
# ============================================================

def validate_answers(answers, questions, batch):

    if not isinstance(answers, dict):
        raise ValueError(
            "JEV response does not contain a valid answers object."
        )

    expected_questions = set(questions.keys())
    returned_questions = set(answers.keys())

    if returned_questions != expected_questions:

        missing = expected_questions - returned_questions
        unexpected = returned_questions - expected_questions

        raise ValueError(
            f"Invalid JEV response. "
            f"Missing answers: {sorted(missing)}. "
            f"Unexpected answers: {sorted(unexpected)}."
        )

    batch_results = {}

    for item in batch:

        key = item["question_key"]

        substitutable_answer = answers[
            f"{key}_substitutable"
        ]

        omittable_answer = answers[
            f"{key}_omittable"
        ]

        if not isinstance(substitutable_answer, dict):
            raise ValueError(
                f"Invalid substitutability response for {key}."
            )

        if not isinstance(omittable_answer, dict):
            raise ValueError(
                f"Invalid omissibility response for {key}."
            )

        substitutable = str(
            substitutable_answer.get("choice", "")
        ).strip().capitalize()

        omittable = str(
            omittable_answer.get("choice", "")
        ).strip().capitalize()

        if substitutable not in ("Yes", "No"):
            raise ValueError(
                f"Invalid substitutability answer for {key}: "
                f"{substitutable}"
            )

        if omittable not in ("Yes", "No"):
            raise ValueError(
                f"Invalid omissibility answer for {key}: "
                f"{omittable}"
            )

        position = item["row_position"]

        if position in batch_results:
            raise ValueError(
                f"Duplicate classification result for row {position}."
            )

        batch_results[position] = {
            "is_substitutable": substitutable,
            "is_omittable": omittable,
            "classification_status": "COMPLETED"
        }

    expected_positions = {
        item["row_position"]
        for item in batch
    }

    if set(batch_results.keys()) != expected_positions:
        raise ValueError(
            "Classification results do not match submitted ingredients."
        )

    return batch_results


# ============================================================
# JEV API REQUEST
# ============================================================

def process_batch(batch_number, batch):

    state = {
        "task": (
            "Classify every ingredient independently for "
            "substitutability and omissibility using its complete "
            "parent recipe context. Apply conservative, recipe-specific "
            "judgement. Do not assume that an alternative exists for "
            "every ingredient. A Yes substitutability decision requires "
            "a credible culinary equivalent that preserves the dish's "
            "essential identity and intended result. A theoretical "
            "replacement or a replacement that fundamentally changes "
            "the dish is not sufficient. A No omissibility decision "
            "means the ingredient must remain represented in the recipe, "
            "although it may still be substitutable. The two decisions "
            "are independent. All four Yes/No combinations are valid."
        )
    }

    for item in batch:

        state[item["question_key"]] = {
            "recipe_id": item["recipe_id"],
            "recipe_context": item["recipe_context"],
            "ingredient": {
                "original_ingredient": item["original_ingredient"],
                "quantity": item["quantity"],
                "unit": item["unit"],
                "ingredient_name": item["ingredient"],
                "size": item["size"],
                "preparation": item["preparation"]
            }
        }

    questions = build_questions(batch)

    payload = {
        "model": MODEL_NAME,
        "state": state,
        "questions": questions
    }

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            print(
                f"Batch {batch_number}: Sending "
                f"{len(batch)} ingredients to JEV "
                f"(attempt {attempt}/{MAX_RETRIES})"
            )

            response = requests.post(
                API_URL,
                headers=headers,
                json=payload,
                timeout=REQUEST_TIMEOUT
            )

            response.raise_for_status()

            result = response.json()

            answers = result.get("answers")

            batch_results = validate_answers(
                answers,
                questions,
                batch
            )

            print(
                f"Batch {batch_number} completed successfully."
            )

            return batch_results

        except Exception as error:

            print(
                f"Batch {batch_number} failed on attempt "
                f"{attempt}: {error}"
            )

            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)

    print(
        f"Batch {batch_number} failed after "
        f"{MAX_RETRIES} attempts."
    )

    return {
        item["row_position"]: {
            "is_substitutable": "",
            "is_omittable": "",
            "classification_status": "FAILED"
        }
        for item in batch
    }


# ============================================================
# MAIN CLASSIFICATION FUNCTION
# ============================================================

def classify_hf_ingredients():

    print(f"\nStarting {MILESTONE}")

    # --------------------------------------------------------
    # PRE-VALIDATION
    # --------------------------------------------------------

    if not API_KEY:
        raise ValueError(
            "OPENROUTER_API_KEY is missing from .env"
        )

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Ingredient input not found: {INPUT_FILE}"
        )

    if not RECIPE_FILE.exists():
        raise FileNotFoundError(
            f"Recipe input not found: {RECIPE_FILE}"
        )

    ingredients_df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig"
    ).reset_index(drop=True)

    recipes_df = pd.read_csv(
        RECIPE_FILE,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # REQUIRED COLUMN VALIDATION
    # --------------------------------------------------------

    ingredient_columns = [
        "recipe_id",
        "original_ingredient",
        "quantity",
        "unit",
        "ingredient",
        "size",
        "preparation"
    ]

    recipe_columns = [
        "recipe_id",
        "title",
        "description",
        "category",
        "cuisine",
        "ingredients",
        "directions"
    ]

    for column in ingredient_columns:

        if column not in ingredients_df.columns:
            raise ValueError(
                f"Missing ingredient column: {column}"
            )

    for column in recipe_columns:

        if column not in recipes_df.columns:
            raise ValueError(
                f"Missing recipe context column: {column}"
            )

    if ingredients_df.empty:
        raise ValueError(
            "No ingredients found for classification."
        )

    # --------------------------------------------------------
    # RECIPE ID VALIDATION
    # --------------------------------------------------------

    ingredients_df["recipe_id"] = pd.to_numeric(
        ingredients_df["recipe_id"],
        errors="coerce"
    ).astype("Int64")

    recipes_df["recipe_id"] = pd.to_numeric(
        recipes_df["recipe_id"],
        errors="coerce"
    ).astype("Int64")

    if ingredients_df["recipe_id"].isna().any():
        raise ValueError(
            "Missing or invalid recipe IDs in ingredient dataset."
        )

    if recipes_df["recipe_id"].isna().any():
        raise ValueError(
            "Missing or invalid recipe IDs in recipe dataset."
        )

    if recipes_df["recipe_id"].duplicated().any():
        raise ValueError(
            "Duplicate recipe IDs in recipe dataset."
        )

    # --------------------------------------------------------
    # BUILD RECIPE CONTEXT
    # --------------------------------------------------------

    recipe_lookup = build_recipe_lookup(recipes_df)

    ingredient_recipe_ids = set(
        ingredients_df["recipe_id"].astype(int)
    )

    missing_ids = ingredient_recipe_ids - set(recipe_lookup.keys())

    if missing_ids:
        raise ValueError(
            f"Recipe context missing for IDs: {sorted(missing_ids)}"
        )

    # --------------------------------------------------------
    # INITIALIZE CLASSIFICATION COLUMNS
    # --------------------------------------------------------

    ingredients_df["is_substitutable"] = pd.Series(
        [""] * len(ingredients_df),
        dtype="object"
    )

    ingredients_df["is_omittable"] = pd.Series(
        [""] * len(ingredients_df),
        dtype="object"
    )

    ingredients_df["classification_status"] = pd.Series(
        ["PENDING"] * len(ingredients_df),
        dtype="object"
    )

    # --------------------------------------------------------
    # PREPARE CLASSIFICATION RECORDS
    # --------------------------------------------------------

    records = []

    for position, row in ingredients_df.iterrows():

        recipe_id = int(row["recipe_id"])

        records.append({
            "row_position": position,
            "question_key": f"ingredient_{position + 1:04d}",
            "recipe_id": recipe_id,
            "recipe_context": recipe_lookup[recipe_id],
            "original_ingredient": clean_value(
                row["original_ingredient"]
            ),
            "quantity": clean_value(row["quantity"]),
            "unit": clean_value(row["unit"]),
            "ingredient": clean_value(row["ingredient"]),
            "size": clean_value(row["size"]),
            "preparation": clean_value(row["preparation"])
        })

    total_ingredients = len(ingredients_df)

    # --------------------------------------------------------
    # CREATE SOURCE ROW HASHES
    # --------------------------------------------------------

    source_columns = list(ingredients_df.columns)

    source_hashes = [
        get_source_row_hash(row, source_columns)
        for _, row in ingredients_df.iterrows()
    ]

    # --------------------------------------------------------
    # LOAD CHECKPOINT
    # --------------------------------------------------------

    checkpoint_data = load_checkpoint(
        total_ingredients,
        source_hashes,
        source_columns
    )

    # --------------------------------------------------------
    # APPLY RECOVERED CLASSIFICATIONS
    # --------------------------------------------------------

    for position, result in checkpoint_data.items():

        ingredients_df.at[
            position, "is_substitutable"
        ] = result["is_substitutable"]

        ingredients_df.at[
            position, "is_omittable"
        ] = result["is_omittable"]

        ingredients_df.at[
            position, "classification_status"
        ] = "COMPLETED"

    # --------------------------------------------------------
    # SELECT UNPROCESSED INGREDIENTS
    # --------------------------------------------------------

    remaining_records = [
        record
        for record in records
        if record["row_position"] not in checkpoint_data
    ]

    batches = [
        remaining_records[i:i + BATCH_SIZE]
        for i in range(0, len(remaining_records), BATCH_SIZE)
    ]

    total_batches = len(batches)

    print(f"\nTotal ingredients: {total_ingredients}")
    print(f"Already completed: {len(checkpoint_data)}")
    print(f"Remaining ingredients: {len(remaining_records)}")
    print(f"Remaining batches: {total_batches}")
    print(f"Batch size: {BATCH_SIZE}")
    print(
        f"Concurrent requests: {MAX_CONCURRENT_REQUESTS}"
    )

    # --------------------------------------------------------
    # PROCESS REMAINING BATCHES
    # --------------------------------------------------------

    with ThreadPoolExecutor(
        max_workers=MAX_CONCURRENT_REQUESTS
    ) as executor:

        futures = {
            executor.submit(
                process_batch,
                batch_number,
                batch
            ): batch
            for batch_number, batch in enumerate(
                batches,
                start=1
            )
        }

        for future in as_completed(futures):

            batch = futures[future]

            try:
                batch_results = future.result()

            except Exception as error:

                print(
                    f"Unexpected batch error: {error}"
                )

                batch_results = {
                    item["row_position"]: {
                        "is_substitutable": "",
                        "is_omittable": "",
                        "classification_status": "FAILED"
                    }
                    for item in batch
                }

            # -----------------------------------------------
            # APPLY RESULTS
            # -----------------------------------------------

            for position, result in batch_results.items():

                ingredients_df.at[
                    position, "is_substitutable"
                ] = result["is_substitutable"]

                ingredients_df.at[
                    position, "is_omittable"
                ] = result["is_omittable"]

                ingredients_df.at[
                    position, "classification_status"
                ] = result["classification_status"]

                if result["classification_status"] == "COMPLETED":

                    checkpoint_data[position] = {
                        "row_position": position,
                        "source_row_hash": source_hashes[position],
                        "is_substitutable": result["is_substitutable"],
                        "is_omittable": result["is_omittable"],
                        "classification_status": "COMPLETED"
                    }

            # -----------------------------------------------
            # SAVE CHECKPOINT AFTER EACH FINISHED BATCH
            # -----------------------------------------------

            save_checkpoint(checkpoint_data)

            print(
                f"Checkpoint updated: "
                f"{len(checkpoint_data)}/{total_ingredients} "
                "ingredients completed."
            )

    # --------------------------------------------------------
    # VALIDATE CLASSIFICATION RESULTS
    # --------------------------------------------------------

    successful = ingredients_df[
        ingredients_df["classification_status"] == "COMPLETED"
    ]

    failed = ingredients_df[
        ingredients_df["classification_status"] == "FAILED"
    ]

    pending = ingredients_df[
        ingredients_df["classification_status"] == "PENDING"
    ]

    valid_flags = ["Yes", "No"]

    for column in [
        "is_substitutable",
        "is_omittable"
    ]:

        if not successful[column].isin(valid_flags).all():
            raise ValueError(
                f"Invalid classification values in {column}."
            )

    successful_count = len(successful)
    failed_count = len(failed)
    pending_count = len(pending)

    if (
        successful_count + failed_count + pending_count
        != total_ingredients
    ):
        raise ValueError(
            "Classification counts do not match input ingredient count."
        )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\nM08 INGREDIENT CLASSIFICATION SUMMARY")
    print("=" * 45)

    print(f"Total ingredients: {total_ingredients}")
    print(f"Successful: {successful_count}")
    print(f"Failed: {failed_count}")
    print(f"Pending: {pending_count}")

    # --------------------------------------------------------
    # STOP IF CLASSIFICATION IS INCOMPLETE
    # --------------------------------------------------------

    if failed_count or pending_count:

        log_pipeline(
            MILESTONE,
            "Review",
            (
                f"M08 incomplete. Completed: {successful_count}; "
                f"failed: {failed_count}; pending: {pending_count}. "
                "Successful classifications are saved in the checkpoint."
            )
        )

        raise ValueError(
            f"M08 incomplete: {failed_count} ingredients failed "
            f"and {pending_count} remain pending. "
            f"Successful classifications are saved in "
            f"{CHECKPOINT_FILE}. Rerun M08 to resume."
        )

    # --------------------------------------------------------
    # SAVE FINAL OUTPUT
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    ingredients_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # SUMMARY DISTRIBUTIONS
    # --------------------------------------------------------

    print("\nSubstitutability distribution:")

    print(
        successful["is_substitutable"]
        .value_counts()
        .reindex(["Yes", "No"], fill_value=0)
        .to_string()
    )

    print("\nOmissibility distribution:")

    print(
        successful["is_omittable"]
        .value_counts()
        .reindex(["Yes", "No"], fill_value=0)
        .to_string()
    )

    print(f"\nOutput saved to: {OUTPUT_FILE}")
    print(f"Checkpoint saved to: {CHECKPOINT_FILE}")

    # --------------------------------------------------------
    # PIPELINE LOGGING
    # --------------------------------------------------------

    log_pipeline(
        MILESTONE,
        "Decision",
        (
            f"Successfully classified all {successful_count} "
            "ingredients. "
            f"Substitutable Yes: "
            f"{(successful['is_substitutable'] == 'Yes').sum()}; "
            f"Substitutable No: "
            f"{(successful['is_substitutable'] == 'No').sum()}; "
            f"Omittable Yes: "
            f"{(successful['is_omittable'] == 'Yes').sum()}; "
            f"Omittable No: "
            f"{(successful['is_omittable'] == 'No').sum()}."
        )
    )

    log_pipeline(
        MILESTONE,
        "Review",
        (
            "Review conservative, independent substitutability "
            "and omissibility decisions in the context of each "
            "parent recipe."
        )
    )

    print("\nM08 completed successfully.")
