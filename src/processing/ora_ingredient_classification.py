
import os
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

MODEL_NAME = "typesafe/jev-1.14"
API_URL = "https://openrouter.ai/api/alpha/decisions"

ORA_DIR = PROCESSED_DATA_DIR / "ora"

INGREDIENT_INPUT = ORA_DIR / "ora_ingredients_10.csv"
RECIPE_INPUT = ORA_DIR / "ora_recipes_7.csv"
OUTPUT_PATH = ORA_DIR / "ora_ingredients_11.csv"
CHECKPOINT_PATH = ORA_DIR / "ora_ingredients_11_checkpoint.csv"

BATCH_SIZE = 5
MAX_CONCURRENT_REQUESTS = 1
MAX_RETRIES = 3
REQUEST_TIMEOUT = 120

# None processes all eligible records.
TEST_LIMIT = None


# ==========================================================
# CLASSIFICATION INSTRUCTIONS
# ==========================================================

TASK_INSTRUCTIONS = """
You are an expert culinary ingredient classification system.

Your task is to classify individual recipe ingredients using the
complete recipe context.

For each ingredient, independently determine:

1. is_substitutable
2. is_omittable

You must consider:
- Recipe title
- Recipe culture
- Complete ingredient list
- Cooking directions
- The specific ingredient being classified
- The ingredient's quantity, unit, size and preparation

Do not classify an ingredient in isolation.

==================================================
1. IS_SUBSTITUTABLE
==================================================

Question:
Can this ingredient be replaced with a suitable alternative
without fundamentally changing the recipe's identity, character
or intended result?

Answer YES when:
- A suitable culinary alternative exists.
- The alternative can perform the ingredient's relevant role.
- The substitution is reasonable in the context of this recipe
  and its culture.

Answer NO when:
- The ingredient is fundamental to the identity of the dish.
- No reasonable alternative would preserve its essential role.
- Replacing it would fundamentally change the intended dish.

Consider the ingredient's function, not merely whether another
ingredient exists that could replace it.

==================================================
2. IS_OMITTABLE
==================================================

Question:
Can this ingredient be completely removed without replacing it
while preserving the essential identity and intended result
of the recipe?

Answer YES when:
- The ingredient is optional or supplementary.
- Removing it would not fundamentally change the dish.
- The dish can reasonably be prepared without it.

Answer NO when:
- The ingredient is essential to the dish.
- Removing it would fundamentally change the dish.
- It provides an essential structural, functional or defining
  culinary role.

==================================================
3. IMPORTANT DISTINCTION
==================================================

Substitutability and omittability are independent decisions.

An ingredient can be substitutable but not omittable.

Example:
Chicken in a chicken curry:
- is_substitutable = YES, because another suitable protein
  may replace it.
- is_omittable = NO, because removing the protein entirely
  changes the essential character of the dish.

Do not automatically assign the same answer to both questions.

==================================================
4. CULTURAL AND RECIPE CONTEXT
==================================================

Consider the recipe's culture and culinary identity.

Do not assume that ingredients commonly used in one cuisine
have the same role in another cuisine.

Consider:
- Traditional use of the ingredient.
- Its role in the cooking method.
- Its contribution to flavour, texture, structure or identity.
- Whether the recipe could reasonably exist without it.

Do not classify an ingredient as omittable merely because
it is used in a small quantity.

Do not classify an ingredient as non-substitutable merely
because it is traditional.

==================================================
5. CLASSIFICATION RULES
==================================================

1. Evaluate each ingredient independently.
2. Use the complete recipe context.
3. Do not modify ingredient names or descriptions.
4. Do not invent ingredients or substitutions.
5. Do not confuse a possible substitute with omission.
6. Return YES or NO for both questions.
7. Do not return uncertain, maybe or other labels.
"""


# ==========================================================
# HELPERS
# ==========================================================

def clean_value(value):
    """Convert values into safe strings."""

    if pd.isna(value):
        return ""

    return str(value).strip()


def normalize_recipe_id(value):
    """Normalize recipe IDs for joining recipe and ingredient files."""

    if pd.isna(value):
        return ""

    try:
        return str(int(float(value)))
    except (ValueError, TypeError):
        return str(value).strip()


def normalize_choice(value):
    """Normalize and validate a JEV Yes/No answer."""

    if isinstance(value, dict):
        value = value.get("choice", "")

    answer = str(value).strip().casefold()

    if answer == "yes":
        return "Yes"

    if answer == "no":
        return "No"

    raise ValueError(f"Invalid classification answer: {value}")


# ==========================================================
# CHECKPOINT MANAGEMENT
# ==========================================================

CHECKPOINT_COLUMNS = [
    "row_id",
    "recipe_id",
    "original_ingredient",
    "is_substitutable",
    "is_omittable",
    "model",
    "input_file",
]


def load_checkpoint(ingredients_df):
    """
    Load and validate previously completed classifications.

    Only successful classifications are stored in the checkpoint.
    """

    if not CHECKPOINT_PATH.exists():
        print("No existing checkpoint found. Starting fresh.")
        return {}

    checkpoint_df = pd.read_csv(CHECKPOINT_PATH)

    missing = [
        column
        for column in CHECKPOINT_COLUMNS
        if column not in checkpoint_df.columns
    ]

    if missing:
        raise ValueError(
            f"Checkpoint is missing columns: {missing}"
        )

    if checkpoint_df.empty:
        print("Existing checkpoint is empty. Starting fresh.")
        return {}

    if not checkpoint_df["model"].eq(MODEL_NAME).all():
        raise ValueError(
            "Checkpoint model does not match the current model."
        )

    if not checkpoint_df["input_file"].eq(
        INGREDIENT_INPUT.name
    ).all():
        raise ValueError(
            "Checkpoint input file does not match the current input."
        )

    if checkpoint_df["row_id"].duplicated().any():
        raise ValueError(
            "Duplicate row IDs found in the checkpoint."
        )

    completed = {}

    for _, saved in checkpoint_df.iterrows():

        try:
            row_id = int(saved["row_id"])
        except (ValueError, TypeError):
            raise ValueError(
                f"Invalid row ID in checkpoint: {saved['row_id']}"
            )

        if row_id < 0 or row_id >= len(ingredients_df):
            raise ValueError(
                f"Checkpoint row ID {row_id} is outside the input dataset."
            )

        current = ingredients_df.loc[row_id]

        saved_recipe_id = normalize_recipe_id(
            saved["recipe_id"]
        )

        current_recipe_id = normalize_recipe_id(
            current["recipe_id"]
        )

        saved_original = clean_value(
            saved["original_ingredient"]
        )

        current_original = clean_value(
            current["original_ingredient"]
        )

        if (
            saved_recipe_id != current_recipe_id
            or saved_original != current_original
        ):
            raise ValueError(
                f"Checkpoint identity mismatch for row {row_id}. "
                "The input data may have changed."
            )

        completed[row_id] = {
            "is_substitutable": normalize_choice(
                saved["is_substitutable"]
            ),
            "is_omittable": normalize_choice(
                saved["is_omittable"]
            ),
        }

    print(
        f"Checkpoint loaded: {len(completed)} "
        "previously completed records."
    )

    return completed


def save_checkpoint(ingredients_df, successful_records):
    """
    Save all successful classifications atomically.

    Failed batches are never added to the checkpoint.
    """

    checkpoint_records = []

    for row_id, result in successful_records.items():

        row = ingredients_df.loc[row_id]

        checkpoint_records.append({
            "row_id": row_id,
            "recipe_id": normalize_recipe_id(
                row["recipe_id"]
            ),
            "original_ingredient": clean_value(
                row["original_ingredient"]
            ),
            "is_substitutable": result["is_substitutable"],
            "is_omittable": result["is_omittable"],
            "model": MODEL_NAME,
            "input_file": INGREDIENT_INPUT.name,
        })

    checkpoint_df = pd.DataFrame(
        checkpoint_records,
        columns=CHECKPOINT_COLUMNS,
    )

    CHECKPOINT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = CHECKPOINT_PATH.with_name(
        CHECKPOINT_PATH.stem + ".tmp.csv"
    )

    checkpoint_df.to_csv(
        temp_path,
        index=False,
    )

    os.replace(
        temp_path,
        CHECKPOINT_PATH,
    )

    print(
        f"Checkpoint saved: {len(successful_records)} "
        "successful records."
    )


# ==========================================================
# BUILD QUESTIONS AND STATE
# ==========================================================

def build_batch_payload(batch_records):
    """
    Build the JEV state and two independent questions
    for every ingredient in the batch.
    """

    state = {
        "task": TASK_INSTRUCTIONS,
    }

    questions = {}

    for position, record in enumerate(batch_records, start=1):

        ingredient_key = f"ingredient_{position:04d}"

        state[ingredient_key] = {
            "recipe_id": record["recipe_id"],

            "recipe_context": {
                "title": record["title"],
                "culture": record["culture"],
                "complete_ingredients": record["recipe_ingredients"],
                "directions": record["directions"],
            },

            "ingredient": {
                "original_ingredient": record["original_ingredient"],
                "quantity": record["quantity"],
                "unit": record["unit"],
                "ingredient_name": record["ingredient"],
                "size": record["size"],
                "preparation": record["preparation"],
            },
        }

        questions[f"{ingredient_key}_substitutable"] = {
            "type": "choice",
            "instructions": (
                "Can this ingredient be replaced with a suitable "
                "alternative while preserving the essential identity "
                "and intended result of this recipe? Consider the "
                "complete recipe context and culture. Answer Yes or No."
            ),
            "criteria": {
                "Yes": (
                    "A suitable culinary alternative can replace "
                    "the ingredient without fundamentally changing "
                    "the recipe's identity or intended result."
                ),
                "No": (
                    "The ingredient has an essential role and no "
                    "reasonable alternative can preserve the "
                    "recipe's essential identity and intended result."
                ),
            },
        }

        questions[f"{ingredient_key}_omittable"] = {
            "type": "choice",
            "instructions": (
                "Can this ingredient be completely removed without "
                "replacement while preserving the essential identity "
                "and intended result of this recipe? Consider the "
                "complete recipe context and culture. Answer Yes or No."
            ),
            "criteria": {
                "Yes": (
                    "The ingredient can be removed without replacement "
                    "without fundamentally changing the recipe."
                ),
                "No": (
                    "Removing the ingredient would fundamentally "
                    "change the recipe's essential identity, structure "
                    "or intended result."
                ),
            },
        }

    return {
        "model": MODEL_NAME,
        "state": state,
        "questions": questions,
    }


# ==========================================================
# JEV API REQUEST
# ==========================================================

def query_jev(batch_records):

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is missing from .env")

    payload = build_batch_payload(batch_records)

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

            result = response.json()

            if not isinstance(result, dict):
                raise ValueError("JEV returned an invalid response.")

            answers = result.get("answers")

            if not isinstance(answers, dict):
                raise ValueError(
                    "JEV response does not contain an answers object."
                )

            return answers

        except Exception as error:

            print(
                f"JEV attempt {attempt}/{MAX_RETRIES} failed: {error}"
            )

            if attempt == MAX_RETRIES:
                raise

            time.sleep(2 ** attempt)


# ==========================================================
# PROCESS ONE BATCH
# ==========================================================

def process_batch(batch_records):

    answers = query_jev(batch_records)

    corrected = {}

    for position, record in enumerate(batch_records, start=1):

        ingredient_key = f"ingredient_{position:04d}"

        substitutable_key = (
            f"{ingredient_key}_substitutable"
        )

        omittable_key = (
            f"{ingredient_key}_omittable"
        )

        if substitutable_key not in answers:
            raise ValueError(
                f"Missing answer: {substitutable_key}"
            )

        if omittable_key not in answers:
            raise ValueError(
                f"Missing answer: {omittable_key}"
            )

        is_substitutable = normalize_choice(
            answers[substitutable_key]
        )

        is_omittable = normalize_choice(
            answers[omittable_key]
        )

        corrected[record["row_id"]] = {
            "is_substitutable": is_substitutable,
            "is_omittable": is_omittable,
        }

    return corrected


# ==========================================================
# LOAD RECIPE CONTEXT
# ==========================================================

def build_recipe_lookup(recipes_df):

    required_columns = [
        "recipe_id",
        "title",
        "culture",
        "ingredients",
        "directions",
    ]

    missing = [
        column
        for column in required_columns
        if column not in recipes_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing recipe context columns: {missing}"
        )

    recipes_df = recipes_df.copy()

    recipes_df["_recipe_key"] = (
        recipes_df["recipe_id"].apply(normalize_recipe_id)
    )

    if recipes_df["_recipe_key"].duplicated().any():
        raise ValueError(
            "Duplicate recipe IDs found in ORA recipe context."
        )

    lookup = {}

    for _, row in recipes_df.iterrows():

        recipe_key = row["_recipe_key"]

        lookup[recipe_key] = {
            "title": clean_value(row["title"]),
            "culture": clean_value(row["culture"]),
            "recipe_ingredients": clean_value(row["ingredients"]),
            "directions": clean_value(row["directions"]),
        }

    return lookup


# ==========================================================
# MAIN PIPELINE FUNCTION
# ==========================================================

def classify_ora_ingredients():

    print("\nORA M14 - INGREDIENT CLASSIFICATION")
    print("=" * 60)

    # ------------------------------------------------------
    # LOAD INPUT FILES
    # ------------------------------------------------------

    if not INGREDIENT_INPUT.exists():
        raise FileNotFoundError(INGREDIENT_INPUT)

    if not RECIPE_INPUT.exists():
        raise FileNotFoundError(RECIPE_INPUT)

    ingredients_df = pd.read_csv(INGREDIENT_INPUT)
    recipes_df = pd.read_csv(RECIPE_INPUT)

    ingredients_df = ingredients_df.reset_index(drop=True)

    original_row_count = len(ingredients_df)

    print(f"Ingredient records: {original_row_count}")
    print(f"Recipe records: {len(recipes_df)}")

    required_ingredient_columns = [
        "recipe_id",
        "original_ingredient",
        "quantity",
        "unit",
        "ingredient",
        "size",
        "preparation",
        "llm_status",
    ]

    missing = [
        column
        for column in required_ingredient_columns
        if column not in ingredients_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing ingredient columns: {missing}"
        )

    # ------------------------------------------------------
    # BUILD RECIPE CONTEXT
    # ------------------------------------------------------

    recipe_lookup = build_recipe_lookup(recipes_df)

    ingredients_df["_recipe_key"] = (
        ingredients_df["recipe_id"].apply(normalize_recipe_id)
    )

    missing_recipe_ids = (
        set(ingredients_df["_recipe_key"])
        - set(recipe_lookup.keys())
    )

    if missing_recipe_ids:
        raise ValueError(
            "Recipe context missing for recipe IDs: "
            f"{sorted(missing_recipe_ids)}"
        )

    # ------------------------------------------------------
    # INITIALIZE CLASSIFICATION COLUMNS
    # ------------------------------------------------------

    ingredients_df["is_substitutable"] = ""
    ingredients_df["is_omittable"] = ""

    ingredients_df["classification_status"] = "PENDING"

    # ------------------------------------------------------
    # EXCLUDE ONLY FAILED LLM PARSING RECORDS
    # ------------------------------------------------------

    failed_mask = (
        ingredients_df["llm_status"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
        .eq("failed")
    )

    ingredients_df.loc[
        failed_mask,
        "classification_status"
    ] = "SKIPPED_FAILED"

    eligible_indices = ingredients_df.index[
        ~failed_mask
    ].tolist()

    total_eligible = len(eligible_indices)
    total_skipped = int(failed_mask.sum())

    print(f"Eligible for classification: {total_eligible}")
    print(
        f"Skipped because llm_status is FAILED: {total_skipped}"
    )

    # ------------------------------------------------------
    # PREPARE CLASSIFICATION RECORDS
    # ------------------------------------------------------

    records = []

    for idx in eligible_indices:

        row = ingredients_df.loc[idx]

        recipe_key = normalize_recipe_id(row["recipe_id"])
        context = recipe_lookup[recipe_key]

        records.append({
            "row_id": int(idx),
            "recipe_id": recipe_key,

            "title": context["title"],
            "culture": context["culture"],
            "recipe_ingredients": context["recipe_ingredients"],
            "directions": context["directions"],

            "original_ingredient": clean_value(
                row["original_ingredient"]
            ),
            "quantity": clean_value(row["quantity"]),
            "unit": clean_value(row["unit"]),
            "ingredient": clean_value(row["ingredient"]),
            "size": clean_value(row["size"]),
            "preparation": clean_value(row["preparation"]),
        })

    # ------------------------------------------------------
    # OPTIONAL TEST LIMIT
    # ------------------------------------------------------

    if TEST_LIMIT is not None:

        records = records[:TEST_LIMIT]

        print(
            f"TEST MODE: Processing {len(records)} "
            "eligible ingredient records."
        )

    # ------------------------------------------------------
    # LOAD CHECKPOINT
    # ------------------------------------------------------

    successful_records = load_checkpoint(ingredients_df)

    # Restore previously completed classifications.
    for row_id, result in successful_records.items():

        if failed_mask.iloc[row_id]:
            raise ValueError(
                f"Checkpoint contains a classification for "
                f"FAILED parsing record {row_id}."
            )

        ingredients_df.at[
            row_id, "is_substitutable"
        ] = result["is_substitutable"]

        ingredients_df.at[
            row_id, "is_omittable"
        ] = result["is_omittable"]

        ingredients_df.at[
            row_id, "classification_status"
        ] = "COMPLETED"

    # Only records without saved classifications are processed.
    records_to_process = [
        record
        for record in records
        if record["row_id"] not in successful_records
    ]

    print(
        f"Previously completed records: {len(successful_records)}"
    )

    print(
        f"Remaining records to process: {len(records_to_process)}"
    )

    # ------------------------------------------------------
    # CREATE REMAINING BATCHES
    # ------------------------------------------------------

    batches = [
        records_to_process[i:i + BATCH_SIZE]
        for i in range(0, len(records_to_process), BATCH_SIZE)
    ]

    print(f"JEV batches remaining: {len(batches)}")

    failed_classification_ids = set()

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

                results = future.result()

                successful_records.update(results)

                # Save after every successful batch.
                save_checkpoint(
                    ingredients_df,
                    successful_records,
                )

                print(
                    f"Batch completed: "
                    f"{len(results)} ingredient records."
                )

            except Exception as error:

                batch_ids = {
                    record["row_id"]
                    for record in batch
                }

                failed_classification_ids.update(batch_ids)

                print(
                    f"Batch failed for rows "
                    f"{sorted(batch_ids)}: {error}"
                )

    # ------------------------------------------------------
    # UPDATE CLASSIFICATION RESULTS
    # ------------------------------------------------------

    for row_id, result in successful_records.items():

        ingredients_df.at[
            row_id, "is_substitutable"
        ] = result["is_substitutable"]

        ingredients_df.at[
            row_id, "is_omittable"
        ] = result["is_omittable"]

        ingredients_df.at[
            row_id, "classification_status"
        ] = "COMPLETED"

    for row_id in failed_classification_ids:

        ingredients_df.at[
            row_id, "classification_status"
        ] = "FAILED"

    # ------------------------------------------------------
    # REMOVE TEMPORARY JOIN COLUMN
    # ------------------------------------------------------

    ingredients_df.drop(
        columns=["_recipe_key"],
        inplace=True,
    )

    # ------------------------------------------------------
    # VALIDATE OUTPUT
    # ------------------------------------------------------

    if len(ingredients_df) != original_row_count:
        raise ValueError(
            "Ingredient row count changed during classification."
        )

    if ingredients_df["original_ingredient"].isna().sum() != (
        pd.read_csv(INGREDIENT_INPUT)["original_ingredient"].isna().sum()
    ):
        raise ValueError(
            "Original ingredient descriptions were altered."
        )

    completed_mask = (
        ingredients_df["classification_status"] == "COMPLETED"
    )

    invalid_completed = ingredients_df[
        completed_mask
        & (
            ~ingredients_df["is_substitutable"].isin(["Yes", "No"])
            | ~ingredients_df["is_omittable"].isin(["Yes", "No"])
        )
    ]

    if not invalid_completed.empty:
        raise ValueError(
            "Completed records contain invalid classification values."
        )

    # Confirm that FAILED parsing records were not classified.
    skipped_failed = ingredients_df[
        ingredients_df["classification_status"] == "SKIPPED_FAILED"
    ]

    if not skipped_failed.empty:

        if (
            skipped_failed["is_substitutable"].fillna("").ne("").any()
            or skipped_failed["is_omittable"].fillna("").ne("").any()
        ):
            raise ValueError(
                "A record with llm_status FAILED was classified."
            )

    # ------------------------------------------------------
    # SAVE OUTPUT
    # ------------------------------------------------------

    ingredients_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # ------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------

    completed_count = int(completed_mask.sum())

    failed_count = len(failed_classification_ids)

    status_counts = (
        ingredients_df["classification_status"]
        .value_counts()
        .to_dict()
    )

    print("\nM14 SUMMARY")
    print("=" * 60)
    print(f"Original ingredient records: {original_row_count}")
    print(f"Eligible records: {total_eligible}")
    print(f"Successfully classified: {completed_count}")
    print(f"Classification failures: {failed_count}")
    print(f"Skipped FAILED parsing records: {total_skipped}")
    print(f"Final output records: {len(ingredients_df)}")

    print("\nClassification status:")
    for status, count in status_counts.items():
        print(f"{status}: {count}")

    print("\nSubstitutability:")
    print(
        ingredients_df.loc[
            completed_mask, "is_substitutable"
        ].value_counts().to_string()
    )

    print("\nOmittability:")
    print(
        ingredients_df.loc[
            completed_mask, "is_omittable"
        ].value_counts().to_string()
    )

    print(f"\nCheckpoint: {CHECKPOINT_PATH}")
    print(f"Output: {OUTPUT_PATH}")

    log_pipeline(
        "Classification as omittable/substitutable",
        "Decision",
        f"Classified {completed_count} ORA ingredient records "
        f"using {MODEL_NAME}. Skipped {total_skipped} records "
        "with llm_status FAILED. Both classification flags "
        "were evaluated independently."
    )

    if failed_count:

        log_pipeline(
            "Classification as omittable/substitutable ",
            "Review",
            f"{failed_count} ingredient records failed M14 "
            "classification and require review."
        )

    # Save output first, then stop downstream processing
    # if any eligible records failed classification.
    if failed_count:

        raise ValueError(
            f"M14 classification incomplete: {failed_count} "
            "eligible records failed. See saved output for details."
        )

    print("\nM14 completed successfully.")
