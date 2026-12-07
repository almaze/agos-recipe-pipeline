
import os
import time
import requests
import pandas as pd

from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

from config import HF_PROCESSED_DIR, PROJECT_ROOT
from src.utils.pipeline_logger import log_pipeline


# ============================================================
# CONFIGURATION
# ============================================================

MILESTONE = "M08 - HF Ingredient Classification"

MODEL_NAME = "typesafe/jev-1.14"
API_URL = "https://openrouter.ai/api/alpha/decisions"

INPUT_FILE = HF_PROCESSED_DIR / "hf_ingredients_5.5.csv"
RECIPE_FILE = HF_PROCESSED_DIR / "hf_recipes_5.csv"
OUTPUT_FILE = HF_PROCESSED_DIR / "hf_ingredients_6.csv"

BATCH_SIZE = 5
MAX_CONCURRENT_REQUESTS = 3
MAX_RETRIES = 3
REQUEST_TIMEOUT = 120


# Load environment variables
load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError("OPENROUTER_API_KEY is missing from .env")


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

            if not isinstance(answers, dict):
                raise ValueError(
                    "JEV response does not contain valid answers."
                )

            expected_questions = set(questions.keys())

            if set(answers.keys()) != expected_questions:
                raise ValueError(
                    "JEV returned missing or unexpected answers."
                )

            batch_results = {}

            for item in batch:

                key = item["question_key"]

                substitutable = answers[
                    f"{key}_substitutable"
                ].get("choice")

                omittable = answers[
                    f"{key}_omittable"
                ].get("choice")

                substitutable = str(
                    substitutable
                ).strip().capitalize()

                omittable = str(
                    omittable
                ).strip().capitalize()

                if substitutable not in ("Yes", "No"):
                    raise ValueError(
                        f"Invalid substitutability answer for {key}."
                    )

                if omittable not in ("Yes", "No"):
                    raise ValueError(
                        f"Invalid omissibility answer for {key}."
                    )

                batch_results[item["row_position"]] = {
                    "is_substitutable": substitutable,
                    "is_omittable": omittable,
                    "classification_status": "COMPLETED"
                }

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

    # Load ingredient and recipe datasets
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Ingredient input not found: {INPUT_FILE}")

    if not RECIPE_FILE.exists():
        raise FileNotFoundError(f"Recipe input not found: {RECIPE_FILE}")

    ingredients_df = pd.read_csv(INPUT_FILE).reset_index(drop=True)
    recipes_df = pd.read_csv(RECIPE_FILE)

    # Validate required columns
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

    # Convert recipe IDs to nullable integers
    ingredients_df["recipe_id"] = pd.to_numeric(
        ingredients_df["recipe_id"],
        errors="coerce"
    ).astype("Int64")

    recipes_df["recipe_id"] = pd.to_numeric(
        recipes_df["recipe_id"],
        errors="coerce"
    ).astype("Int64")

    if ingredients_df["recipe_id"].isna().any():
        raise ValueError("Missing recipe IDs in ingredient dataset.")

    if recipes_df["recipe_id"].isna().any():
        raise ValueError("Missing recipe IDs in recipe dataset.")

    if recipes_df["recipe_id"].duplicated().any():
        raise ValueError("Duplicate recipe IDs in recipe dataset.")

    # Build recipe context lookup
    recipe_lookup = build_recipe_lookup(recipes_df)

    # Validate ingredient-to-recipe relationships
    missing_ids = set(
        ingredients_df["recipe_id"].astype(int)
    ) - set(recipe_lookup.keys())

    if missing_ids:
        raise ValueError(
            f"Recipe context missing for IDs: {missing_ids}"
        )

    total_ingredients = len(ingredients_df)

    if total_ingredients == 0:
        raise ValueError("No ingredients found for classification.")

    # Initialize classification columns
    ingredients_df["is_substitutable"] = ""
    ingredients_df["is_omittable"] = ""
    ingredients_df["classification_status"] = "PENDING"

    # Prepare classification records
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

    # Create batches
    batches = [
        records[i:i + BATCH_SIZE]
        for i in range(0, len(records), BATCH_SIZE)
    ]

    total_batches = len(batches)

    print(f"Total ingredients: {total_ingredients}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Total batches: {total_batches}")
    print(
        f"Concurrent requests: {MAX_CONCURRENT_REQUESTS}"
    )

    # Process batches concurrently
    with ThreadPoolExecutor(
        max_workers=MAX_CONCURRENT_REQUESTS
    ) as executor:

        futures = {
            executor.submit(
                process_batch,
                batch_number,
                batch
            ): batch_number

            for batch_number, batch in enumerate(
                batches, start=1
            )
        }

        for future in as_completed(futures):

            batch_results = future.result()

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

    # Validate results
    successful = ingredients_df[
        ingredients_df["classification_status"] == "COMPLETED"
    ]

    failed = ingredients_df[
        ingredients_df["classification_status"] != "COMPLETED"
    ]

    if not successful.empty:

        valid_flags = ["Yes", "No"]

        for column in [
            "is_substitutable",
            "is_omittable"
        ]:
            if not successful[column].isin(valid_flags).all():
                raise ValueError(
                    f"Invalid classification values in {column}."
                )

    # Save output, including failed records for inspection
    ingredients_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    successful_count = len(successful)
    failed_count = len(failed)

    # Summary
    print("\nM08 INGREDIENT CLASSIFICATION SUMMARY")
    print("=" * 45)
    print(f"Total ingredients: {total_ingredients}")
    print(f"Successful: {successful_count}")
    print(f"Failed: {failed_count}")

    print("\nSubstitutability distribution:")
    print(
        successful["is_substitutable"].value_counts().to_string()
    )

    print("\nOmissibility distribution:")
    print(
        successful["is_omittable"].value_counts().to_string()
    )

    print(f"\nOutput saved to: {OUTPUT_FILE}")

    # Log decision
    log_pipeline(
        MILESTONE,
        "Decision",
        (
            f"Classified {successful_count} of "
            f"{total_ingredients} ingredients. "
            f"Failed: {failed_count}."
        )
    )

    # Log review
    log_pipeline(
        MILESTONE,
        "Review",
        (
            "Review conservative, independent substitutability "
            "and omissibility decisions in the context of each "
            "parent recipe."
        )
    )

    # Stop downstream processing if incomplete
    if failed_count:
        raise ValueError(
            f"M08 incomplete: {failed_count} ingredients failed "
            "classification. Downstream processing must stop."
        )
