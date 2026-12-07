
import os
import time
import json
import hashlib
import threading
import requests
import pandas as pd

from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

from config import PROCESSED_DATA_DIR, PROJECT_ROOT
from src.utils.pipeline_logger import log_pipeline


# ============================================================
# CONFIGURATION
# ============================================================

MILESTONE = "ORA M05"

MODEL_NAME = "typesafe/jev-1.14"
API_URL = "https://openrouter.ai/api/alpha/decisions"

ORA_DIR = PROCESSED_DATA_DIR / "ora"

INPUT_FILE = ORA_DIR / "ora_recipes_4.csv"
OUTPUT_FILE = ORA_DIR / "ora_recipes_5.csv"
CHECKPOINT_FILE = ORA_DIR / "ora_recipes_5_checkpoint.csv"

BATCH_SIZE = 3
MAX_CONCURRENT_REQUESTS = 3
MAX_RETRIES = 3
REQUEST_TIMEOUT = 120

RECIPE_COLUMNS = [
    "title",
    "culture",
    "ingredients",
    "directions"
]

VALID_CATEGORIES = [
    "Main",
    "Side",
    "Soup",
    "Salad",
    "Protein",
    "Others",
]

MEAL_TYPES = [
    "Breakfast",
    "Lunch",
    "Dinner",
    "Snack",
]

CATEGORY_ID_MAPPING = {
    "Main": 5,
    "Side": 10,
    "Soup": 3,
    "Salad": None,
    "Protein": None,
    "Others": None,
}

CHECKPOINT_COLUMNS = [
    "row_position",
    "input_signature",
    "category",
    "category_id",
    "meal_type",
    "classification_status",
    "classification_cost",
]


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError(
        "OPENROUTER_API_KEY is missing from the root .env file."
    )


# ============================================================
# SHARED CHECKPOINT STATE
# ============================================================

checkpoint_records = {}
checkpoint_lock = threading.Lock()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def clean_value(value):

    if pd.isna(value):
        return ""

    return str(value).strip()


def create_input_signature(row):

    relevant_fields = [
        clean_value(row["title"]),
        clean_value(row["culture"]),
        clean_value(row["ingredients"]),
        clean_value(row["directions"]),
    ]

    content = json.dumps(
        relevant_fields,
        ensure_ascii=False
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def validate_classification(result):

    category = result.get("category")

    if category not in VALID_CATEGORIES:
        return False

    expected_id = CATEGORY_ID_MAPPING[category]
    actual_id = result.get("category_id")

    if expected_id is None:

        if pd.notna(actual_id):
            return False

    elif pd.isna(actual_id) or int(actual_id) != expected_id:
        return False

    meal_type = result.get("meal_type", "")

    if not isinstance(meal_type, str) or not meal_type.strip():
        return False

    assigned = meal_type.split(";")

    if (
        not assigned
        or len(assigned) != len(set(assigned))
        or not set(assigned).issubset(set(MEAL_TYPES))
    ):
        return False

    return True


# ============================================================
# CHECKPOINT MANAGEMENT
# ============================================================

def save_checkpoint_locked():

    """
    Save successful classifications using atomic replacement.

    This function must be called while checkpoint_lock is held.
    """

    CHECKPOINT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_df = pd.DataFrame(
        list(checkpoint_records.values()),
        columns=CHECKPOINT_COLUMNS
    )

    temp_file = CHECKPOINT_FILE.with_name(
        CHECKPOINT_FILE.name + ".tmp"
    )

    checkpoint_df.to_csv(
        temp_file,
        index=False,
        encoding="utf-8-sig"
    )

    os.replace(
        temp_file,
        CHECKPOINT_FILE
    )


def load_checkpoint(df):

    """
    Load successful classifications from the previous run.

    A checkpoint record is reused only when:
    - Its row position exists in the current input.
    - Its input signature is unchanged.
    - Its classification result passes validation.
    """

    if not CHECKPOINT_FILE.exists():

        print("\nNo existing checkpoint found.")

        return {}

    checkpoint_df = pd.read_csv(
        CHECKPOINT_FILE
    )

    missing_columns = [
        column
        for column in CHECKPOINT_COLUMNS
        if column not in checkpoint_df.columns
    ]

    if missing_columns:

        raise ValueError(
            "Checkpoint is missing required columns: "
            f"{missing_columns}. Inspect or rename the checkpoint "
            "before continuing."
        )

    current_signatures = {
        position: create_input_signature(row)
        for position, (_, row) in enumerate(df.iterrows())
    }

    loaded = {}

    stale_count = 0
    invalid_count = 0

    for _, row in checkpoint_df.iterrows():

        if pd.isna(row["row_position"]):
            invalid_count += 1
            continue

        position = int(row["row_position"])

        if position not in current_signatures:
            stale_count += 1
            continue

        if (
            clean_value(row["input_signature"])
            != current_signatures[position]
        ):
            stale_count += 1
            continue

        category_id = (
            int(row["category_id"])
            if pd.notna(row["category_id"])
            else None
        )

        result = {
            "row_position": position,
            "input_signature": current_signatures[position],
            "category": clean_value(row["category"]),
            "category_id": category_id,
            "meal_type": clean_value(row["meal_type"]),
            "classification_status": "SUCCESS",
            "classification_cost": float(
                row["classification_cost"]
                if pd.notna(row["classification_cost"])
                else 0.0
            ),
        }

        if not validate_classification(result):
            invalid_count += 1
            continue

        loaded[position] = result

    print("\nCHECKPOINT SUMMARY")
    print("=" * 50)
    print(f"Valid successful records: {len(loaded)}")
    print(f"Stale records ignored: {stale_count}")
    print(f"Invalid records ignored: {invalid_count}")

    return loaded


def persist_successful_results(successful_results):

    """
    Save newly successful records immediately.

    Thread-safe because batches run concurrently.
    """

    if not successful_results:
        return

    with checkpoint_lock:

        for result in successful_results:

            position = result["row_position"]

            checkpoint_records[position] = result

        save_checkpoint_locked()


# ============================================================
# JEV QUESTIONS
# ============================================================

def build_questions(batch):

    questions = {}

    for item in batch:

        key = item["question_key"]

        # ----------------------------------------------------
        # CATEGORY CLASSIFICATION
        # ----------------------------------------------------

        questions[f"{key}_category"] = {
            "type": "choice",
            "instructions": (
                "Classify this recipe into exactly ONE of the "
                "six permitted categories. Use its title, culture, "
                "ingredients, and directions. If it does not clearly "
                "fit Main, Side, Soup, Salad, or Protein, classify "
                "it as Others."
            ),
            "criteria": {
                "Main": (
                    "A complete or substantial prepared dish "
                    "normally served as the principal dish of a meal."
                ),
                "Side": (
                    "A dish normally served alongside a main dish, "
                    "rather than as the principal component."
                ),
                "Soup": (
                    "A liquid or broth-based dish, including clear "
                    "soups, thick soups, and soup-like preparations."
                ),
                "Salad": (
                    "A dish primarily composed of raw or cooked "
                    "vegetables, fruits, legumes, grains, or other "
                    "ingredients assembled and served as a salad."
                ),
                "Protein": (
                    "A preparation primarily centred on meat, poultry, "
                    "fish, seafood, eggs, or plant-based protein, "
                    "where the protein itself is the defining component."
                ),
                "Others": (
                    "The recipe does not appropriately fit Main, "
                    "Side, Soup, Salad, or Protein."
                )
            }
        }

        # ----------------------------------------------------
        # MULTI-LABEL MEAL TYPE CLASSIFICATION
        # ----------------------------------------------------

        for meal_type in MEAL_TYPES:

            questions[
                f"{key}_meal_{meal_type.lower()}"
            ] = {
                "type": "choice",
                "instructions": (
                    f"Determine whether this recipe is suitable "
                    f"for {meal_type}. Evaluate this meal type "
                    "independently from the other meal types. "
                    "A recipe can be suitable for multiple meals. "
                    "Consider customary food practices, the nature "
                    "of the dish, and its cultural context."
                ),
                "criteria": {
                    "Yes": (
                        f"The recipe is reasonably suitable for "
                        f"{meal_type} in its culinary and cultural context."
                    ),
                    "No": (
                        f"The recipe is not reasonably suitable for "
                        f"{meal_type} in its culinary and cultural context."
                    )
                }
            }

    return questions


# ============================================================
# BUILD BATCH STATE
# ============================================================

def build_batch_state(batch):

    state = {
        "task": (
            "Classify every supplied recipe independently. "
            "For each recipe, assign exactly one category from "
            "Main, Side, Soup, Salad, Protein, or Others. "
            "Also independently evaluate Breakfast, Lunch, "
            "Dinner, and Snack. Meal type is multi-label, so "
            "multiple Yes answers are allowed. Do not mix "
            "information between different recipes."
        )
    }

    for item in batch:

        state[item["question_key"]] = {
            "title": item["title"],
            "culture": item["culture"],
            "ingredients": item["ingredients"],
            "directions": item["directions"]
        }

    return state


# ============================================================
# VALIDATE ONE RECIPE'S JEV ANSWERS
# ============================================================

def parse_recipe_answer(item, answers):

    key = item["question_key"]

    # --------------------------------------------------------
    # CATEGORY
    # --------------------------------------------------------

    category_answer = answers[
        f"{key}_category"
    ].get("choice")

    category_lookup = {
        value.casefold(): value
        for value in VALID_CATEGORIES
    }

    category = category_lookup.get(
        str(category_answer).strip().casefold()
    )

    if category is None:

        raise ValueError(
            f"Invalid category for row {item['row_position']}: "
            f"{category_answer}"
        )

    # --------------------------------------------------------
    # MEAL TYPES
    # --------------------------------------------------------

    selected_meal_types = []

    for meal_type in MEAL_TYPES:

        answer_key = (
            f"{key}_meal_{meal_type.lower()}"
        )

        answer = answers[answer_key].get("choice")
        answer = str(answer).strip().casefold()

        if answer not in ("yes", "no"):

            raise ValueError(
                f"Invalid {meal_type} answer for row "
                f"{item['row_position']}: {answer}"
            )

        if answer == "yes":
            selected_meal_types.append(meal_type)

    if not selected_meal_types:

        raise ValueError(
            f"No valid meal type assigned to row "
            f"{item['row_position']}."
        )

    return {
        "row_position": item["row_position"],
        "input_signature": item["input_signature"],
        "category": category,
        "category_id": CATEGORY_ID_MAPPING[category],
        "meal_type": ";".join(selected_meal_types),
        "classification_status": "SUCCESS",
    }


# ============================================================
# PROCESS ONE BATCH
# ============================================================

def process_batch(batch_number, batch):

    pending = list(batch)

    successful_results = []

    accumulated_cost = {
        item["row_position"]: 0.0
        for item in batch
    }

    for attempt in range(1, MAX_RETRIES + 1):

        if not pending:
            break

        state = build_batch_state(pending)
        questions = build_questions(pending)

        payload = {
            "model": MODEL_NAME,
            "state": state,
            "questions": questions
        }

        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }

        print(
            f"Batch {batch_number}: Sending "
            f"{len(pending)} outstanding recipes to JEV "
            f"(attempt {attempt}/{MAX_RETRIES})"
        )

        try:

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

            # ------------------------------------------------
            # ALLOCATE API COST FOR THIS ATTEMPT
            # ------------------------------------------------

            usage = result.get("usage", {})
            batch_cost = usage.get("cost", 0)

            try:
                batch_cost = float(batch_cost or 0)
            except (TypeError, ValueError):
                batch_cost = 0.0

            cost_per_recipe = batch_cost / len(pending)

            for item in pending:

                accumulated_cost[item["row_position"]] += (
                    cost_per_recipe
                )

            # ------------------------------------------------
            # VALIDATE EACH RECIPE INDEPENDENTLY
            # ------------------------------------------------

            next_pending = []
            newly_successful = []

            for item in pending:

                try:

                    required_keys = {
                        f"{item['question_key']}_category",
                        *{
                            f"{item['question_key']}_meal_{meal.lower()}"
                            for meal in MEAL_TYPES
                        }
                    }

                    missing_keys = (
                        required_keys - set(answers.keys())
                    )

                    if missing_keys:

                        raise ValueError(
                            f"Missing answer keys: {missing_keys}"
                        )

                    recipe_result = parse_recipe_answer(
                        item,
                        answers
                    )

                    recipe_result["classification_cost"] = (
                        accumulated_cost[item["row_position"]]
                    )

                    newly_successful.append(recipe_result)
                    successful_results.append(recipe_result)

                except Exception as error:

                    print(
                        f"Row {item['row_position']} needs retry: "
                        f"{error}"
                    )

                    next_pending.append(item)

            # ------------------------------------------------
            # SAVE SUCCESSFUL RECIPES IMMEDIATELY
            # ------------------------------------------------

            persist_successful_results(newly_successful)

            pending = next_pending

            print(
                f"Batch {batch_number}: "
                f"{len(newly_successful)} newly successful, "
                f"{len(pending)} remaining."
            )

        except Exception as error:

            print(
                f"Batch {batch_number} failed on "
                f"attempt {attempt}: {error}"
            )

        if pending and attempt < MAX_RETRIES:
            time.sleep(2 ** attempt)

    # --------------------------------------------------------
    # PREPARE FINAL BATCH RESULTS
    # --------------------------------------------------------

    batch_results = {}

    for result in successful_results:

        batch_results[result["row_position"]] = result

    for item in pending:

        position = item["row_position"]

        batch_results[position] = {
            "row_position": position,
            "input_signature": item["input_signature"],
            "category": "",
            "category_id": None,
            "meal_type": "",
            "classification_status": "FAILED",
            "classification_cost": accumulated_cost[position]
        }

    if pending:

        print(
            f"Batch {batch_number}: "
            f"{len(pending)} recipes failed after "
            f"{MAX_RETRIES} attempts."
        )

    else:

        print(
            f"Batch {batch_number} completed successfully."
        )

    return batch_results


# ============================================================
# MAIN CLASSIFICATION FUNCTION
# ============================================================

def classify_ora_recipes():

    print(f"\nStarting {MILESTONE} - ORA Classification")

    # --------------------------------------------------------
    # LOAD INPUT
    # --------------------------------------------------------

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE).reset_index(drop=True)

    missing_columns = [
        column
        for column in RECIPE_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Input file is missing columns: {missing_columns}"
        )

    if df.empty:

        raise ValueError(
            "The ORA input file contains no recipes."
        )

    total_recipes = len(df)

    # --------------------------------------------------------
    # INITIALIZE OUTPUT COLUMNS
    # --------------------------------------------------------

    df["category"] = ""
    df["category_id"] = pd.Series(
        [pd.NA] * total_recipes,
        dtype="Int64"
    )
    df["meal_type"] = ""
    df["classification_status"] = "PENDING"
    df["classification_cost"] = 0.0

    # --------------------------------------------------------
    # CREATE INPUT SIGNATURES
    # --------------------------------------------------------

    df["input_signature"] = df.apply(
        create_input_signature,
        axis=1
    )

    # --------------------------------------------------------
    # LOAD CHECKPOINT
    # --------------------------------------------------------

    loaded_checkpoint = load_checkpoint(df)

    with checkpoint_lock:

        checkpoint_records.clear()
        checkpoint_records.update(loaded_checkpoint)

    # --------------------------------------------------------
    # RESTORE SUCCESSFUL CLASSIFICATIONS
    # --------------------------------------------------------

    for position, result in loaded_checkpoint.items():

        df.at[position, "category"] = result["category"]

        df.at[position, "category_id"] = result["category_id"]

        df.at[position, "meal_type"] = result["meal_type"]

        df.at[position, "classification_status"] = "SUCCESS"

        df.at[position, "classification_cost"] = (
            result["classification_cost"]
        )

    # --------------------------------------------------------
    # PREPARE OUTSTANDING RECIPES ONLY
    # --------------------------------------------------------

    records = []

    for position, row in df.iterrows():

        if row["classification_status"] == "SUCCESS":
            continue

        records.append({
            "row_position": position,
            "question_key": f"recipe_{position + 1:04d}",
            "input_signature": row["input_signature"],
            "title": clean_value(row["title"]),
            "culture": clean_value(row["culture"]),
            "ingredients": clean_value(row["ingredients"]),
            "directions": clean_value(row["directions"])
        })

    # --------------------------------------------------------
    # CREATE BATCHES
    # --------------------------------------------------------

    batches = [
        records[i:i + BATCH_SIZE]
        for i in range(0, len(records), BATCH_SIZE)
    ]

    total_batches = len(batches)

    already_completed = total_recipes - len(records)

    print("\nORA M05 CHECKPOINT STATUS")
    print("=" * 50)
    print(f"Total recipes: {total_recipes}")
    print(f"Already completed: {already_completed}")
    print(f"Recipes remaining: {len(records)}")
    print(f"Remaining batches: {total_batches}")
    print(f"Batch size: {BATCH_SIZE}")
    print(
        f"Concurrent requests: {MAX_CONCURRENT_REQUESTS}"
    )
    print(f"Maximum retries: {MAX_RETRIES}")

    # --------------------------------------------------------
    # PROCESS OUTSTANDING BATCHES CONCURRENTLY
    # --------------------------------------------------------

    completed_batches = 0

    if batches:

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
                    batches,
                    start=1
                )
            }

            for future in as_completed(futures):

                batch_results = future.result()

                for position, result in batch_results.items():

                    df.at[position, "category"] = (
                        result["category"]
                    )

                    df.at[position, "category_id"] = (
                        result["category_id"]
                    )

                    df.at[position, "meal_type"] = (
                        result["meal_type"]
                    )

                    df.at[position, "classification_status"] = (
                        result["classification_status"]
                    )

                    df.at[position, "classification_cost"] = (
                        result["classification_cost"]
                    )

                completed_batches += 1

                print(
                    f"Progress: {completed_batches}/{total_batches} "
                    f"remaining batches completed."
                )

    else:

        print("\nAll recipes were already completed.")

    # --------------------------------------------------------
    # VALIDATE RESULTS
    # --------------------------------------------------------

    successful = df[
        df["classification_status"] == "SUCCESS"
    ]

    failed = df[
        df["classification_status"] != "SUCCESS"
    ]

    if not successful["category"].isin(
        VALID_CATEGORIES
    ).all():

        raise ValueError(
            "Invalid category labels found."
        )

    for _, row in successful.iterrows():

        expected_id = CATEGORY_ID_MAPPING[row["category"]]
        actual_id = row["category_id"]

        if expected_id is None:

            if pd.notna(actual_id):

                raise ValueError(
                    f"Unexpected category ID for {row['category']}."
                )

        elif pd.isna(actual_id) or int(actual_id) != expected_id:

            raise ValueError(
                f"Incorrect category ID for {row['category']}."
            )

    for value in successful["meal_type"]:

        assigned = value.split(";")

        if (
            not assigned
            or len(assigned) != len(set(assigned))
            or not set(assigned).issubset(set(MEAL_TYPES))
        ):

            raise ValueError(
                f"Invalid meal type classification: {value}"
            )

    # --------------------------------------------------------
    # SAVE FINAL OUTPUT
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.drop(
        columns=["input_signature"],
        inplace=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    successful_count = len(successful)
    failed_count = len(failed)

    total_cost = df["classification_cost"].sum()

    print("\nORA M05 CLASSIFICATION SUMMARY")
    print("=" * 50)
    print(f"Total recipes: {total_recipes}")
    print(f"Previously checkpointed: {already_completed}")
    print(f"Successful recipes: {successful_count}")
    print(f"Failed recipes: {failed_count}")
    print(f"Estimated API cost represented: ${total_cost:.6f}")

    print("\nCategory distribution:")
    print(
        successful["category"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nCategory ID distribution:")
    print(
        successful["category_id"]
        .value_counts(dropna=False)
        .sort_index()
        .to_string()
    )

    print("\nMeal type distribution:")

    meal_counts = {
        meal_type: 0
        for meal_type in MEAL_TYPES
    }

    for value in successful["meal_type"]:

        for meal_type in value.split(";"):
            meal_counts[meal_type] += 1

    for meal_type, count in meal_counts.items():
        print(f"{meal_type}: {count}")

    print(f"\nOutput saved to: {OUTPUT_FILE}")
    print(f"Checkpoint saved to: {CHECKPOINT_FILE}")

    # --------------------------------------------------------
    # PIPELINE LOGGING
    # --------------------------------------------------------

    log_pipeline(
        MILESTONE,
        "Decision",
        (
            f"Classified {successful_count} of {total_recipes} "
            f"ORA recipes using JEV in batches of {BATCH_SIZE}, "
            f"with {MAX_CONCURRENT_REQUESTS} concurrent requests. "
            f"Previously checkpointed: {already_completed}. "
            f"Failed: {failed_count}. "
            f"Estimated API cost represented: ${total_cost:.6f}."
        )
    )

    log_pipeline(
        MILESTONE,
        "Review",
        (
            "Review category assignments and multi-label meal "
            "types. Main, Side, and Soup map to A-GOS category "
            "IDs 5, 10, and 3 respectively. Salad, Protein, "
            "and Others retain null category IDs."
        )
    )

    # --------------------------------------------------------
    # STOP IF INCOMPLETE
    # --------------------------------------------------------

    if failed_count:

        raise ValueError(
            f"{MILESTONE} incomplete: {failed_count} recipes "
            "failed classification. Successful recipes are "
            "preserved in the checkpoint. Rerun the pipeline "
            "to process only outstanding recipes."
        )
