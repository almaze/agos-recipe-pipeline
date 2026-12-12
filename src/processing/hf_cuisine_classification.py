
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from dotenv import load_dotenv

from config import PROJECT_ROOT, HF_PROCESSED_DIR
from src.utils.pipeline_logger import log_pipeline


# ==========================================================
# CONFIGURATION
# ==========================================================

INPUT_FILE = HF_PROCESSED_DIR / "hf_filtered_recipes.csv"

OUTPUT_FILE = (
    HF_PROCESSED_DIR / "hf_cuisine_classified_test.csv"
    if True
    else HF_PROCESSED_DIR / "hf_cuisine_classified_3.csv"
)

CHECKPOINT_FILE = (
    HF_PROCESSED_DIR / "hf_cuisine_classification_test_checkpoint.csv"
    if True
    else HF_PROCESSED_DIR / "hf_cuisine_classification_checkpoint.csv"
)

API_URL = "https://openrouter.ai/api/alpha/decisions"
MODEL_NAME = "typesafe/jev-1.14"

BATCH_SIZE = 5
MAX_CONCURRENT_REQUESTS = 2
MAX_RETRIES = 3
REQUEST_TIMEOUT = 120

TEST_MODE = False
TEST_RECIPE_LIMIT = 20

CLASSIFICATION_VERSION = "HF_CLASSIFICATION_V4"

MILESTONE = "M05 - HF Cuisine and Meal Type Classification"


# ==========================================================
# CUISINE REFERENCE
# ==========================================================

CUISINE_ID_MAP = {
    "Indian": 2,
    "Filipino": 4,
    "Indonesian": 14,
    "Russian": 20,
    "Turkish": 31,
    "Ukrainian": 34,
    "Other": None,
    "Unclear": None,
}

CUISINE_LABELS = list(CUISINE_ID_MAP.keys())

MEAL_TYPES = [
    "Breakfast",
    "Lunch",
    "Dinner",
    "Snack",
]


# ==========================================================
# INPUT VALIDATION
# ==========================================================

REQUIRED_COLUMNS = [
    "source_recipe_id",
    "title",
    "description",
    "ingredients",
    "directions",
    "category",
]


# ==========================================================
# ENVIRONMENT
# ==========================================================

load_dotenv(PROJECT_ROOT / ".env")

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

if not OPENROUTER_API_KEY:
    raise ValueError(
        "OPENROUTER_API_KEY is missing from the .env file."
    )


# ==========================================================
# DATA HELPERS
# ==========================================================

def clean_value(value):

    if pd.isna(value):
        return ""

    return str(value).strip()


def build_recipe_context(row):

    return {
        "title": clean_value(row["title"]),
        "description": clean_value(row["description"]),
        "ingredients": clean_value(row["ingredients"]),
        "directions": clean_value(row["directions"]),
        "category": clean_value(row["category"]),
    }


# ==========================================================
# JEV QUESTION BUILDERS
# ==========================================================

def build_cuisine_question(recipe_id):

    return {
        "type": "choice",

        "instructions": (
            f"Classify the cuisine of the recipe identified as "
            f"'{recipe_id}' in the state. Examine only that recipe's "
            "title, description, ingredients, directions, and category. "
            "Consider cultural origin, characteristic ingredients, "
            "ingredient combinations, and traditional preparation "
            "techniques. Do not infer cuisine from the author's "
            "nationality or website. Select exactly one option. "
            "Use Other for an identifiable cuisine outside the six "
            "target cuisines. Use Unclear when evidence is insufficient."
        ),

        "criteria": {
            "Indian": "The recipe is characteristic of Indian cuisine.",
            "Filipino": "The recipe is characteristic of Filipino cuisine.",
            "Indonesian": "The recipe is characteristic of Indonesian cuisine.",
            "Russian": "The recipe is characteristic of Russian cuisine.",
            "Turkish": "The recipe is characteristic of Turkish cuisine.",
            "Ukrainian": "The recipe is characteristic of Ukrainian cuisine.",
            "Other": "The recipe belongs to another identifiable cuisine.",
            "Unclear": "There is insufficient evidence to identify its cuisine.",
        },
    }


def build_meal_type_question(recipe_id, meal_type):

    return {
        "type": "choice",

        "instructions": (
            f"Evaluate whether the recipe identified as '{recipe_id}' "
            f"in the state is suitable for {meal_type}. Examine only "
            "that recipe's title, description, ingredients, directions, "
            "and category. Consider typical serving occasions and the "
            "nature of the dish. Do not determine meal type solely from "
            "the A-GOS category. Evaluate this meal occasion independently "
            "of the other meal occasions. Answer Yes if reasonably "
            "suitable; otherwise answer No."
        ),

        "criteria": {
            "Yes": f"The recipe is suitable for {meal_type}.",
            "No": f"The recipe is not suitable for {meal_type}.",
        },
    }


# ==========================================================
# BATCH CONSTRUCTION
# ==========================================================

def build_batch_payload(batch):

    recipes_state = {}
    questions = {}

    for position, recipe_context in batch:

        recipe_id = f"recipe_{position + 1:06d}"

        recipes_state[recipe_id] = recipe_context

        # Cuisine question
        questions[f"{recipe_id}_cuisine"] = (
            build_cuisine_question(recipe_id)
        )

        # Four independent meal-type questions
        for meal_type in MEAL_TYPES:

            question_key = (
                f"{recipe_id}_{meal_type.lower()}"
            )

            questions[question_key] = (
                build_meal_type_question(
                    recipe_id,
                    meal_type,
                )
            )

    return {
        "model": MODEL_NAME,

        "state": {
            "recipes": recipes_state,
            "task": (
                "Classify every recipe independently. "
                "Use the recipe identifiers in the questions "
                "to identify which recipe each question concerns."
            ),
        },

        "questions": questions,
    }


# ==========================================================
# JEV API REQUEST
# ==========================================================

def query_jev_batch(batch_number, batch):

    payload = build_batch_payload(batch)

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    expected_question_count = len(payload["questions"])

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            print(
                f"Batch {batch_number}: Sending "
                f"{len(batch)} recipes to JEV "
                f"(attempt {attempt}/{MAX_RETRIES})"
            )

            response = requests.post(
                API_URL,
                headers=headers,
                json=payload,
                timeout=REQUEST_TIMEOUT,
            )

            response.raise_for_status()

            result = response.json()

            answers = result.get("answers")

            if not isinstance(answers, dict):
                raise ValueError(
                    f"Invalid JEV response: {result}"
                )

            if len(answers) != expected_question_count:
                raise ValueError(
                    f"Batch {batch_number}: expected "
                    f"{expected_question_count} answers, "
                    f"received {len(answers)}."
                )

            return answers

        except (
            requests.RequestException,
            ValueError,
            KeyError,
        ) as error:

            print(
                f"Batch {batch_number} failed: {error}"
            )

            if attempt == MAX_RETRIES:
                raise

            time.sleep(2 ** attempt)


# ==========================================================
# RESPONSE VALIDATION
# ==========================================================

def extract_choice(answer, question_name):

    if not isinstance(answer, dict):
        raise ValueError(
            f"Invalid answer for {question_name}: {answer}"
        )

    choice = answer.get("choice")

    if not isinstance(choice, str):
        raise ValueError(
            f"Missing choice for {question_name}: {answer}"
        )

    return choice.strip()


def parse_batch_results(batch, answers):

    results = []

    for position, _ in batch:

        recipe_id = f"recipe_{position + 1:06d}"

        # --------------------------------------------------
        # CUISINE
        # --------------------------------------------------

        cuisine_key = f"{recipe_id}_cuisine"

        cuisine = extract_choice(
            answers.get(cuisine_key),
            cuisine_key,
        )

        # Match cuisine labels without depending on case.
        cuisine_lookup = {
            label.casefold(): label
            for label in CUISINE_ID_MAP
        }

        cuisine = cuisine_lookup.get(cuisine.casefold())

        if cuisine is None:
            raise ValueError(
                f"Invalid cuisine for {recipe_id}."
            )

        cuisine_id = CUISINE_ID_MAP[cuisine]

        # --------------------------------------------------
        # MEAL TYPES
        # --------------------------------------------------

        selected_meal_types = []

        for meal_type in MEAL_TYPES:

            question_key = (
                f"{recipe_id}_{meal_type.lower()}"
            )

            choice = extract_choice(
                answers.get(question_key),
                question_key,
            )

            choice = choice.casefold()

            if choice not in ("yes", "no"):
                raise ValueError(
                    f"Invalid {meal_type} answer for "
                    f"{recipe_id}: {choice}"
                )

            if choice == "yes":
                selected_meal_types.append(meal_type)

        # Return "No" when none of the four meal types
        # receives a Yes decision.
        meal_type_result = (
            "; ".join(selected_meal_types)
            if selected_meal_types
            else "No"
        )

        results.append({
            "position": position,
            "cuisine": cuisine,
            "cuisine_id": cuisine_id,
            "meal_type": meal_type_result,
            "classification_status": "SUCCESS",
            "classification_version": CLASSIFICATION_VERSION,
        })

    return results


# ==========================================================
# BATCH PROCESSING
# ==========================================================

def process_batch(batch_number, batch):

    answers = query_jev_batch(
        batch_number,
        batch,
    )

    return parse_batch_results(
        batch,
        answers,
    )


# ==========================================================
# CHECKPOINT MANAGEMENT
# ==========================================================

CHECKPOINT_COLUMNS = [
    "position",
    "source_recipe_id",
    "cuisine",
    "cuisine_id",
    "meal_type",
    "classification_status",
    "classification_version",
]


def load_checkpoint():

    if not CHECKPOINT_FILE.exists():
        return {}

    checkpoint_df = pd.read_csv(CHECKPOINT_FILE)

    required = set(CHECKPOINT_COLUMNS)

    if not required.issubset(checkpoint_df.columns):
        print("Existing checkpoint has an outdated schema.")
        return {}

    checkpoint_df = checkpoint_df[
        checkpoint_df["classification_version"]
        == CLASSIFICATION_VERSION
    ]

    checkpoint_df = checkpoint_df[
        checkpoint_df["classification_status"] == "SUCCESS"
    ]

    checkpoint = {}

    for _, row in checkpoint_df.iterrows():

        position = int(row["position"])

        checkpoint[position] = {
            "cuisine": row["cuisine"],
            "cuisine_id": (
                int(row["cuisine_id"])
                if pd.notna(row["cuisine_id"])
                else None
            ),
            "meal_type": row["meal_type"],
            "classification_status": "SUCCESS",
            "classification_version": CLASSIFICATION_VERSION,
        }

    return checkpoint

def save_checkpoint(df):

    checkpoint_df = df[
        df["classification_status"] == "SUCCESS"
    ].copy()

    if checkpoint_df.empty:
        return

    # Add recipe position for checkpoint recovery.
    checkpoint_df["position"] = checkpoint_df.index

    checkpoint_df = checkpoint_df[CHECKPOINT_COLUMNS]

    CHECKPOINT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_df.to_csv(
        CHECKPOINT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

# ==========================================================
# OUTPUT VALIDATION
# ==========================================================

def validate_output(df, original_count):

    if len(df) != original_count:
        raise ValueError(
            "Output validation failed: recipe count changed."
        )

    if df["classification_status"].isna().any():
        raise ValueError(
            "Output validation failed: missing status values."
        )

    successful_df = df[
        df["classification_status"] == "SUCCESS"
    ]

    invalid_statuses = set(
        df["classification_status"].dropna()
    ) - {"SUCCESS", "FAILED", "PENDING"}

    if invalid_statuses:
        raise ValueError(
            f"Invalid classification statuses: {invalid_statuses}"
        )

    # Validate cuisine labels.
    invalid_cuisines = successful_df[
        ~successful_df["cuisine"].isin(CUISINE_LABELS)
    ]

    if not invalid_cuisines.empty:
        raise ValueError(
            "Output validation failed: invalid cuisine labels."
        )

    # Validate cuisine IDs.
    for _, row in successful_df.iterrows():

        expected_id = CUISINE_ID_MAP[row["cuisine"]]
        actual_id = row["cuisine_id"]

        if expected_id is None:

            if pd.notna(actual_id):
                raise ValueError(
                    f"Invalid ID for cuisine {row['cuisine']}."
                )

        elif pd.isna(actual_id) or int(actual_id) != expected_id:

            raise ValueError(
                f"Incorrect cuisine ID for {row['cuisine']}."
            )

    # Validate meal types.
    for value in successful_df["meal_type"].fillna(""):

        value = str(value).strip()

        if value == "No":
            continue

        selected = [
            item.strip()
            for item in value.split(";")
            if item.strip()
        ]

        if (
            not selected
            or not set(selected).issubset(set(MEAL_TYPES))
            or len(selected) != len(set(selected))
        ):
            raise ValueError(
                f"Invalid meal type value: {value}"
            )

    return successful_df


# ==========================================================
# MAIN FUNCTION
# ==========================================================

def classify_hf_cuisines():

    print(
        "\nStarting M05 - HF Cuisine and Meal Type Classification"
    )

    # ------------------------------------------------------
    # LOAD INPUT
    # ------------------------------------------------------

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if TEST_MODE:
        df = df.head(TEST_RECIPE_LIMIT).copy()

    df = df.reset_index(drop=True)

    total_recipes = len(df)

    if total_recipes == 0:
        raise ValueError("Input file contains no recipes.")

    print(f"Total recipes: {total_recipes}")

    # ------------------------------------------------------
    # INITIALISE OUTPUT
    # ------------------------------------------------------

    df["cuisine"] = None
    df["cuisine_id"] = pd.NA
    df["meal_type"] = None
    df["classification_status"] = "PENDING"
    df["classification_version"] = CLASSIFICATION_VERSION

    # ------------------------------------------------------
    # LOAD CHECKPOINT
    # ------------------------------------------------------

    checkpoint = load_checkpoint()

    for position, result in checkpoint.items():

        if position >= total_recipes:
            continue

        df.at[position, "cuisine"] = result["cuisine"]
        df.at[position, "cuisine_id"] = result["cuisine_id"]
        df.at[position, "meal_type"] = result["meal_type"]
        df.at[position, "classification_status"] = "SUCCESS"

    already_classified = len(checkpoint)

    remaining_records = []

    for position in range(total_recipes):

        if df.at[position, "classification_status"] == "SUCCESS":
            continue

        row = df.iloc[position]

        remaining_records.append((
            position,
            build_recipe_context(row),
        ))

    print(f"Already classified: {already_classified}")
    print(f"Remaining recipes: {len(remaining_records)}")
    print(f"Recipes per API request: {BATCH_SIZE}")
    print(f"Concurrent API requests: {MAX_CONCURRENT_REQUESTS}")
    print(
        f"Questions per recipe: 5 "
        "(1 cuisine + 4 independent Yes/No meal-type decisions)"
    )

    # ------------------------------------------------------
    # CREATE BATCHES
    # ------------------------------------------------------

    batches = [
        remaining_records[i:i + BATCH_SIZE]
        for i in range(0, len(remaining_records), BATCH_SIZE)
    ]

    total_batches = len(batches)

    # ------------------------------------------------------
    # CONCURRENT BATCH EXECUTION
    # ------------------------------------------------------

    with ThreadPoolExecutor(
        max_workers=MAX_CONCURRENT_REQUESTS
    ) as executor:

        future_to_batch = {
            executor.submit(
                process_batch,
                batch_number,
                batch,
            ): (batch_number, batch)

            for batch_number, batch in enumerate(
                batches,
                start=1,
            )
        }

        for future in as_completed(future_to_batch):

            batch_number, batch = future_to_batch[future]

            try:

                results = future.result()

                for result in results:

                    position = result.pop("position")

                    for column, value in result.items():
                        df.at[position, column] = value

                print(
                    f"Completed batch "
                    f"{batch_number}/{total_batches}"
                )

            except Exception as error:

                print(
                    f"Batch {batch_number}/{total_batches} "
                    f"failed: {error}"
                )

                for position, _ in batch:
                    df.at[position, "classification_status"] = "FAILED"

            # Save completed classifications after each batch.
            save_checkpoint(df)

    # ------------------------------------------------------
    # VALIDATE
    # ------------------------------------------------------

    successful_df = validate_output(
        df,
        total_recipes,
    )

    # ------------------------------------------------------
    # SAVE OUTPUT
    # ------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # ------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------

    successful = len(successful_df)

    failed = (
        df["classification_status"] == "FAILED"
    ).sum()

    pending = (
        df["classification_status"] == "PENDING"
    ).sum()

    print("\nCLASSIFICATION SUMMARY")
    print("=" * 45)

    print(f"Total recipes: {total_recipes}")
    print(f"Total batches: {total_batches}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Pending: {pending}")

    print("\nCuisine distribution:")

    print(
        successful_df["cuisine"]
        .value_counts()
        .to_string()
    )

    print("\nMeal type distribution:")

    for meal_type in MEAL_TYPES:

        count = successful_df["meal_type"].apply(
            lambda value: meal_type in [
                item.strip()
                for item in str(value).split(";")
            ]
        ).sum()

        print(f"{meal_type}: {count}")

    no_meal_type_count = (
        successful_df["meal_type"] == "No"
    ).sum()

    print(f"No meal type: {no_meal_type_count}")

    print(f"\nOutput saved to: {OUTPUT_FILE}")
    print(f"Checkpoint saved to: {CHECKPOINT_FILE}")

    # ------------------------------------------------------
    # PIPELINE LOGGING
    # ------------------------------------------------------

    log_pipeline(
        MILESTONE,
        "Decision",
        (
            f"JEV classified recipes using batches of {BATCH_SIZE}, "
            f"with up to {MAX_CONCURRENT_REQUESTS} concurrent requests. "
            "Each recipe was classified using title, description, "
            "ingredients, directions, and category. Cuisine IDs were "
            "assigned using the fixed A-GOS mapping in Python. "
            "Four independent Yes/No meal-type decisions were used. "
            "All valid JEV choices were accepted without probability "
            "or confidence thresholds. Recipes with no selected meal "
            "types were assigned meal_type='No'."
        ),
    )

    log_pipeline(
        MILESTONE,
        "Review",
        (
            f"Processed {total_recipes} recipes. "
            f"Successful: {successful}. "
            f"Failed: {failed}. "
            f"Pending: {pending}."
        ),
    )

    if failed or pending:
        print(
            "\nWARNING: Failed or pending recipes must be "
            "reviewed before proceeding."
        )

    return df
