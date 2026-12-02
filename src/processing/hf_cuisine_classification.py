
import os
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from dotenv import load_dotenv

from config import PROJECT_ROOT, HF_PROCESSED_DIR
from src.utils.pipeline_logger import log_pipeline


# ==========================================================
# CONFIGURATION
# ==========================================================

INPUT_FILE = HF_PROCESSED_DIR / "hf_candidates_cuisines_2.csv"
OUTPUT_FILE = HF_PROCESSED_DIR / "hf_cuisine_classified_3.csv"

API_URL = "https://openrouter.ai/api/alpha/decisions"
MODEL_NAME = "typesafe/jev-1.14"

BATCH_SIZE = 2
MAX_CONCURRENT_REQUESTS = 2
MAX_RETRIES = 3
REQUEST_TIMEOUT = 120

TEST_MODE = False
TEST_RECIPE_LIMIT = 4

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
    "url",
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
    """
    Preserve the exact six agreed classification fields.
    """

    return {
        "url": clean_value(row["url"]),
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
            "title, description, ingredients, directions, category, "
            "and URL. Consider cultural origin, characteristic "
            "ingredients, ingredient combinations, and traditional "
            "preparation techniques. Do not infer cuisine from the "
            "author's nationality or website. Select exactly one "
            "option. Use Other for an identifiable cuisine outside "
            "the six target cuisines. Use Unclear when evidence is "
            "insufficient."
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
    """
    Put multiple recipes into one JEV state.

    Each recipe receives five independent questions:
    one cuisine question and four meal-type questions.
    """

    recipes_state = {}
    questions = {}

    for position, recipe_context in batch:

        recipe_id = f"recipe_{position + 1:03d}"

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

    payload = {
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

    return payload


# ==========================================================
# JEV API REQUEST
# ==========================================================

def query_jev_batch(batch_number, batch):

    payload = build_batch_payload(batch)

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            print(
                f"Batch {batch_number}: "
                f"Sending {len(batch)} recipes to JEV "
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

            expected_question_count = len(payload["questions"])

            if len(answers) != expected_question_count:
                raise ValueError(
                    f"Batch {batch_number}: expected "
                    f"{expected_question_count} answers, "
                    f"received {len(answers)}."
                )

            return answers

        except (requests.RequestException, ValueError, KeyError) as error:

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
    """
    Convert JEV answers into individual recipe results.
    """

    results = []

    for position, _ in batch:

        recipe_id = f"recipe_{position + 1:03d}"

        # --------------------------------------------------
        # CUISINE
        # --------------------------------------------------

        cuisine_key = f"{recipe_id}_cuisine"

        cuisine = extract_choice(
            answers.get(cuisine_key),
            cuisine_key,
        )

        if cuisine not in CUISINE_ID_MAP:
            raise ValueError(
                f"Invalid cuisine for {recipe_id}: {cuisine}"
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

            if choice not in ("Yes", "No"):
                raise ValueError(
                    f"Invalid {meal_type} answer for "
                    f"{recipe_id}: {choice}"
                )

            if choice == "Yes":
                selected_meal_types.append(meal_type)

        results.append({
            "position": position,
            "cuisine": cuisine,
            "cuisine_id": cuisine_id,
            "meal_type": "; ".join(selected_meal_types),
            "classification_status": "SUCCESS",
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

    results = parse_batch_results(
        batch,
        answers,
    )

    return results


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

        selected = [
            item.strip()
            for item in value.split(";")
            if item.strip()
        ]

        if not set(selected).issubset(set(MEAL_TYPES)):
            raise ValueError(
                f"Invalid meal type value: {value}"
            )

    return successful_df


# ==========================================================
# MAIN FUNCTION
# ==========================================================

def classify_hf_cuisines():

    print("\nStarting M05 - HF Cuisine and Meal Type Classification")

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

    # ------------------------------------------------------
    # CREATE BATCHES
    # ------------------------------------------------------

    records = []

    for position in range(total_recipes):

        row = df.iloc[position]

        records.append((
            position,
            build_recipe_context(row),
        ))

    batches = [
        records[i:i + BATCH_SIZE]
        for i in range(0, total_recipes, BATCH_SIZE)
    ]

    total_batches = len(batches)

    print(f"Batch size: {BATCH_SIZE}")
    print(f"Total batches: {total_batches}")
    print(
        f"Concurrent requests: {MAX_CONCURRENT_REQUESTS}"
    )

    # ------------------------------------------------------
    # CONCURRENT BATCH EXECUTION
    # ------------------------------------------------------

    successful = 0
    failed = 0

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

                    successful += 1

                print(
                    f"Batch {batch_number}/{total_batches} "
                    f"completed successfully."
                )

            except Exception as error:

                failed += len(batch)

                print(
                    f"Batch {batch_number}/{total_batches} "
                    f"failed: {error}"
                )

                for position, _ in batch:
                    df.at[position, "classification_status"] = "FAILED"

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
    failed = total_recipes - successful

    print("\nM05 CLASSIFICATION SUMMARY")
    print("=" * 45)

    print(f"Total recipes: {total_recipes}")
    print(f"Total batches: {total_batches}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    print("\nCuisine distribution:")
    print(
        successful_df["cuisine"]
        .value_counts()
        .to_string()
    )

    print("\nMeal type distribution:")

    for meal_type in MEAL_TYPES:

        count = successful_df["meal_type"].fillna("").apply(
            lambda value: meal_type in [
                item.strip()
                for item in value.split(";")
                if item.strip()
            ]
        ).sum()

        print(f"{meal_type}: {count}")

    print(f"\nOutput saved to: {OUTPUT_FILE}")

    # ------------------------------------------------------
    # PIPELINE LOGGING
    # ------------------------------------------------------

    log_pipeline(
        MILESTONE,
        "Decision",
        (
            f"JEV classified recipes using batches of {BATCH_SIZE}, "
            f"with up to {MAX_CONCURRENT_REQUESTS} concurrent requests. "
            "Each recipe was classified using url, title, description, "
            "ingredients, directions, and category. Cuisine IDs were "
            "assigned using the fixed A-GOS mapping in Python. "
            "Meal types support multiple selections. No checkpointing."
        ),
    )

    log_pipeline(
        MILESTONE,
        "Review",
        (
            f"Processed {total_recipes} recipes in {total_batches} "
            f"batches. Successful: {successful}. Failed: {failed}."
        ),
    )

    if failed:
        print(
            "\nWARNING: Failed recipes must be reviewed before "
            "proceeding to the next milestone."
        )

    return df
