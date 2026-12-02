
import hashlib
import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from groq import Groq

from config import PROJECT_ROOT, AGOS_RAW_DIR, HF_PROCESSED_DIR


# ==========================================================
# CONFIGURATION
# ==========================================================

load_dotenv(PROJECT_ROOT / ".env")

MODEL_NAME = "qwen/qwen3.8-27b"

CUISINE_FILE = AGOS_RAW_DIR / "cuisines.csv"

INPUT_FILE = HF_PROCESSED_DIR / "hf_cuisine_candidates.csv"

OUTPUT_FILE = HF_PROCESSED_DIR / "hf_cuisine_classified.csv"

CHECKPOINT_FILE = (
    HF_PROCESSED_DIR /
    "hf_candidates_cuisine_classification_checkpoint.csv"
)

CHECKPOINT_INTERVAL = 20
MAX_RETRIES = 3

client = None


# ==========================================================
# TARGET CUISINES
# ==========================================================

TARGET_CUISINES = {
    "Indian": 2,
    "Filipino": 4,
    "Indonesian": 14,
    "Russian": 20,
    "Turkish": 31,
    "Ukrainian": 34,
}

SPECIAL_LABELS = ["Other", "Unclear"]

REQUIRED_COLUMNS = [
    "title",
    "description",
    "ingredients",
    "steps",
    "url",
]


# ==========================================================
# GROQ CLIENT
# ==========================================================

def get_groq_client():
    """Initialise Groq only when an API request is needed."""

    global client

    if client is None:
        load_dotenv(PROJECT_ROOT / ".env")

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Check your project's .env file."
            )

        client = Groq(api_key=api_key)

    return client


# ==========================================================
# LOAD AND VALIDATE CUISINE CATALOG
# ==========================================================

def load_cuisine_mapping(cuisine_file=CUISINE_FILE):
    """Load the six target cuisines and validate their A-GOS IDs."""

    cuisine_file = Path(cuisine_file)

    if not cuisine_file.is_absolute():
        cuisine_file = PROJECT_ROOT / cuisine_file

    if not cuisine_file.exists():
        raise FileNotFoundError(
            f"Cuisine file not found: {cuisine_file}"
        )

    cuisine_df = pd.read_csv(cuisine_file)

    required = {"id", "title"}

    if not required.issubset(cuisine_df.columns):
        raise ValueError(
            "Cuisine CSV must contain 'id' and 'title' columns."
        )

    cuisine_df = cuisine_df.dropna(
        subset=["id", "title"]
    ).copy()

    cuisine_df["title"] = (
        cuisine_df["title"].astype(str).str.strip()
    )

    cuisine_df["id"] = pd.to_numeric(
        cuisine_df["id"], errors="raise"
    ).astype(int)

    catalog = dict(
        zip(
            cuisine_df["title"].str.casefold(),
            cuisine_df["id"],
        )
    )

    mapping = {}

    for cuisine, expected_id in TARGET_CUISINES.items():

        actual_id = catalog.get(cuisine.casefold())

        if actual_id is None:
            raise ValueError(
                f"{cuisine} is missing from the A-GOS catalogue."
            )

        if actual_id != expected_id:
            raise ValueError(
                f"Incorrect ID for {cuisine}. "
                f"Expected {expected_id}, found {actual_id}."
            )

        mapping[cuisine] = actual_id

    return mapping


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def clean_value(value, limit=None):
    """Convert missing values to empty strings."""

    if pd.isna(value):
        return ""

    value = str(value).strip()

    if limit is not None:
        return value[:limit]

    return value


def calculate_source_fingerprint(df):
    """
    Generate a fingerprint of the complete input dataset.

    The fingerprint changes if the source data, column order,
    or row order changes.
    """

    dataframe_hash = pd.util.hash_pandas_object(
        df.astype("string").fillna(""),
        index=True,
    )

    content = (
        "|".join(df.columns).encode("utf-8")
        + dataframe_hash.values.tobytes()
    )

    return hashlib.sha256(content).hexdigest()


# ==========================================================
# CUISINE CLASSIFICATION
# ==========================================================

def classify_recipe_cuisine(row, cuisine_mapping):
    """Classify one recipe using Groq."""

    title = clean_value(row.get("title"))
    description = clean_value(row.get("description"), 1500)
    ingredients = clean_value(row.get("ingredients"), 3000)
    steps = clean_value(row.get("steps"), 2000)
    url = clean_value(row.get("url"), 500)

    allowed_labels = (
        list(cuisine_mapping.keys()) + SPECIAL_LABELS
    )

    prompt = f"""
You are an expert in international food culture and
recipe classification.

TASK:
Identify the most appropriate cuisine of this recipe.

AVAILABLE CUISINES:
{", ".join(allowed_labels)}

CLASSIFICATION RULES:

1. Return exactly one label from the available cuisines.
2. Prioritise the established cultural origin of the dish.
3. Consider the title, description, ingredient combinations,
   and traditional preparation methods.
4. Use characteristic ingredient combinations and techniques,
   not isolated ingredients, as evidence.
5. The URL is supporting context only. Never classify based
   solely on the website or URL.
6. Do not assume cuisine based only on the author's nationality,
   website location, or ingredient availability.
7. Choose a specific cuisine only when supported by evidence.
8. Use Other when the recipe has an identifiable cuisine
   outside the six target cuisines.
9. Use Unclear when the available information is insufficient
   to establish a reasonable cuisine.
10. Never invent cultural origins.
11. Return ONLY the exact cuisine label. Do not explain.

RECIPE INFORMATION:

Title: {title}
Description: {description}
Ingredients: {ingredients}
Steps: {steps}
URL: {url}

CUISINE:
"""

    for attempt in range(MAX_RETRIES):

        try:
            response = get_groq_client().chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                temperature=0,
                max_completion_tokens=50,
            )

            result = response.choices[0].message.content

            if not result:
                raise ValueError("Empty response from model.")

            result = (
                result.strip()
                .strip('"')
                .strip("'")
                .strip(".")
            )

            matched_label = next(
                (
                    label for label in allowed_labels
                    if result.casefold() == label.casefold()
                ),
                None,
            )

            if matched_label is None:
                raise ValueError(
                    f"Invalid cuisine response: {result}"
                )

            cuisine_id = cuisine_mapping.get(matched_label)

            return {
                "cuisine": matched_label,
                "cuisine_id": cuisine_id,
                "classification_status": "SUCCESS",
            }

        except Exception as error:

            print(
                f"Attempt {attempt + 1}/{MAX_RETRIES} failed "
                f"for '{title}': {error}"
            )

            if attempt < MAX_RETRIES - 1:
                wait_time = 2 ** (attempt + 1)

                print(f"Retrying in {wait_time} seconds...")
                time.sleep(wait_time)

    print(f"Classification failed: {title}")

    return {
        "cuisine": pd.NA,
        "cuisine_id": pd.NA,
        "classification_status": "FAILED",
    }


# ==========================================================
# CHECKPOINT MANAGEMENT
# ==========================================================

def save_checkpoint(df, checkpoint_file, source_fingerprint):
    """Save checkpoint atomically to avoid partial checkpoint files."""

    checkpoint_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_df = df.copy()

    checkpoint_df["_source_fingerprint"] = source_fingerprint

    temporary_file = checkpoint_file.with_suffix(
        checkpoint_file.suffix + ".tmp"
    )

    checkpoint_df.to_csv(
        temporary_file,
        index=False,
        encoding="utf-8-sig",
    )

    temporary_file.replace(checkpoint_file)


def load_checkpoint(input_df, checkpoint_file, source_fingerprint):
    """Load and validate an existing checkpoint."""

    if not checkpoint_file.exists():

        print("No checkpoint found. Starting classification from scratch.")

        df = input_df.copy()

        df["cuisine"] = pd.NA
        df["classification_status"] = "PENDING"

        return df

    print("Existing checkpoint found. Validating...")

    checkpoint_df = pd.read_csv(checkpoint_file)

    if len(checkpoint_df) != len(input_df):
        raise ValueError(
            "Checkpoint row count does not match the input dataset. "
            "Move the old checkpoint before starting a new run."
        )

    if "_source_fingerprint" not in checkpoint_df.columns:
        raise ValueError(
            "Checkpoint has no source fingerprint. "
            "Move the old checkpoint before starting a new run."
        )

    fingerprints = checkpoint_df["_source_fingerprint"].dropna().unique()

    if (
        len(fingerprints) != 1
        or fingerprints[0] != source_fingerprint
    ):
        raise ValueError(
            "Checkpoint belongs to a different input dataset. "
            "Move the old checkpoint before starting a new run."
        )

    missing_columns = set(input_df.columns).difference(
        checkpoint_df.columns
    )

    if missing_columns:
        raise ValueError(
            f"Checkpoint is missing source columns: {missing_columns}"
        )

    checkpoint_df.drop(
        columns=["_source_fingerprint"],
        inplace=True,
    )

    if "cuisine" not in checkpoint_df.columns:
        raise ValueError("Checkpoint is missing the cuisine column.")

    if "classification_status" not in checkpoint_df.columns:
        raise ValueError(
            "Checkpoint is missing classification_status."
        )

    print("Checkpoint validated successfully.")

    successful = (
        checkpoint_df["classification_status"] == "SUCCESS"
    ).sum()

    print(f"Previously classified recipes: {successful}")

    return checkpoint_df


# ==========================================================
# MAIN PROCESSING FUNCTION
# ==========================================================

def process_cuisines(
    input_path=INPUT_FILE,
    output_path=OUTPUT_FILE,
    checkpoint_path=CHECKPOINT_FILE,
):
    """Classify recipes, save progress and export the final dataset."""

    input_path = Path(input_path)
    output_path = Path(output_path)
    checkpoint_path = Path(checkpoint_path)

    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path

    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_ROOT / checkpoint_path

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    # Load and validate A-GOS cuisine IDs.
    cuisine_mapping = load_cuisine_mapping()

    print(f"Loaded {len(cuisine_mapping)} target cuisines.")

    # Read source dataset.
    input_df = pd.read_csv(input_path)

    missing_columns = set(REQUIRED_COLUMNS).difference(
        input_df.columns
    )

    if missing_columns:
        raise ValueError(
            f"Input dataset is missing columns: {sorted(missing_columns)}"
        )

    if "cuisine_id" not in input_df.columns:
        raise ValueError(
            "Input dataset must contain an existing cuisine_id column."
        )

    print(f"Total recipes: {len(input_df)}")

    # Calculate fingerprint before loading checkpoint.
    source_fingerprint = calculate_source_fingerprint(input_df)

    # Load previous progress or initialise a new run.
    df = load_checkpoint(
        input_df,
        checkpoint_path,
        source_fingerprint,
    )

    # Ensure IDs use nullable integer type.
    df["cuisine_id"] = pd.to_numeric(
        df["cuisine_id"],
        errors="coerce",
    ).astype("Int64")

    attempted = 0

    successful_before = (
        df["classification_status"] == "SUCCESS"
    ).sum()

    # Process pending and failed recipes.
    for index in df.index:

        status = df.at[index, "classification_status"]

        if status == "SUCCESS":
            continue

        recipe_title = clean_value(df.at[index, "title"])

        print(
            f"\nProcessing recipe {index + 1}/{len(df)}: "
            f"{recipe_title}"
        )

        result = classify_recipe_cuisine(
            df.loc[index],
            cuisine_mapping,
        )

        df.at[index, "cuisine"] = result["cuisine"]
        df.at[index, "cuisine_id"] = result["cuisine_id"]

        df.at[index, "classification_status"] = (
            result["classification_status"]
        )

        attempted += 1

        # Save progress every 50 attempted recipes.
        if attempted % CHECKPOINT_INTERVAL == 0:

            save_checkpoint(
                df,
                checkpoint_path,
                source_fingerprint,
            )

            print(
                f"\nCheckpoint saved. "
                f"Attempted in this run: {attempted}"
            )

    # Final checkpoint save.
    save_checkpoint(
        df,
        checkpoint_path,
        source_fingerprint,
    )

    # Convert cuisine IDs to nullable integers.
    df["cuisine_id"] = pd.to_numeric(
        df["cuisine_id"],
        errors="coerce",
    ).astype("Int64")

    # Export final output.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    # Summary.
    successful = (
        df["classification_status"] == "SUCCESS"
    ).sum()

    failed = (
        df["classification_status"] == "FAILED"
    ).sum()

    print("\n" + "=" * 50)
    print("CUISINE CLASSIFICATION COMPLETED")
    print("=" * 50)

    print(f"Total recipes: {len(df)}")
    print(f"Successful classifications: {successful}")
    print(f"Failed classifications: {failed}")
    print(f"Successful before this run: {successful_before}")
    print(f"Attempted in this run: {attempted}")

    print(f"\nOutput saved to: {output_path}")
    print(f"Checkpoint saved to: {checkpoint_path}")

    print("\nCuisine distribution:")
    print(df["cuisine"].value_counts(dropna=False))

    print("\nCuisine ID validation:")
    print(df["cuisine_id"].value_counts(dropna=False).sort_index())

    return df


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    process_cuisines()
