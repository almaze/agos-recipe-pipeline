
import json
import re
from html import escape

import pandas as pd

from config import PROCESSED_DATA_DIR


# ============================================================
# FILE CONFIGURATION
# ============================================================

INPUT_FILE = (
    PROCESSED_DATA_DIR / "hf" / "hf_recipes_adapated_9.csv"
)

OUTPUT_FILE = (
    PROCESSED_DATA_DIR / "hf" / "hf_recipes_11.csv"
)


# ============================================================
# A-GOS RECIPES DATABASE SCHEMA
# ============================================================

OUTPUT_COLUMNS = [
    "id",
    "ship_id",
    "source",
    "title",
    "description",
    "steps",
    "video_url",
    "position",
    "on_off",
    "created_at",
    "updated_at",
    "category_id",
    "file_url",
    "img",
    "cuisine_id",
    "portion_size",
    "preparation_time",
    "cooking_time",
    "total_time",
    "calories",
    "protein",
    "fat",
    "saturated_fat",
    "carbohydrates",
    "sugars",
    "dietary_fiber",
    "sodium",
    "portion_amount",
    "classify_status",
    "classify_error",
    "classify_updated_at",
    "is_ai_generated",
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def clean_value(value):
    """Convert missing or whitespace-only values to empty strings."""

    if pd.isna(value):
        return ""

    value = str(value).strip()

    if value.lower() in {"nan", "none", "null"}:
        return ""

    return value


def json_en(value):
    """Create a valid English-language JSON object."""

    return json.dumps(
        {"en": clean_value(value)},
        ensure_ascii=False
    )


def directions_to_html(value):
    """
    Convert adapted directions into HTML paragraphs.

    Each direction becomes a separate paragraph.
    """

    value = clean_value(value)

    if not value:
        return ""

    # Normalize line endings
    value = value.replace("\r\n", "\n").replace("\r", "\n")

    # Split directions into separate paragraphs
    paragraphs = [
        line.strip()
        for line in value.split("\n")
        if line.strip()
    ]

    # If directions are supplied as one continuous paragraph,
    # preserve them as one paragraph.
    if not paragraphs:
        return ""

    html_paragraphs = [
        f"<p>{escape(paragraph)}</p>"
        for paragraph in paragraphs
    ]

    return "".join(html_paragraphs)


def validate_required_columns(df):
    """Ensure all required HF columns are present."""

    required_columns = [
        "recipe_id",
        "title",
        "description",
        "category_id",
        "cuisine_id",
        "image",
        "prep_time",
        "cook_time",
        "total_time",
        "servings",
        "yields",
        "calories",
        "protein_g",
        "fat_g",
        "saturated_fat_g",
        "carbohydrates_g",
        "sugars_g",
        "dietary_fiber_g",
        "sodium_mg",
        "steps",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"HF input is missing required columns: {missing_columns}"
        )


def validate_recipe_ids(df):
    """Validate recipe IDs and ensure there are no duplicates."""

    if df["recipe_id"].isna().any():
        raise ValueError("Missing recipe IDs found.")

    ids = pd.to_numeric(
        df["recipe_id"],
        errors="coerce"
    )

    if ids.isna().any():
        raise ValueError("Invalid recipe IDs found.")

    if (ids <= 0).any():
        raise ValueError("Recipe IDs must be positive.")

    if (ids % 1 != 0).any():
        raise ValueError("Recipe IDs must be integers.")

    if ids.duplicated().any():
        raise ValueError("Duplicate recipe IDs found.")

    return ids.astype("int64")


def validate_json_columns(df):
    """Validate title, description and steps as JSON objects."""

    for column in ["title", "description", "steps"]:

        for index, value in df[column].items():

            try:
                parsed = json.loads(value)

            except (json.JSONDecodeError, TypeError):
                raise ValueError(
                    f"Invalid JSON in {column}, row {index + 2}."
                )

            if not isinstance(parsed, dict) or "en" not in parsed:
                raise ValueError(
                    f"Invalid English JSON structure in "
                    f"{column}, row {index + 2}."
                )


def numeric_value(value):
    """Return a clean numeric value or blank."""

    value = clean_value(value)

    if not value:
        return ""

    try:
        number = pd.to_numeric(value, errors="raise")

        if not pd.notna(number):
            return ""

        return number

    except (ValueError, TypeError):
        raise ValueError(
            f"Invalid numeric value: {value}"
        )


def get_portion_amount(row):
    """Extract numeric portion amount from servings."""

    servings = numeric_value(row.get("servings", ""))

    if servings == "":
        return ""

    if float(servings).is_integer():
        return int(servings)

    return ""


# ============================================================
# MAIN STANDARDIZATION
# ============================================================

def main():

    print("\n========== M11: HF RECIPE STANDARDIZATION ==========")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    # --------------------------------------------------------
    # LOAD INPUT
    # --------------------------------------------------------

    df = pd.read_csv(
        INPUT_FILE,
        dtype=str,
        keep_default_na=False
    )

    print(f"Input recipes: {len(df)}")

    validate_required_columns(df)

    if df.empty:
        raise ValueError("HF input contains no recipes.")

    recipe_ids = validate_recipe_ids(df)

    # --------------------------------------------------------
    # CREATE OUTPUT DATAFRAME
    # --------------------------------------------------------

    output = pd.DataFrame(
        "",
        index=df.index,
        columns=OUTPUT_COLUMNS
    )

    # --------------------------------------------------------
    # DATABASE IDENTIFIERS AND SOURCE
    # --------------------------------------------------------

    output["id"] = recipe_ids.astype(str)

    output["source"] = "hugging face"

    # --------------------------------------------------------
    # JSON FIELDS
    # --------------------------------------------------------

    output["title"] = df["title"].apply(json_en)

    output["description"] = df["description"].apply(json_en)

    output["steps"] = df["steps"].apply(
        lambda value: json_en(
            directions_to_html(value)
        )
    )

    # --------------------------------------------------------
    # CATEGORY AND CUISINE
    # --------------------------------------------------------

    output["category_id"] = df["category_id"].apply(
        lambda value: clean_value(value)
    )

    output["cuisine_id"] = df["cuisine_id"].apply(
        lambda value: clean_value(value)
    )

    # --------------------------------------------------------
    # IMAGE
    # --------------------------------------------------------

    output["img"] = df["image"].apply(clean_value)

    # --------------------------------------------------------
    # PORTION INFORMATION
    # --------------------------------------------------------

    output["portion_size"] = df["yields"].apply(clean_value)

    output["portion_amount"] = df.apply(
        get_portion_amount,
        axis=1
    )

    # --------------------------------------------------------
    # TIME INFORMATION
    # --------------------------------------------------------

    output["preparation_time"] = df["prep_time"].apply(clean_value)

    output["cooking_time"] = df["cook_time"].apply(clean_value)

    output["total_time"] = df["total_time"].apply(clean_value)

    # --------------------------------------------------------
    # NUTRITIONAL INFORMATION
    # --------------------------------------------------------

    nutrition_mapping = {
        "calories": "calories",
        "protein": "protein_g",
        "fat": "fat_g",
        "saturated_fat": "saturated_fat_g",
        "carbohydrates": "carbohydrates_g",
        "sugars": "sugars_g",
        "dietary_fiber": "dietary_fiber_g",
        "sodium": "sodium_mg",
    }

    for database_column, source_column in nutrition_mapping.items():

        output[database_column] = df[source_column].apply(
            numeric_value
        )

    # --------------------------------------------------------
    # DATABASE DEFAULTS
    # --------------------------------------------------------

    output["position"] = "0"
    output["on_off"] = "1"
    output["is_ai_generated"] = "0"

    # Other fields remain blank:
    # ship_id, video_url, file_url, created_at, updated_at,
    # classify_status, classify_error, classify_updated_at

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    if list(output.columns) != OUTPUT_COLUMNS:
        raise ValueError(
            "Output columns do not match the A-GOS recipes schema."
        )

    if len(output) != len(df):
        raise ValueError(
            "Output recipe count does not match input recipe count."
        )

    if output["id"].duplicated().any():
        raise ValueError("Duplicate output recipe IDs found.")

    validate_json_columns(output)

    for column in ["category_id", "cuisine_id"]:
        if (output[column].str.strip() == "").any():
            raise ValueError(
                f"Missing values found in required mapping: {column}"
            )

        values = pd.to_numeric(
            output[column],
            errors="coerce"
        )

        if values.isna().any() or (values <= 0).any():
            raise ValueError(
                f"Invalid values found in {column}."
            )

        if (values % 1 != 0).any():
            raise ValueError(
                f"Non-integer values found in {column}."
            )

        output[column] = values.astype("int64").astype(str)

    # --------------------------------------------------------
    # SAVE OUTPUT
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # RELOAD AND VERIFY
    # --------------------------------------------------------

    saved = pd.read_csv(
        OUTPUT_FILE,
        dtype=str,
        keep_default_na=False
    )

    if len(saved) != len(df):
        raise ValueError(
            "Saved output record count validation failed."
        )

    if list(saved.columns) != OUTPUT_COLUMNS:
        raise ValueError(
            "Saved output schema validation failed."
        )

    validate_json_columns(saved)

    if set(saved["id"]) != set(recipe_ids.astype(str)):
        raise ValueError(
            "Saved recipe IDs do not match the input recipe IDs."
        )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n========== M11 SUMMARY ==========")
    print(f"Input recipes:       {len(df)}")
    print(f"Output recipes:      {len(saved)}")
    print(f"Database columns:    {len(saved.columns)}")
    print("Source:              hugging face")
    print("JSON validation:     PASSED")
    print("Recipe ID check:     PASSED")
    print("Schema validation:   PASSED")
    print("Record count check:  PASSED")
    print(f"\nOutput file: {OUTPUT_FILE}")
