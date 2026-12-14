
import html
import json
import re

import pandas as pd

from config import PROCESSED_DATA_DIR


# ---------------------------------------------------------------------
# M-Final: HF Recipe Export
# ---------------------------------------------------------------------

INPUT_FILE = PROCESSED_DATA_DIR / "hf" / "hf_recipes_adapted_9.csv"
OUTPUT_FILE = PROCESSED_DATA_DIR / "hf" / "hf_recipes_final.csv"


# Original A-GOS recipes table schema (32 columns).
AGOS_COLUMNS = [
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

# Common final schema for HF and ORA.
FINAL_COLUMNS = AGOS_COLUMNS + [
    "category",
    "meal_type",
    "source_id",
]


# ---------------------------------------------------------------------
# HF category mapping to the common ORA categories
# ---------------------------------------------------------------------

CATEGORY_MAPPING = {
    "appetizers-and-snacks": "Appetizer",
    "dessert": "Dessert",
    "desserts": "Dessert",
    "main-dish": "Main",
    "salad": "Salad",
    "side-dish": "Side",
    "soups-stew-and-chili": "Soup",
    "soups-stews-and-chili": "Soup",
    "sauce & dressing": "Sauce & Dressing",
    "drinks": "Drink",
}


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def clean_value(value):
    """Return an empty string for missing or null-like values."""

    if value is None:
        return ""

    value = str(value).strip()

    if value.lower() in {"", "nan", "none", "null", "nat"}:
        return ""

    return value


def json_en(value):
    """Convert a value into the A-GOS English JSON structure."""

    return json.dumps(
        {"en": clean_value(value)},
        ensure_ascii=False,
    )


def directions_to_html(value):
    """Convert recipe directions into HTML paragraphs."""

    value = clean_value(value)

    if not value:
        return ""

    # Preserve existing HTML.
    if re.search(
        r"<\s*(p|div|ol|ul|li|br)\b",
        value,
        flags=re.IGNORECASE,
    ):
        return value

    value = value.replace("\r\n", "\n").replace("\r", "\n")

    paragraphs = [
        line.strip()
        for line in value.split("\n")
        if line.strip()
    ]

    return "".join(
        f"<p>{html.escape(paragraph)}</p>"
        for paragraph in paragraphs
    )


def json_steps(value):
    """Convert directions into the A-GOS English JSON structure."""

    return json.dumps(
        {"en": directions_to_html(value)},
        ensure_ascii=False,
    )


def integer_value(value, field_name):
    """Convert an integer-like value to an integer."""

    value = clean_value(value)

    if not value:
        return ""

    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"Invalid {field_name}: {value!r}. Expected an integer."
        )

    if not number.is_integer():
        raise ValueError(
            f"Invalid {field_name}: {value!r}. Expected a whole number."
        )

    return int(number)


def standardize_category(value):
    """Map HF category values to the common ORA category labels."""

    category = clean_value(value).lower()

    if category not in CATEGORY_MAPPING:
        raise ValueError(
            f"Unrecognized HF category: {value!r}"
        )

    return CATEGORY_MAPPING[category]


# ---------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------

def validate_required_columns(df):
    """Check that all required HF input columns are present."""

    required_columns = [
        "source_recipe_id",
        "id",
        "title",
        "description",
        "category",
        "cuisine_id",
        "meal_type",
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
            f"Missing required HF input columns: {missing_columns}"
        )


def validate_identifiers(df):
    """Validate internal recipe IDs and original HF source IDs."""

    ids = [
        integer_value(value, "id")
        for value in df["id"]
    ]

    if any(value == "" for value in ids):
        raise ValueError("Input contains missing recipe IDs.")

    if any(value <= 0 for value in ids):
        raise ValueError("Recipe IDs must be positive.")

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate internal recipe IDs found.")

    source_ids = df["source_recipe_id"].map(clean_value)

    if source_ids.eq("").any():
        raise ValueError("Input contains missing source_recipe_id values.")

    if source_ids.duplicated().any():
        duplicates = source_ids[source_ids.duplicated()].tolist()

        raise ValueError(
            f"Duplicate source_recipe_id values found: {duplicates[:10]}"
        )


def validate_categories(df):
    """Ensure every input category has a valid standard mapping."""

    for value in df["category"]:
        standardize_category(value)

    if df["category"].map(clean_value).eq("").any():
        raise ValueError("Input contains missing categories.")


# ---------------------------------------------------------------------
# Output validation
# ---------------------------------------------------------------------

def validate_json_columns(df):
    """Validate title, description, and steps JSON structures."""

    for column in ["title", "description", "steps"]:

        for index, value in df[column].items():

            try:
                parsed = json.loads(value)

            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Invalid JSON in {column}, row {index}."
                ) from exc

            if not isinstance(parsed, dict) or "en" not in parsed:
                raise ValueError(
                    f"Invalid English JSON structure in {column}, "
                    f"row {index}."
                )


def validate_output(final_df, input_df):
    """Validate the final HF export against the input."""

    # -------------------------------------------------------------
    # Schema and column order
    # -------------------------------------------------------------

    if list(final_df.columns) != FINAL_COLUMNS:
        raise ValueError(
            "Final output columns do not match the expected 35-column schema."
        )

    if len(final_df) != len(input_df):
        raise ValueError(
            f"Recipe count mismatch: "
            f"input={len(input_df)}, output={len(final_df)}"
        )

    # -------------------------------------------------------------
    # Primary key: id must be an integer
    # -------------------------------------------------------------

    if not pd.api.types.is_integer_dtype(final_df["id"]):
        raise ValueError(
            "The A-GOS primary key column 'id' must contain integers."
        )

    expected_ids = [
        integer_value(value, "id")
        for value in input_df["id"]
    ]

    if final_df["id"].tolist() != expected_ids:
        raise ValueError(
            "Final recipe IDs do not match the input IDs."
        )

    if final_df["id"].duplicated().any():
        raise ValueError(
            "Duplicate internal recipe IDs found in final output."
        )

    if (final_df["id"] <= 0).any():
        raise ValueError(
            "Final recipe IDs must be positive."
        )

    # -------------------------------------------------------------
    # Original source IDs
    # -------------------------------------------------------------

    expected_source_ids = (
        input_df["source_recipe_id"].map(clean_value).tolist()
    )

    if final_df["source_id"].tolist() != expected_source_ids:
        raise ValueError(
            "Final source_id values do not match source_recipe_id."
        )

    if final_df["source_id"].duplicated().any():
        raise ValueError(
            "Duplicate source IDs found in final output."
        )

    # -------------------------------------------------------------
    # Source
    # -------------------------------------------------------------

    if not final_df["source"].eq("hugging face").all():
        raise ValueError("Incorrect source value found.")

    # -------------------------------------------------------------
    # Category ID must remain empty
    # -------------------------------------------------------------

    if final_df["category_id"].map(clean_value).ne("").any():
        raise ValueError(
            "category_id must be empty for all HF recipes."
        )

    # -------------------------------------------------------------
    # Standardized categories
    # -------------------------------------------------------------

    expected_categories = [
        standardize_category(value)
        for value in input_df["category"]
    ]

    if final_df["category"].tolist() != expected_categories:
        raise ValueError(
            "HF category standardization failed."
        )

    # -------------------------------------------------------------
    # Meal types must be preserved
    # -------------------------------------------------------------

    expected_meal_types = (
        input_df["meal_type"].map(clean_value).tolist()
    )

    if final_df["meal_type"].tolist() != expected_meal_types:
        raise ValueError(
            "Meal type values were not preserved."
        )

    # -------------------------------------------------------------
    # Cuisine IDs
    # -------------------------------------------------------------

    expected_cuisine_ids = [
        integer_value(value, "cuisine_id")
        for value in input_df["cuisine_id"]
    ]

    actual_cuisine_ids = [
        integer_value(value, "cuisine_id")
        for value in final_df["cuisine_id"]
    ]

    if actual_cuisine_ids != expected_cuisine_ids:
        raise ValueError(
            "Cuisine IDs were not correctly normalized."
        )

    # -------------------------------------------------------------
    # JSON validation
    # -------------------------------------------------------------

    validate_json_columns(final_df)


# ---------------------------------------------------------------------
# M-Final preparation
# ---------------------------------------------------------------------

def hf_recipes_11():

    print("\n" + "=" * 65)
    print("M-Final: HF Recipe Export")
    print("=" * 65)

    # Read input as strings to preserve original values.
    df = pd.read_csv(
        INPUT_FILE,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    print(f"Input recipes: {len(df):,}")

    # Classification summary.
    print("\nInput classification summary:")

    print(
        f"Missing categories: "
        f"{df['category'].map(clean_value).eq('').sum():,}"
    )

    print(
        f"Missing meal types: "
        f"{df['meal_type'].map(clean_value).eq('').sum():,}"
    )

    # Input validation.
    print("\nValidating input...")

    validate_required_columns(df)
    validate_identifiers(df)
    validate_categories(df)

    print("Input validation passed.")

    # -------------------------------------------------------------
    # Build final dataset
    # -------------------------------------------------------------

    records = []

    for _, row in df.iterrows():

        record = {
            column: ""
            for column in AGOS_COLUMNS
        }

        # Identifiers and source.
        record["id"] = integer_value(row["id"], "id")
        record["source"] = "hugging face"

        # Recipe content.
        record["title"] = json_en(row["title"])
        record["description"] = json_en(row["description"])
        record["steps"] = json_steps(row["steps"])

        # Default values.
        record["position"] = 0
        record["on_off"] = 1
        record["is_ai_generated"] = 0

        # category_id intentionally remains empty.

        # Image and cuisine.
        record["img"] = clean_value(row["image"])

        record["cuisine_id"] = integer_value(
            row["cuisine_id"],
            "cuisine_id",
        )

        # Portion information.
        record["portion_size"] = clean_value(row["yields"])

        record["portion_amount"] = integer_value(
            row["servings"],
            "servings",
        )

        # Preparation and cooking times.
        record["preparation_time"] = clean_value(row["prep_time"])
        record["cooking_time"] = clean_value(row["cook_time"])
        record["total_time"] = clean_value(row["total_time"])

        # Nutrition.
        record["calories"] = clean_value(row["calories"])
        record["protein"] = clean_value(row["protein_g"])
        record["fat"] = clean_value(row["fat_g"])
        record["saturated_fat"] = clean_value(row["saturated_fat_g"])
        record["carbohydrates"] = clean_value(row["carbohydrates_g"])
        record["sugars"] = clean_value(row["sugars_g"])
        record["dietary_fiber"] = clean_value(row["dietary_fiber_g"])
        record["sodium"] = clean_value(row["sodium_mg"])

        # Additional common export columns.
        record["category"] = standardize_category(row["category"])
        record["meal_type"] = clean_value(row["meal_type"])
        record["source_id"] = clean_value(row["source_recipe_id"])

        records.append(record)

    final_df = pd.DataFrame(
        records,
        columns=FINAL_COLUMNS,
    )

    # Enforce the A-GOS primary key data type.
    final_df["id"] = final_df["id"].astype("int64")

    # -------------------------------------------------------------
    # Validate before saving
    # -------------------------------------------------------------

    print("\nValidating final output...")

    validate_output(final_df, df)

    # -------------------------------------------------------------
    # Save output
    # -------------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    final_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------
    # Reload saved CSV and validate again
    # -------------------------------------------------------------

    saved_df = pd.read_csv(
        OUTPUT_FILE,
        dtype={"id": "int64"},
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    validate_output(saved_df, df)

    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------

    print("\n" + "=" * 65)
    print("M-Final HF EXPORT SUMMARY")
    print("=" * 65)

    print(f"Input recipes:        {len(df):,}")
    print(f"Output recipes:       {len(saved_df):,}")
    print(f"Output columns:       {len(saved_df.columns)}")
    print(f"Unique internal IDs:  {saved_df['id'].nunique():,}")
    print(f"Unique source IDs:    {saved_df['source_id'].nunique():,}")

    print("\nCategory counts:")
    print(saved_df["category"].value_counts().to_string())

    print("\nMeal type counts:")
    print(saved_df["meal_type"].value_counts().to_string())

    print("\nSource:")
    print(saved_df["source"].value_counts().to_string())

    print(f"\nOutput saved to: {OUTPUT_FILE}")
    print("M-Final HF export completed successfully.")

    return saved_df
