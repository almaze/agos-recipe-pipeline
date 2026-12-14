# src/processing/ora_recipes_final.py

import json
import re
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------
# FILE PATHS
# ---------------------------------------------------------

INPUT_FILE = Path(
    "data/processed/ora/ora_recipes_adapted_16.csv"
)

OUTPUT_FILE = Path(
    "data/processed/ora/ora_recipes_final.csv"
)


# ---------------------------------------------------------
# OUTPUT SCHEMA
# Original 32 A-GOS recipes columns, followed by 3 columns.
# ---------------------------------------------------------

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

EXTRA_COLUMNS = [
    "category",
    "meal_type",
    "source_id",
]

FINAL_COLUMNS = OUTPUT_COLUMNS + EXTRA_COLUMNS


# ---------------------------------------------------------
# INPUT VALIDATION
# ---------------------------------------------------------

def validate_input(df: pd.DataFrame) -> None:
    required_columns = [
        "id",
        "source_recipe_id",
        "title",
        "steps",
        "category",
        "meal_type",
        "cuisine_id",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required input columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Input file contains no recipes.")

    if df["id"].isna().any():
        raise ValueError("Input contains missing recipe IDs.")

    if df["id"].duplicated().any():
        duplicates = df.loc[
            df["id"].duplicated(keep=False), "id"
        ].tolist()

        raise ValueError(
            f"Duplicate internal recipe IDs found: {duplicates[:10]}"
        )

    numeric_ids = pd.to_numeric(df["id"], errors="coerce")

    if numeric_ids.isna().any():
        raise ValueError(
            "Input id column contains non-numeric values."
        )

    if (numeric_ids % 1 != 0).any():
        raise ValueError(
            "Input id column contains non-integer values."
        )

    if df["source_recipe_id"].isna().any():
        raise ValueError(
            "Input contains missing source_recipe_id values."
        )

    if df["title"].isna().any() or (
        df["title"].astype(str).str.strip() == ""
    ).any():
        raise ValueError("Input contains missing recipe titles.")

    if df["steps"].isna().any() or (
        df["steps"].astype(str).str.strip() == ""
    ).any():
        raise ValueError("Input contains missing recipe steps.")

    if df["category"].isna().any() or (
        df["category"].astype(str).str.strip() == ""
    ).any():
        raise ValueError("Input contains missing categories.")


# ---------------------------------------------------------
# VALUE CLEANING
# ---------------------------------------------------------

def clean_value(value):
    if pd.isna(value):
        return None

    value = str(value).strip()

    if value == "":
        return None

    return value


def clean_integer(value, column_name):
    if pd.isna(value) or str(value).strip() == "":
        return pd.NA

    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"Invalid integer value in {column_name}: {value}"
        )

    if not number.is_integer():
        raise ValueError(
            f"Non-integer value in {column_name}: {value}"
        )

    return int(number)


# ---------------------------------------------------------
# TITLE JSON CONVERSION
# ---------------------------------------------------------

def convert_title(value):
    title = clean_value(value)

    if title is None:
        return None

    return json.dumps(
        {"en": title},
        ensure_ascii=False,
    )


# ---------------------------------------------------------
# STEPS HTML CONVERSION
# ---------------------------------------------------------

def convert_steps(value):
    """
    Convert recipe directions into HTML and store them
    inside the A-GOS English JSON structure.

    Existing HTML is preserved.
    Numbered instructions become ordered lists.
    """

    steps = clean_value(value)

    if steps is None:
        return None

    # Preserve existing HTML.
    if re.search(r"<[a-zA-Z][^>]*>", steps):
        html = steps

    else:
        lines = [
            line.strip()
            for line in steps.splitlines()
            if line.strip()
        ]

        numbered_pattern = re.compile(
            r"^\s*\d+[\.\)]\s*(.+)$"
        )

        bullet_pattern = re.compile(
            r"^\s*[-*]\s*(.+)$"
        )

        if lines and all(
            numbered_pattern.match(line)
            for line in lines
        ):
            items = [
                numbered_pattern.match(line).group(1)
                for line in lines
            ]

            html = "<ol>" + "".join(
                f"<li>{item}</li>"
                for item in items
            ) + "</ol>"

        elif lines and all(
            bullet_pattern.match(line)
            for line in lines
        ):
            items = [
                bullet_pattern.match(line).group(1)
                for line in lines
            ]

            html = "<ul>" + "".join(
                f"<li>{item}</li>"
                for item in items
            ) + "</ul>"

        else:
            html = "".join(
                f"<p>{line}</p>"
                for line in lines
            )

    return json.dumps(
        {"en": html},
        ensure_ascii=False,
    )


# ---------------------------------------------------------
# OUTPUT VALIDATION
# ---------------------------------------------------------

def validate_output(
    output: pd.DataFrame,
    input_df: pd.DataFrame,
) -> None:

    # Exact schema and column order.
    if output.columns.tolist() != FINAL_COLUMNS:
        raise ValueError(
            "Output schema or column order is incorrect."
        )

    # Record count.
    if len(output) != len(input_df):
        raise ValueError(
            "Output record count does not match input."
        )

    # Internal recipe IDs must be preserved.
    expected_ids = pd.to_numeric(
        input_df["id"]
    ).astype("int64")

    actual_ids = pd.to_numeric(
        output["id"]
    ).astype("int64")

    if not expected_ids.reset_index(drop=True).equals(
        actual_ids.reset_index(drop=True)
    ):
        raise ValueError(
            "Output id values do not match input id values."
        )

    if output["id"].duplicated().any():
        raise ValueError(
            "Output contains duplicate internal recipe IDs."
        )

    # Original archive IDs must be preserved separately.
    expected_source_ids = (
        input_df["source_recipe_id"]
        .apply(clean_value)
        .reset_index(drop=True)
    )

    actual_source_ids = (
        output["source_id"]
        .apply(clean_value)
        .reset_index(drop=True)
    )

    if not expected_source_ids.equals(actual_source_ids):
        raise ValueError(
            "Output source_id values do not match "
            "input source_recipe_id values."
        )

    # Source value.
    if not (output["source"] == "open recipe archive").all():
        raise ValueError(
            "Invalid source value found in output."
        )

    # category_id must remain empty.
    if output["category_id"].notna().any():
        raise ValueError(
            "category_id must be empty for all ORA recipes."
        )

    # Category and meal_type must be preserved.
    for column in ["category", "meal_type"]:
        expected = (
            input_df[column]
            .apply(clean_value)
            .reset_index(drop=True)
        )

        actual = (
            output[column]
            .apply(clean_value)
            .reset_index(drop=True)
        )

        if not expected.equals(actual):
            raise ValueError(
                f"{column} values were changed during export."
            )

    # Required output content.
    if output["title"].isna().any():
        raise ValueError("Output contains missing titles.")

    if output["steps"].isna().any():
        raise ValueError("Output contains missing steps.")

    # Validate title and steps JSON.
    for column in ["title", "steps"]:
        for index, value in output[column].items():
            try:
                parsed = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                raise ValueError(
                    f"Invalid JSON in {column}, row {index}."
                )

            if not isinstance(parsed, dict) or "en" not in parsed:
                raise ValueError(
                    f"Invalid English JSON structure in "
                    f"{column}, row {index}."
                )

    # Integer fields.
    integer_columns = [
        "id",
        "position",
        "on_off",
        "cuisine_id",
        "is_ai_generated",
    ]

    for column in integer_columns:
        if output[column].isna().any():
            raise ValueError(
                f"Missing values found in integer column {column}."
            )

        if not pd.api.types.is_integer_dtype(output[column]):
            raise ValueError(
                f"Column {column} is not an integer dtype."
            )


# ---------------------------------------------------------
# M-FINAL
# ---------------------------------------------------------

def prepare_ora_recipes():

    print("\n" + "=" * 60)
    print("M-FINAL: ORA FINAL RECIPE EXPORT")
    print("=" * 60)

    # Read input.
    print("\nReading Stage 16 input...")

    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig",
        dtype={
            "source_recipe_id": "string",
        },
    )

    print(f"Input recipes: {len(df):,}")

    # Validate input.
    print("\nValidating input...")

    validate_input(df)

    # Create output dataframe.
    output = pd.DataFrame(index=df.index)

    # -----------------------------------------------------
    # ORIGINAL A-GOS 32-COLUMN SCHEMA
    # -----------------------------------------------------

    output["id"] = pd.to_numeric(
        df["id"]
    ).astype("int64")

    output["ship_id"] = pd.NA

    output["source"] = "open recipe archive"

    output["title"] = df["title"].apply(convert_title)

    # Description is unavailable in the Stage 16 input.
    output["description"] = pd.NA

    output["steps"] = df["steps"].apply(convert_steps)

    output["video_url"] = pd.NA

    output["position"] = 0

    output["on_off"] = 1

    output["created_at"] = pd.NA

    output["updated_at"] = pd.NA

    # Do not assign A-GOS category IDs.
    output["category_id"] = pd.Series(
        pd.NA,
        index=df.index,
        dtype="Int64",
    )

    output["file_url"] = pd.NA

    output["img"] = pd.NA

    output["cuisine_id"] = df["cuisine_id"].apply(
        lambda value: clean_integer(
            value,
            "cuisine_id",
        )
    ).astype("Int64")

    output["portion_size"] = pd.NA

    output["preparation_time"] = pd.NA

    output["cooking_time"] = pd.NA

    output["total_time"] = pd.NA

    output["calories"] = pd.NA

    output["protein"] = pd.NA

    output["fat"] = pd.NA

    output["saturated_fat"] = pd.NA

    output["carbohydrates"] = pd.NA

    output["sugars"] = pd.NA

    output["dietary_fiber"] = pd.NA

    output["sodium"] = pd.NA

    output["portion_amount"] = pd.NA

    output["classify_status"] = pd.NA

    output["classify_error"] = pd.NA

    output["classify_updated_at"] = pd.NA

    output["is_ai_generated"] = 0

    # -----------------------------------------------------
    # THREE ADDITIONAL METADATA COLUMNS
    # -----------------------------------------------------

    # Copy existing classification values.
    output["category"] = df["category"].apply(clean_value)

    # Preserve the original meal_type representation.
    output["meal_type"] = df["meal_type"].apply(clean_value)

    # Original Open Recipe Archive ID.
    # This is NOT the internal pipeline recipe ID.
    output["source_id"] = df["source_recipe_id"].apply(
        clean_value
    )

    # Enforce exact final column order.
    output = output[FINAL_COLUMNS].copy()

    # Convert integer columns to appropriate dtypes.
    output["id"] = output["id"].astype("int64")
    output["position"] = output["position"].astype("int64")
    output["on_off"] = output["on_off"].astype("int64")
    output["cuisine_id"] = output["cuisine_id"].astype("Int64")
    output["category_id"] = output["category_id"].astype("Int64")
    output["is_ai_generated"] = output[
        "is_ai_generated"
    ].astype("int64")

    # -----------------------------------------------------
    # VALIDATE BEFORE SAVING
    # -----------------------------------------------------

    print("\nValidating final dataset...")

    validate_output(output, df)

    # -----------------------------------------------------
    # SAVE
    # -----------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # -----------------------------------------------------
    # VALIDATE SAVED FILE
    # -----------------------------------------------------

    saved = pd.read_csv(
        OUTPUT_FILE,
        encoding="utf-8-sig",
        dtype={
            "source_id": "string",
        },
    )

    if saved.columns.tolist() != FINAL_COLUMNS:
        raise ValueError(
            "Saved CSV has an incorrect column schema."
        )

    if len(saved) != len(df):
        raise ValueError(
            "Saved CSV record count does not match input."
        )

    saved_ids = pd.to_numeric(
        saved["id"]
    ).astype("int64")

    if not saved_ids.equals(
        output["id"].reset_index(drop=True)
    ):
        raise ValueError(
            "Saved CSV internal IDs do not match output IDs."
        )

    saved_source_ids = (
        saved["source_id"]
        .astype("string")
        .reset_index(drop=True)
    )

    expected_source_ids = (
        df["source_recipe_id"]
        .astype("string")
        .reset_index(drop=True)
    )

    if not saved_source_ids.equals(expected_source_ids):
        raise ValueError(
            "Saved CSV source IDs do not match input source IDs."
        )

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("M-FINAL COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"Input recipes:       {len(df):,}")
    print(f"Output recipes:      {len(output):,}")
    print(f"Output columns:      {len(output.columns)}")
    print(f"Unique internal IDs: {output['id'].nunique():,}")
    print(f"Unique source IDs:   {output['source_id'].nunique():,}")

    print("\nCategory counts:")
    print(output["category"].value_counts(dropna=False).to_string())

    print("\nMeal type counts:")
    print(output["meal_type"].value_counts(dropna=False).to_string())

    print("\nSource:")
    print(output["source"].value_counts().to_string())

    print(f"\nOutput saved to: {OUTPUT_FILE}")

    return output