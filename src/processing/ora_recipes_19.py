
import json
import re
import html
from pathlib import Path

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ORA_INPUT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ora"
    / "ora_recipes_adapted_18.csv"
)

ORA_OUTPUT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ora"
    / "ora_recipes_19.csv"
)

SOURCE_NAME = "open recipe archive"


# ============================================================
# A-GOS RECIPES DATABASE SCHEMA
# Exact column order: 32 columns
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


INTEGER_COLUMNS = [
    "id",
    "ship_id",
    "position",
    "on_off",
    "category_id",
    "cuisine_id",
    "portion_amount",
    "is_ai_generated",
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def clean_value(value):
    """Convert a value into a clean string."""

    if pd.isna(value):
        return ""

    return str(value).strip()


def to_english_json(value):
    """Convert text into A-GOS English JSON format."""

    value = clean_value(value)

    if not value:
        return ""

    return json.dumps(
        {"en": value},
        ensure_ascii=False
    )


def format_steps(value):
    """
    Format adapted ORA steps as HTML inside English JSON.

    Existing HTML is preserved.
    Plain-text directions are converted into paragraphs.
    """

    value = clean_value(value)

    if not value:
        return ""

    # Preserve existing HTML formatting.
    if re.search(r"<[a-zA-Z][^>]*>", value):

        formatted = value

    else:

        lines = [
            line.strip()
            for line in value.splitlines()
            if line.strip()
        ]

        formatted = "".join(
            f"<p>{html.escape(line)}</p>"
            for line in lines
        )

    return json.dumps(
        {"en": formatted},
        ensure_ascii=False
    )


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_input(df):

    required_columns = [
        "recipe_id",
        "title",
        "category_id",
        "cuisine_id",
        "steps",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:

        raise ValueError(
            "ORA input contains no recipes."
        )

    # Validate original recipe IDs.
    recipe_ids = pd.to_numeric(
        df["recipe_id"],
        errors="coerce"
    )

    if recipe_ids.isna().any():

        raise ValueError(
            "Missing or invalid ORA recipe IDs found."
        )

    if (recipe_ids % 1 != 0).any():

        raise ValueError(
            "ORA recipe IDs must be integers."
        )

    if recipe_ids.duplicated().any():

        duplicates = recipe_ids[
            recipe_ids.duplicated()
        ].tolist()

        raise ValueError(
            f"Duplicate ORA recipe IDs: {duplicates[:10]}"
        )

    # Validate category and cuisine IDs.
    for column in ["category_id", "cuisine_id"]:

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        if values.isna().any():

            raise ValueError(
                f"Missing or invalid values in {column}."
            )

        if (values % 1 != 0).any():

            raise ValueError(
                f"{column} must contain integer values."
            )


# ============================================================
# OUTPUT VALIDATION
# ============================================================

def validate_output(output, input_df):

    # Schema validation.
    if list(output.columns) != OUTPUT_COLUMNS:

        raise ValueError(
            "Output columns do not match A-GOS schema."
        )

    if len(output) != len(input_df):

        raise ValueError(
            "Output recipe count differs from input."
        )

    # ID preservation.
    expected_ids = pd.to_numeric(
        input_df["recipe_id"],
        errors="raise"
    ).astype("Int64")

    if not output["id"].reset_index(drop=True).equals(
        expected_ids.reset_index(drop=True)
    ):

        raise ValueError(
            "ORA recipe IDs were changed during processing."
        )

    if not output["id"].is_unique:

        raise ValueError(
            "Duplicate IDs found in output."
        )

    # Source validation.
    if not output["source"].eq(SOURCE_NAME).all():

        raise ValueError(
            "Incorrect source values found."
        )

    # JSON validation.
    for column in ["title", "description", "steps"]:

        for index, value in output[column].items():

            if value:

                try:
                    json.loads(value)

                except json.JSONDecodeError as exc:

                    raise ValueError(
                        f"Invalid JSON in {column}, "
                        f"row {index}: {exc}"
                    )

    # Required recipe content.
    if output["title"].eq("").any():

        raise ValueError(
            "Some recipes have missing titles."
        )

    if output["steps"].eq("").any():

        raise ValueError(
            "Some recipes have missing adapted steps."
        )

    # Integer validation.
    for column in INTEGER_COLUMNS:

        if not pd.api.types.is_integer_dtype(
            output[column].dtype
        ):

            raise ValueError(
                f"{column} is not an integer column."
            )


# ============================================================
# MAIN PROCESSING
# ============================================================

def prepare_ora_recipes():

    print("=" * 60)
    print("ORA FINAL RECIPE PREPARATION - STAGE 19")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. Read input
    # --------------------------------------------------------

    print("\nReading ORA input...")

    if not ORA_INPUT.exists():

        raise FileNotFoundError(
            f"Input file not found: {ORA_INPUT}"
        )

    df = pd.read_csv(
        ORA_INPUT,
        dtype=str,
        encoding="utf-8-sig",
        keep_default_na=False
    )

    print(f"Input recipes: {len(df)}")

    # --------------------------------------------------------
    # 2. Validate input
    # --------------------------------------------------------

    print("\nValidating input...")

    validate_input(df)

    print("Input validation: PASSED")

    # --------------------------------------------------------
    # 3. Create output dataframe
    # --------------------------------------------------------

    print("\nPreparing A-GOS records...")

    output = pd.DataFrame(
        "",
        index=range(len(df)),
        columns=OUTPUT_COLUMNS
    )

    # --------------------------------------------------------
    # 4. Map recipe IDs WITHOUT modification
    # --------------------------------------------------------

    output["id"] = pd.to_numeric(
        df["recipe_id"],
        errors="raise"
    ).astype("Int64")

    # --------------------------------------------------------
    # 5. Map source
    # --------------------------------------------------------

    output["source"] = SOURCE_NAME

    # --------------------------------------------------------
    # 6. Map title
    # --------------------------------------------------------

    output["title"] = df["title"].apply(
        to_english_json
    )

    # --------------------------------------------------------
    # 7. Description
    # --------------------------------------------------------

    # No separate description field is available
    # in the supplied ORA structure.
    output["description"] = ""

    # --------------------------------------------------------
    # 8. Map adapted steps
    # --------------------------------------------------------

    output["steps"] = df["steps"].apply(
        format_steps
    )

    # --------------------------------------------------------
    # 9. Map category and cuisine
    # --------------------------------------------------------

    output["category_id"] = pd.to_numeric(
        df["category_id"],
        errors="raise"
    ).astype("Int64")

    output["cuisine_id"] = pd.to_numeric(
        df["cuisine_id"],
        errors="raise"
    ).astype("Int64")

    # --------------------------------------------------------
    # 10. Database defaults
    # --------------------------------------------------------

    output["position"] = 0
    output["on_off"] = 1
    output["is_ai_generated"] = 0

    # --------------------------------------------------------
    # 11. Remaining fields
    # --------------------------------------------------------

    # The following fields remain empty because
    # they are not available in the supplied ORA input:
    #
    # ship_id
    # video_url
    # created_at
    # updated_at
    # file_url
    # img
    # portion_size
    # preparation_time
    # cooking_time
    # total_time
    # calories
    # protein
    # fat
    # saturated_fat
    # carbohydrates
    # sugars
    # dietary_fiber
    # sodium
    # portion_amount
    # classify_status
    # classify_error
    # classify_updated_at

    # --------------------------------------------------------
    # 12. Apply correct data types
    # --------------------------------------------------------

    for column in INTEGER_COLUMNS:

        output[column] = pd.to_numeric(
            output[column],
            errors="raise"
        ).astype("Int64")

    for column in OUTPUT_COLUMNS:

        if column not in INTEGER_COLUMNS:

            output[column] = (
                output[column]
                .fillna("")
                .astype(str)
            )

    # --------------------------------------------------------
    # 13. Validate output
    # --------------------------------------------------------

    print("\nValidating final output...")

    validate_output(output, df)

    print("Output validation: PASSED")

    # --------------------------------------------------------
    # 14. Export CSV
    # --------------------------------------------------------

    ORA_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.to_csv(
        ORA_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 15. Execution summary
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("ORA STAGE 19 COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"Input recipes: {len(df)}")
    print(f"Output recipes: {len(output)}")
    print(f"Output columns: {len(output.columns)}")

    print(
        f"First ORA recipe ID: {output['id'].min()}"
    )

    print(
        f"Last ORA recipe ID: {output['id'].max()}"
    )

    print(f"Source: {SOURCE_NAME}")

    print("\nCategory distribution:")
    print(
        output["category_id"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nCuisine distribution:")
    print(
        output["cuisine_id"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nVALIDATION RESULTS")
    print("-" * 40)
    print("Schema validation: PASSED")
    print("Recipe ID preservation: PASSED")
    print("ID uniqueness within ORA: PASSED")
    print("JSON validation: PASSED")
    print("Integer data types: PASSED")
    print("Record count validation: PASSED")

    print(f"\nOutput saved to:\n{ORA_OUTPUT}")
