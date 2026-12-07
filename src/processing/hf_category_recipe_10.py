
import pandas as pd

from config import PROCESSED_DATA_DIR


INPUT_FILE = PROCESSED_DATA_DIR / "hf" / "hf_recipes_adapated_9.csv"
OUTPUT_FILE = PROCESSED_DATA_DIR / "hf" / "hf_category_recipe_10.csv"

OUTPUT_COLUMNS = [
    "id",
    "recipe_id",
    "category_id",
    "created_at",
    "updated_at",
]


def main():
    print("\nHF M10: Creating category_recipe relationship file")

    # Load input
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    required_columns = ["recipe_id", "category_id"]
    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Keep the existing recipe and category IDs
    output_df = df[["recipe_id", "category_id"]].copy()

    # Validate required values
    if output_df.isnull().any().any():
        raise ValueError(
            "Missing recipe_id or category_id values found."
        )

    # Ensure IDs are valid integers
    for column in required_columns:
        numeric_values = pd.to_numeric(
            output_df[column],
            errors="coerce"
        )

        if numeric_values.isnull().any():
            raise ValueError(
                f"Invalid values found in {column}."
            )

        if (numeric_values % 1 != 0).any():
            raise ValueError(
                f"Non-integer values found in {column}."
            )

        output_df[column] = numeric_values.astype("int64")

    # Each recipe should have only one category relationship
    if output_df["recipe_id"].duplicated().any():
        duplicates = output_df.loc[
            output_df["recipe_id"].duplicated(keep=False),
            "recipe_id"
        ].tolist()

        raise ValueError(
            f"Duplicate recipe_id values found: {duplicates[:10]}"
        )

    # Prepare database-compatible columns
    output_df.insert(0, "id", "")
    output_df["created_at"] = ""
    output_df["updated_at"] = ""

    # Enforce exact column order
    output_df = output_df[OUTPUT_COLUMNS]

    # Save output
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(OUTPUT_FILE, index=False)

    # Validate saved output
    saved_df = pd.read_csv(
        OUTPUT_FILE,
        dtype=str,
        keep_default_na=False
    )

    if list(saved_df.columns) != OUTPUT_COLUMNS:
        raise ValueError("Output column structure is incorrect.")

    if len(saved_df) != len(df):
        raise ValueError("Output row count does not match input.")

    if not (
        (saved_df["id"] == "").all()
        and (saved_df["created_at"] == "").all()
        and (saved_df["updated_at"] == "").all()
    ):
        raise ValueError("Unexpected values in generated columns.")

    print(f"Input recipes: {len(df)}")
    print(f"Category relationships created: {len(saved_df)}")
    print(f"Output file: {OUTPUT_FILE}")
    print("Validation: PASSED")
