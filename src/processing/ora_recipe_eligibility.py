
import pandas as pd

from config import PROCESSED_DATA_DIR


ORA_DIR = PROCESSED_DATA_DIR / "ora"

INPUT_FILE = ORA_DIR / "ora_recipes_5.csv"
OUTPUT_FILE = ORA_DIR / "ora_recipes_6.csv"

VALID_CATEGORY_IDS = {3, 5, 10}


def filter_ora_recipe_eligibility():
    """Retain ORA recipes with a valid A-GOS category_id."""

    print("\nStarting ORA M06 - Recipe Eligibility Filtering")

    # Load classified recipes
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    if "category_id" not in df.columns:
        raise ValueError("Input file is missing the required category_id column.")

    total_recipes = len(df)

    # Convert category_id to numeric and validate integer values
    numeric_category_ids = pd.to_numeric(
        df["category_id"],
        errors="raise"
    )

    non_integer_values = (
        numeric_category_ids.notna()
        & (numeric_category_ids % 1 != 0)
    )

    if non_integer_values.any():
        raise ValueError(
            "category_id contains non-integer values. "
            "Please inspect the input file before proceeding."
        )

    df["category_id"] = numeric_category_ids.astype("Int64")

    # Retain only recipes with an A-GOS category ID
    eligible_df = df[df["category_id"].notna()].copy()

    # Validate category IDs
    unexpected_ids = (
        set(eligible_df["category_id"].dropna().unique())
        - VALID_CATEGORY_IDS
    )

    if unexpected_ids:
        raise ValueError(
            f"Unexpected category IDs found: {unexpected_ids}"
        )

    excluded_count = total_recipes - len(eligible_df)

    # Validate output
    if eligible_df["category_id"].isna().any():
        raise ValueError("Eligibility filtering failed: null category_id found.")

    if not pd.api.types.is_integer_dtype(eligible_df["category_id"].dtype):
        raise TypeError("category_id must have an integer dtype.")

    # Save eligible recipes
    ORA_DIR.mkdir(parents=True, exist_ok=True)

    eligible_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # Summary
    print("\nORA M06 ELIGIBILITY SUMMARY")
    print("=" * 50)
    print(f"Total recipes: {total_recipes}")
    print(f"Eligible recipes: {len(eligible_df)}")
    print(f"Excluded recipes: {excluded_count}")
    print("\nEligible category distribution:")
    print(eligible_df["category"].value_counts(dropna=False))
    print("\nCategory ID distribution:")
    print(eligible_df["category_id"].value_counts(dropna=False))
    print(f"\nOutput saved to: {OUTPUT_FILE}")

    return eligible_df
