
import pandas as pd

from config import HF_PROCESSED_DIR
from src.utils.pipeline_logger import log_pipeline


def filter_hf_recipe_eligibility():

    print("\nStarting M06 - HF Recipe Eligibility")

    input_file = HF_PROCESSED_DIR / "hf_cuisine_classified_3.csv"
    output_file = HF_PROCESSED_DIR / "hf_recipes_4.csv"

    # Load classified recipes
    df = pd.read_csv(input_file)

    # Check required column
    if "cuisine_id" not in df.columns:
        raise ValueError("Missing required column: cuisine_id")

    # Convert cuisine_id to nullable integer
    df["cuisine_id"] = df["cuisine_id"].astype("Int64")

    total_before = len(df)

    # Keep only recipes with a cuisine_id
    eligible_df = df[
        df["cuisine_id"].notna()
    ].copy()

    total_after = len(eligible_df)
    excluded = total_before - total_after

    # Validate output
    if eligible_df["cuisine_id"].isna().any():
        raise ValueError("M06 validation failed: missing cuisine_id found.")

    if "meal_type" not in eligible_df.columns:
        raise ValueError("M06 validation failed: meal_type column is missing.")

    if "category" not in eligible_df.columns:
        raise ValueError("M06 validation failed: category column is missing.")

    if len(eligible_df) + excluded != total_before:
        raise ValueError("M06 validation failed: record count mismatch.")

    # Save eligible recipes
    eligible_df.to_csv(output_file, index=False)

    print("\nM06 RECIPE ELIGIBILITY SUMMARY")
    print("=" * 45)
    print(f"Total recipes before filtering: {total_before}")
    print(f"Eligible recipes retained: {total_after}")
    print(f"Recipes excluded: {excluded}")
    print(f"Output saved to: {output_file}")
    # Log decision
    log_pipeline(
        "M06 - HF Recipe Eligibility",
        "Decision",
        (
            f"Retained {total_after} of {total_before} recipes "
            f"with a valid cuisine_id. Excluded {excluded} recipes."
        )
    )

    # Log review
    log_pipeline(
        "M06 - HF Recipe Eligibility",
        "Review",
        (
            "Verify that all retained recipes have a cuisine_id "
            "and that category and meal_type columns are preserved."
        )
    )