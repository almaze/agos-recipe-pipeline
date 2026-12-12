import pandas as pd

from config import HF_PROCESSED_DIR
from src.utils.pipeline_logger import log_pipeline


INPUT_FILE = HF_PROCESSED_DIR / "hf_cuisine_classified_test.csv"
OUTPUT_FILE = HF_PROCESSED_DIR / "hf_target_cuisines_3.csv"

EXCLUDED_CUISINES = ["Other", "Unclear"]


def filter_hf_target_cuisines():

    print("\nStarting M06 - HF Target Cuisine Filtering")

    # 1. Input validation
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"M05 input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    if "cuisine" not in df.columns:
        raise ValueError(
            "Input file is missing the required 'cuisine' column."
        )

    input_count = len(df)

    print(f"Input recipes: {input_count}")

    # 2. Remove Other and Unclear cuisines
    excluded_mask = df["cuisine"].isin(EXCLUDED_CUISINES)

    excluded_count = int(excluded_mask.sum())

    filtered_df = df.loc[~excluded_mask].copy()

    retained_count = len(filtered_df)

    # 3. Output validation
    remaining_excluded = filtered_df[
        filtered_df["cuisine"].isin(EXCLUDED_CUISINES)
    ]

    if not remaining_excluded.empty:
        raise ValueError(
            "Output validation failed: Other or Unclear cuisines remain."
        )

    # 4. Row-count validation
    if input_count != retained_count + excluded_count:
        raise ValueError(
            "Row-count validation failed: "
            f"{input_count} != {retained_count} + {excluded_count}"
        )

    # 5. Output integrity validation
    if list(filtered_df.columns) != list(df.columns):
        raise ValueError(
            "Output validation failed: columns have changed."
        )

    if not filtered_df.equals(df.loc[~excluded_mask]):
        raise ValueError(
            "Output validation failed: retained records have changed."
        )

    # Save output
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    filtered_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # Results
    print("\nM06 Filtering Results")
    print(f"Input recipes: {input_count}")
    print(f"Excluded recipes: {excluded_count}")
    print(f"Retained recipes: {retained_count}")
    print(f"Output file: {OUTPUT_FILE}")

    # Pipeline log
    log_pipeline(
        "M06 - HF Target Cuisine Filtering",
        "Decision",
        (
            f"Removed recipes classified as Other or Unclear. "
            f"Input: {input_count}; "
            f"Excluded: {excluded_count}; "
            f"Retained: {retained_count}."
        ),
    )

    print("\nM06 completed successfully.")

    return filtered_df