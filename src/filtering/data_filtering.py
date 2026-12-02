
import pandas as pd
from src.utils.pipeline_logger import log_pipeline
from config import HF_RAW_DIR, HF_PROCESSED_DIR


def filter_hf_recipes():

    input_file = HF_RAW_DIR / "allrecipes_train.csv"
    output_file = HF_PROCESSED_DIR / "hf_filtered_recipes.csv"

    if not input_file.exists():
        raise FileNotFoundError(f"HF input file not found: {input_file}")

    HF_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_file)

    if "category" not in df.columns:
        raise ValueError("Missing required column: category")

    target_categories = [
        "side-dish",
        "main-dish",
        "salad",
        "soups-stews-and-chili",
        "protein",
    ]

    filtered_df = df[
        df["category"]
        .astype("string")
        .str.strip()
        .str.lower()
        .isin(target_categories)
    ].copy()

    if filtered_df.empty:
        raise ValueError("HF filtering produced zero records.")

    filtered_df.to_csv(output_file, index=False)

    # Validate saved output
    saved_df = pd.read_csv(output_file)

    if len(saved_df) != len(filtered_df):
        raise RuntimeError("HF filtering output validation failed.")

    print(f"HF recipes before filtering: {len(df)}")
    print(f"HF recipes after filtering: {len(filtered_df)}")
    print(f"Saved to: {output_file}")

    return filtered_df

log_pipeline(
    "M02 - HF Data Filtering",
    "Decision",
    "Dataset filtered by given categories: main-dish, side-dish, soups, salads, and proteins."
)