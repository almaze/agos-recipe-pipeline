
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

    # Assign source references before filtering.
    if "source_recipe_id" not in df.columns:
        df.insert(
            0,
            "source_recipe_id",
            [f"HF_{i:06d}" for i in range(1, len(df) + 1)]
        )
    else:
        if df["source_recipe_id"].isna().any():
            raise ValueError("Existing source_recipe_id contains missing values.")

        if df["source_recipe_id"].duplicated().any():
            raise ValueError("Existing source_recipe_id contains duplicates.")

    # Map original dataset categories to the approved categories.
    category_mapping = {
        "main-dish": "Main",
        "main": "Main",

        "side-dish": "Side",
        "side": "Side",

        "soups-stews-and-chili": "Soup",
        "soup": "Soup",

        "salad": "Salad",
        "salads": "Salad",

        "appetizers-and-snacks": "Appetizer",
        "appetizer": "Appetizer",
        "appetizers": "Appetizer",

        "desserts": "Dessert",
        "dessert": "Dessert",

        "beverages": "Drink",
        "drinks": "Drink",
        "drink": "Drink",

        "sauces-and-condiments": "Sauce & Dressing",
        "sauce-and-dressing": "Sauce & Dressing",
        "sauces-and-dressings": "Sauce & Dressing",
        "sauce": "Sauce & Dressing",
        "dressing": "Sauce & Dressing",
    }

    normalized_categories = (
        df["category"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    mapped_categories = normalized_categories.map(category_mapping)

    # Filter using the approved categories.
    filtered_df = df[mapped_categories.notna()].copy()

    if filtered_df.empty:
        raise ValueError("HF filtering produced zero records.")

    # Category counts for reporting (original category remains unchanged).
    category_counts = (
        mapped_categories[mapped_categories.notna()]
        .value_counts()
        .reindex(
            [
                "Main",
                "Side",
                "Soup",
                "Salad",
                "Appetizer",
                "Dessert",
                "Drink",
                "Sauce & Dressing",
            ],
            fill_value=0
        )
    )

    filtered_df.to_csv(output_file, index=False)

    # Validate saved output.
    saved_df = pd.read_csv(
        output_file,
        dtype={"source_recipe_id": "string"}
    )

    if len(saved_df) != len(filtered_df):
        raise RuntimeError("HF filtering output validation failed.")

    expected_ids = (
        filtered_df["source_recipe_id"]
        .astype("string")
        .reset_index(drop=True)
    )

    actual_ids = (
        saved_df["source_recipe_id"]
        .astype("string")
        .reset_index(drop=True)
    )

    if actual_ids.tolist() != expected_ids.tolist():
        raise RuntimeError("HF source reference validation failed.")

    if saved_df["source_recipe_id"].duplicated().any():
        raise RuntimeError("Duplicate source_recipe_id found in output.")

    # Report results.
    excluded_count = len(df) - len(filtered_df)

    print(f"\nHF recipes before filtering: {len(df)}")
    print(f"HF recipes retained: {len(filtered_df)}")
    print(f"HF recipes excluded: {excluded_count}")

    print("\nRecipes retained by category:")
    print(category_counts.to_string())

    print(f"\nSaved to: {output_file}")

    # Log the filtering decision.
    log_pipeline(
        "M02 - HF Data Filtering",
        "Decision",
        (
            f"Applied eight-category filtering. "
            f"Before: {len(df)}; "
            f"Retained: {len(filtered_df)}; "
            f"Excluded: {excluded_count}; "
            f"Category counts: {category_counts.to_dict()}. "
            f"Assigned source_recipe_id before filtering."
        )
    )

    return filtered_df
