
import pandas as pd

from config import PROCESSED_DATA_DIR
from src.utils.pipeline_logger import log_pipeline


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ORA_DIR = PROCESSED_DATA_DIR / "ora"

INPUT_FILE = ORA_DIR / "ora_selected_recipes_8.csv"
OUTPUT_FILE = ORA_DIR / "ora_recipes_9.csv"

# HF recipe IDs: 444-479
# ORA continues from the next available ID.
START_RECIPE_ID = 480


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def assign_ora_recipe_ids():

    print("\nStarting ORA M09 recipe ID assignment...")

    # Check input file.
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    recipes = pd.read_csv(INPUT_FILE)

    if recipes.empty:
        raise ValueError("The selected ORA dataset is empty.")

    # Prevent accidental overwriting of existing IDs.
    if "recipe_id" in recipes.columns:
        raise ValueError(
            "The input already contains a recipe_id column. "
            "Refusing to overwrite existing IDs."
        )

    # Required recipe content.
    required_columns = [
        "title",
        "ingredients",
        "directions"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in recipes.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    total_recipes = len(recipes)

    print(f"Recipes received: {total_recipes}")
    print(f"Starting recipe ID: {START_RECIPE_ID}")

    # --------------------------------------------------
    # ASSIGN SEQUENTIAL RECIPE IDs
    # --------------------------------------------------

    recipes.insert(
        0,
        "recipe_id",
        range(
            START_RECIPE_ID,
            START_RECIPE_ID + total_recipes
        )
    )

    # --------------------------------------------------
    # VALIDATE RECIPE IDs
    # --------------------------------------------------

    expected_last_id = (
        START_RECIPE_ID + total_recipes - 1
    )

    if recipes["recipe_id"].isna().any():
        raise ValueError("Missing recipe IDs detected.")

    if recipes["recipe_id"].duplicated().any():
        raise ValueError("Duplicate recipe IDs detected.")

    if recipes["recipe_id"].nunique() != total_recipes:
        raise ValueError(
            "Recipe ID uniqueness validation failed."
        )

    if recipes["recipe_id"].iloc[0] != START_RECIPE_ID:
        raise ValueError("Incorrect first recipe ID.")

    if recipes["recipe_id"].iloc[-1] != expected_last_id:
        raise ValueError("Incorrect last recipe ID.")

    # --------------------------------------------------
    # SAVE OUTPUT
    # --------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    recipes.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------
    # REPORT
    # --------------------------------------------------

    print("\nORA M09 RESULTS")
    print("=" * 45)

    print(f"Recipes processed: {total_recipes}")
    print(f"First recipe ID: {START_RECIPE_ID}")
    print(f"Last recipe ID: {expected_last_id}")
    print(f"Unique recipe IDs: {recipes['recipe_id'].nunique()}")
    print("Missing recipe IDs: 0")
    print("Duplicate recipe IDs: 0")

    print("\nSample assigned recipe IDs:")

    print(
        recipes[["recipe_id", "title"]]
        .head(10)
        .to_string(index=False)
    )

    # --------------------------------------------------
    # PIPELINE DECISION LOG
    # --------------------------------------------------

    log_pipeline(
        "ORA M09",
        "Decision",
        (
            "Decision: Assign sequential numeric recipe IDs "
            "to the 300 selected ORA recipes, continuing "
            "immediately after the HF recipe ID range. "
            "HF IDs are 444-479; ORA IDs start at 480. "
            "This maintains a continuous recipe ID sequence "
            "for the eventual HF and ORA merge and A-GOS "
            "database restoration. All original recipe "
            "columns and content, including ingredients "
            "and directions, are preserved unchanged."
        )
    )

    print("\nORA M09 completed successfully.")
    print(f"Output saved to: {OUTPUT_FILE}")

    return recipes
