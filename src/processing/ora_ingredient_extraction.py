
import re

import pandas as pd

from config import PROCESSED_DATA_DIR
from src.utils.pipeline_logger import log_pipeline


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ORA_DIR = PROCESSED_DATA_DIR / "ora"

INPUT_FILE = ORA_DIR / "ora_recipes_9.csv"
OUTPUT_FILE = ORA_DIR / "ora_ingredients_10.csv"


# --------------------------------------------------
# INGREDIENT EXTRACTION
# --------------------------------------------------

def extract_ingredient_lines(value):
    """
    Extract individual ingredient lines from Markdown content.

    Removes Markdown bullet markers and surrounding whitespace.
    Preserves the original ingredient wording.
    """

    if pd.isna(value):
        return []

    ingredients = []

    for line in str(value).splitlines():

        line = line.strip()

        if not line:
            continue

        # Remove Markdown bullet marker only.
        line = re.sub(r"^[-*+]\s+", "", line)

        line = line.strip()

        if line:
            ingredients.append(line)

    return ingredients


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def extract_ora_ingredients():

    print("\nStarting ORA M10 ingredient extraction...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    recipes = pd.read_csv(INPUT_FILE)

    required_columns = [
        "recipe_id",
        "ingredients"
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

    if recipes.empty:
        raise ValueError("Input recipe dataset is empty.")

    if recipes["recipe_id"].isna().any():
        raise ValueError("Missing recipe IDs detected.")

    if recipes["recipe_id"].duplicated().any():
        raise ValueError("Duplicate recipe IDs detected.")

    # --------------------------------------------------
    # EXTRACT INGREDIENTS
    # --------------------------------------------------

    extracted_records = []

    recipes_without_ingredients = []

    for _, recipe in recipes.iterrows():

        recipe_id = recipe["recipe_id"]

        ingredient_lines = extract_ingredient_lines(
            recipe["ingredients"]
        )

        if not ingredient_lines:
            recipes_without_ingredients.append(recipe_id)
            continue

        for ingredient_index, ingredient in enumerate(
            ingredient_lines,
            start=1
        ):

            extracted_records.append({
                "recipe_id": recipe_id,
                "ingredient_index": ingredient_index,
                "original_ingredient": ingredient
            })

    ingredients_df = pd.DataFrame(
        extracted_records,
        columns=[
            "recipe_id",
            "ingredient_index",
            "original_ingredient"
        ]
    )

    # --------------------------------------------------
    # VALIDATION
    # --------------------------------------------------

    if ingredients_df.empty:
        raise ValueError(
            "No ingredients were extracted from the recipes."
        )

    if ingredients_df["original_ingredient"].isna().any():
        raise ValueError(
            "Missing original ingredient values detected."
        )

    if ingredients_df.duplicated(
        subset=["recipe_id", "ingredient_index"]
    ).any():
        raise ValueError(
            "Duplicate ingredient indexes detected."
        )

    represented_recipe_ids = set(
        ingredients_df["recipe_id"].unique()
    )

    expected_recipe_ids = set(recipes["recipe_id"])

    missing_recipe_ids = (
        expected_recipe_ids - represented_recipe_ids
    )

    # --------------------------------------------------
    # SAVE OUTPUT
    # --------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    ingredients_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------
    # REPORT
    # --------------------------------------------------

    print("\nORA M10 EXTRACTION RESULTS")
    print("=" * 50)

    print(f"Recipes received: {len(recipes)}")
    print(f"Recipes represented: {len(represented_recipe_ids)}")
    print(f"Recipes without ingredients: {len(recipes_without_ingredients)}")
    print(f"Total extracted ingredients: {len(ingredients_df)}")
    print(f"Missing recipe IDs in output: {len(missing_recipe_ids)}")

    print("\nIngredient count statistics:")

    ingredient_counts = (
        ingredients_df
        .groupby("recipe_id")
        .size()
    )

    print(f"Average: {ingredient_counts.mean():.2f}")
    print(f"Minimum: {ingredient_counts.min()}")
    print(f"Maximum: {ingredient_counts.max()}")

    print("\nSample extracted ingredients:")

    print(
        ingredients_df.head(15).to_string(index=False)
    )

    if recipes_without_ingredients:
        print("\nRecipes without extracted ingredients:")
        print(recipes_without_ingredients)

    # --------------------------------------------------
    # PIPELINE LOG
    # --------------------------------------------------

    log_pipeline(
        "ORA M10",
        "Decision",
        (
            "Decision: Extract individual ingredient lines "
            "from the original Markdown ingredient content "
            "using newline separation and removal of Markdown "
            "bullet markers. Preserve original ingredient "
            "wording and associate every extracted line with "
            "its parent recipe_id. No ingredient parsing, "
            "normalization, or classification is performed "
            "during extraction."
        )
    )

    print("\nORA M10 completed successfully.")
    print(f"Output saved to: {OUTPUT_FILE}")

    return ingredients_df
