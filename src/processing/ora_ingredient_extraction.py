
import re

import pandas as pd

from config import PROCESSED_DATA_DIR
from src.utils.pipeline_logger import log_pipeline


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ORA_DIR = PROCESSED_DATA_DIR / "ora"

INPUT_FILE = ORA_DIR / "ora_recipes_6.csv"
RECIPE_OUTPUT_FILE = ORA_DIR / "ora_recipes_7.csv"
INGREDIENT_OUTPUT_FILE = ORA_DIR / "ora_ingredients_7.csv"

LAST_HF_RECIPE_ID = 766
START_RECIPE_ID = LAST_HF_RECIPE_ID + 1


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

    print("\nStarting ORA M09: Recipe IDs and Ingredient Extraction...")

    # --------------------------------------------------
    # LOAD AND VALIDATE INPUT
    # --------------------------------------------------

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    recipes = pd.read_csv(INPUT_FILE)

    if recipes.empty:
        raise ValueError("Input recipe dataset is empty.")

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

    if "recipe_id" in recipes.columns:
        raise ValueError(
            "The input already contains a recipe_id column. "
            "Refusing to overwrite existing IDs."
        )

    total_recipes = len(recipes)

    print(f"Recipes received: {total_recipes}")
    print(f"Last HF recipe ID: {LAST_HF_RECIPE_ID}")
    print(f"First ORA recipe ID: {START_RECIPE_ID}")

    # --------------------------------------------------
    # ASSIGN RECIPE IDS
    # --------------------------------------------------

    recipes.insert(
        0,
        "recipe_id",
        range(
            START_RECIPE_ID,
            START_RECIPE_ID + total_recipes
        )
    )

    expected_last_id = START_RECIPE_ID + total_recipes - 1

    if recipes["recipe_id"].isna().any():
        raise ValueError("Missing recipe IDs detected.")

    if recipes["recipe_id"].duplicated().any():
        raise ValueError("Duplicate recipe IDs detected.")

    if recipes["recipe_id"].iloc[0] != START_RECIPE_ID:
        raise ValueError("Incorrect first recipe ID.")

    if recipes["recipe_id"].iloc[-1] != expected_last_id:
        raise ValueError("Incorrect last recipe ID.")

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
    # VALIDATE INGREDIENTS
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
    # SAVE OUTPUTS
    # --------------------------------------------------

    ORA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    recipes.to_csv(
        RECIPE_OUTPUT_FILE,
        index=False
    )

    ingredients_df.to_csv(
        INGREDIENT_OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------
    # REPORT
    # --------------------------------------------------

    ingredient_counts = (
        ingredients_df
        .groupby("recipe_id")
        .size()
    )

    print("\nORA M09 RESULTS")
    print("=" * 50)

    print(f"Recipes processed: {total_recipes}")
    print(f"First recipe ID: {START_RECIPE_ID}")
    print(f"Last recipe ID: {expected_last_id}")
    print(f"Unique recipe IDs: {recipes['recipe_id'].nunique()}")

    print(f"\nTotal extracted ingredients: {len(ingredients_df)}")
    print(f"Recipes represented: {len(represented_recipe_ids)}")
    print(f"Recipes without ingredients: {len(recipes_without_ingredients)}")
    print(f"Recipes missing from ingredient output: {len(missing_recipe_ids)}")

    print("\nIngredient count statistics:")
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
        "ORA M09",
        "Decision",
        (
            "Combined recipe ID assignment and ingredient extraction. "
            "All processed ORA recipes are retained without stratification. "
            "Sequential recipe IDs begin at 767, immediately after the "
            "last HF recipe ID of 766. Ingredient content is split into "
            "individual lines, with Markdown bullet markers removed. "
            "Original ingredient wording is preserved. Each extracted "
            "ingredient is associated with its parent recipe_id. "
            "No ingredient parsing, normalization, or classification "
            "is performed at this stage."
        )
    )

    print("\nORA M09 completed successfully.")
    print(f"Recipe output: {RECIPE_OUTPUT_FILE}")
    print(f"Ingredient output: {INGREDIENT_OUTPUT_FILE}")

    return recipes, ingredients_df
