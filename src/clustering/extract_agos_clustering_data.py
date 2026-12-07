
from pathlib import Path
import json
import re
import html
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "agos"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "clustering"

RECIPES_FILE = DATA_DIR / "filtered_recipes" / "filtered_recipes.csv"
INGREDIENTS_FILE = DATA_DIR / "ingredients.csv"
INGREDIENT_RECIPE_FILE = DATA_DIR / "ingredient_recipe.csv"

OUTPUT_FILE = OUTPUT_DIR / "agos_clustering_source.csv"


def extract_text(value):
    """Extract readable text from JSON fields, regardless of language key."""

    if pd.isna(value):
        return ""

    value = str(value).strip()

    if not value:
        return ""

    try:
        parsed = json.loads(value)

        if isinstance(parsed, dict):
            values = [
                str(v).strip()
                for v in parsed.values()
                if v is not None and str(v).strip()
            ]
            return " ".join(values)

        if isinstance(parsed, list):
            return " ".join(str(v) for v in parsed if v is not None)

        return str(parsed)

    except (json.JSONDecodeError, TypeError):
        return value


def clean_html(value):
    """Remove HTML tags and normalize whitespace."""

    value = html.unescape(str(value or ""))
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading A-GOS data...")

    recipes = pd.read_csv(RECIPES_FILE)
    ingredients = pd.read_csv(INGREDIENTS_FILE)
    ingredient_recipe = pd.read_csv(INGREDIENT_RECIPE_FILE)

    # --------------------------------------------------
    # 1. Extract recipe information
    # --------------------------------------------------

    recipes["recipe_name"] = recipes["title"].apply(extract_text)
    recipes["description_text"] = recipes["description"].apply(extract_text)
    recipes["cooking_method"] = (
        recipes["steps"].apply(extract_text).apply(clean_html)
    )

    recipes["cuisine"] = recipes["cuisine"].fillna("").astype(str)
    recipes["category"] = recipes["category"].apply(extract_text)

    # --------------------------------------------------
    # 2. Extract ingredient names
    # --------------------------------------------------

    ingredients["ingredient_name"] = (
        ingredients["title"].apply(extract_text)
    )

    # Only use ingredient relationships belonging to
    # the filtered A-GOS recipes.
    filtered_recipe_ids = set(recipes["id"].dropna().astype(int))

    ingredient_recipe["recipe_id"] = pd.to_numeric(
        ingredient_recipe["recipe_id"], errors="coerce"
    )

    ingredient_recipe["ingredient_id"] = pd.to_numeric(
        ingredient_recipe["ingredient_id"], errors="coerce"
    )

    filtered_relationships = ingredient_recipe[
        ingredient_recipe["recipe_id"].isin(filtered_recipe_ids)
    ].copy()

    # --------------------------------------------------
    # 3. Join recipe relationships to ingredient names
    # --------------------------------------------------

    ingredient_links = filtered_relationships.merge(
        ingredients[["id", "ingredient_name"]],
        left_on="ingredient_id",
        right_on="id",
        how="left",
        validate="many_to_one"
    )

    if ingredient_links["ingredient_name"].isna().any():
        raise ValueError(
            "Some ingredient IDs could not be resolved."
        )

    # Preserve relationship order.
    ingredient_links = ingredient_links.sort_values("id_x")

    ingredient_groups = (
        ingredient_links.groupby("recipe_id")["ingredient_name"]
        .apply(
            lambda values: list(dict.fromkeys(
                str(name).strip()
                for name in values
                if pd.notna(name) and str(name).strip()
            ))
        )
        .to_dict()
    )

    # --------------------------------------------------
    # 4. Build the clustering source dataset
    # --------------------------------------------------

    output = pd.DataFrame({
        "source_dataset": "agos",
        "source_recipe_id": recipes["id"],
        "recipe_name": recipes["recipe_name"],
        "description": recipes["description_text"],
        "ingredients": recipes["id"].map(
            lambda recipe_id: ingredient_groups.get(int(recipe_id), [])
        ),
        "cooking_method": recipes["cooking_method"],
        "cuisine": recipes["cuisine"],
        "category": recipes["category"],
    })

    # --------------------------------------------------
    # 5. Validation
    # --------------------------------------------------

    if output["source_recipe_id"].duplicated().any():
        raise ValueError("Duplicate A-GOS recipe IDs found.")

    if len(output) != len(recipes):
        raise ValueError(
            "Output recipe count does not match input recipe count."
        )

    missing_ingredients = output[
        output["ingredients"].apply(len) == 0
    ]

    if not missing_ingredients.empty:
        raise ValueError(
            f"{len(missing_ingredients)} recipes have no ingredients."
        )

    output.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    # --------------------------------------------------
    # 6. Report
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("A-GOS CLUSTERING DATA EXTRACTION")
    print("=" * 65)

    print(f"Filtered recipes: {len(recipes)}")
    print(f"Filtered ingredient relationships: {len(filtered_relationships)}")
    print(f"Recipes extracted: {len(output)}")
    print(
        "Recipes with ingredients:",
        output["ingredients"].apply(len).gt(0).sum()
    )
    print(
        "Average ingredients per recipe:",
        round(output["ingredients"].apply(len).mean(), 2)
    )

    print("\nSample extracted records:")

    for _, row in output.head(5).iterrows():
        print(f"\nID: {row['source_recipe_id']}")
        print(f"Title: {row['recipe_name']}")
        print(f"Cuisine: {row['cuisine']}")
        print(f"Category: {row['category']}")
        print(f"Ingredients: {row['ingredients']}")
        print(f"Cooking method: {row['cooking_method'][:250]}")

    print(f"\nOutput saved to:\n{OUTPUT_FILE}")
