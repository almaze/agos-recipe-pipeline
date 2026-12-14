
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

HF_DIR = PROJECT_ROOT / "data" / "processed" / "hf"

INGREDIENT_RECIPE_FILE = HF_DIR / "hf_ingredients_recipes_9.csv"
ADAPTED_RECIPES_FILE = HF_DIR / "hf_recipes_adapted_8.csv"
FINAL_RECIPES_FILE = HF_DIR / "hf_recipes_final.csv"

OUTPUT_FILE = HF_DIR / "hf_ingredients_recipes_final.csv"


def normalize_numeric_id(series: pd.Series, column_name: str) -> pd.Series:
    """Validate and normalize numeric IDs."""

    numeric = pd.to_numeric(series, errors="coerce")

    invalid = series.notna() & numeric.isna()
    if invalid.any():
        examples = series[invalid].head(5).tolist()
        raise ValueError(
            f"Invalid numeric IDs in {column_name}: {examples}"
        )

    non_integer = numeric.notna() & (numeric % 1 != 0)
    if non_integer.any():
        examples = numeric[non_integer].head(5).tolist()
        raise ValueError(
            f"Non-integer IDs in {column_name}: {examples}"
        )

    return numeric.astype("Int64").astype("string")


def normalize_source_id(series: pd.Series) -> pd.Series:
    """Preserve alphanumeric source IDs as strings."""

    return series.astype("string").str.strip()


def update_hf_ingredient_recipe_ids() -> None:
    """Replace intermediate HF recipe IDs with final HF recipe IDs."""

    # Check input files.
    for file_path in (
        INGREDIENT_RECIPE_FILE,
        ADAPTED_RECIPES_FILE,
        FINAL_RECIPES_FILE,
    ):
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

    # Load input files.
    ingredient_recipe = pd.read_csv(
        INGREDIENT_RECIPE_FILE,
        dtype={"recipe_id": "string"},
    )

    adapted_recipes = pd.read_csv(
        ADAPTED_RECIPES_FILE,
        dtype={
            "recipe_id": "string",
            "source_recipe_id": "string",
        },
    )

    final_recipes = pd.read_csv(
        FINAL_RECIPES_FILE,
        dtype={
            "id": "string",
            "source_id": "string",
        },
    )

    # Validate required columns.
    required_columns = {
        "ingredient_recipe": {"recipe_id", "ingredient_id"},
        "adapted_recipes": {"recipe_id", "source_recipe_id"},
        "final_recipes": {"id", "source_id"},
    }

    datasets = {
        "ingredient_recipe": ingredient_recipe,
        "adapted_recipes": adapted_recipes,
        "final_recipes": final_recipes,
    }

    for dataset_name, required in required_columns.items():
        missing = required - set(datasets[dataset_name].columns)

        if missing:
            raise ValueError(
                f"{dataset_name} is missing columns: {sorted(missing)}"
            )

    # Normalize numeric IDs.
    ingredient_recipe["recipe_id"] = normalize_numeric_id(
        ingredient_recipe["recipe_id"],
        "ingredient_recipe.recipe_id",
    )

    adapted_recipes["recipe_id"] = normalize_numeric_id(
        adapted_recipes["recipe_id"],
        "adapted_recipes.recipe_id",
    )

    final_recipes["id"] = normalize_numeric_id(
        final_recipes["id"],
        "final_recipes.id",
    )

    # Preserve alphanumeric source IDs.
    adapted_recipes["source_recipe_id"] = normalize_source_id(
        adapted_recipes["source_recipe_id"]
    )

    final_recipes["source_id"] = normalize_source_id(
        final_recipes["source_id"]
    )

    # Validate adapted recipe mapping.
    adapted_mapping = adapted_recipes[
        ["recipe_id", "source_recipe_id"]
    ].copy()

    if adapted_mapping.isna().any().any():
        raise ValueError(
            "Missing recipe_id or source_recipe_id in HF adapted recipes."
        )

    if adapted_mapping["recipe_id"].duplicated().any():
        raise ValueError(
            "Duplicate intermediate recipe IDs in HF adapted recipes."
        )

    if adapted_mapping["source_recipe_id"].duplicated().any():
        raise ValueError(
            "Duplicate source_recipe_id values in HF adapted recipes."
        )

    # Build final recipe mapping.
    final_mapping = final_recipes[
        ["source_id", "id"]
    ].copy()

    if final_mapping.isna().any().any():
        raise ValueError(
            "Missing source_id or id in HF final recipes."
        )

    if final_mapping["source_id"].duplicated().any():
        raise ValueError(
            "Duplicate source_id values in HF final recipes."
        )

    if final_mapping["id"].duplicated().any():
        raise ValueError(
            "Duplicate final recipe IDs in HF final recipes."
        )

    # Map intermediate recipe IDs to final recipe IDs.
    crosswalk = adapted_mapping.merge(
        final_mapping,
        left_on="source_recipe_id",
        right_on="source_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmapped_adapted = crosswalk["_merge"] != "both"

    if unmapped_adapted.any():
        missing_ids = (
            crosswalk.loc[unmapped_adapted, "source_recipe_id"]
            .drop_duplicates()
            .head(10)
            .tolist()
        )

        raise ValueError(
            "Some HF adapted recipes have no matching final recipe. "
            f"Unmapped source_recipe_id values: {missing_ids}"
        )

    crosswalk = crosswalk[
        ["recipe_id", "id"]
    ].rename(
        columns={"id": "final_recipe_id"}
    )

    # Preserve original ingredient-recipe row order.
    ingredient_recipe["_original_row"] = range(
        len(ingredient_recipe)
    )

    # Map ingredient-recipe records to final recipe IDs.
    updated = ingredient_recipe.merge(
        crosswalk,
        on="recipe_id",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    unmapped_ingredients = updated["_merge"] != "both"

    if unmapped_ingredients.any():
        missing_ids = (
            updated.loc[unmapped_ingredients, "recipe_id"]
            .drop_duplicates()
            .head(10)
            .tolist()
        )

        raise ValueError(
            "Some HF ingredient records have no matching final recipe. "
            f"Unmapped intermediate recipe IDs: {missing_ids}"
        )

    # Replace only recipe_id.
    updated["recipe_id"] = updated["final_recipe_id"]

    # Restore original order and remove temporary columns.
    updated = (
        updated.sort_values("_original_row")
        .drop(
            columns=[
                "_original_row",
                "final_recipe_id",
                "_merge",
            ]
        )
        .reset_index(drop=True)
    )

    # Final validation.
    if len(updated) != len(ingredient_recipe):
        raise ValueError(
            "Ingredient-recipe row count changed during ID mapping."
        )

    if updated["recipe_id"].isna().any():
        raise ValueError(
            "Null recipe IDs found after HF ID mapping."
        )

    # Save updated file without overwriting the original.
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    updated.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nHF ingredient-recipe ID update completed.")
    print("-" * 50)
    print(f"Original ingredient records: {len(ingredient_recipe):,}")
    print(f"Updated ingredient records:  {len(updated):,}")
    print(f"Intermediate recipes mapped: {crosswalk['recipe_id'].nunique():,}")
    print(f"Final HF recipes available:  {len(final_recipes):,}")
    print(f"Output file: {OUTPUT_FILE}")
