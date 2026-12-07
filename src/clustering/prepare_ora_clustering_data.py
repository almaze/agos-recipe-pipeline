
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ora"
    / "ora_recipes_adapted_18.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "clustering"
    / "ora_clustering_source.csv"
)

OUTPUT_COLUMNS = [
    "source_dataset",
    "source_recipe_id",
    "recipe_name",
    "description",
    "ingredients",
    "cooking_method",
    "cuisine",
    "category",
]


def main():
    print("=" * 65)
    print("ORA CLUSTERING DATA PREPARATION")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "recipe_id",
        "title",
        "adapted_ingredients",
        "steps",
        "category",
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required ORA columns: {missing}"
        )

    # ORA uses culture as its available cuisine descriptor.
    if "culture" in df.columns:
        cuisine_values = df["culture"]
    elif "cuisine" in df.columns:
        cuisine_values = df["cuisine"]
    else:
        cuisine_values = ""

    output = pd.DataFrame({
        "source_dataset": "open recipe archive",
        "source_recipe_id": df["recipe_id"],
        "recipe_name": df["title"],
        "description": "",
        "ingredients": df["adapted_ingredients"],
        "cooking_method": df["steps"],
        "cuisine": cuisine_values,
        "category": df["category"],
    })

    output = output[OUTPUT_COLUMNS]

    # Validate recipe IDs.
    if output["source_recipe_id"].isna().any():
        raise ValueError("ORA output contains missing recipe IDs.")

    if output["source_recipe_id"].duplicated().any():
        duplicates = output.loc[
            output["source_recipe_id"].duplicated(keep=False),
            "source_recipe_id",
        ].tolist()
        raise ValueError(f"Duplicate ORA recipe IDs found: {duplicates}")

    if output["recipe_name"].isna().any():
        raise ValueError("ORA output contains missing recipe names.")

    if output["ingredients"].isna().any():
        raise ValueError("ORA output contains missing adapted ingredients.")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_FILE, index=False)

    print(f"Input recipes: {len(df)}")
    print(f"Output recipes: {len(output)}")
    print(f"Output columns: {list(output.columns)}")
    print(f"Output file: {OUTPUT_FILE}")
    print("ORA clustering data preparation completed successfully.")
