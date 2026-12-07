
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "hf"
    / "hf_recipes_adapated_9.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "clustering"
    / "hf_clustering_source.csv"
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
    print("HF CLUSTERING DATA PREPARATION")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    # Use the available title column.
    if "title" in df.columns:
        title_column = "title"
    elif "original_title" in df.columns:
        title_column = "original_title"
    else:
        raise ValueError(
            "HF input must contain either 'title' or 'original_title'."
        )

    required_columns = [
        "recipe_id",
        "description",
        "adapted_ingredients",
        "steps",
        "cuisine",
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required HF columns: {missing}"
        )

    output = pd.DataFrame({
        "source_dataset": "hugging face",
        "source_recipe_id": df["recipe_id"],
        "recipe_name": df[title_column],
        "description": df["description"],
        "ingredients": df["adapted_ingredients"],
        "cooking_method": df["steps"],
        "cuisine": df["cuisine"],
        "category": (
            df["category"]
            if "category" in df.columns
            else ""
        ),
    })

    output = output[OUTPUT_COLUMNS]

    # Validate recipe IDs.
    if output["source_recipe_id"].isna().any():
        raise ValueError("HF output contains missing recipe IDs.")

    if output["source_recipe_id"].duplicated().any():
        duplicates = output.loc[
            output["source_recipe_id"].duplicated(keep=False),
            "source_recipe_id",
        ].tolist()
        raise ValueError(f"Duplicate HF recipe IDs found: {duplicates}")

    if output["recipe_name"].isna().any():
        raise ValueError("HF output contains missing recipe names.")

    if output["ingredients"].isna().any():
        raise ValueError("HF output contains missing adapted ingredients.")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_FILE, index=False)

    print(f"Input recipes: {len(df)}")
    print(f"Output recipes: {len(output)}")
    print(f"Output columns: {list(output.columns)}")
    print(f"Output file: {OUTPUT_FILE}")
    print("HF clustering data preparation completed successfully.")
