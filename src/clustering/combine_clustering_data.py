
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLUSTERING_DIR = PROJECT_ROOT / "data" / "processed" / "clustering"

INPUT_FILES = {
    "A-GOS": CLUSTERING_DIR / "agos_clustering_source.csv",
    "HF": CLUSTERING_DIR / "hf_clustering_source.csv",
    "ORA": CLUSTERING_DIR / "ora_clustering_source.csv",
}

OUTPUT_FILE = CLUSTERING_DIR / "combined_clustering_source.csv"

EXPECTED_COLUMNS = [
    "source_dataset",
    "source_recipe_id",
    "recipe_name",
    "description",
    "ingredients",
    "cooking_method",
    "cuisine",
    "category",
]

EXPECTED_COUNTS = {
    "A-GOS": 88,
    "HF": 323,
    "ORA": 1262,
}


def main():
    print("=" * 65)
    print("COMBINE CLUSTERING DATASETS")
    print("=" * 65)

    datasets = []

    # Load and validate each dataset.
    for dataset_name, input_file in INPUT_FILES.items():

        print(f"\nLoading {dataset_name}...")

        if not input_file.exists():
            raise FileNotFoundError(
                f"{dataset_name} clustering file not found: {input_file}"
            )

        df = pd.read_csv(input_file)

        if list(df.columns) != EXPECTED_COLUMNS:
            raise ValueError(
                f"{dataset_name} has an unexpected schema.\n"
                f"Expected: {EXPECTED_COLUMNS}\n"
                f"Received: {list(df.columns)}"
            )

        expected_count = EXPECTED_COUNTS[dataset_name]

        if len(df) != expected_count:
            raise ValueError(
                f"{dataset_name} recipe count mismatch. "
                f"Expected {expected_count}, received {len(df)}."
            )

        if df["source_recipe_id"].isna().any():
            raise ValueError(
                f"{dataset_name} contains missing source recipe IDs."
            )

        if df["recipe_name"].isna().any():
            raise ValueError(
                f"{dataset_name} contains missing recipe names."
            )

        if df["ingredients"].isna().any():
            raise ValueError(
                f"{dataset_name} contains missing ingredient data."
            )

        print(f"Recipes loaded: {len(df)}")

        datasets.append(df)

    # Combine all three datasets.
    combined = pd.concat(datasets, ignore_index=True)

    # Validate total count.
    expected_total = sum(EXPECTED_COUNTS.values())

    if len(combined) != expected_total:
        raise ValueError(
            f"Combined recipe count mismatch. "
            f"Expected {expected_total}, received {len(combined)}."
        )

    # Check duplicate source records within each dataset.
    duplicate_mask = combined.duplicated(
        subset=["source_dataset", "source_recipe_id"],
        keep=False,
    )

    if duplicate_mask.any():
        duplicates = combined.loc[
            duplicate_mask,
            ["source_dataset", "source_recipe_id", "recipe_name"],
        ]

        raise ValueError(
            "Duplicate source records detected:\n"
            f"{duplicates.to_string(index=False)}"
        )

    # Validate dataset distribution.
    distribution = combined["source_dataset"].value_counts().to_dict()

    expected_distribution = {
        "agos": 88,
        "hugging face": 323,
        "open recipe archive": 1262,
    }

    if distribution != expected_distribution:
        raise ValueError(
            "Dataset distribution mismatch.\n"
            f"Expected: {expected_distribution}\n"
            f"Received: {distribution}"
        )

    # Save combined dataset.
    combined = combined[EXPECTED_COLUMNS]

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 65)
    print("COMBINATION VALIDATION")
    print("=" * 65)

    print(f"Total recipes: {len(combined)}")
    print(f"A-GOS recipes: {distribution['agos']}")
    print(f"HF recipes: {distribution['hugging face']}")
    print(f"ORA recipes: {distribution['open recipe archive']}")
    print("Duplicate source records: 0")
    print(f"Output columns: {list(combined.columns)}")
    print(f"Output file: {OUTPUT_FILE}")

    print("\nClustering dataset combination completed successfully.")
