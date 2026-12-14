
import pandas as pd

from config import ORA_RAW_DIR, ORA_PROCESSED_DIR
from src.utils.pipeline_logger import log_pipeline


def filter_ora_recipes():

    input_file = ORA_RAW_DIR / "ora_all_collections.csv"

    output_dir = ORA_PROCESSED_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_file)

    # Assign IDs based on original input row position
    df["source_recipe_id"] = [
        f"ORA_{i:04d}" for i in range(1, len(df) + 1)
    ]

    log_pipeline(
        "ORA M01",
        "Decision",
        f"Loaded {len(df)} recipes from ora_all_collections.csv."
    )

    target_cultures = [
        "india",
        "philippines",
        "turkey",
        "indonesia",
        "russia",
        "ukraine",
    ]

    filtered_df = df[
        df["culture"]
        .astype("string")
        .str.strip()
        .str.lower()
        .isin(target_cultures)
    ].copy()

    output_file = output_dir / "ora_filtered_recipes_1.csv"
    filtered_df.to_csv(output_file, index=False)

    excluded_count = len(df) - len(filtered_df)

    log_pipeline(
        "ORA M01",
        "Decision",
        f"Retained {len(filtered_df)} recipes matching the six target cultures."
    )

    log_pipeline(
        "ORA M01",
        "Review",
        f"Excluded {excluded_count} recipes that did not match the target cultures."
    )

    print(f"ORA recipes before filtering: {len(df)}")
    print(f"ORA recipes after filtering: {len(filtered_df)}")
    print(f"ORA recipes excluded: {excluded_count}")
    print(f"Saved to: {output_file}")

    return filtered_df
