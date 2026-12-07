
import json
import pandas as pd

from config import AGOS_RAW_DIR, PROCESSED_DATA_DIR
from src.utils.pipeline_logger import log_pipeline


ORA_DIR = PROCESSED_DATA_DIR / "ora"


def extract_cuisine_title(value):
    """Extract the English cuisine name from the A-GOS title field."""

    if pd.isna(value):
        return None

    try:
        title = json.loads(value)

        if isinstance(title, dict):
            return title.get("en")

    except (json.JSONDecodeError, TypeError):
        return str(value).strip()

    return None


def build_ora_cuisine_mapping(cuisines):
    """Build a normalized A-GOS cuisine-name-to-ID mapping."""

    mapping = {}

    for _, row in cuisines.iterrows():

        cuisine_name = extract_cuisine_title(row["title"])

        if cuisine_name:
            normalized_name = cuisine_name.strip().lower()
            mapping[normalized_name] = int(row["id"])

    return mapping


def map_ora_ids():

    input_file = ORA_DIR / "ora_recipes_2.csv"
    cuisines_file = AGOS_RAW_DIR / "cuisines.csv"
    output_file = ORA_DIR / "ora_recipes_3.csv"

    print("\nStarting ORA A-GOS cuisine ID mapping...")

    # Load ORA recipes.
    df = pd.read_csv(input_file)

    required_columns = ["culture", "ingredients", "directions"]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required ORA columns: {missing_columns}"
        )

    if "category_id" in df.columns or "cuisine_id" in df.columns:
        raise ValueError(
            "category_id or cuisine_id already exists in the input."
        )

    # Load A-GOS cuisine reference.
    cuisines = pd.read_csv(cuisines_file)

    required_reference_columns = ["id", "title"]

    missing_reference_columns = [
        column for column in required_reference_columns
        if column not in cuisines.columns
    ]

    if missing_reference_columns:
        raise ValueError(
            f"Missing columns in A-GOS cuisines.csv: "
            f"{missing_reference_columns}"
        )

    cuisine_mapping = build_ora_cuisine_mapping(cuisines)

    # ORA culture -> A-GOS cuisine name.
    culture_names = {
        "india": "indian",
        "indian": "indian",
        "philippines": "filipino",
        "filipino": "filipino",
        "turkey": "turkish",
        "turkish": "turkish",
        "russian": "russian",
        "ukraine": "ukrainian",
        "ukrainian": "ukrainian",
        "indonesia": "indonesian",
        "indonesian": "indonesian",
    }

    source_cultures = (
        df["culture"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    agos_cuisine_names = source_cultures.map(culture_names)
    cuisine_ids = agos_cuisine_names.map(cuisine_mapping)

    # Add nullable category and cuisine IDs.
    df["category_id"] = pd.Series(
        pd.NA,
        index=df.index,
        dtype="Int64",
    )

    df["cuisine_id"] = cuisine_ids.astype("Int64")

    # Place both ID columns immediately after culture.
    columns = list(df.columns)

    columns.remove("category_id")
    columns.remove("cuisine_id")

    culture_index = columns.index("culture") + 1

    columns[culture_index:culture_index] = [
        "category_id",
        "cuisine_id",
    ]

    df = df[columns]

    # Validate mapping results.
    total_recipes = len(df)
    mapped_recipes = int(df["cuisine_id"].notna().sum())
    unmapped_recipes = total_recipes - mapped_recipes

    unmapped_cultures = (
        df.loc[df["cuisine_id"].isna(), "culture"]
        .dropna()
        .unique()
    )

    if mapped_recipes + unmapped_recipes != total_recipes:
        raise ValueError("Cuisine ID mapping record-count validation failed.")

    # Save output.
    df.to_csv(output_file, index=False, encoding="utf-8-sig")

    log_pipeline(
        "ORA M03",
        "Decision",
        f"Mapped cuisine IDs for {mapped_recipes} of {total_recipes} recipes.",
    )

    if unmapped_recipes > 0:
        log_pipeline(
            "ORA M03",
            "Review",
            f"{unmapped_recipes} recipes have no mapped cuisine ID.",
        )

    print("\nORA A-GOS cuisine ID mapping summary")
    print("--------------------------------------")
    print(f"Total recipes: {total_recipes}")
    print(f"Mapped cuisine IDs: {mapped_recipes}")
    print(f"Unmapped cuisine IDs: {unmapped_recipes}")
    print("Category IDs: Not yet assigned")

    if len(unmapped_cultures) > 0:
        print("\nUnmapped ORA cultures:")

        for culture in unmapped_cultures:
            print(f"  - {culture}")

    print(f"\nOutput saved to: {output_file}")

    return df
