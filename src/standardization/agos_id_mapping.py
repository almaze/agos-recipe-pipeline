
import json
import pandas as pd

from config import AGOS_RAW_DIR, HF_PROCESSED_DIR
from src.utils.pipeline_logger import log_pipeline


# ==========================================================
# 1. LOAD A-GOS REFERENCE DATA
# ==========================================================

def load_agos_reference_data():

    categories_file = AGOS_RAW_DIR / "categories.csv"

    if not categories_file.exists():
        raise FileNotFoundError(
            f"A-GOS categories file not found: {categories_file}"
        )

    categories = pd.read_csv(categories_file)
    #print(categories[["id", "title"]].to_string(index=False))

    if "id" not in categories.columns or "title" not in categories.columns:
        raise ValueError("A-GOS categories file must contain id and title columns.")

    return categories


# ==========================================================
# 2. EXTRACT CATEGORY TITLE
# ==========================================================

def extract_category_title(value):

    try:
        title_data = json.loads(value)

        if isinstance(title_data, dict):

            # Prefer Ukrainian, then English, then first available translation
            title = (
                title_data.get("ua")
                or title_data.get("en")
                or next(
                    (v for v in title_data.values() if v),
                    ""
                )
            )

        else:
            title = title_data

    except (json.JSONDecodeError, TypeError):
        title = value

    if pd.isna(title):
        return ""

    return str(title).strip()


# ==========================================================
# 3. BUILD A-GOS CATEGORY ID MAPPING
# ==========================================================

def build_category_mapping(categories):

    mapping = {}

    for _, row in categories.iterrows():

        title = extract_category_title(row["title"])

        if not title:
            continue

        normalized_title = title.lower()

        if normalized_title in mapping:
            print(f"Warning: Duplicate category name: {normalized_title}")
            continue

        mapping[normalized_title] = int(row["id"])

    return mapping


# ==========================================================
# 4. MAP HUGGING FACE CATEGORY IDS
# ==========================================================

def map_hf_ids(df):

    categories = load_agos_reference_data()
    category_mapping = build_category_mapping(categories)

    df = df.copy()

    # Exclude categories not available in A-GOS
    excluded_categories = ["salad", "protein"]

    source_categories = (
        df["category"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    excluded_count = source_categories.isin(excluded_categories).sum()

    df = df.loc[
        ~source_categories.isin(excluded_categories)
    ].copy()

    print(
        f"Excluded {excluded_count} Salad and Protein recipes "
        "because these categories are unavailable in A-GOS."
    )

    # HF category names -> A-GOS category names
    category_names = {
        "side-dish": "sides",
        "main-dish": "main course",
        "soups-stews-and-chili": "soups",
    }

    # HF does not provide cuisine information
    df["cuisine_id"] = pd.Series(
        pd.NA,
        index=df.index,
        dtype="Int64"
    )

    source_categories = (
        df["category"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    # Map HF categories to A-GOS category names
    agos_category_names = source_categories.map(category_names)

    # Map A-GOS category names to IDs
    category_ids = agos_category_names.map(category_mapping)

    df["category_id"] = category_ids.astype("Int64")

    # Identify any remaining unmapped categories
    unmapped = df.loc[
        df["category_id"].isna(),
        "category"
    ].dropna().unique()

    if len(unmapped) > 0:
        raise ValueError(
            f"Unmapped HF categories: {list(unmapped)}"
        )

    # Place standardized columns beside category
    columns = list(df.columns)

    columns.remove("category_id")
    columns.remove("cuisine_id")

    category_index = columns.index("category") + 1

    columns[category_index:category_index] = [
        "category_id",
        "cuisine_id"
    ]

    return df[columns]




# ==========================================================
# 5. STANDARDIZE HUGGING FACE RECIPES
# ==========================================================

def standardize_hf_recipes():

    input_file = HF_PROCESSED_DIR / "hf_filtered_recipes.csv"

    output_file = HF_PROCESSED_DIR / "hf_standardized_recipes_1.csv"

    # Validate input
    if not input_file.exists():
        raise FileNotFoundError(
            f"HF input file not found: {input_file}"
        )

    hf_df = pd.read_csv(input_file)

    if hf_df.empty:
        raise ValueError("HF input dataset is empty.")

    if "category" not in hf_df.columns:
        raise ValueError("HF dataset is missing the category column.")

    print("\nStandardizing Hugging Face recipes...")

    # Perform standardization
    standardized_df = map_hf_ids(hf_df)

    # Validate standardized data
    if standardized_df["category_id"].isna().any():
        raise ValueError("Missing A-GOS category IDs detected.")

    # Validate that only the intended categories were excluded
    expected_count = len(hf_df) - (
        hf_df["category"]
        .astype("string")
        .str.strip()
        .str.lower()
        .isin(["salad", "protein"])
    ).sum()

    if len(standardized_df) != expected_count:
        raise ValueError(
            f"Recipe count mismatch. Expected {expected_count}, "
            f"got {len(standardized_df)}."
        )

    # Save output
    output_file.parent.mkdir(parents=True, exist_ok=True)

    standardized_df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    # Validate saved output
    saved_df = pd.read_csv(output_file)

    if len(saved_df) != expected_count:
        raise RuntimeError("Saved output record count mismatch.")

    if saved_df["category_id"].isna().any():
        raise RuntimeError("Saved output contains missing category IDs.")

    print(f"HF recipes standardized: {len(saved_df)}")
    print(f"Saved to: {output_file}")

    # Record decision
    log_pipeline(
        "M03 - HF Data Standardisation",
        "Decision",
        "Only Sides, Main Course, and Soups were retained. Salad and Protein recipes were excluded because these categories are missing from the A-GOS category list. HF cuisine IDs remain null because HF does not provide cuisine information."
    )

    # Record review
    log_pipeline(
        "M03 - HF Data Standardisation",
        "Review",
        f"Standardisation successful. {len(saved_df)} recipes validated and saved."
    )

    return standardized_df
