
import re

import pandas as pd
from rapidfuzz import fuzz

from config import PROCESSED_DATA_DIR
from src.utils.pipeline_logger import log_pipeline


# ============================================================
# CONFIGURATION
# ============================================================

ORA_DIR = PROCESSED_DATA_DIR / "ora"

INPUT_FILE = ORA_DIR / "ora_recipes_3.csv"
OUTPUT_FILE = ORA_DIR / "ora_recipes_4.csv"


# ============================================================
# EXPLICIT RECIPE EXCLUSIONS
# ============================================================

EXCLUDED_RECIPE_TITLES = {
    "Cream of Cinnamon",
    "Cream of Citron",
    "Cream of Cloves",
    "Cream of Mint",
    "Cream of Noyau",
    "Cream of Vanilla",
    "Pomade Divine",
    "Pomade for Hair that is Falling Off",
    "Pomatum",
    "Rose Cream",
    "Rose Lip-salve",
    "Round Plum Pickle",
}


# ============================================================
# DESSERT KEYWORDS
# ============================================================

DESSERT_KEYWORDS = [
    "cake", "cheesecake", "pudding", "frosting", "icing",
    "ice cream", "iced cream", "sorbet", "sherbet", "mousse",
    "meringue", "custard", "tart", "sweetmeat", "sweetmeats",
    "candy", "candied", "confection", "confectionery",
    "macaroon", "marshmallow", "jelly", "jam", "preserve",
    "preserves", "fruit fool", "trifle", "blancmange",
    "fudge", "caramel", "sweet roll", "sweet rolls",
    "sweet biscuit", "sweet biscuits",
]


# ============================================================
# DRINK KEYWORDS
# ============================================================

DRINK_KEYWORDS = [
    "sarbat", "sharbat", "sherbet", "punch", "lemonade",
    "cordial", "beverage", "beverages", "drink", "drinks",
    "cocktail", "tea", "coffee", "chocolate drink",
    "fruit juice", "juice", "syrup",
]


# ============================================================
# APPETIZER KEYWORDS
# ============================================================

APPETIZER_KEYWORDS = [
    "appetizer", "appetizers", "appetiser", "appetisers",
    "starter", "starters", "hors d'oeuvre", "hors d’œuvre",
    "canape", "canapes", "amuse-bouche", "amuse bouche",
    "finger food", "tapas",
]


# ============================================================
# REGEX HELPER
# ============================================================

def build_pattern(keywords):
    """
    Build a case-insensitive regex using word boundaries.
    """

    return re.compile(
        r"\b(?:"
        + "|".join(re.escape(keyword) for keyword in keywords)
        + r")\b",
        flags=re.IGNORECASE,
    )


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(value):
    """
    Normalize text for exact title matching and fuzzy comparison.
    """

    if pd.isna(value):
        return ""

    text = str(value).lower().strip()
    text = re.sub(r"\s+", " ", text)

    return text


# Pre-normalize the explicit exclusion titles.
NORMALIZED_EXCLUDED_TITLES = {
    normalize_text(title)
    for title in EXCLUDED_RECIPE_TITLES
}


# ============================================================
# RECIPE COMPLETENESS
# ============================================================

def recipe_completeness_score(row):
    """
    Score recipe completeness to select the best
    representative when duplicate recipes are found.
    """

    fields = [
        "title",
        "description",
        "ingredients",
        "directions",
        "body",
    ]

    available_fields = 0
    total_characters = 0

    for field in fields:

        if field not in row.index:
            continue

        value = normalize_text(row[field])

        if value:
            available_fields += 1
            total_characters += len(value)

    return available_fields, total_characters


# ============================================================
# RAPIDFUZZ DUPLICATE DETECTION
# ============================================================

def remove_duplicate_recipes(df):
    """
    Identify likely duplicate recipes using RapidFuzz.

    Comparisons are restricted to recipes sharing
    the same cuisine_id.

    A duplicate requires:
        - Title similarity >= 90
        - Ingredient similarity >= 85

    If ingredient information is unavailable for either
    recipe, title similarity must be >= 98.

    The most complete recipe is retained.
    """

    df = df.reset_index(drop=True).copy()

    if "cuisine_id" not in df.columns:
        raise ValueError("Missing required column: cuisine_id")

    if "title" not in df.columns:
        raise ValueError("Missing required column: title")

    if "ingredients" not in df.columns:
        raise ValueError("Missing required column: ingredients")

    normalized_titles = {
        i: normalize_text(df.at[i, "title"])
        for i in df.index
    }

    normalized_ingredients = {
        i: normalize_text(df.at[i, "ingredients"])
        for i in df.index
    }

    completeness = {
        i: recipe_completeness_score(df.loc[i])
        for i in df.index
    }

    retained_positions = []
    duplicate_count = 0

    cuisine_groups = df.groupby(
        "cuisine_id",
        sort=False,
        dropna=True,
    ).groups

    for cuisine_id, group_indices in cuisine_groups.items():

        group_positions = list(group_indices)

        group_positions.sort(
            key=lambda i: completeness[i],
            reverse=True,
        )

        group_retained = []

        for current_index in group_positions:

            current_title = normalized_titles[current_index]
            current_ingredients = normalized_ingredients[current_index]

            is_duplicate = False

            for retained_index in group_retained:

                retained_title = normalized_titles[retained_index]
                retained_ingredients = normalized_ingredients[retained_index]

                title_score = fuzz.token_set_ratio(
                    current_title,
                    retained_title,
                )

                if title_score < 90:
                    continue

                if current_ingredients and retained_ingredients:

                    ingredient_score = fuzz.token_set_ratio(
                        current_ingredients,
                        retained_ingredients,
                    )

                    if ingredient_score >= 85:
                        is_duplicate = True
                        break

                else:

                    if title_score >= 98:
                        is_duplicate = True
                        break

            if is_duplicate:
                duplicate_count += 1

            else:
                group_retained.append(current_index)

        retained_positions.extend(group_retained)

    # Recipes without cuisine_id are retained.
    missing_cuisine_positions = df.index[
        df["cuisine_id"].isna()
    ].tolist()

    retained_positions.extend(missing_cuisine_positions)

    retained_positions = sorted(set(retained_positions))

    result_df = df.loc[retained_positions].copy()

    return result_df, duplicate_count


# ============================================================
# MAIN ORA M04 FUNCTION
# ============================================================

def deduplicate_ora_recipes():

    print("\nStarting ORA recipe filtering and deduplication...")

    # --------------------------------------------------------
    # 1. Validate input
    # --------------------------------------------------------

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    if "title" not in df.columns:
        raise ValueError(
            "Input dataset must contain a 'title' column."
        )

    if "cuisine_id" not in df.columns:
        raise ValueError(
            "Input dataset must contain a 'cuisine_id' column."
        )

    original_count = len(df)

    print(f"Original recipes: {original_count}")

    # --------------------------------------------------------
    # 2. Build keyword patterns
    # --------------------------------------------------------

    dessert_pattern = build_pattern(DESSERT_KEYWORDS)
    drink_pattern = build_pattern(DRINK_KEYWORDS)
    appetizer_pattern = build_pattern(APPETIZER_KEYWORDS)

    titles = df["title"].fillna("").astype(str)

    normalized_titles = titles.map(normalize_text)

    # --------------------------------------------------------
    # 3. Identify explicit title exclusions
    # --------------------------------------------------------

    explicit_exclusion_mask = normalized_titles.isin(
        NORMALIZED_EXCLUDED_TITLES
    )

    explicit_exclusion_count = int(
        explicit_exclusion_mask.sum()
    )

    # --------------------------------------------------------
    # 4. Identify unwanted recipe categories
    # --------------------------------------------------------

    dessert_mask = titles.str.contains(
        dessert_pattern,
        na=False,
    )

    drink_mask = titles.str.contains(
        drink_pattern,
        na=False,
    )

    appetizer_mask = titles.str.contains(
        appetizer_pattern,
        na=False,
    )

    keyword_exclusion_mask = (
        dessert_mask |
        drink_mask |
        appetizer_mask
    )

    # Combine all exclusions without double-counting rows.
    excluded_mask = (
        explicit_exclusion_mask |
        keyword_exclusion_mask
    )

    filtered_count = int(excluded_mask.sum())

    # --------------------------------------------------------
    # 5. Remove excluded recipes
    # --------------------------------------------------------

    candidates_df = df.loc[~excluded_mask].copy()

    after_filtering_count = len(candidates_df)

    # --------------------------------------------------------
    # 6. Remove duplicates using RapidFuzz
    # --------------------------------------------------------

    print("\nRunning RapidFuzz duplicate detection...")

    final_df, duplicate_count = remove_duplicate_recipes(
        candidates_df
    )

    final_count = len(final_df)

    # --------------------------------------------------------
    # 7. Validate results
    # --------------------------------------------------------

    if final_count + duplicate_count != after_filtering_count:
        raise ValueError(
            "Deduplication validation failed: "
            "retained recipes plus duplicates do not equal "
            "the filtered recipe count."
        )

    if final_df["cuisine_id"].isna().sum() != candidates_df["cuisine_id"].isna().sum():
        raise ValueError(
            "Cuisine ID validation failed: recipes with missing "
            "cuisine IDs were unexpectedly removed."
        )

    remaining_excluded = final_df["title"].map(
        normalize_text
    ).isin(NORMALIZED_EXCLUDED_TITLES).sum()

    if remaining_excluded:
        raise ValueError(
            "Explicitly excluded recipe titles remain in the output."
        )

    # --------------------------------------------------------
    # 8. Save final dataset
    # --------------------------------------------------------

    ORA_DIR.mkdir(parents=True, exist_ok=True)

    final_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 9. Pipeline decision logging
    # --------------------------------------------------------

    log_pipeline(
        "ORA M04",
        "Decision",
        "Excluded drinks, desserts and appetizers using "
        "predefined recipe-title keywords."
    )

    log_pipeline(
        "ORA M04",
        "Decision",
        f"Explicitly excluded {explicit_exclusion_count} "
        "recipes with irrelevant or non-food titles."
    )

    log_pipeline(
        "ORA M04",
        "Decision",
        "Removed duplicate recipes using RapidFuzz, comparing "
        "recipe titles and ingredients within the same cuisine_id. "
        "The most complete recipe was retained."
    )

    log_pipeline(
        "ORA M04",
        "Decision",
        f"Filtering excluded {filtered_count} recipes; "
        f"RapidFuzz removed {duplicate_count} duplicates; "
        f"{final_count} recipes were retained."
    )

    # --------------------------------------------------------
    # 10. Print summary
    # --------------------------------------------------------

    print("\nORA M04 filtering and deduplication summary")
    print("--------------------------------------------")

    print(f"Original recipes: {original_count}")
    print(f"Desserts identified: {int(dessert_mask.sum())}")
    print(f"Drinks identified: {int(drink_mask.sum())}")
    print(f"Appetizers identified: {int(appetizer_mask.sum())}")
    print(f"Explicit title exclusions: {explicit_exclusion_count}")
    print(f"Total recipes excluded: {filtered_count}")
    print(f"Recipes after category filtering: {after_filtering_count}")
    print(f"Duplicate recipes removed: {duplicate_count}")
    print(f"Final recipes retained: {final_count}")

    print(f"\nOutput saved to: {OUTPUT_FILE}")

    return final_df
