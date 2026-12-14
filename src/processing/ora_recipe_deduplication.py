
import pandas as pd
from rapidfuzz import fuzz

from config import PROCESSED_DATA_DIR
from src.utils.pipeline_logger import log_pipeline


ORA_DIR = PROCESSED_DATA_DIR / "ora"

INPUT_FILE = ORA_DIR / "ora_recipes_3.csv"
OUTPUT_FILE = ORA_DIR / "ora_recipes_4.csv"


def normalize_text(value):
    """Normalize text for duplicate comparison."""

    if pd.isna(value):
        return ""

    text = str(value).lower().strip()
    text = " ".join(text.split())

    return text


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

    # Retain recipes without cuisine_id.
    missing_cuisine_positions = df.index[
        df["cuisine_id"].isna()
    ].tolist()

    retained_positions.extend(missing_cuisine_positions)

    retained_positions = sorted(set(retained_positions))

    result_df = df.loc[retained_positions].copy()

    return result_df, duplicate_count


def deduplicate_ora_recipes():

    print("\nStarting ORA recipe deduplication...")

    # --------------------------------------------------------
    # 1. Validate input file
    # --------------------------------------------------------

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Required input file not found: {INPUT_FILE}. "
            "ORA M03 must be completed before running M04."
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "source_recipe_id",
        "title",
        "cuisine_id",
        "ingredients",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns in ORA M04 input: "
            f"{missing_columns}"
        )

    if df["source_recipe_id"].isna().any():
        raise ValueError(
            "Input contains missing source_recipe_id values."
        )

    if df["source_recipe_id"].duplicated().any():
        raise ValueError(
            "Input contains duplicate source_recipe_id values."
        )

    original_count = len(df)

    print(f"Original recipes: {original_count}")

    log_pipeline(
        "ORA M04 - Deduplication",
        "Decision",
        f"Input validation passed. Loaded {original_count} recipes "
        "from ora_recipes_3.csv with valid, unique source_recipe_id values."
    )

    # --------------------------------------------------------
    # 2. Remove duplicates using RapidFuzz
    # --------------------------------------------------------

    print("\nRunning RapidFuzz duplicate detection...")

    final_df, duplicate_count = remove_duplicate_recipes(df)

    final_count = len(final_df)

    # --------------------------------------------------------
    # 3. Validate results
    # --------------------------------------------------------

    if final_count + duplicate_count != original_count:
        raise ValueError(
            "Deduplication validation failed: "
            "retained recipes plus duplicates do not equal "
            "the original recipe count."
        )

    if final_df["source_recipe_id"].duplicated().any():
        raise ValueError(
            "Deduplication output contains duplicate source_recipe_id values."
        )

    if final_df["source_recipe_id"].isna().any():
        raise ValueError(
            "Deduplication output contains missing source_recipe_id values."
        )

    # Move only source_recipe_id to the first column.
    columns = list(final_df.columns)
    columns.remove("source_recipe_id")
    columns.insert(0, "source_recipe_id")
    final_df = final_df[columns]

    # --------------------------------------------------------
    # 4. Save output
    # --------------------------------------------------------

    final_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 5. Pipeline logging
    # --------------------------------------------------------

    log_pipeline(
        "ORA M04 - Deduplication",
        "Decision",
        "Applied RapidFuzz duplicate detection within the same "
        "cuisine_id. Title similarity threshold: 90; ingredient "
        "similarity threshold: 85; title-only threshold when "
        "ingredient information is unavailable: 98. "
        "The most complete recipe was retained."
    )

    log_pipeline(
        "ORA M04 - Deduplication",
        "Decision",
        f"Duplicate detection removed {duplicate_count} recipes. "
        f"{final_count} of {original_count} recipes were retained."
    )

    # --------------------------------------------------------
    # 6. Print summary
    # --------------------------------------------------------

    print("\nORA M04 deduplication summary")
    print("--------------------------------")
    print(f"Original recipes: {original_count}")
    print(f"Duplicate recipes removed: {duplicate_count}")
    print(f"Final recipes retained: {final_count}")
    print(f"Output saved to: {OUTPUT_FILE}")

    return final_df
