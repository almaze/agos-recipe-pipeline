
import re
import unicodedata

import pandas as pd
from rapidfuzz import fuzz

from config import PROCESSED_DATA_DIR
from src.utils.pipeline_logger import log_pipeline


# ============================================================
# CONFIGURATION
# ============================================================

ORA_DIR = PROCESSED_DATA_DIR / "ora"

INPUT_FILE = ORA_DIR / "ora_recipes_5.csv"
OUTPUT_FILE = ORA_DIR / "ora_recipes_6.csv"

SIMILARITY_THRESHOLD = 85

MILESTONE = "M07"


# ============================================================
# NORMALIZE RECIPE TITLES
# ============================================================

def normalize_title(title):

    if pd.isna(title):
        return ""

    title = str(title).lower()

    # Remove diacritics.
    title = unicodedata.normalize("NFKD", title)
    title = "".join(
        char for char in title
        if not unicodedata.combining(char)
    )

    # Remove punctuation and special characters.
    title = re.sub(r"[^a-z0-9\s]", " ", title)

    # Normalize whitespace.
    title = re.sub(r"\s+", " ", title).strip()

    # Collapse consecutive repeated characters.
    title = re.sub(r"(.)\1+", r"\1", title)

    return title


# ============================================================
# CALCULATE RECIPE COMPLETENESS
# ============================================================

def calculate_completeness(row):

    fields = [
        "title",
        "ingredients",
        "directions",
        "body",
        "source_title",
        "source_url",
        "source_year",
        "license"
    ]

    score = 0

    for field in fields:

        if field not in row.index:
            continue

        value = row[field]

        if pd.notna(value) and str(value).strip():
            score += 1

    # Ingredients and directions are the most important fields.
    for field in ["ingredients", "directions"]:

        if field in row.index:

            value = row[field]

            if pd.notna(value):
                score += len(str(value).strip())

    return score


# ============================================================
# FIND DUPLICATE GROUPS
# ============================================================

def find_duplicate_groups(df):

    duplicate_groups = []

    # Compare only recipes within the same culture
    # and sharing the same first two normalized characters.

    grouped = df.groupby(
        ["culture", "title_prefix"],
        dropna=False
    )

    for _, group in grouped:

        if len(group) < 2:
            continue

        indices = group.index.tolist()

        parent = {index: index for index in indices}

        def find(index):

            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]

            return index

        def union(index_1, index_2):

            root_1 = find(index_1)
            root_2 = find(index_2)

            if root_1 != root_2:
                parent[root_2] = root_1

        # Compare every pair within the group.
        for position, index_1 in enumerate(indices):

            title_1 = df.at[index_1, "normalized_title"]

            for index_2 in indices[position + 1:]:

                title_2 = df.at[index_2, "normalized_title"]

                if not title_1 or not title_2:
                    continue

                ratio = fuzz.ratio(title_1, title_2)

                token_ratio = fuzz.token_sort_ratio(
                    title_1,
                    title_2
                )

                similarity = max(ratio, token_ratio)

                if similarity >= SIMILARITY_THRESHOLD:
                    union(index_1, index_2)

        # Collect connected duplicate groups.
        components = {}

        for index in indices:

            root = find(index)

            components.setdefault(root, []).append(index)

        for component in components.values():

            if len(component) > 1:
                duplicate_groups.append(component)

    return duplicate_groups


# ============================================================
# REMOVE DUPLICATES
# ============================================================

def remove_ora_duplicates():

    print("\nStarting ORA recipe deduplication.")

    # --------------------------------------------------------
    # Load recipes
    # --------------------------------------------------------

    df = pd.read_csv(INPUT_FILE)

    original_count = len(df)

    required_columns = {
        "title",
        "culture",
        "ingredients",
        "directions"
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Input file is missing columns: {sorted(missing)}"
        )

    print(f"Recipes loaded: {original_count}")

    # --------------------------------------------------------
    # Normalize titles and create grouping prefix
    # --------------------------------------------------------

    df = df.reset_index(drop=True)

    df["normalized_title"] = df["title"].apply(
        normalize_title
    )

    df["title_prefix"] = df["normalized_title"].str[:2]

    # --------------------------------------------------------
    # Find duplicate groups
    # --------------------------------------------------------

    duplicate_groups = find_duplicate_groups(df)

    print(f"Duplicate groups found: {len(duplicate_groups)}")

    # --------------------------------------------------------
    # Select recipes to remove
    # --------------------------------------------------------

    indices_to_remove = set()

    for group in duplicate_groups:

        # Calculate completeness for every recipe.
        completeness = {
            index: calculate_completeness(df.loc[index])
            for index in group
        }

        # Retain the most complete recipe.
        retained_index = max(
            group,
            key=lambda index: (
                completeness[index],
                -index
            )
        )

        for index in group:

            if index != retained_index:
                indices_to_remove.add(index)

    # --------------------------------------------------------
    # Create final dataset
    # --------------------------------------------------------

    result = df.drop(
        index=list(indices_to_remove)
    ).copy()

    # Remove temporary comparison columns.
    result = result.drop(
        columns=[
            "normalized_title",
            "title_prefix"
        ]
    )

    result = result.reset_index(drop=True)

    # --------------------------------------------------------
    # Save output
    # --------------------------------------------------------

    result.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Print summary
    # --------------------------------------------------------

    removed_count = original_count - len(result)

    print("\nORA deduplication completed.")
    print(f"Original recipes: {original_count}")
    print(f"Duplicate groups: {len(duplicate_groups)}")
    print(f"Duplicates removed: {removed_count}")
    print(f"Recipes retained: {len(result)}")
    print(f"Output: {OUTPUT_FILE}")

    # --------------------------------------------------------
    # Pipeline logging
    # --------------------------------------------------------

    log_pipeline(
        MILESTONE,
        "Deduplication",
        (
            f"RapidFuzz title deduplication completed. "
            f"Threshold: {SIMILARITY_THRESHOLD}%. "
            f"Original: {original_count}. "
            f"Duplicate groups: {len(duplicate_groups)}. "
            f"Removed: {removed_count}. "
            f"Retained: {len(result)}."
        )
    )
