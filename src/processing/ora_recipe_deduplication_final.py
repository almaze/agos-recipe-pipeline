
import re
import unicodedata
from itertools import combinations

import pandas as pd
from rapidfuzz import fuzz

from config import PROCESSED_DATA_DIR
from src.utils.pipeline_logger import log_pipeline


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

ORA_DIR = PROCESSED_DATA_DIR / "ora"

INPUT_FILE = ORA_DIR / "ora_recipes_6.csv"
OUTPUT_FILE = ORA_DIR / "ora_recipe_candidates_7.csv"

SIMILARITY_THRESHOLD = 80

MILESTONE = "M07.1"


# ---------------------------------------------------------
# TITLE NORMALIZATION
# ---------------------------------------------------------

def normalize_title(title):

    if pd.isna(title):
        return ""

    title = str(title).lower().strip()

    title = unicodedata.normalize("NFKD", title)

    title = "".join(
        char for char in title
        if not unicodedata.combining(char)
    )

    title = re.sub(r"[^a-z0-9\s]", " ", title)
    title = re.sub(r"\s+", " ", title).strip()

    return title


# ---------------------------------------------------------
# SIMILARITY CALCULATION
# ---------------------------------------------------------

def calculate_similarity(title_1, title_2):
    scores = {
        "ratio": fuzz.ratio(title_1, title_2),
        "WRatio": fuzz.WRatio(title_1, title_2),
        "token_sort_ratio": fuzz.token_sort_ratio(
            title_1, title_2
        ),
    }

    best_scorer = max(scores, key=scores.get)

    return scores[best_scorer], best_scorer


# ---------------------------------------------------------
# M07.1 - GENERATE CANDIDATE PAIRS
# ---------------------------------------------------------

def generate_ora_duplicate_candidates():

    print("\n" + "=" * 65)
    print("ORA M07.1 - RAPIDFUZZ CANDIDATE GENERATION")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE).reset_index(drop=True)

    required_columns = [
        "title",
        "culture",
        "cuisine_id",
        "ingredients",
        "directions",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Internal row positions refer to the original
    # ora_recipes_6.csv dataframe.
    df["_normalized_title"] = df["title"].apply(
        normalize_title
    )

    candidate_records = []

    total_comparisons = 0
    sent_to_jev = 0
    no_jev_verification = 0

    # Compare only within the same cuisine and culture.
    for (cuisine_id, culture), group in df.groupby(
        ["cuisine_id", "culture"],
        dropna=False,
        sort=False,
    ):

        positions = group.index.tolist()

        print(
            f"\nCuisine: {cuisine_id} | "
            f"Culture: {culture} | "
            f"Recipes: {len(positions)}"
        )

        for pos_1, pos_2 in combinations(positions, 2):

            recipe_1 = df.iloc[pos_1]
            recipe_2 = df.iloc[pos_2]

            title_1 = recipe_1["_normalized_title"]
            title_2 = recipe_2["_normalized_title"]

            if not title_1 or not title_2:
                continue

            total_comparisons += 1

            similarity, best_scorer = calculate_similarity(
                title_1,
                title_2,
            )

            if similarity >= SIMILARITY_THRESHOLD:
                status = "SENT_TO_JEV"
                sent_to_jev += 1
            else:
                status = "NO_JEV_VERIFICATION"
                no_jev_verification += 1

            candidate_records.append({
                "candidate_id": f"M07_{pos_1}_{pos_2}",
                "recipe_index_1": pos_1,
                "title_1": recipe_1["title"],
                "recipe_index_2": pos_2,
                "title_2": recipe_2["title"],
                "culture": culture,
                "cuisine_id": cuisine_id,
                "title_similarity": round(similarity, 2),
                "best_scorer": best_scorer,
                "candidate_status": status,
            })

    # -----------------------------------------------------
    # SAVE ALL PAIRS IN ONE FILE
    # -----------------------------------------------------

    output_columns = [
        "candidate_id",
        "recipe_index_1",
        "title_1",
        "recipe_index_2",
        "title_2",
        "culture",
        "cuisine_id",
        "title_similarity",
        "best_scorer",
        "candidate_status",
    ]

    candidate_df = pd.DataFrame(
        candidate_records,
        columns=output_columns,
    )

    candidate_df = candidate_df.sort_values(
        by=["candidate_status", "title_similarity"],
        ascending=[True, False],
    )

    # Create output directory if it does not exist
    ORA_DIR.mkdir(parents=True, exist_ok=True)

    candidate_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("ORA M07.1 - COMPLETE")
    print("=" * 65)

    print(f"Input recipes: {len(df)}")
    print(f"Total comparisons: {total_comparisons}")
    print(f"Sent to JEV: {sent_to_jev}")
    print(f"No JEV verification: {no_jev_verification}")

    print(f"Threshold: {SIMILARITY_THRESHOLD}")
    print(f"Output: {OUTPUT_FILE}")

    print("\nTop candidate matches:")

    if sent_to_jev:
        print(
            candidate_df[
                candidate_df["candidate_status"] == "SENT_TO_JEV"
            ][
                [
                    "title_1",
                    "title_2",
                    "title_similarity",
                    "best_scorer",
                ]
            ].head(20).to_string(index=False)
        )
    else:
        print("No candidate pairs met the threshold.")

    log_pipeline(
        MILESTONE,
        "Decision",
        (
            f"Compared {total_comparisons} recipe pairs. "
            f"{sent_to_jev} sent to JEV and "
            f"{no_jev_verification} require no JEV verification. "
            f"Threshold: {SIMILARITY_THRESHOLD}."
        ),
    )

    return candidate_df
