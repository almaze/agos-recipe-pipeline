
import re
import pandas as pd

from config import HF_PROCESSED_DIR
from src.utils.pipeline_logger import log_pipeline


# ==========================================================
# CONFIGURATION
# ==========================================================

INPUT_FILE = HF_PROCESSED_DIR / "hf_standardized_recipes_1.csv"

OUTPUT_FILE = HF_PROCESSED_DIR / "hf_candidates_cuisines_2.csv"

SEARCH_COLUMNS = [
    "title",
    "description",
    "ingredients",
    "directions",
]


# ==========================================================
# CUISINE KEYWORDS
# ==========================================================

KEYWORDS = {
    "Indian": [
        "biryani", "tikka masala", "tandoori", "paneer",
        "korma", "vindaloo", "saag", "dal", "dosa",
        "chana masala", "pakora"
    ],

    "Filipino": [
        "adobo", "sinigang", "lumpia", "pancit",
        "kare-kare", "sisig", "lechon", "arroz caldo",
        "longganisa"
    ],

    "Indonesian": [
        "rendang", "nasi goreng", "satay", "sate",
        "gado-gado", "soto", "bakso", "mie goreng",
        "nasi uduk", "ayam penyet"
    ],

    "Russian": [
        "pelmeni", "pirozhki", "blini", "shchi",
        "solyanka", "beef stroganoff", "okroshka",
        "kulebyaka", "golubtsy"
    ],

    "Turkish": [
        "kebab", "doner", "döner", "lahmacun",
        "menemen", "manti", "borek", "börek",
        "imam bayildi", "mercimek", "gozleme", "köfte"
    ],

    "Ukrainian": [
        "varenyky", "holubtsi", "deruny", "banosh",
        "pampushky", "kapusniak", "nalysnyky",
        "borshch"
    ],
}


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def find_cuisine_matches(recipe_text):

    cuisines = []
    matched_terms = []

    for cuisine, terms in KEYWORDS.items():

        cuisine_matches = [
            term for term in terms
            if re.search(
                re.escape(term),
                recipe_text,
                re.IGNORECASE
            )
        ]

        if cuisine_matches:
            cuisines.append(cuisine)
            matched_terms.extend(cuisine_matches)

    return (
        "; ".join(cuisines),
        "; ".join(dict.fromkeys(matched_terms))
    )

# ==========================================================
# MAIN PROCESSING FUNCTION
# ==========================================================

def filter_cuisine_candidates():

    print("\nLoading standardized HF recipes...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    original_count = len(df)

    print(f"Original recipes: {original_count}")

    # ------------------------------------------------------
    # VALIDATE REQUIRED COLUMNS
    # ------------------------------------------------------

    required_columns = SEARCH_COLUMNS + [
        "category_id",
        "cuisine_id",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # ------------------------------------------------------
    # EXCLUDE RECIPES WITHOUT A-GOS CATEGORY MAPPING
    # ------------------------------------------------------


    df["category_id"] = df["category_id"].astype("Int64")
    df["cuisine_id"] = df["cuisine_id"].astype("Int64")

    print(f"Recipes remaining: {len(df)}")

    # ------------------------------------------------------
    # COMBINE SEARCHABLE RECIPE CONTENT
    # ------------------------------------------------------

    recipe_text = (
        df[SEARCH_COLUMNS]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
    )

    # ------------------------------------------------------
    # IDENTIFY CUISINE CANDIDATES
    # ------------------------------------------------------

    results = recipe_text.apply(find_cuisine_matches)

    df["candidate_cuisine"] = results.apply(
        lambda result: result[0]
    )

    df["matched_keywords"] = results.apply(
        lambda result: result[1]
    )

    # ------------------------------------------------------
    # KEEP RECIPES MATCHING AT LEAST ONE CUISINE
    # ------------------------------------------------------

    candidates = df.loc[
        df["candidate_cuisine"].ne("")
    ].copy()

    # ------------------------------------------------------
    # VALIDATE OUTPUT
    # ------------------------------------------------------

    if candidates.empty:
        raise ValueError(
            "No cuisine candidates were identified."
        )

    if not candidates["candidate_cuisine"].notna().all():
        raise ValueError(
            "Some candidate recipes have missing cuisine labels."
        )

    if not candidates["matched_keywords"].notna().all():
        raise ValueError(
            "Some candidate recipes have missing matched keywords."
        )

    if candidates["candidate_cuisine"].eq("").any():
        raise ValueError(
            "Some output recipes have empty candidate cuisines."
        )

    if candidates["matched_keywords"].eq("").any():
        raise ValueError(
            "Some output recipes have empty matched keywords."
        )

    # ------------------------------------------------------
    # EXPORT CANDIDATE DATASET
    # ------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    candidates.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # ------------------------------------------------------
    # VALIDATE SAVED OUTPUT
    # ------------------------------------------------------

    saved_df = pd.read_csv(OUTPUT_FILE)

    if len(saved_df) != len(candidates):
        raise ValueError(
            "Saved output row count does not match "
            "the in-memory candidate dataset."
        )

    if list(saved_df.columns) != list(candidates.columns):
        raise ValueError(
            "Saved output columns do not match "
            "the candidate dataset."
        )

    # ------------------------------------------------------
    # PIPELINE LOGGING
    # ------------------------------------------------------

    log_pipeline(
        "M04 - HF Cuisine Candidate Identification",
        "Decision",
        (
            "Recipes were screened using cuisine-specific keywords "
            "across title, description, ingredients and directions. "
            "Word-boundary matching was used to reduce false positives. "
            "Original recipe columns were preserved. This is to prevent slugging "
            "Through 8000 recipes list"
        )
    )

    log_pipeline(
        "M04 - HF Cuisine Candidate Identification",
        "Review",
        (
            f"Input recipes: {original_count}; "
            f"recipes screened: {len(df)}; "
            f"cuisine candidates identified: {len(candidates)}; "
            f"recipes without keyword matches: "
            f"{len(df) - len(candidates)}."
        )
    )

    # ------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------

    print("\n" + "=" * 55)
    print("HF CUISINE CANDIDATE IDENTIFICATION COMPLETED")
    print("=" * 55)

    print(f"Original recipes: {original_count}")
    print(f"Recipes screened: {len(df)}")
    print(f"Candidate recipes: {len(candidates)}")
    print(
        "Recipes excluded by keyword filtering: "
        f"{len(df) - len(candidates)}"
    )

    print("\nCandidate distribution:")

    for cuisine in KEYWORDS:

        count = candidates["candidate_cuisine"].apply(
            lambda value: cuisine in value.split("; ")
        ).sum()

        print(f"{cuisine}: {count}")

    print(
        "\nMissing category IDs in output:",
        candidates["category_id"].isna().sum()
    )

    print(
        "Missing cuisine IDs in output:",
        candidates["cuisine_id"].isna().sum()
    )

    print(f"\nOutput saved to: {OUTPUT_FILE}")

    return candidates



