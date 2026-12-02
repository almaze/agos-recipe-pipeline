
import re
import pandas as pd

from config import HF_PROCESSED_DIR


INPUT_FILE = HF_PROCESSED_DIR / "hf_cleaned_recipes.csv"
OUTPUT_FILE = HF_PROCESSED_DIR / "hf_cuisine_candidates.csv"

SEARCH_COLUMNS = ["title", "description", "ingredients", "steps"]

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
    ]
}


def filter_cuisine_candidates():

    print("Loading cleaned HF recipes...")

    df = pd.read_csv(INPUT_FILE)

    original_count = len(df)

    # Validate required columns
    required_columns = SEARCH_COLUMNS + ["category_id", "cuisine_id"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    # Exclude recipes without an A-GOS category mapping
    missing_category_count = df["category_id"].isna().sum()

    df = df.dropna(subset=["category_id"]).copy()

    # Preserve nullable integer IDs
    df["category_id"] = df["category_id"].astype("Int64")
    df["cuisine_id"] = df["cuisine_id"].astype("Int64")

    print(f"Original recipes: {original_count}")
    print(f"Recipes without category ID excluded: {missing_category_count}")
    print(f"Recipes remaining: {len(df)}")

    # Combine searchable recipe content
    text = (
        df[SEARCH_COLUMNS]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
    )

    candidate_cuisines = []
    matched_keywords = []

    # Identify cuisine keyword matches
    for recipe_text in text:

        cuisines = []
        recipe_keywords = []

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
                recipe_keywords.extend(cuisine_matches)

        candidate_cuisines.append("; ".join(cuisines))

        matched_keywords.append(
            "; ".join(dict.fromkeys(recipe_keywords))
        )

    # Keep recipes matching at least one target cuisine
    mask = pd.Series(
        candidate_cuisines,
        index=df.index
    ).ne("")

    candidates = df.loc[mask].copy()

    candidates["candidate_cuisine"] = pd.Series(
        candidate_cuisines,
        index=df.index
    ).loc[mask]

    candidates["matched_keywords"] = pd.Series(
        matched_keywords,
        index=df.index
    ).loc[mask]

    # Remove duplicate recipes using URL where available
    candidates = candidates.drop_duplicates(
        subset=["url"] if "url" in candidates.columns else ["title"]
    ).copy()

    # Ensure IDs remain nullable integers
    candidates["category_id"] = candidates["category_id"].astype("Int64")
    candidates["cuisine_id"] = candidates["cuisine_id"].astype("Int64")

    # Export candidate dataset
    candidates.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # Summary
    print("\nCuisine filtering completed.")
    print(f"Original recipes: {original_count}")
    print(f"Recipes after category filtering: {len(df)}")
    print(f"Candidate recipes: {len(candidates)}")
    print(f"Recipes excluded by keyword filtering: {len(df) - len(candidates)}")

    print("\nCandidate distribution:")

    for cuisine in KEYWORDS:

        count = candidates["candidate_cuisine"].str.contains(
            rf"(?:^|; ){re.escape(cuisine)}(?:;|$)",
            regex=True
        ).sum()

        print(f"{cuisine}: {count}")

    print("\nMissing category IDs:", candidates["category_id"].isna().sum())
    print("Missing cuisine IDs:", candidates["cuisine_id"].isna().sum())

    print(f"\nOutput saved to: {OUTPUT_FILE}")

    return candidates


if __name__ == "__main__":
    filter_cuisine_candidates()
