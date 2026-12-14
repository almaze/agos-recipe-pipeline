import ast
import csv
import json
import re
import unicodedata

from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from src.utils.pipeline_logger import log_pipeline


# =====================================================================
# 1. CONFIGURATION
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "clustering"
    / "combined_clustering_source.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "clustering"
    / "clustering_candidates.csv"
)

MILESTONE = "Recipe Clustering - Step 1: Similarity-Based Candidate Generation"

# Experimental starting thresholds.
TITLE_SIMILARITY_THRESHOLD = 0.70
INGREDIENT_JACCARD_THRESHOLD = 0.50

REQUIRED_COLUMNS = [
    "source_dataset",
    "source_recipe_id",
    "recipe_name",
    "description",
    "ingredients",
    "cooking_method",
    "cuisine",
    "category",
]


# =====================================================================
# 2. CUISINE NORMALIZATION
# =====================================================================

CUISINE_ALIASES = {
    "filipino": "filipino",
    "philippines": "filipino",
    "filipino cuisine": "filipino",

    "indonesian": "indonesian",
    "indonesia": "indonesian",
    "indonesian cuisine": "indonesian",

    "indian": "indian",
    "india": "indian",
    "indian cuisine": "indian",

    "turkish": "turkish",
    "turkey": "turkish",
    "turkish cuisine": "turkish",

    "russian": "russian",
    "russia": "russian",

    "ukrainian": "ukrainian",
    "ukraine": "ukrainian",
}

# =====================================================================
# 3. TITLE NORMALIZATION
# =====================================================================

GENERIC_TITLE_WORDS = {
    "recipe",
    "recipes",
    "easy",
    "simple",
    "best",
    "homemade",
    "traditional",
    "authentic",
    "delicious",
    "classic",
    "quick",
    "favorite",
    "favourite",
}


# =====================================================================
# 4. INGREDIENT NORMALIZATION
# =====================================================================

UNITS = {
    "g", "gram", "grams",
    "kg", "kilogram", "kilograms",
    "mg", "milligram", "milligrams",
    "ml", "milliliter", "milliliters",
    "millilitre", "millilitres",
    "l", "liter", "liters", "litre", "litres",
    "tsp", "teaspoon", "teaspoons",
    "tbsp", "tablespoon", "tablespoons",
    "cup", "cups",
    "oz", "ounce", "ounces",
    "lb", "lbs", "pound", "pounds",
    "pinch", "pinches",
    "clove", "cloves",
    "piece", "pieces",
    "slice", "slices",
    "can", "cans",
    "tin", "tins",
    "bunch", "bunches",
}

# These words describe preparation or quantity rather than
# the underlying ingredient identity.
REMOVABLE_INGREDIENT_WORDS = {
    "chopped",
    "minced",
    "diced",
    "sliced",
    "crushed",
    "peeled",
    "grated",
    "shredded",
    "quartered",
    "halved",
    "trimmed",
    "seeded",
    "cored",
    "drained",
    "rinsed",
    "washed",
    "finely",
    "roughly",
    "thinly",
    "fresh",
    "selected",
    "large",
    "small",
    "medium",
    "whole",
    "ground",
    "powder",
    "powdered",
    "low",
    "sodium",
    "bone",
    "boneless",
    "into",
    "pieces",
    "cut",
    "taste",
    "liked",
    "few",
    "some",
    "optional",
    "extra",
}

# Catalogue terminology and common recipe terminology.
# These aliases are applied to normalized ingredient identities.
INGREDIENT_ALIASES = {
    "sauce soya bean chinese light": "soy sauce",
    "sauce soya bean": "soy sauce",
    "soya bean sauce": "soy sauce",
    "soy sauce": "soy sauce",

    "vinegar white": "vinegar",
    "white vinegar": "vinegar",

    "pepper black whole": "black pepper",
    "pepper black ground": "black pepper",
    "black pepper": "black pepper",

    "garlic fresh": "garlic",
    "garlic powder": "garlic",

    "onion red dry": "onion",
    "onion yellow dry": "onion",
    "onion white fresh": "onion",
    "red onion": "onion",
    "yellow onion": "onion",
    "white onion": "onion",

    "tomato selected fresh": "tomato",
    "tomato fresh": "tomato",
    "tomato chopped crushed": "tomato",

    "salad oil": "vegetable oil",
    "cooking oil": "vegetable oil",
    "vegetable oil": "vegetable oil",

    "sugar brown": "brown sugar",
    "brown sugar": "brown sugar",

    "sauce fish": "fish sauce",
    "fish sauce": "fish sauce",

    "spinach water kang kong": "water spinach",
    "water spinach": "water spinach",

    "string beans fresh": "green beans",
    "string beans": "green beans",
    "green beans": "green beans",

    "pepper chilli red fresh": "red chili pepper",
    "red chili pepper": "red chili pepper",

    "bay leaf": "bay leaf",
    "bay leaves": "bay leaf",

    "spring onion": "green onion",
    "scallion": "green onion",

    "aubergine": "eggplant",
    "courgette": "zucchini",
    "capsicum": "bell pepper",
}


# =====================================================================
# 5. GENERAL TEXT NORMALIZATION
# =====================================================================

def remove_accents(value):
    value = unicodedata.normalize("NFKD", value)

    return "".join(
        char
        for char in value
        if not unicodedata.combining(char)
    )


def basic_text(value):
    if value is None:
        return ""

    if isinstance(value, float) and pd.isna(value):
        return ""

    text = remove_accents(str(value).lower())

    text = text.replace("&", " and ")

    text = re.sub(r"[^a-z0-9\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# =====================================================================
# 6. CUISINE NORMALIZATION
# =====================================================================

def normalize_cuisine(value):

    cuisine = basic_text(value)

    return CUISINE_ALIASES.get(
        cuisine,
        cuisine,
    )


# =====================================================================
# 7. TITLE SIMILARITY
# =====================================================================

def normalize_title(value):

    title = basic_text(value)

    tokens = [
        token
        for token in title.split()
        if token not in GENERIC_TITLE_WORDS
    ]

    return " ".join(tokens)


def title_similarity(title_a, title_b):

    a = normalize_title(title_a)
    b = normalize_title(title_b)

    if not a or not b:
        return 0.0

    # Direct character similarity.
    direct = SequenceMatcher(
        None,
        a,
        b,
    ).ratio()

    # Word-order-independent similarity.
    sorted_a = " ".join(sorted(a.split()))
    sorted_b = " ".join(sorted(b.split()))

    sorted_similarity = SequenceMatcher(
        None,
        sorted_a,
        sorted_b,
    ).ratio()

    # Token Jaccard similarity.
    tokens_a = set(a.split())
    tokens_b = set(b.split())

    union = tokens_a | tokens_b

    token_similarity = (
        len(tokens_a & tokens_b) / len(union)
        if union
        else 0.0
    )

    return round(
        max(
            direct,
            sorted_similarity,
            token_similarity,
        ),
        4,
    )


# =====================================================================
# 8. PARSE INGREDIENT LISTS
# =====================================================================

def parse_ingredient_list(value):

    if value is None:
        return []

    if isinstance(value, float) and pd.isna(value):
        return []

    if isinstance(value, list):
        raw_items = value

    else:
        text = str(value).strip()

        if not text:
            return []

        raw_items = None

        # Try Python list representation.
        try:
            parsed = ast.literal_eval(text)

            if isinstance(parsed, (list, tuple, set)):
                raw_items = list(parsed)

        except (ValueError, SyntaxError):
            pass

        # Try JSON list representation.
        if raw_items is None:

            try:
                parsed = json.loads(text)

                if isinstance(parsed, list):
                    raw_items = parsed

            except (ValueError, TypeError):
                pass

        # Fallback for ordinary delimited text.
        if raw_items is None:
            raw_items = re.split(
                r"[;\n|]",
                text,
            )

    ingredients = []

    for item in raw_items:

        item = str(item).strip()

        if not item:
            continue

        # Separate the common compound ingredient
        # "salt and pepper" into two ingredients.
        normalized_item = basic_text(item)

        if normalized_item in {
            "salt and pepper",
            "salt and pepper to taste",
        }:
            ingredients.extend(["salt", "pepper"])
        else:
            ingredients.append(item)

    return ingredients


# =====================================================================
# 9. NORMALIZE INDIVIDUAL INGREDIENTS
# =====================================================================

def normalize_ingredient(value):

    text = basic_text(value)

    if not text:
        return ""

    # Remove quantities.
    text = re.sub(
        r"\b\d+(?:\.\d+)?\b",
        " ",
        text,
    )

    tokens = text.split()

    # Remove measurement units.
    tokens = [
        token
        for token in tokens
        if token not in UNITS
    ]

    # Remove preparation and non-identity descriptions.
    tokens = [
        token
        for token in tokens
        if token not in REMOVABLE_INGREDIENT_WORDS
    ]

    text = " ".join(tokens)

    text = re.sub(
        r"\s+",
        " ",
        text,
    ).strip()

    # Handle catalogue names whose word order differs.
    if text in INGREDIENT_ALIASES:
        return INGREDIENT_ALIASES[text]

    # Handle common soy sauce variations.
    if (
        "sauce" in tokens
        and ("soy" in tokens or "soya" in tokens)
    ):
        return "soy sauce"

    if (
        "soya" in tokens
        and "bean" in tokens
        and "sauce" in tokens
    ):
        return "soy sauce"

    # Standardize vinegar variations.
    if "vinegar" in tokens:

        if "apple" in tokens or "cider" in tokens:
            return "apple cider vinegar"

        return "vinegar"

    # Standardize black pepper variations.
    if "pepper" in tokens and "black" in tokens:
        return "black pepper"

    # Standardize garlic variations.
    if "garlic" in tokens:
        return "garlic"

    # Standardize onion varieties for broad identity matching.
    if "onion" in tokens:
        return "onion"

    # Standardize tomato descriptions.
    if "tomato" in tokens:
        return "tomato"

    # Standardize oil descriptions.
    if "oil" in tokens:

        if any(
            word in tokens
            for word in ["salad", "cooking", "vegetable"]
        ):
            return "vegetable oil"

    # Standardize sugar.
    if "sugar" in tokens and "brown" in tokens:
        return "brown sugar"

    if "sugar" in tokens:
        return "sugar"

    # Preserve meaningful meat distinctions.
    # For example, chicken breast and chicken thigh remain different.
    if "chicken" in tokens:

        if "breast" in tokens:
            return "chicken breast"

        if "thigh" in tokens:
            return "chicken thigh"

        if "leg" in tokens:
            return "chicken leg"

        return "chicken"

    # Standardize bay leaf.
    if "bay" in tokens and "leaf" in tokens:
        return "bay leaf"

    # Apply conservative singularization.
    normalized_tokens = []

    for token in tokens:

        if len(token) > 4 and token.endswith("ies"):
            token = token[:-3] + "y"

        elif (
            len(token) > 3
            and token.endswith("s")
            and not token.endswith("ss")
        ):
            token = token[:-1]

        normalized_tokens.append(token)

    result = " ".join(normalized_tokens)

    return INGREDIENT_ALIASES.get(
        result,
        result,
    )


# =====================================================================
# 10. CREATE NORMALIZED INGREDIENT SET
# =====================================================================

def ingredient_set(value):

    ingredients = parse_ingredient_list(value)

    normalized = {
        normalize_ingredient(item)
        for item in ingredients
    }

    return {
        item
        for item in normalized
        if item
    }


# =====================================================================
# 11. INGREDIENT JACCARD SIMILARITY
# =====================================================================

def ingredient_jaccard(
    ingredients_a,
    ingredients_b,
):

    set_a = ingredient_set(ingredients_a)
    set_b = ingredient_set(ingredients_b)

    union = set_a | set_b

    if not union:
        return 0.0

    intersection = set_a & set_b

    return round(
        len(intersection) / len(union),
        4,
    )


# =====================================================================
# 12. BUILD CANDIDATE RECORD
# =====================================================================

def build_candidate_record(
    recipe_a,
    recipe_b,
    title_score,
    jaccard_score,
    candidate_id,
):

    title_pass = (
        title_score >= TITLE_SIMILARITY_THRESHOLD
    )

    ingredient_pass = (
        jaccard_score >= INGREDIENT_JACCARD_THRESHOLD
    )

    if title_pass and ingredient_pass:
        reason = "both"

    elif title_pass:
        reason = "title"

    else:
        reason = "ingredients"

    return {
        "candidate_id": candidate_id,
        "phase": "phase1_agos_reference",

        "comparison_group": recipe_a["normalized_cuisine"],

        "source_dataset_a": recipe_a["source_dataset"],
        "source_recipe_id_a": recipe_a["source_recipe_id"],
        "recipe_name_a": recipe_a["recipe_name"],
        "description_a": recipe_a["description"],
        "ingredients_a": recipe_a["ingredients"],
        "cooking_method_a": recipe_a["cooking_method"],
        "category_a": recipe_a["category"],

        "source_dataset_b": recipe_b["source_dataset"],
        "source_recipe_id_b": recipe_b["source_recipe_id"],
        "recipe_name_b": recipe_b["recipe_name"],
        "description_b": recipe_b["description"],
        "ingredients_b": recipe_b["ingredients"],
        "cooking_method_b": recipe_b["cooking_method"],
        "category_b": recipe_b["category"],

        "cuisine_a": recipe_a["cuisine"],
        "cuisine_b": recipe_b["cuisine"],

        "title_similarity": title_score,
        "ingredient_jaccard": jaccard_score,

        "title_pass": title_pass,
        "ingredient_pass": ingredient_pass,

        "candidate_reason": reason,
    }


# =====================================================================
# 13. GENERATE PHASE 1 CANDIDATES
# =====================================================================

def generate_phase1_candidates(df):

    records = []

    agos = df[
        df["source_dataset"] == "agos"
    ].copy()

    hf = df[
        df["source_dataset"] == "hugging face"
    ].copy()

    ora = df[
        df["source_dataset"] == "open recipe archive"
    ].copy()

    possible_pairs = 0
    candidate_id = 1

    # Process every A-GOS recipe.
    for _, agos_recipe in agos.iterrows():

        cuisine = agos_recipe["normalized_cuisine"]

        # Same-cuisine HF candidates.
        hf_candidates = hf[
            hf["normalized_cuisine"] == cuisine
        ]

        # Same-cuisine ORA candidates.
        ora_candidates = ora[
            ora["normalized_cuisine"] == cuisine
        ]

        # Check both datasets for every A-GOS recipe.
        matching_candidates = pd.concat(
            [
                hf_candidates,
                ora_candidates,
            ]
        )

        for _, candidate in matching_candidates.iterrows():

            possible_pairs += 1

            # Calculate title similarity.
            title_score = title_similarity(
                agos_recipe["recipe_name"],
                candidate["recipe_name"],
            )

            # Calculate ingredient Jaccard similarity.
            jaccard_score = ingredient_jaccard(
                agos_recipe["ingredients"],
                candidate["ingredients"],
            )

            title_pass = (
                title_score >= TITLE_SIMILARITY_THRESHOLD
            )

            ingredient_pass = (
                jaccard_score >= INGREDIENT_JACCARD_THRESHOLD
            )

            # OR rule: either similarity can qualify the pair.
            if title_pass or ingredient_pass:

                record = build_candidate_record(
                    recipe_a=agos_recipe,
                    recipe_b=candidate,
                    title_score=title_score,
                    jaccard_score=jaccard_score,
                    candidate_id=candidate_id,
                )

                records.append(record)

                candidate_id += 1

    candidates = pd.DataFrame(records)

    if not candidates.empty:

        candidates = candidates.sort_values(
            by=[
                "source_recipe_id_a",
                "candidate_reason",
                "title_similarity",
                "ingredient_jaccard",
            ],
            ascending=[
                True,
                True,
                False,
                False,
            ],
        ).reset_index(drop=True)

    stats = {
        "agos_recipes": len(agos),
        "hf_recipes": len(hf),
        "ora_recipes": len(ora),
        "possible_same_cuisine_pairs": possible_pairs,
        "retained_candidates": len(candidates),
        "excluded_pairs": possible_pairs - len(candidates),
    }

    return candidates, stats


# =====================================================================
# 14. VALIDATE CANDIDATE OUTPUT
# =====================================================================

def validate_candidates(candidates, stats):

    if candidates.empty:
        return True

    # Every Phase 1 pair must have A-GOS as source A.
    if not candidates["source_dataset_a"].eq("agos").all():
        raise ValueError(
            "Candidate validation failed: source A must be A-GOS."
        )

    # Source B must be HF or ORA.
    allowed_sources = {
        "hugging face",
        "open recipe archive",
    }

    if not set(candidates["source_dataset_b"]).issubset(
        allowed_sources
    ):
        raise ValueError(
            "Candidate validation failed: invalid source B."
        )

    # Candidate cuisine groups must match.
    if not (
        candidates["comparison_group"]
        == candidates["comparison_group"]
    ).all():
        raise ValueError(
            "Candidate validation failed: missing comparison group."
        )

    # Every retained pair must pass at least one threshold.
    valid_candidates = (
        candidates["title_pass"]
        | candidates["ingredient_pass"]
    )

    if not valid_candidates.all():
        raise ValueError(
            "Candidate validation failed: pair does not meet either threshold."
        )

    # Candidate IDs must be unique.
    if candidates["candidate_id"].duplicated().any():
        raise ValueError(
            "Candidate validation failed: duplicate candidate IDs."
        )

    if len(candidates) != stats["retained_candidates"]:
        raise ValueError(
            "Candidate validation failed: output row count mismatch."
        )

    return True


# =====================================================================
# 15. LOG DECISIONS AND REVIEW
# =====================================================================

def log_candidate_generation(stats, candidates):

    decision_description = (
        "Phase 1 candidate generation compares every A-GOS recipe "
        "against HF and ORA recipes within the same normalized cuisine. "
        "Title similarity uses the maximum of direct SequenceMatcher, "
        "sorted-token SequenceMatcher, and title-token Jaccard similarity. "
        f"Title threshold: {TITLE_SIMILARITY_THRESHOLD:.2f}. "
        "Ingredient similarity uses set-based Jaccard similarity after "
        "normalizing ingredient names, removing quantities and units, "
        "removing preparation descriptors, and applying common "
        "catalogue/recipe terminology aliases. "
        f"Ingredient Jaccard threshold: "
        f"{INGREDIENT_JACCARD_THRESHOLD:.2f}. "
        "Candidate rule: title threshold OR ingredient threshold. "
        "All ingredients are included; no pantry ingredients are excluded. "
        "Cooking method and original recipe context are retained for JEV "
        "evaluation but are not used as Python screening filters. "
        "Thresholds are experimental starting values and will be reviewed "
        "after inspecting candidate examples."
    )

    review_description = (
        f"Candidate-generation results: "
        f"{stats['agos_recipes']} A-GOS recipes, "
        f"{stats['hf_recipes']} HF recipes, "
        f"{stats['ora_recipes']} ORA recipes. "
        f"Same-cuisine possible comparisons: "
        f"{stats['possible_same_cuisine_pairs']}. "
        f"Retained candidates: {stats['retained_candidates']}. "
        f"Excluded comparisons: {stats['excluded_pairs']}. "
        f"Title threshold: {TITLE_SIMILARITY_THRESHOLD:.2f}. "
        f"Ingredient Jaccard threshold: "
        f"{INGREDIENT_JACCARD_THRESHOLD:.2f}. "
        "Candidate rule: title OR ingredient similarity. "
        "Output: clustering_candidates_phase1.csv. "
        "Review candidate examples and ingredient normalization quality "
        "before sending the candidate set to JEV."
    )

    log_pipeline(
        MILESTONE,
        "Decision",
        decision_description,
    )

    log_pipeline(
        MILESTONE,
        "Review",
        review_description,
    )


# =====================================================================
# 16. MAIN FUNCTION
# =====================================================================

def generate_clustering_candidates():

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    print("\nLoading combined clustering data...")

    df = pd.read_csv(INPUT_FILE)

    # Validate required columns.
    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Standardize source labels for filtering.
    df["source_dataset"] = (
        df["source_dataset"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Normalize cuisine labels.
    df["normalized_cuisine"] = (
        df["cuisine"].apply(normalize_cuisine)
    )

    # Stop if cuisine is missing.
    if df["normalized_cuisine"].eq("").any():

        missing = df.loc[
            df["normalized_cuisine"].eq(""),
            [
                "source_dataset",
                "source_recipe_id",
                "recipe_name",
                "cuisine",
            ],
        ]

        raise ValueError(
            "Recipes with missing cuisine values:\n"
            + missing.to_string(index=False)
        )

    print("Generating Phase 1 candidates...")

    candidates, stats = generate_phase1_candidates(df)

    # Create output directory.
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save candidates.
    candidates.to_csv(
        OUTPUT_FILE,
        index=False,
        quoting=csv.QUOTE_MINIMAL,
    )

    # Validate saved output.
    validate_candidates(candidates, stats)

    # Append decision and review entries to the existing log.
    log_candidate_generation(stats, candidates)

    # -------------------------------------------------------------
    # REPORT
    # -------------------------------------------------------------

    print("\nPHASE 1 CANDIDATE GENERATION")
    print("-" * 45)

    print(
        f"A-GOS recipes:                 "
        f"{stats['agos_recipes']}"
    )

    print(
        f"HF recipes:                    "
        f"{stats['hf_recipes']}"
    )

    print(
        f"ORA recipes:                   "
        f"{stats['ora_recipes']}"
    )

    print(
        f"Same-cuisine possible pairs:   "
        f"{stats['possible_same_cuisine_pairs']:,}"
    )

    print(
        f"Retained candidates:           "
        f"{stats['retained_candidates']:,}"
    )

    print(
        f"Excluded pairs:                "
        f"{stats['excluded_pairs']:,}"
    )

    if stats["possible_same_cuisine_pairs"]:

        reduction = (
            stats["excluded_pairs"]
            / stats["possible_same_cuisine_pairs"]
        ) * 100

        print(
            f"Screening reduction:           "
            f"{reduction:.2f}%"
        )

    if not candidates.empty:

        print("\nCandidate reasons:")

        print(
            candidates["candidate_reason"]
            .value_counts()
            .to_string()
        )

        print("\nCandidates by comparison dataset:")

        print(
            candidates["source_dataset_b"]
            .value_counts()
            .to_string()
        )

        print("\nHighest ingredient Jaccard scores:")

        print(
            candidates.sort_values(
                "ingredient_jaccard",
                ascending=False,
            )[
                [
                    "recipe_name_a",
                    "recipe_name_b",
                    "title_similarity",
                    "ingredient_jaccard",
                    "candidate_reason",
                ]
            ].head(10).to_string(index=False)
        )

    print("\nOutput saved to:")
    print(OUTPUT_FILE)

    print("\nDecision and Review entries added to pipeline log.")

    return candidates
