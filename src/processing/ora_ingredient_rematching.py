
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import random
import re
import time
import urllib.error
import urllib.request

import pandas as pd
from dotenv import load_dotenv
from rapidfuzz import fuzz, process

from config import PROCESSED_DATA_DIR, AGOS_RAW_DIR, PROJECT_ROOT
from src.utils.pipeline_logger import log_pipeline


# ============================================================
# CONFIGURATION
# ============================================================

MILESTONE = "ORA M15.5"

MODEL = "typesafe/jev-1.14"
ENDPOINT = "https://openrouter.ai/api/alpha/decisions"

ORA_DIR = PROCESSED_DATA_DIR / "ora"

INPUT_FILE = ORA_DIR / "ora_ingredients_15.csv"
RECIPE_FILE = ORA_DIR / "ora_recipes_9.csv"
CATALOGUE_FILE = AGOS_RAW_DIR / "ingredients.csv"
OUTPUT_FILE = ORA_DIR / "ora_ingredients_155.csv"

MAX_WORKERS = 1
MAX_RETRIES = 3
REQUEST_TIMEOUT = 120
CANDIDATE_LIMIT = 40

WATER_CATALOGUE_ID = 1204
EGG_CATALOGUE_NAME = "EGG FRESH (MEDIUM-LARGE)"

VALID_MATCH_TYPES = {
    "Exact Match",
    "Equivalent Name",
    "Acceptable Substitute",
    "No Match",
}


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError(
        "OPENROUTER_API_KEY is missing from the root .env file."
    )


# ============================================================
# NORMALIZATION
# ============================================================

def clean_value(value):
    if pd.isna(value):
        return ""

    return str(value).strip()


def normalize_name(value):
    """Normalize a name without removing meaningful ingredient words."""

    value = clean_value(value).casefold()
    value = value.replace("&", " and ")
    value = re.sub(r"[_\-]", " ", value)
    value = re.sub(r"[^\w\s]", " ", value)
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def extract_catalogue_name(value):
    """Extract English ingredient name from A-GOS title JSON."""

    if isinstance(value, dict):
        return value.get("en", "")

    try:
        parsed = json.loads(value)

        if isinstance(parsed, dict):
            return parsed.get("en", "")

    except (TypeError, json.JSONDecodeError):
        pass

    return ""


# ============================================================
# DETERMINISTIC ALIASES
# ============================================================

# These aliases are used only when the target catalogue entry exists.
# They do not alter the original ingredient text.

DETERMINISTIC_ALIASES = {

    # Water variations
    "boiling water": "water",
    "hot water": "water",
    "cold water": "water",
    "warm water": "water",
    "sufficient water": "water",
    "water to taste": "water",

    # Egg-white variations
    "egg white": EGG_CATALOGUE_NAME,
    "egg whites": EGG_CATALOGUE_NAME,
    "white of egg": EGG_CATALOGUE_NAME,
    "white of an egg": EGG_CATALOGUE_NAME,
    "whites of two eggs": EGG_CATALOGUE_NAME,
    "white of two eggs": EGG_CATALOGUE_NAME,
    "whites of egg": EGG_CATALOGUE_NAME,
    "whites of eggs": EGG_CATALOGUE_NAME,

    # Onion variations
    "sliced onion": "onion",
    "chopped onion": "onion",
    "diced onion": "onion",

    # Flour variation
    "rice flour": "rice flour",
}


EGG_WHITE_ALIASES = {
    "egg white",
    "egg whites",
    "white of egg",
    "white of an egg",
    "whites of two eggs",
    "white of two eggs",
    "whites of egg",
    "whites of eggs",
}


# ============================================================
# DETERMINISTIC MATCHING
# ============================================================

def find_deterministic_match(ingredient, catalogue):

    normalized = normalize_name(ingredient)
    target_name = DETERMINISTIC_ALIASES.get(normalized)

    if not target_name:
        return None

    # --------------------------------------------------------
    # WATER: retain the established M15 water mapping.
    # --------------------------------------------------------

    if target_name == "water":

        matches = catalogue[
            catalogue["id"] == WATER_CATALOGUE_ID
        ]

        if matches.empty:
            raise ValueError(
                f"A-GOS water ID {WATER_CATALOGUE_ID} was not found."
            )

        selected = matches.iloc[0]

        if "water" not in selected["name"].casefold():
            raise ValueError(
                f"A-GOS ID {WATER_CATALOGUE_ID} is not a water ingredient."
            )

    # --------------------------------------------------------
    # EGG WHITE: resolve by actual catalogue name.
    # Do not assume that row index 682 is the ingredient ID.
    # --------------------------------------------------------

    elif normalized in EGG_WHITE_ALIASES:

        target_normalized = normalize_name(EGG_CATALOGUE_NAME)

        matches = catalogue[
            catalogue["normalized_name"] == target_normalized
        ]

        if matches.empty:
            raise ValueError(
                f"{EGG_CATALOGUE_NAME} was not found in the A-GOS catalogue."
            )

        # Use the actual catalogue ID from the matching row.
        selected = matches.iloc[0]

    # --------------------------------------------------------
    # OTHER ALIASES: exact normalized catalogue-name lookup.
    # --------------------------------------------------------

    else:

        target_normalized = normalize_name(target_name)

        matches = catalogue[
            catalogue["normalized_name"] == target_normalized
        ]

        if matches.empty:
            return None

        selected = matches.iloc[0]

    return {
        "agos_ingredient_id": int(selected["id"]),
        "agos_ingredient_name": selected["name"],
        "match_type": "Equivalent Name",
        "rematching_method": "DETERMINISTIC",
        "rematching_status": "COMPLETED",
        "rematching_cost": 0.0,
    }


# ============================================================
# API
# ============================================================

def call_jev(payload):
    """Call JEV with retries for temporary API failures."""

    for attempt in range(MAX_RETRIES):

        try:
            request = urllib.request.Request(
                ENDPOINT,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )

            with urllib.request.urlopen(
                request,
                timeout=REQUEST_TIMEOUT,
            ) as response:

                result = json.loads(
                    response.read().decode("utf-8")
                )

                if not isinstance(result.get("answers"), dict):
                    raise ValueError(
                        "JEV response does not contain valid answers."
                    )

                return result

        except urllib.error.HTTPError as error:

            retryable = (
                error.code == 429
                or error.code >= 500
            )

            if not retryable or attempt == MAX_RETRIES - 1:
                raise

            retry_after = error.headers.get("Retry-After")

            try:
                wait_time = float(retry_after)
            except (TypeError, ValueError):
                wait_time = min(2 ** attempt, 60)

            wait_time += random.uniform(0, 1)

            print(
                f"JEV HTTP {error.code}. "
                f"Retrying in {wait_time:.1f}s."
            )

            time.sleep(wait_time)

        except (
            urllib.error.URLError,
            ConnectionError,
            TimeoutError,
        ) as error:

            if attempt == MAX_RETRIES - 1:
                raise

            wait_time = min(2 ** attempt, 60)
            wait_time += random.uniform(0, 1)

            print(
                f"JEV connection error: {error}. "
                f"Retrying in {wait_time:.1f}s."
            )

            time.sleep(wait_time)

    raise RuntimeError("JEV request failed after all retries.")


def get_api_cost(result):

    usage = result.get("usage", {}) or {}

    try:
        return float(usage.get("cost", 0) or 0)
    except (TypeError, ValueError):
        return 0.0


# ============================================================
# LOAD CATALOGUE
# ============================================================

def load_catalogue():

    catalogue = pd.read_csv(CATALOGUE_FILE)

    required = {"id", "title"}

    if not required.issubset(catalogue.columns):
        raise ValueError(
            f"Catalogue is missing columns: "
            f"{required - set(catalogue.columns)}"
        )

    catalogue["name"] = catalogue["title"].apply(
        extract_catalogue_name
    )

    catalogue["id"] = pd.to_numeric(
        catalogue["id"],
        errors="coerce",
    )

    catalogue = catalogue.dropna(
        subset=["id", "name"]
    ).copy()

    catalogue["id"] = catalogue["id"].astype(int)

    catalogue["normalized_name"] = (
        catalogue["name"].apply(normalize_name)
    )

    catalogue = catalogue[
        catalogue["normalized_name"] != ""
    ].copy()

    # IMPORTANT:
    # Preserve every catalogue ID.
    # Do not drop duplicate normalized names.
    catalogue = catalogue.sort_values(
        "id"
    ).reset_index(drop=True)

    if catalogue.empty:
        raise ValueError("The A-GOS catalogue is empty.")

    # --------------------------------------------------------
    # VALIDATE WATER ENTRY
    # --------------------------------------------------------

    water = catalogue[
        catalogue["id"] == WATER_CATALOGUE_ID
    ]

    if water.empty:
        raise ValueError(
            f"Water catalogue ID {WATER_CATALOGUE_ID} is missing."
        )

    if "water" not in water.iloc[0]["name"].casefold():
        raise ValueError(
            f"Catalogue ID {WATER_CATALOGUE_ID} "
            "is not a water ingredient."
        )

    # --------------------------------------------------------
    # VALIDATE EGG ENTRY BY NAME, NOT ROW INDEX OR ASSUMED ID
    # --------------------------------------------------------

    egg_normalized = normalize_name(EGG_CATALOGUE_NAME)

    egg = catalogue[
        catalogue["normalized_name"] == egg_normalized
    ]

    if egg.empty:
        raise ValueError(
            f"{EGG_CATALOGUE_NAME} was not found "
            "in the A-GOS catalogue."
        )

    print("\nValidated deterministic catalogue entries:")
    print(
        f"Water: ID {water.iloc[0]['id']} - "
        f"{water.iloc[0]['name']}"
    )
    print(
        f"Egg: ID {egg.iloc[0]['id']} - "
        f"{egg.iloc[0]['name']}"
    )

    return catalogue


# ============================================================
# LOAD INPUTS
# ============================================================

def load_inputs():

    ingredients = pd.read_csv(INPUT_FILE)
    recipes = pd.read_csv(RECIPE_FILE)
    catalogue = load_catalogue()

    required_ingredient_columns = {
        "recipe_id",
        "original_ingredient",
        "ingredient",
        "match_type",
        "matching_status",
        "agos_ingredient_id",
        "agos_ingredient_name",
    }

    required_recipe_columns = {
        "recipe_id",
        "title",
        "culture",
        "category",
        "directions",
    }

    missing_ingredients = (
        required_ingredient_columns - set(ingredients.columns)
    )

    missing_recipes = (
        required_recipe_columns - set(recipes.columns)
    )

    if missing_ingredients:
        raise ValueError(
            f"M15 ingredient file is missing columns: "
            f"{missing_ingredients}"
        )

    if missing_recipes:
        raise ValueError(
            f"Recipe file is missing columns: "
            f"{missing_recipes}"
        )

    ingredients["recipe_id"] = (
        ingredients["recipe_id"].astype(str)
    )

    recipes["recipe_id"] = recipes["recipe_id"].astype(str)

    if recipes["recipe_id"].duplicated().any():
        raise ValueError(
            "Duplicate recipe IDs found in recipe file."
        )

    if not ingredients["recipe_id"].isin(
        recipes["recipe_id"]
    ).all():
        raise ValueError(
            "Some ingredient records have no matching recipe."
        )

    ingredients = ingredients.reset_index(drop=True)

    return ingredients, recipes, catalogue


# ============================================================
# RECIPE CONTEXT
# ============================================================

def build_recipe_context(recipe, recipe_ingredients):
    """Build complete recipe context for rematching."""

    full_ingredient_list = []

    for _, row in recipe_ingredients.iterrows():

        full_ingredient_list.append({
            "original_ingredient": clean_value(
                row["original_ingredient"]
            ),
            "parsed_ingredient": clean_value(
                row["ingredient"]
            ),
        })

    return {
        "recipe_title": clean_value(recipe["title"]),
        "recipe_culture": clean_value(recipe["culture"]),
        "recipe_category": clean_value(recipe["category"]),
        "recipe_directions": clean_value(recipe["directions"]),
        "complete_recipe_ingredients": full_ingredient_list,
    }


# ============================================================
# CANDIDATE SHORTLIST
# ============================================================

def get_candidate_shortlist(ingredient, catalogue):
    """
    Use fuzzy name similarity to shortlist catalogue candidates.

    The LLM makes the final semantic decision using recipe context.
    """

    normalized = normalize_name(ingredient)

    names = catalogue["normalized_name"].tolist()

    matches = process.extract(
        normalized,
        names,
        scorer=fuzz.WRatio,
        limit=CANDIDATE_LIMIT,
    )

    selected_indices = [
        match[2] for match in matches
    ]

    shortlist = catalogue.iloc[
        selected_indices
    ].copy()

    # Include likely candidates based on individual meaningful words.
    words = [
        word for word in normalized.split()
        if len(word) > 2
    ]

    if words:

        word_matches = catalogue[
            catalogue["normalized_name"].apply(
                lambda name: any(
                    word in name.split()
                    for word in words
                )
            )
        ]

        shortlist = pd.concat(
            [shortlist, word_matches]
        ).drop_duplicates(subset=["id"])

    return shortlist.head(
        CANDIDATE_LIMIT
    ).reset_index(drop=True)


# ============================================================
# REFINED JEV MATCHING
# ============================================================

def select_candidate(context, target, candidates):
    """Ask JEV to identify the best catalogue equivalent or substitute."""

    criteria = {
        f"agos_{int(row.id)}": row.name
        for row in candidates.itertuples(index=False)
    }

    criteria["none"] = (
        "None of the supplied catalogue ingredients "
        "is a defensible match."
    )

    instructions = """
You are performing a SECOND-PASS A-GOS ingredient catalogue matching task.

The ingredient was previously classified as No Match.
Reconsider it carefully.

Use:
- The original ingredient wording.
- The parsed ingredient name.
- The full recipe title.
- The recipe culture and category.
- The complete ingredient list.
- The recipe directions.
- The supplied A-GOS catalogue candidates.

Look beyond literal name similarity. Consider:

1. Common and alternative ingredient names.
2. British, Indian, historical and regional ingredient terminology.
3. Singular/plural differences and spelling variations.
4. Descriptive forms and preparation words that do not change ingredient identity.
5. Whether a candidate performs the same culinary function in this recipe.

Examples:
- boiling water, hot water, cold water -> water
- egg white, white of an egg -> EGG FRESH (MEDIUM-LARGE)
- sliced onion -> onion
- rice-flour -> rice flour

Important restrictions:
- Do not confuse an ingredient with a cooking instruction, utensil or non-food material.
- Do not choose a candidate merely because it is vaguely related.
- Do not treat a different ingredient as equivalent just because it can be used in the same dish.
- An Acceptable Substitute is allowed only when the candidate can reasonably replace the original ingredient in this particular recipe.
- Do not invent catalogue names or IDs.
- Select "none" if no supplied candidate is defensible.

Choose the best candidate if it is an exact match, equivalent name or acceptable substitute.
"""

    payload = {
        "model": MODEL,
        "state": {
            **context,
            "original_ingredient_line": clean_value(
                target["original_ingredient"]
            ),
            "parsed_ingredient": clean_value(
                target["ingredient"]
            ),
            "previous_match_type": "No Match",
            "catalogue_candidates": [
                {
                    "id": int(row.id),
                    "name": row.name,
                }
                for row in candidates.itertuples(index=False)
            ],
        },
        "questions": {
            "best_candidate": {
                "type": "choice",
                "instructions": instructions,
                "criteria": criteria,
            }
        },
    }

    result = call_jev(payload)

    answer = result["answers"]["best_candidate"]
    choice = answer.get("choice")

    if choice == "none":
        return None, get_api_cost(result)

    if not isinstance(choice, str) or not choice.startswith("agos_"):
        raise ValueError(
            f"Unexpected JEV candidate selection: {choice}"
        )

    selected_id = int(choice.replace("agos_", ""))

    selected = candidates[
        candidates["id"] == selected_id
    ]

    if selected.empty:
        raise ValueError(
            f"JEV returned catalogue ID {selected_id}, "
            "which was not in the candidate shortlist."
        )

    row = selected.iloc[0]

    return {
        "id": int(row["id"]),
        "name": row["name"],
    }, get_api_cost(result)


# ============================================================
# CLASSIFY SELECTED CANDIDATE
# ============================================================

def classify_selected_candidate(context, target, candidate):
    """Validate the selected candidate and determine its match type."""

    payload = {
        "model": MODEL,
        "state": {
            **context,
            "original_ingredient_line": clean_value(
                target["original_ingredient"]
            ),
            "parsed_ingredient": clean_value(
                target["ingredient"]
            ),
            "agos_candidate": candidate,
        },
        "questions": {
            "match_type": {
                "type": "choice",
                "instructions": """
Classify the relationship between the original recipe ingredient
and the selected A-GOS catalogue candidate.

Use the complete recipe context.

Choose exactly one classification:

- Exact Match: Both identify the same ingredient with no meaningful difference.
- Equivalent Name: Both identify the same ingredient under different names,
  regional terminology, historical terminology, spelling or descriptive wording.
- Acceptable Substitute: They are different ingredients, but the catalogue
  ingredient can reasonably replace the original in this particular recipe.
- No Match: The candidate is not a defensible match or substitute.

Do not classify a merely related ingredient as equivalent.
If uncertain, choose No Match.
""",
                "criteria": {
                    "Exact Match": (
                        "The original and catalogue names identify "
                        "the same ingredient."
                    ),
                    "Equivalent Name": (
                        "Different names identify the same ingredient."
                    ),
                    "Acceptable Substitute": (
                        "A different ingredient can replace the original "
                        "in this recipe."
                    ),
                    "No Match": (
                        "The candidate is not a defensible match or substitute."
                    ),
                },
            }
        },
    }

    result = call_jev(payload)

    match_type = result["answers"]["match_type"].get("choice")

    if match_type not in VALID_MATCH_TYPES:
        raise ValueError(
            f"Unexpected JEV match classification: {match_type}"
        )

    return match_type, get_api_cost(result)


# ============================================================
# PROCESS ONE UNMATCHED INGREDIENT
# ============================================================

def rematch_one_ingredient(
    row,
    recipe,
    recipe_ingredients,
    catalogue,
):
    """Rematch one previously unmatched ingredient."""

    target = row.to_dict()

    # First: deterministic aliases.
    deterministic = find_deterministic_match(
        target["ingredient"],
        catalogue,
    )

    if deterministic:
        return deterministic

    # Second: shortlist candidates from the catalogue.
    candidates = get_candidate_shortlist(
        target["ingredient"],
        catalogue,
    )

    if candidates.empty:
        return {
            "agos_ingredient_id": None,
            "agos_ingredient_name": None,
            "match_type": "No Match",
            "rematching_method": "LLM",
            "rematching_status": "UNRESOLVED",
            "rematching_cost": 0.0,
        }

    context = build_recipe_context(
        recipe,
        recipe_ingredients,
    )

    candidate, selection_cost = select_candidate(
        context,
        target,
        candidates,
    )

    if candidate is None:
        return {
            "agos_ingredient_id": None,
            "agos_ingredient_name": None,
            "match_type": "No Match",
            "rematching_method": "LLM",
            "rematching_status": "UNRESOLVED",
            "rematching_cost": selection_cost,
        }

    match_type, classification_cost = (
        classify_selected_candidate(
            context,
            target,
            candidate,
        )
    )

    total_cost = selection_cost + classification_cost

    if match_type == "No Match":
        return {
            "agos_ingredient_id": None,
            "agos_ingredient_name": None,
            "match_type": "No Match",
            "rematching_method": "LLM",
            "rematching_status": "UNRESOLVED",
            "rematching_cost": total_cost,
        }

    return {
        "agos_ingredient_id": candidate["id"],
        "agos_ingredient_name": candidate["name"],
        "match_type": match_type,
        "rematching_method": "LLM",
        "rematching_status": "COMPLETED",
        "rematching_cost": total_cost,
    }


# ============================================================
# MAIN FUNCTION
# ============================================================

def rematch_ora_unmatched_ingredients():

    print(f"\nStarting {MILESTONE} - ORA No-Match Rematching")

    ingredients, recipes, catalogue = load_inputs()

    original_record_count = len(ingredients)

    # Add audit columns.
    ingredients["rematching_status"] = "NOT_REQUIRED"
    ingredients["rematching_method"] = "NONE"
    ingredients["rematching_cost"] = 0.0

    # Only rematch completed No Match records.
    eligible_mask = (
        ingredients["match_type"].astype(str).str.strip().eq("No Match")
        & ingredients["matching_status"].astype(str).str.strip().eq("COMPLETED")
        & ingredients["ingredient"].notna()
        & ingredients["ingredient"].astype(str).str.strip().ne("")
    )

    eligible_rows = ingredients[
        eligible_mask
    ].copy()

    print("\nM15.5 INPUT SUMMARY")
    print("=" * 55)
    print(f"Total ingredient records: {len(ingredients)}")
    print(f"Eligible No Match records: {len(eligible_rows)}")

    print(
        "Skipped failed/incomplete records:",
        len(
            ingredients[
                ingredients["matching_status"].astype(str).str.strip()
                != "COMPLETED"
            ]
        ),
    )

    print(f"Catalogue entries: {len(catalogue)}")

    if eligible_rows.empty:

        print("\nNo eligible No Match records found.")

        OUTPUT_FILE.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        ingredients.to_csv(
            OUTPUT_FILE,
            index=False,
            encoding="utf-8-sig",
        )

        return

    # Build recipe lookup and full ingredient context.
    recipe_lookup = {
        str(row["recipe_id"]): row
        for _, row in recipes.iterrows()
    }

    recipe_ingredient_groups = {
        str(recipe_id): group
        for recipe_id, group in ingredients.groupby("recipe_id")
    }

    total_cost = 0.0
    completed = 0
    unresolved = 0
    failed = 0
    deterministic_count = 0
    llm_count = 0

    def process_row(index, row):

        recipe_id = str(row["recipe_id"])

        recipe = recipe_lookup[recipe_id]

        recipe_ingredients = recipe_ingredient_groups[
            recipe_id
        ]

        result = rematch_one_ingredient(
            row,
            recipe,
            recipe_ingredients,
            catalogue,
        )

        return index, result

    print(
        f"\nRematching {len(eligible_rows)} ingredients "
        f"with {MAX_WORKERS} concurrent workers."
    )

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        futures = {
            executor.submit(
                process_row,
                index,
                row,
            ): index
            for index, row in eligible_rows.iterrows()
        }

        for future in as_completed(futures):

            index = futures[future]

            try:
                result_index, result = future.result()

                for column, value in result.items():
                    ingredients.at[result_index, column] = value

                total_cost += float(
                    result.get("rematching_cost", 0.0)
                )

                if result["rematching_method"] == "DETERMINISTIC":
                    deterministic_count += 1

                elif result["rematching_method"] == "LLM":
                    llm_count += 1

                if result["rematching_status"] == "COMPLETED":
                    completed += 1

                else:
                    unresolved += 1

            except Exception as error:

                print(
                    f"Rematching failed for ingredient row "
                    f"{index}: {error}"
                )

                ingredients.at[
                    index, "rematching_status"
                ] = "FAILED"

                ingredients.at[
                    index, "rematching_method"
                ] = "LLM"

                failed += 1

            processed = completed + unresolved + failed

            print(
                f"Progress: {processed}/{len(eligible_rows)} | "
                f"Matched: {completed} | "
                f"Unresolved: {unresolved} | "
                f"Failed: {failed}"
            )

    # --------------------------------------------------------
    # VALIDATE OUTPUT
    # --------------------------------------------------------

    if len(ingredients) != original_record_count:
        raise ValueError(
            "Ingredient record count changed unexpectedly."
        )

    # Every newly assigned catalogue ID must exist.
    valid_catalogue_ids = set(
        catalogue["id"].astype(int)
    )

    rematched_ids = pd.to_numeric(
        ingredients.loc[
            eligible_mask,
            "agos_ingredient_id"
        ],
        errors="coerce",
    ).dropna().astype(int)

    invalid_ids = set(rematched_ids) - valid_catalogue_ids

    if invalid_ids:
        raise ValueError(
            f"Invalid catalogue IDs found in rematched output: "
            f"{invalid_ids}"
        )

    # Validate deterministic egg mappings against the actual
    # catalogue name, not an assumed numerical ID.
    egg_rows = ingredients[
        ingredients["ingredient"].apply(
            lambda value: normalize_name(value) in EGG_WHITE_ALIASES
        )
        & ingredients["rematching_method"].eq("DETERMINISTIC")
    ]

    if not egg_rows.empty:

        expected_egg_name = normalize_name(EGG_CATALOGUE_NAME)

        for _, egg_row in egg_rows.iterrows():

            actual_name = normalize_name(
                egg_row["agos_ingredient_name"]
            )

            if actual_name != expected_egg_name:
                raise ValueError(
                    "An egg-white mapping did not resolve to "
                    f"{EGG_CATALOGUE_NAME}."
                )

    # --------------------------------------------------------
    # SAVE OUTPUT
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    ingredients.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("ORA M15.5 REMATCHING SUMMARY")
    print("=" * 60)

    print(f"Original ingredient records: {len(ingredients)}")
    print(f"Eligible No Match records: {len(eligible_rows)}")
    print(f"Successfully rematched: {completed}")
    print(f"Still No Match: {unresolved}")
    print(f"Failed rematching: {failed}")
    print(f"Deterministic matches: {deterministic_count}")
    print(f"LLM-processed records: {llm_count}")
    print(f"Total rematching API cost: ${total_cost:.6f}")

    print("\nFinal matching outcomes:")
    print(
        ingredients["match_type"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nFinal rematching status:")
    print(
        ingredients["rematching_status"]
        .value_counts(dropna=False)
        .to_string()
    )

    # Show all deterministic mappings for inspection.
    print("\nDETERMINISTIC MATCHES")
    print("=" * 60)

    deterministic_rows = ingredients[
        ingredients["rematching_method"].eq("DETERMINISTIC")
    ]

    if not deterministic_rows.empty:

        print(
            deterministic_rows[
                [
                    "ingredient",
                    "agos_ingredient_id",
                    "agos_ingredient_name",
                    "match_type",
                ]
            ].to_string(index=False)
        )

    else:
        print("No deterministic matches were made.")

    print(f"\nOutput: {OUTPUT_FILE}")

    log_pipeline(
        "ORA M15.5",
        "Decision",
        (
            f"Rematched eligible No Match ingredients using "
            f"deterministic aliases and refined JEV catalogue matching. "
            f"Successfully rematched: {completed}; "
            f"unresolved: {unresolved}; "
            f"failed: {failed}; "
            f"API cost: ${total_cost:.6f}. "
            f"Output: ora_ingredients_155.csv."
        ),
    )
