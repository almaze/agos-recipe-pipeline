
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

from config import AGOS_RAW_DIR, PROCESSED_DATA_DIR, PROJECT_ROOT
from src.utils.pipeline_logger import log_pipeline


load_dotenv(PROJECT_ROOT / ".env")


# ==========================================================
# PATHS
# ==========================================================

ORA_DIR = PROCESSED_DATA_DIR / "ora"

ORA_RECIPES_PATH = ORA_DIR / "ora_recipes_7.csv"
ORA_INGREDIENTS_PATH = ORA_DIR / "ora_ingredients_11.csv"

CATALOGUE_PATH = AGOS_RAW_DIR / "ingredients.csv"

OUTPUT_PATH = ORA_DIR / "ora_ingredients_12.csv"

CHECKPOINT_PATH = ORA_DIR / "ora_ingredients_12_checkpoint.csv"

CANDIDATE_CACHE_PATH = ORA_DIR / "ora_candidate_cache_12.csv"


# ==========================================================
# CONFIGURATION
# ==========================================================

MODEL = "typesafe/jev-1.14"

ENDPOINT = "https://openrouter.ai/api/alpha/decisions"

BATCH_SIZE = 200
MAX_WORKERS = 3
MAX_RETRIES = 5
REQUEST_TIMEOUT = 120

WATER_INGREDIENT_ID = 1216

VALID_MATCH_TYPES = {
    "Exact Match",
    "Equivalent Name",
    "Acceptable Substitute",
    "No Match",
}


# ==========================================================
# API
# ==========================================================

def call_jev(payload, api_key):
    """Send a structured decision request to JEV."""

    for attempt in range(MAX_RETRIES):

        try:
            request = urllib.request.Request(
                ENDPOINT,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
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

                if "answers" not in result:
                    raise ValueError(
                        "JEV response does not contain answers."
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

    raise RuntimeError(
        "JEV request failed after all retry attempts."
    )


def get_api_cost(result):
    """Extract API cost when the provider supplies it."""

    usage = result.get("usage", {}) or {}

    try:
        return float(usage.get("cost", 0) or 0)
    except (TypeError, ValueError):
        return 0.0


# ==========================================================
# NORMALIZATION
# ==========================================================

def normalize_ingredient_name(value):
    """Normalize ingredient names for matching and caching."""

    if pd.isna(value):
        return ""

    value = str(value).casefold().strip()
    value = re.sub(r"\s+", " ", value)

    return value


def safe_text(value):
    """Convert a value to text without producing 'nan'."""

    if pd.isna(value):
        return ""

    return str(value).strip()


# ==========================================================
# CATALOGUE PROCESSING
# ==========================================================

def extract_catalogue_name(value):
    """Extract the English name from catalogue title JSON."""

    if isinstance(value, dict):
        return value.get("en")

    try:
        parsed = json.loads(value)

        if isinstance(parsed, dict):
            return parsed.get("en")

    except (TypeError, json.JSONDecodeError):
        pass

    return None


def load_catalogue():
    """Load and prepare the A-GOS ingredient catalogue."""

    catalogue = pd.read_csv(CATALOGUE_PATH)

    required_columns = {"id", "title"}

    if not required_columns.issubset(catalogue.columns):
        raise ValueError(
            "A-GOS catalogue is missing required columns."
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
        catalogue["name"].apply(normalize_ingredient_name)
    )

    catalogue = catalogue[
        catalogue["normalized_name"] != ""
    ].copy()

    # Preserve the explicitly selected active water ID.
    # For all other duplicate normalized names, retain
    # the lowest catalogue ID as before.
    catalogue["_priority"] = 1

    catalogue.loc[
        (
            catalogue["normalized_name"]
            == "mineral water"
        )
        & (
            catalogue["id"]
            == WATER_INGREDIENT_ID
        ),
        "_priority",
    ] = 0

    catalogue = catalogue.sort_values(
        ["normalized_name", "_priority", "id"]
    )

    catalogue = catalogue.drop_duplicates(
        subset=["normalized_name"],
        keep="first",
    )

    catalogue = catalogue[
        ["id", "name", "normalized_name"]
    ].reset_index(drop=True)

    if catalogue.empty:
        raise ValueError(
            "No valid ingredient records found in A-GOS catalogue."
        )

    # Verify the explicitly selected water ID survived processing.
    water_record = catalogue[
        catalogue["id"] == WATER_INGREDIENT_ID
    ]

    if water_record.empty:
        raise ValueError(
            f"A-GOS water ingredient ID {WATER_INGREDIENT_ID} "
            "was not found in the processed catalogue."
        )

    if "water" not in str(
        water_record.iloc[0]["name"]
    ).casefold():
        raise ValueError(
            f"A-GOS ingredient ID {WATER_INGREDIENT_ID} "
            "does not contain 'water' in its catalogue name."
        )

    return catalogue


# ==========================================================
# INPUT VALIDATION
# ==========================================================

def load_inputs():
    """Load and validate all M15 input files."""

    recipes = pd.read_csv(ORA_RECIPES_PATH)
    ingredients = pd.read_csv(ORA_INGREDIENTS_PATH)

    required_recipe_columns = {
        "recipe_id",
        "title",
        "ingredients",
        "directions",
        "culture",
    }

    required_ingredient_columns = {
        "recipe_id",
        "original_ingredient",
        "ingredient",
        "llm_status",
        "is_substitutable",
        "is_omittable",
    }

    if not required_recipe_columns.issubset(recipes.columns):
        raise ValueError(
            "ORA recipe input is missing required columns: "
            f"{required_recipe_columns - set(recipes.columns)}"
        )

    if not required_ingredient_columns.issubset(
        ingredients.columns
    ):
        raise ValueError(
            "ORA ingredient input is missing required columns: "
            f"{required_ingredient_columns - set(ingredients.columns)}"
        )

    # Use string IDs for reliable joining.
    recipes["recipe_id"] = recipes["recipe_id"].astype(str)
    ingredients["recipe_id"] = ingredients["recipe_id"].astype(str)

    if recipes["recipe_id"].duplicated().any():
        raise ValueError(
            "Duplicate recipe_id values found in recipe input."
        )

    # Assign source row identifiers before filtering.
    ingredients = ingredients.reset_index(drop=True)
    ingredients["_source_row"] = ingredients.index

    # Only FAILED parsing records are excluded from matching.
    failed_mask = (
        ingredients["llm_status"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
        .eq("FAILED")
    )

    eligible = ingredients.loc[~failed_mask].copy()
    skipped = ingredients.loc[failed_mask].copy()

    # Every eligible ingredient must have a parsed name.
    if eligible["ingredient"].isna().any():
        raise ValueError(
            "An eligible ORA ingredient has a missing parsed name. "
            "Only llm_status = FAILED may be skipped."
        )

    if (
        eligible["ingredient"]
        .astype(str)
        .str.strip()
        .eq("")
        .any()
    ):
        raise ValueError(
            "An eligible ORA ingredient has an empty parsed name."
        )

    # All ingredient records must have a corresponding recipe.
    recipe_ids = set(recipes["recipe_id"])

    if not ingredients["recipe_id"].isin(recipe_ids).all():
        raise ValueError(
            "Some ingredient records have no matching recipe."
        )

    catalogue = load_catalogue()

    return recipes, ingredients, eligible, skipped, catalogue


# ==========================================================
# PROJECT-SPECIFIC EDGE CASE
# ==========================================================

def get_water_mapping(ingredient, catalogue):
    """
    Map the exact parsed ingredient 'water' to
    A-GOS Mineral Water ID 1216.
    """

    if normalize_ingredient_name(ingredient) != "water":
        return None

    water = catalogue[
        catalogue["id"] == WATER_INGREDIENT_ID
    ]

    if water.empty:
        raise ValueError(
            "Water edge-case mapping failed: "
            f"A-GOS ingredient ID {WATER_INGREDIENT_ID} "
            "was not found."
        )

    water_name = str(water.iloc[0]["name"])

    if "water" not in water_name.casefold():
        raise ValueError(
            "Water edge-case validation failed. "
            f"Catalogue ID {WATER_INGREDIENT_ID} "
            f"contains '{water_name}'."
        )

    return {
        "agos_ingredient_id": WATER_INGREDIENT_ID,
        "agos_ingredient_name": water_name,
        "match_type": "Equivalent Name",
        "matching_status": "COMPLETED",
        "api_cost": 0.0,
    }


# ==========================================================
# RECIPE CONTEXT
# ==========================================================

def build_recipe_context(recipe, recipe_ingredients):
    """Build complete recipe context for ingredient matching."""

    directions = safe_text(recipe.get("directions"))
    culture = safe_text(recipe.get("culture"))
    category = safe_text(recipe.get("category"))

    ingredient_list = []

    for _, row in recipe_ingredients.iterrows():

        ingredient_list.append({
            "original_ingredient": safe_text(
                row["original_ingredient"]
            ),
            "parsed_ingredient": safe_text(
                row["ingredient"]
            ),
        })

    return {
        "recipe_title": safe_text(recipe["title"]),
        "recipe_culture": culture,
        "recipe_category": category,
        "recipe_directions": directions,
        "recipe_ingredients": ingredient_list,
    }


# ==========================================================
# JEV CANDIDATE SELECTION
# ==========================================================

def select_candidate(
    state,
    candidates,
    api_key,
    instructions,
):
    """Select one catalogue candidate from a supplied batch."""

    criteria = {
        f"agos_{item['id']}": item["name"]
        for item in candidates
    }

    criteria["none"] = (
        "None of the supplied catalogue ingredients is suitable."
    )

    payload = {
        "model": MODEL,
        "state": {
            **state,
            "catalogue_candidates": candidates,
        },
        "questions": {
            "best_candidate": {
                "type": "choice",
                "instructions": instructions,
                "criteria": criteria,
            }
        },
    }

    result = call_jev(payload, api_key)

    answer = result["answers"]["best_candidate"]
    choice = answer["choice"]

    if choice != "none":

        if not choice.startswith("agos_"):
            raise ValueError(
                f"Unexpected candidate selection: {choice}"
            )

        selected_id = int(
            choice.replace("agos_", "")
        )

        valid_ids = {
            item["id"] for item in candidates
        }

        if selected_id not in valid_ids:
            raise ValueError(
                f"JEV selected an invalid catalogue ID: {selected_id}"
            )

    return {
        "choice": choice,
        "cost": get_api_cost(result),
    }


# ==========================================================
# CATALOGUE SEARCH
# ==========================================================

def search_catalogue(
    state,
    catalogue,
    api_key,
    instructions,
):
    """
    Search the catalogue in batches.

    Each batch returns one candidate. JEV then compares
    the batch winners to identify the final candidate.
    """

    batch_winners = []
    total_cost = 0.0

    for start in range(0, len(catalogue), BATCH_SIZE):

        batch = catalogue.iloc[
            start:start + BATCH_SIZE
        ]

        candidates = [
            {
                "id": int(row.id),
                "name": row.name,
            }
            for row in batch.itertuples(index=False)
        ]

        result = select_candidate(
            state,
            candidates,
            api_key,
            instructions,
        )

        total_cost += result["cost"]

        if result["choice"] != "none":

            selected_id = int(
                result["choice"].replace("agos_", "")
            )

            selected = next(
                item for item in candidates
                if item["id"] == selected_id
            )

            batch_winners.append(selected)

    if not batch_winners:
        return {
            "candidate": None,
            "total_cost": total_cost,
        }

    final_result = select_candidate(
        state,
        batch_winners,
        api_key,
        instructions,
    )

    total_cost += final_result["cost"]

    if final_result["choice"] == "none":
        return {
            "candidate": None,
            "total_cost": total_cost,
        }

    selected_id = int(
        final_result["choice"].replace("agos_", "")
    )

    selected_rows = catalogue[
        catalogue["id"] == selected_id
    ]

    if selected_rows.empty:
        raise ValueError(
            f"Selected catalogue ID {selected_id} not found."
        )

    selected = selected_rows.iloc[0]

    return {
        "candidate": {
            "id": int(selected["id"]),
            "name": selected["name"],
        },
        "total_cost": total_cost,
    }


# ==========================================================
# PHASE A: EXACT / EQUIVALENT CANDIDATE DISCOVERY
# ==========================================================

EXACT_EQUIVALENT_INSTRUCTIONS = (
    "Find the best A-GOS catalogue ingredient that is an "
    "EXACT MATCH or EQUIVALENT NAME for the supplied ingredient. "
    "This is ingredient-name identification only. Do not select "
    "a different ingredient merely because it could be used as "
    "a substitute. Do not make recipe-contextual substitution "
    "decisions at this stage. Select none if no exact or "
    "equivalent-name candidate exists."
)


def discover_candidate(
    normalized_ingredient,
    catalogue,
    api_key,
):
    """Discover an exact/equivalent candidate for one ingredient."""

    state = {
        "normalized_ingredient": normalized_ingredient,
    }

    result = search_catalogue(
        state,
        catalogue,
        api_key,
        EXACT_EQUIVALENT_INSTRUCTIONS,
    )

    return {
        "candidate": result["candidate"],
        "discovery_cost": result["total_cost"],
    }


# ==========================================================
# CANDIDATE CACHE
# ==========================================================

def load_candidate_cache():
    """Load previous candidate discoveries."""

    if not CANDIDATE_CACHE_PATH.exists():
        return {}

    cache_df = pd.read_csv(CANDIDATE_CACHE_PATH)

    cache = {}

    for _, row in cache_df.iterrows():

        candidate_id = pd.to_numeric(
            row.get("candidate_id"),
            errors="coerce",
        )

        if pd.isna(candidate_id):
            candidate = None
        else:
            candidate = {
                "id": int(candidate_id),
                "name": row["candidate_name"],
            }

        discovery_cost = pd.to_numeric(
            row.get("discovery_cost", 0),
            errors="coerce",
        )

        if pd.isna(discovery_cost):
            discovery_cost = 0.0

        cache[row["normalized_ingredient"]] = {
            "candidate": candidate,
            "discovery_cost": float(discovery_cost),
        }

    return cache


def save_candidate_cache(cache):
    """Save candidate discoveries."""

    records = []

    for name, result in cache.items():

        candidate = result["candidate"]

        records.append({
            "normalized_ingredient": name,
            "candidate_id": (
                candidate["id"] if candidate else None
            ),
            "candidate_name": (
                candidate["name"] if candidate else None
            ),
            "discovery_cost": result["discovery_cost"],
        })

    pd.DataFrame(records).to_csv(
        CANDIDATE_CACHE_PATH,
        index=False,
    )


def build_candidate_cache(
    ingredients,
    catalogue,
    api_key,
):
    """Discover candidates once per unique normalized ingredient."""

    unique_names = sorted({
        normalize_ingredient_name(value)
        for value in ingredients["ingredient"].dropna()
        if normalize_ingredient_name(value) != ""
        and normalize_ingredient_name(value) != "water"
    })

    cache = load_candidate_cache()

    missing = [
        name for name in unique_names
        if name not in cache
    ]

    print("\nPHASE A: CANDIDATE DISCOVERY")
    print("Unique ingredients:", len(unique_names))
    print("Cached discoveries:", len(cache))
    print("New discoveries:", len(missing))

    completed = 0

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        futures = {
            executor.submit(
                discover_candidate,
                name,
                catalogue,
                api_key,
            ): name
            for name in missing
        }

        for future in as_completed(futures):

            name = futures[future]
            result = future.result()

            cache[name] = result

            completed += 1

            save_candidate_cache(cache)

            candidate = result["candidate"]

            print(
                f"[Discovery {completed}/{len(missing)}] "
                f"{name} -> "
                f"{candidate['name'] if candidate else 'No candidate'}"
            )

    return cache


# ==========================================================
# PHASE B: RECIPE-CONTEXTUAL CLASSIFICATION
# ==========================================================

def classify_candidate(
    context,
    target,
    candidate,
    api_key,
):
    """Classify a candidate using complete recipe context."""

    payload = {
        "model": MODEL,
        "state": {
            **context,
            "original_ingredient_line": target[
                "original_ingredient"
            ],
            "parsed_ingredient": target["ingredient"],
            "agos_candidate": candidate,
        },
        "questions": {
            "match_type": {
                "type": "choice",
                "instructions": (
                    "Classify the relationship between the original "
                    "recipe ingredient and the selected A-GOS candidate. "
                    "Evaluate the candidate in the context of the full "
                    "recipe and directions. Select exactly one label."
                ),
                "criteria": {
                    "Exact Match": (
                        "Both names identify the same ingredient "
                        "without a meaningful naming difference."
                    ),
                    "Equivalent Name": (
                        "Both names identify the same ingredient "
                        "under different naming conventions."
                    ),
                    "Acceptable Substitute": (
                        "They are different ingredients, but the "
                        "catalogue ingredient can replace the original "
                        "in this particular recipe."
                    ),
                    "No Match": (
                        "The candidate is not a suitable match or "
                        "substitute in this recipe."
                    ),
                },
            }
        },
    }

    result = call_jev(payload, api_key)

    match_type = result["answers"]["match_type"]["choice"]

    if match_type not in VALID_MATCH_TYPES:
        raise ValueError(
            f"Unexpected JEV match classification: {match_type}"
        )

    return {
        "match_type": match_type,
        "cost": get_api_cost(result),
    }


CONTEXTUAL_SUBSTITUTE_INSTRUCTIONS = (
    "Find the best A-GOS catalogue ingredient that can function "
    "as an ACCEPTABLE SUBSTITUTE for the target ingredient in "
    "this specific recipe. Use the recipe title, culture, category, "
    "directions, original ingredient line, parsed ingredient and "
    "complete recipe ingredient list. Consider culinary function, "
    "not just name similarity. Do not select an unrelated ingredient. "
    "Select none if no suitable substitute exists."
)


def find_contextual_substitute(
    context,
    target,
    catalogue,
    api_key,
    excluded_ids=None,
):
    """Search the catalogue for a recipe-specific substitute."""

    excluded_ids = excluded_ids or set()

    available_catalogue = catalogue[
        ~catalogue["id"].isin(excluded_ids)
    ]

    state = {
        **context,
        "original_ingredient_line": target[
            "original_ingredient"
        ],
        "parsed_ingredient": target["ingredient"],
    }

    return search_catalogue(
        state,
        available_catalogue,
        api_key,
        CONTEXTUAL_SUBSTITUTE_INSTRUCTIONS,
    )


# ==========================================================
# MATCH ONE INGREDIENT
# ==========================================================

def match_one_ingredient(
    context,
    target,
    candidate_cache,
    catalogue,
    api_key,
):
    """Match one ingredient using the two-phase process."""

    # Project-specific deterministic water mapping.
    water_result = get_water_mapping(
        target["ingredient"],
        catalogue,
    )

    if water_result is not None:
        return water_result

    normalized_name = normalize_ingredient_name(
        target["ingredient"]
    )

    cached_result = candidate_cache.get(normalized_name)

    candidate = (
        cached_result["candidate"]
        if cached_result
        else None
    )

    total_cost = 0.0
    excluded_ids = set()

    # First classify the exact/equivalent candidate.
    if candidate:

        classification = classify_candidate(
            context,
            target,
            candidate,
            api_key,
        )

        total_cost += classification["cost"]
        excluded_ids.add(candidate["id"])

        if classification["match_type"] != "No Match":

            return {
                "agos_ingredient_id": candidate["id"],
                "agos_ingredient_name": candidate["name"],
                "match_type": classification["match_type"],
                "matching_status": "COMPLETED",
                "api_cost": total_cost,
            }

    # No candidate, or the candidate was classified No Match.
    # Search for a contextual substitute.
    substitute_result = find_contextual_substitute(
        context,
        target,
        catalogue,
        api_key,
        excluded_ids=excluded_ids,
    )

    total_cost += substitute_result["total_cost"]

    substitute = substitute_result["candidate"]

    if substitute is None:

        return {
            "agos_ingredient_id": None,
            "agos_ingredient_name": None,
            "match_type": "No Match",
            "matching_status": "COMPLETED",
            "api_cost": total_cost,
        }

    # Independently validate the proposed substitute.
    classification = classify_candidate(
        context,
        target,
        substitute,
        api_key,
    )

    total_cost += classification["cost"]

    if classification["match_type"] == "No Match":

        return {
            "agos_ingredient_id": None,
            "agos_ingredient_name": None,
            "match_type": "No Match",
            "matching_status": "COMPLETED",
            "api_cost": total_cost,
        }

    return {
        "agos_ingredient_id": substitute["id"],
        "agos_ingredient_name": substitute["name"],
        "match_type": classification["match_type"],
        "matching_status": "COMPLETED",
        "api_cost": total_cost,
    }


# ==========================================================
# MAPPING CHECKPOINT
# ==========================================================

def load_mapping_checkpoint():
    """Load completed ingredient mappings."""

    if not CHECKPOINT_PATH.exists():
        return [], set()

    checkpoint = pd.read_csv(CHECKPOINT_PATH)

    if checkpoint.empty:
        return [], set()

    required_columns = {
        "_source_row",
        "agos_ingredient_id",
        "agos_ingredient_name",
        "match_type",
        "matching_status",
        "api_cost",
    }

    if not required_columns.issubset(checkpoint.columns):
        raise ValueError(
            "Mapping checkpoint has an unexpected column structure."
        )

    completed = checkpoint[
        checkpoint["matching_status"] == "COMPLETED"
    ]

    results = completed.to_dict("records")

    completed_rows = set(
        completed["_source_row"].astype(int)
    )

    print(
        "Completed records recovered from checkpoint:",
        len(completed_rows),
    )

    return results, completed_rows


def save_mapping_checkpoint(results):
    """Save completed mappings."""

    pd.DataFrame(results).to_csv(
        CHECKPOINT_PATH,
        index=False,
    )


# ==========================================================
# MAIN M15 FUNCTION
# ==========================================================

def match_ora_ingredients():
    """Run M15: ORA Ingredient Catalogue Matching."""

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY not found in environment."
        )

    (
        recipes,
        ingredients,
        eligible,
        skipped,
        catalogue,
    ) = load_inputs()

    print("\nM15 INPUT SUMMARY")
    print("Recipes:", len(recipes))
    print("Original ingredient records:", len(ingredients))
    print("Eligible ingredient records:", len(eligible))
    print("Skipped FAILED parsing records:", len(skipped))
    print("Catalogue entries:", len(catalogue))

    log_pipeline(
        "M15 Ingredient Catalogue Matching",
        "Decision",
        (
            "Matching eligible ORA ingredients against the complete "
            "A-GOS catalogue using exact/equivalent candidate discovery "
            "followed by recipe-contextual classification and substitute "
            "validation. Only records with llm_status = FAILED are "
            "excluded from matching. Original ingredient records, "
            "classification fields and recipe directions remain unchanged."
        ),
    )

    # Recipe lookup.
    recipe_lookup = {
        row["recipe_id"]: row
        for _, row in recipes.iterrows()
    }

    # ------------------------------------------------------
    # PHASE A
    # ------------------------------------------------------

    candidate_cache = build_candidate_cache(
        eligible,
        catalogue,
        api_key,
    )

    discovery_cost = sum(
        float(result.get("discovery_cost", 0) or 0)
        for result in candidate_cache.values()
    )

    # ------------------------------------------------------
    # PHASE B
    # ------------------------------------------------------

    print("\nPHASE B: RECIPE-CONTEXTUAL MATCHING")

    results, completed_rows = load_mapping_checkpoint()

    # A checkpoint must not contain rows outside the eligible input.
    eligible_source_rows = set(
        eligible["_source_row"].astype(int)
    )

    unexpected_checkpoint_rows = (
        completed_rows - eligible_source_rows
    )

    if unexpected_checkpoint_rows:
        raise ValueError(
            "Mapping checkpoint contains source rows that are not "
            "eligible for matching. Review or remove the checkpoint."
        )

    pending_tasks = []

    for _, target_row in eligible.iterrows():

        source_row = int(target_row["_source_row"])

        if source_row in completed_rows:
            continue

        recipe_id = target_row["recipe_id"]

        if recipe_id not in recipe_lookup:
            raise ValueError(
                f"Recipe ID {recipe_id} was not found."
            )

        recipe = recipe_lookup[recipe_id]

        # Use the complete recipe ingredient list, including records
        # that are excluded from matching because parsing failed.
        recipe_ingredients = ingredients[
            ingredients["recipe_id"] == recipe_id
        ]

        context = build_recipe_context(
            recipe,
            recipe_ingredients,
        )

        pending_tasks.append((
            source_row,
            target_row.to_dict(),
            context,
        ))

    print("Remaining eligible records:", len(pending_tasks))

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        futures = {}

        for source_row, target, context in pending_tasks:

            future = executor.submit(
                match_one_ingredient,
                context,
                target,
                candidate_cache,
                catalogue,
                api_key,
            )

            futures[future] = (
                source_row,
                target,
            )

        for future in as_completed(futures):

            source_row, target = futures[future]

            # API or processing errors raise here.
            # They must not be converted into No Match.
            result = future.result()

            record = {
                "_source_row": source_row,
                "agos_ingredient_id": result[
                    "agos_ingredient_id"
                ],
                "agos_ingredient_name": result[
                    "agos_ingredient_name"
                ],
                "match_type": result["match_type"],
                "matching_status": result["matching_status"],
                "api_cost": result.get("api_cost", 0.0),
            }

            results.append(record)
            completed_rows.add(source_row)

            save_mapping_checkpoint(results)

            print(
                f"[{len(completed_rows)}/{len(eligible)}] "
                f"Recipe {target['recipe_id']} | "
                f"{target['original_ingredient']} | "
                f"{result['match_type']}"
            )

    # ------------------------------------------------------
    # OUTPUT VALIDATION
    # ------------------------------------------------------

    if completed_rows != eligible_source_rows:
        raise RuntimeError(
            "M15 incomplete: not all eligible ingredient records "
            "were matched."
        )

    mapping_df = pd.DataFrame(results)

    mapping_df = mapping_df.drop_duplicates(
        subset=["_source_row"],
        keep="last",
    )

    mapping_df = mapping_df.sort_values(
        "_source_row"
    )

    if len(mapping_df) != len(eligible):
        raise RuntimeError(
            "M15 validation failed: mapping row count differs "
            "from eligible input row count."
        )

    if not (
        mapping_df["matching_status"] == "COMPLETED"
    ).all():
        raise RuntimeError(
            "M15 validation failed: unresolved matching records."
        )

    # Join matching results back to ALL original M14 records.
    mapping_columns = [
        "_source_row",
        "agos_ingredient_id",
        "agos_ingredient_name",
        "match_type",
        "matching_status",
    ]

    final_df = ingredients.merge(
        mapping_df[mapping_columns],
        on="_source_row",
        how="left",
        validate="one_to_one",
    )

    # Mark the failed parsing record without attempting a match.
    failed_mask = (
        final_df["llm_status"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
        .eq("FAILED")
    )

    final_df.loc[
        failed_mask,
        "matching_status",
    ] = "SKIPPED_FAILED"

    # Failed parsing records must not receive catalogue matches.
    if final_df.loc[
        failed_mask,
        "agos_ingredient_id",
    ].notna().any():
        raise RuntimeError(
            "Failed parsing records must not have A-GOS ingredient IDs."
        )

    if final_df.loc[
        failed_mask,
        "agos_ingredient_name",
    ].notna().any():
        raise RuntimeError(
            "Failed parsing records must not have A-GOS ingredient names."
        )

    if final_df.loc[
        failed_mask,
        "match_type",
    ].notna().any():
        raise RuntimeError(
            "Failed parsing records must not have a match type."
        )

    # Preserve the catalogue ID as a nullable integer.
    final_df["agos_ingredient_id"] = pd.to_numeric(
        final_df["agos_ingredient_id"],
        errors="coerce",
    ).astype("Int64")

    # Remove the internal row identifier.
    final_df = final_df.drop(
        columns=["_source_row"]
    )

    # Confirm No Match records have no catalogue ID or name.
    no_match = final_df["match_type"] == "No Match"

    if final_df.loc[
        no_match,
        "agos_ingredient_id",
    ].notna().any():
        raise RuntimeError(
            "No Match records must not contain A-GOS IDs."
        )

    if final_df.loc[
        no_match,
        "agos_ingredient_name",
    ].notna().any():
        raise RuntimeError(
            "No Match records must not contain A-GOS names."
        )

    # Confirm all matched IDs are integers.
    matched = final_df["agos_ingredient_id"].notna()

    if not final_df.loc[
        matched,
        "agos_ingredient_id",
    ].apply(lambda value: float(value).is_integer()).all():
        raise RuntimeError(
            "Invalid non-integer A-GOS ingredient ID detected."
        )

    # Confirm output row count and status counts.
    if len(final_df) != len(ingredients):
        raise RuntimeError(
            "M15 validation failed: output row count differs "
            "from original M14 input."
        )

    if (
        final_df["matching_status"] == "COMPLETED"
    ).sum() != len(eligible):
        raise RuntimeError(
            "M15 validation failed: eligible completion count "
            "does not match input."
        )

    if (
        final_df["matching_status"] == "SKIPPED_FAILED"
    ).sum() != len(skipped):
        raise RuntimeError(
            "M15 validation failed: skipped parsing count "
            "does not match input."
        )

    # Only the four agreed matching columns are appended.
    expected_new_columns = [
        "agos_ingredient_id",
        "agos_ingredient_name",
        "match_type",
        "matching_status",
    ]

    if final_df.columns[-4:].tolist() != expected_new_columns:
        raise RuntimeError(
            "Unexpected output column structure."
        )

    # Preserve original ingredient descriptions exactly.
    original_descriptions = (
        ingredients["original_ingredient"]
        .reset_index(drop=True)
    )

    final_descriptions = (
        final_df["original_ingredient"]
        .reset_index(drop=True)
    )

    if not original_descriptions.equals(final_descriptions):
        raise RuntimeError(
            "Original ingredient descriptions were modified."
        )

    # Preserve M14 classification flags.
    for column in ["is_substitutable", "is_omittable"]:

        original_values = (
            ingredients[column]
            .reset_index(drop=True)
        )

        final_values = (
            final_df[column]
            .reset_index(drop=True)
        )

        if not original_values.equals(final_values):
            raise RuntimeError(
                f"Original classification field '{column}' was modified."
            )

    final_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # ------------------------------------------------------
    # SUMMARY AND LOGGING
    # ------------------------------------------------------

    contextual_cost = sum(
        float(row.get("api_cost", 0) or 0)
        for row in results
    )

    total_api_cost = discovery_cost + contextual_cost

    match_counts = final_df["match_type"].value_counts()

    status_counts = final_df["matching_status"].value_counts()

    print("\n" + "=" * 55)
    print("M15 COMPLETED")
    print("=" * 55)

    print("Original ingredient records:", len(ingredients))
    print("Eligible ingredient records:", len(eligible))
    print(
        "Successfully matched:",
        int(
            (final_df["matching_status"] == "COMPLETED").sum()
        ),
    )
    print(
        "Skipped FAILED parsing records:",
        int(
            (final_df["matching_status"] == "SKIPPED_FAILED").sum()
        ),
    )
    print("Final output records:", len(final_df))

    print("\nMatching status:")
    for status, count in status_counts.items():
        print(f"{status}: {count}")

    print("\nMatching outcomes:")
    for match_type in [
        "Exact Match",
        "Equivalent Name",
        "Acceptable Substitute",
        "No Match",
    ]:
        print(
            f"{match_type}: "
            f"{int(match_counts.get(match_type, 0))}"
        )

    print(
        "\nMatched catalogue IDs:",
        int(final_df["agos_ingredient_id"].notna().sum()),
    )

    print(
        "Unmatched ingredients:",
        int(no_match.sum()),
    )

    print(
        "Candidate discovery API cost:",
        round(discovery_cost, 6),
    )

    print(
        "Contextual matching API cost:",
        round(contextual_cost, 6),
    )

    print(
        "Total API cost:",
        round(total_api_cost, 6),
    )

    print("Output:", OUTPUT_PATH)

    log_pipeline(
        "Ingredient Catalogue Matching",
        "Decision",
        (
            f"Completed matching {len(eligible)} eligible ORA ingredient "
            f"records. Exact: {int(match_counts.get('Exact Match', 0))}; "
            f"Equivalent: {int(match_counts.get('Equivalent Name', 0))}; "
            f"Acceptable Substitute: "
            f"{int(match_counts.get('Acceptable Substitute', 0))}; "
            f"No Match: {int(match_counts.get('No Match', 0))}. "
            f"Skipped FAILED parsing records: {len(skipped)}. "
            f"Aggregate API cost: ${total_api_cost:.6f}. "
            f"Output: {OUTPUT_PATH}."
        ),
    )

    log_pipeline(
        "Ingredient Catalogue Matching",
        "Review",
        (
            "Recipe ingredient 'water' is mapped deterministically "
            f"to A-GOS Mineral Water ID {WATER_INGREDIENT_ID} "
            "as an Equivalent Name. This rule applies only to the "
            "exact normalized parsed ingredient 'water'. "
            "Records with llm_status = FAILED are retained in the "
            "output but excluded from catalogue matching."
        ),
    )

    return final_df
