
import hashlib
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from config import PROJECT_ROOT, HF_PROCESSED_DIR
from src.utils.pipeline_logger import log_pipeline


# ============================================================
# CONFIGURATION
# ============================================================

RECIPE_FILE = HF_PROCESSED_DIR / "hf_recipes_4.csv"
INGREDIENT_FILE = HF_PROCESSED_DIR / "hf_ingredients_7.csv"

ADAPTATION_LOG_FILE = HF_PROCESSED_DIR / "hf_recipe_adaptation_log_8.csv"
ADAPTED_RECIPES_FILE = HF_PROCESSED_DIR / "hf_recipes_adapted_8.csv"
EXCLUSIONS_FILE = HF_PROCESSED_DIR / "hf_recipe_exclusions_8.csv"

CHECKPOINT_FILE = HF_PROCESSED_DIR / "hf_recipe_adaptation_checkpoint_8.csv"

load_dotenv(PROJECT_ROOT / ".env")

MODEL = "openai/gpt-4.1-mini"

MAX_WORKERS = 2
MAX_RETRIES = 3
MAX_TOKENS = 4000
REQUEST_TIMEOUT = 120


# ============================================================
# HELPERS
# ============================================================

def is_missing(value):
    if value is None:
        return True

    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def safe_text(value):
    return "" if is_missing(value) else str(value).strip()


def safe_float(value):
    if is_missing(value):
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def format_quantity(value):
    if value is None:
        return None

    number = float(value)

    if number.is_integer():
        return str(int(number))

    return f"{number:g}"


def ingredient_line(quantity, unit, ingredient, preparation=""):
    """Build an adapted ingredient line."""

    parts = []

    quantity_text = format_quantity(quantity)

    if quantity_text:
        parts.append(quantity_text)

    if unit and quantity_text:
        parts.append(str(unit).strip())

    parts.append(str(ingredient).strip())

    if preparation:
        parts.append(str(preparation).strip())

    return " ".join(part for part in parts if part)


def atomic_write_csv(dataframe, destination):
    """Write CSV atomically."""

    temporary = destination.with_suffix(
        destination.suffix + ".tmp"
    )

    dataframe.to_csv(
        temporary,
        index=False,
        encoding="utf-8-sig",
    )

    os.replace(temporary, destination)


def normalize_yes_no(value, column):
    value = safe_text(value).casefold()

    if value == "yes":
        return "Yes"

    if value == "no":
        return "No"

    raise ValueError(
        f"Invalid value in {column}: {value!r}. "
        "Expected Yes or No."
    )


def recipe_signature(recipe, ingredient_rows):
    """Identify the exact input data used for a recipe result."""

    payload = {
        "recipe_id": str(recipe["recipe_id"]),
        "title": safe_text(recipe.get("title")),
        "directions": safe_text(recipe.get("directions")),
        "ingredients": [
            {
                "ingredient_index": int(row["ingredient_index"]),
                "original_ingredient": safe_text(
                    row.get("original_ingredient")
                ),
                "ingredient": safe_text(row.get("ingredient")),
                "quantity": safe_float(row.get("quantity")),
                "unit": safe_text(row.get("unit")),
                "preparation": safe_text(row.get("preparation")),
                "is_omittable": safe_text(
                    row.get("is_omittable")
                ),
                "agos_ingredient_id": (
                    None
                    if is_missing(row.get("agos_ingredient_id"))
                    else int(row["agos_ingredient_id"])
                ),
                "agos_ingredient_name": safe_text(
                    row.get("agos_ingredient_name")
                ),
                "match_type": safe_text(row.get("match_type")),
                "matching_status": safe_text(
                    row.get("matching_status")
                ),
            }
            for row in ingredient_rows
        ],
    }

    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def get_exclusion_details(ingredient_rows):
    """
    Determine recipe exclusion using the following priority:

    1. SKIPPED ingredient -> UNRESOLVED_INGREDIENT
    2. No Match + is_omittable No -> NO_MATCH_NOT_OMITTABLE
    """

    skipped = [
        row for row in ingredient_rows
        if row["matching_status"] == "SKIPPED"
    ]

    if skipped:
        reasons = [
            (
                f"{safe_text(row['original_ingredient'])} "
                "could not be processed during M09 ingredient matching."
            )
            for row in skipped
        ]

        return {
            "excluded": True,
            "exclusion_reason_code": "UNRESOLVED_INGREDIENT",
            "exclusion_reason": " ".join(reasons),
            "excluded_ingredients": [
                safe_text(row["original_ingredient"])
                for row in skipped
            ],
            "trigger_rows": skipped,
        }

    unmatched_non_removable = [
        row for row in ingredient_rows
        if (
            row["matching_status"] == "COMPLETED"
            and row["match_type"] == "No Match"
            and row["is_omittable"] == "No"
        )
    ]

    if unmatched_non_removable:
        reasons = [
            (
                f"{safe_text(row['original_ingredient'])} "
                "has no A-GOS catalogue match and cannot be omitted."
            )
            for row in unmatched_non_removable
        ]

        return {
            "excluded": True,
            "exclusion_reason_code": "NO_MATCH_NOT_OMITTABLE",
            "exclusion_reason": " ".join(reasons),
            "excluded_ingredients": [
                safe_text(row["original_ingredient"])
                for row in unmatched_non_removable
            ],
            "trigger_rows": unmatched_non_removable,
        }

    return {
        "excluded": False,
        "exclusion_reason_code": None,
        "exclusion_reason": None,
        "excluded_ingredients": [],
        "trigger_rows": [],
    }


# ============================================================
# INPUT LOADING AND VALIDATION
# ============================================================

def load_inputs():

    if not RECIPE_FILE.exists():
        raise FileNotFoundError(
            f"Recipe input not found: {RECIPE_FILE}"
        )

    if not INGREDIENT_FILE.exists():
        raise FileNotFoundError(
            f"Ingredient input not found: {INGREDIENT_FILE}"
        )

    recipes = pd.read_csv(RECIPE_FILE)
    ingredients = pd.read_csv(INGREDIENT_FILE)

    recipe_required = {
        "recipe_id",
        "title",
        "ingredients",
        "directions",
    }

    ingredient_required = {
        "recipe_id",
        "ingredient_index",
        "original_ingredient",
        "quantity",
        "unit",
        "ingredient",
        "preparation",
        "is_omittable",
        "agos_ingredient_id",
        "agos_ingredient_name",
        "match_type",
        "matching_status",
    }

    missing_recipe = recipe_required - set(recipes.columns)
    missing_ingredient = ingredient_required - set(
        ingredients.columns
    )

    if missing_recipe:
        raise ValueError(
            "Recipe file is missing columns: "
            + ", ".join(sorted(missing_recipe))
        )

    if missing_ingredient:
        raise ValueError(
            "Ingredient file is missing columns: "
            + ", ".join(sorted(missing_ingredient))
        )

    if recipes["recipe_id"].isna().any():
        raise ValueError("Recipe file contains missing recipe IDs.")

    if ingredients["recipe_id"].isna().any():
        raise ValueError("Ingredient file contains missing recipe IDs.")

    if recipes["recipe_id"].duplicated().any():
        raise ValueError("Recipe file contains duplicate recipe IDs.")

    for dataframe, label in [
        (recipes, "Recipe"),
        (ingredients, "Ingredient"),
    ]:
        numeric_ids = pd.to_numeric(
            dataframe["recipe_id"],
            errors="coerce",
        )

        if numeric_ids.isna().any():
            raise ValueError(
                f"{label} file contains non-numeric recipe IDs."
            )

        if (numeric_ids % 1 != 0).any():
            raise ValueError(
                f"{label} file contains non-integer recipe IDs."
            )

        dataframe["recipe_id"] = numeric_ids.astype("int64")

    numeric_indexes = pd.to_numeric(
        ingredients["ingredient_index"],
        errors="coerce",
    )

    if numeric_indexes.isna().any():
        raise ValueError("Invalid ingredient_index values.")

    if (numeric_indexes % 1 != 0).any():
        raise ValueError("Ingredient indexes must be integers.")

    ingredients["ingredient_index"] = (
        numeric_indexes.astype("int64")
    )

    if ingredients.duplicated(
        subset=["recipe_id", "ingredient_index"]
    ).any():
        raise ValueError(
            "Duplicate ingredient indexes exist within recipes."
        )

    numeric_catalogue_ids = pd.to_numeric(
        ingredients["agos_ingredient_id"],
        errors="coerce",
    )

    non_integer_ids = (
        numeric_catalogue_ids.notna()
        & (numeric_catalogue_ids % 1 != 0)
    )

    if non_integer_ids.any():
        raise ValueError(
            "A-GOS ingredient IDs contain non-integer values."
        )

    ingredients["agos_ingredient_id"] = (
        numeric_catalogue_ids.astype("Int64")
    )

    ingredients["is_omittable"] = ingredients[
        "is_omittable"
    ].apply(
        lambda value: normalize_yes_no(
            value,
            "is_omittable",
        )
    )

    # Normalize M09 matching status.
    ingredients["matching_status"] = (
        ingredients["matching_status"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    valid_statuses = {"COMPLETED", "SKIPPED"}

    invalid_statuses = (
        set(ingredients["matching_status"].unique())
        - valid_statuses
    )

    if invalid_statuses:
        raise ValueError(
            "Unexpected matching_status values: "
            + ", ".join(sorted(invalid_statuses))
        )

    completed = ingredients["matching_status"] == "COMPLETED"
    skipped = ingredients["matching_status"] == "SKIPPED"

    valid_match_types = {
        "Exact Match",
        "Equivalent Name",
        "Acceptable Substitute",
        "No Match",
    }

    completed_types = set(
        ingredients.loc[completed, "match_type"].dropna().unique()
    )

    invalid_types = completed_types - valid_match_types

    if invalid_types:
        raise ValueError(
            "Unexpected match_type values in completed records: "
            + ", ".join(sorted(invalid_types))
        )

    if ingredients.loc[completed, "match_type"].isna().any():
        raise ValueError(
            "Some completed ingredients have missing match_type."
        )

    # Skipped rows must not have a catalogue mapping.
    if ingredients.loc[
        skipped, "agos_ingredient_id"
    ].notna().any():
        raise ValueError(
            "A skipped ingredient unexpectedly has an A-GOS ID."
        )

    if ingredients.loc[
        skipped, "agos_ingredient_name"
    ].fillna("").str.strip().ne("").any():
        raise ValueError(
            "A skipped ingredient unexpectedly has an A-GOS name."
        )

    if "api_cost" in ingredients.columns:
        skipped_costs = pd.to_numeric(
            ingredients.loc[skipped, "api_cost"],
            errors="coerce",
        )

        invalid_skipped_costs = (
            skipped_costs.notna()
            & (skipped_costs != 0)
        )

        if invalid_skipped_costs.any():
            raise ValueError(
                "Skipped ingredients unexpectedly have non-zero API cost."
            )

    completed_no_match = (
        completed
        & (ingredients["match_type"] == "No Match")
    )

    completed_matched = (
        completed
        & (ingredients["match_type"] != "No Match")
    )

    if ingredients.loc[
        completed_no_match, "agos_ingredient_id"
    ].notna().any():
        raise ValueError(
            "A completed No Match ingredient unexpectedly has an A-GOS ID."
        )

    if ingredients.loc[
        completed_no_match, "agos_ingredient_name"
    ].fillna("").str.strip().ne("").any():
        raise ValueError(
            "A completed No Match ingredient unexpectedly has an A-GOS name."
        )

    if ingredients.loc[
        completed_matched, "agos_ingredient_id"
    ].isna().any():
        raise ValueError(
            "A completed matched ingredient is missing its A-GOS ID."
        )

    if ingredients.loc[
        completed_matched, "agos_ingredient_name"
    ].fillna("").str.strip().eq("").any():
        raise ValueError(
            "A completed matched ingredient is missing its A-GOS name."
        )

    recipe_ids = set(recipes["recipe_id"])
    ingredient_recipe_ids = set(ingredients["recipe_id"])

    missing_recipes = ingredient_recipe_ids - recipe_ids
    recipes_without_ingredients = recipe_ids - ingredient_recipe_ids

    if missing_recipes:
        raise ValueError(
            "Ingredient records reference recipe IDs absent from "
            "hf_recipes_5.csv: "
            + ", ".join(map(str, sorted(missing_recipes)))
        )

    if recipes_without_ingredients:
        raise ValueError(
            "Recipes without ingredient records: "
            + ", ".join(
                map(str, sorted(recipes_without_ingredients))
            )
        )

    ingredients = ingredients.sort_values(
        ["recipe_id", "ingredient_index"],
        kind="stable",
    )

    print("\nM09 INPUT VALIDATION")
    print(f"Completed ingredients: {int(completed.sum())}")
    print(f"Skipped ingredients: {int(skipped.sum())}")
    print(
        "Recipes containing skipped ingredients: "
        f"{ingredients.loc[skipped, 'recipe_id'].nunique()}"
    )

    return recipes, ingredients


# ============================================================
# RECIPE ADAPTATION PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are a professional culinary recipe adaptation assistant.

Python has already determined recipe eligibility and approved
all ingredient matching decisions.

You must not:
- Reconsider recipe inclusion or exclusion.
- Perform new ingredient catalogue matching.
- Change an approved A-GOS replacement.
- Introduce new ingredients.
- Restore an ingredient that Python has instructed you to omit.
- Invent cooking temperatures, cooking times, quantities, or methods.

You will receive:
1. The recipe title.
2. The original cooking directions.
3. The complete original ingredient list.
4. A list of specific ingredient adaptations required by Python.

SUBSTITUTE:
- Use exactly the approved A-GOS replacement.
- Select a sensible quantity and unit based on the original
  amount and culinary context.
- Do not invent unsupported or falsely precise quantities.
- If no defensible quantity can be determined, return null
  for replacement_quantity and replacement_unit.
- Do not change the approved replacement name.

OMIT:
- Remove the specified ingredient completely.
- Remove or revise directions that depend exclusively on it.
- Do not introduce a replacement.

DIRECTIONS:
- Return the complete revised cooking directions.
- Preserve the original cooking sequence wherever possible.
- Preserve unrelated preparation instructions.
- Update instructions only where substitutions or omissions
  require a change.
- Use the approved replacement name when referring to it.
- Do not refer to omitted ingredients.
- Do not introduce ingredients outside the retained ingredient
  list and approved replacements.
- Do not change unrelated temperatures or cooking times.

If no meaningful change to the directions is necessary,
return the original directions unchanged.

Return every requested adaptation exactly once.

Return valid JSON only, without Markdown fences.

Required JSON structure:

{
  "recipe_id": 444,
  "adaptations": [
    {
      "ingredient_index": 1,
      "action": "SUBSTITUTE",
      "replacement_quantity": 2,
      "replacement_unit": "tablespoons",
      "adaptation_reason": "Brief explanation."
    },
    {
      "ingredient_index": 2,
      "action": "OMIT",
      "replacement_quantity": null,
      "replacement_unit": null,
      "adaptation_reason": "Brief explanation."
    }
  ],
  "adapted_directions": "Complete revised cooking directions."
}
"""


def build_user_prompt(recipe, all_ingredient_rows, required_rows):

    complete_ingredients = []

    for row in all_ingredient_rows:
        complete_ingredients.append({
            "ingredient_index": int(row["ingredient_index"]),
            "original_ingredient": safe_text(
                row["original_ingredient"]
            ),
            "parsed_ingredient": safe_text(row["ingredient"]),
            "quantity": safe_float(row.get("quantity")),
            "unit": safe_text(row.get("unit")),
            "preparation": safe_text(row.get("preparation")),
            "match_type": safe_text(row.get("match_type")),
            "agos_ingredient_name": safe_text(
                row.get("agos_ingredient_name")
            ),
        })

    required_adaptations = []

    for row in required_rows:
        index = int(row["ingredient_index"])

        if row["match_type"] == "Acceptable Substitute":
            required_adaptations.append({
                "ingredient_index": index,
                "action": "SUBSTITUTE",
                "original_ingredient": safe_text(
                    row["original_ingredient"]
                ),
                "original_quantity": safe_float(
                    row.get("quantity")
                ),
                "original_unit": safe_text(row.get("unit")),
                "preparation": safe_text(
                    row.get("preparation")
                ),
                "approved_replacement": safe_text(
                    row.get("agos_ingredient_name")
                ),
                "approved_replacement_id": int(
                    row["agos_ingredient_id"]
                ),
            })

        elif (
            row["match_type"] == "No Match"
            and row["is_omittable"] == "Yes"
        ):
            required_adaptations.append({
                "ingredient_index": index,
                "action": "OMIT",
                "original_ingredient": safe_text(
                    row["original_ingredient"]
                ),
                "original_quantity": safe_float(
                    row.get("quantity")
                ),
                "original_unit": safe_text(row.get("unit")),
                "preparation": safe_text(
                    row.get("preparation")
                ),
            })

    request_data = {
        "recipe_id": int(recipe["recipe_id"]),
        "title": safe_text(recipe.get("title")),
        "original_directions": safe_text(
            recipe.get("directions")
        ),
        "complete_original_ingredients": complete_ingredients,
        "required_adaptations": required_adaptations,
    }

    return json.dumps(
        request_data,
        ensure_ascii=False,
    )


# ============================================================
# MODEL RESPONSE PARSING
# ============================================================

def parse_model_response(content):

    if not isinstance(content, str) or not content.strip():
        raise ValueError("The model returned an empty response.")

    raw = content.strip()

    if raw.startswith("```"):
        raw = re.sub(
            r"^```(?:json)?\s*",
            "",
            raw,
            flags=re.IGNORECASE,
        )
        raw = re.sub(r"\s*```$", "", raw)

    def decode_json(value):
        try:
            return json.loads(value)

        except json.JSONDecodeError:
            start = value.find("{")
            end = value.rfind("}")

            if start < 0 or end <= start:
                raise

            return json.loads(value[start:end + 1])

    try:
        parsed = decode_json(raw)

    except json.JSONDecodeError as error:
        raise ValueError(
            "Model response was not valid JSON. Preview: "
            + raw[:500]
        ) from error

    if isinstance(parsed, str):
        try:
            parsed = decode_json(parsed.strip())

        except json.JSONDecodeError as error:
            raise ValueError(
                "Model returned an invalid JSON string."
            ) from error

    if not isinstance(parsed, dict):
        raise ValueError(
            "Expected a JSON object, received "
            + type(parsed).__name__
        )

    return parsed


# ============================================================
# RESPONSE VALIDATION
# ============================================================

def validate_response(response, recipe_id, required_rows):

    if str(response.get("recipe_id")) != str(recipe_id):
        raise ValueError("Incorrect recipe_id returned.")

    adaptations = response.get("adaptations")

    if not isinstance(adaptations, list):
        raise ValueError("Invalid adaptations structure.")

    expected = {}

    for row in required_rows:
        index = int(row["ingredient_index"])

        expected[index] = (
            "SUBSTITUTE"
            if row["match_type"] == "Acceptable Substitute"
            else "OMIT"
        )

    received = {}

    for item in adaptations:

        if not isinstance(item, dict):
            raise ValueError("Invalid adaptation entry.")

        index = item.get("ingredient_index")

        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("Invalid ingredient_index.")

        if index in received:
            raise ValueError(
                f"Duplicate adaptation for index {index}."
            )

        if index not in expected:
            raise ValueError(
                f"Unexpected adaptation for index {index}."
            )

        action = item.get("action")

        if action != expected[index]:
            raise ValueError(
                f"Incorrect action for ingredient index {index}."
            )

        reason = item.get("adaptation_reason")

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(
                f"Missing adaptation reason for index {index}."
            )

        if action == "SUBSTITUTE":

            quantity = item.get("replacement_quantity")
            unit = item.get("replacement_unit")

            if quantity is not None:

                if isinstance(quantity, bool):
                    raise ValueError(
                        f"Invalid replacement quantity at index {index}."
                    )

                try:
                    quantity = float(quantity)

                except (TypeError, ValueError):
                    raise ValueError(
                        f"Invalid replacement quantity at index {index}."
                    )

                if quantity <= 0:
                    raise ValueError(
                        "Replacement quantity must be positive."
                    )

            if unit is not None and not isinstance(unit, str):
                raise ValueError(
                    f"Invalid replacement unit at index {index}."
                )

            if unit is not None and not unit.strip():
                unit = None

            if quantity is None and unit is not None:
                raise ValueError(
                    "Replacement unit cannot be provided "
                    "without a replacement quantity."
                )

            item["replacement_quantity"] = quantity
            item["replacement_unit"] = unit

        else:
            item["replacement_quantity"] = None
            item["replacement_unit"] = None

        received[index] = item

    if set(received) != set(expected):

        missing = sorted(set(expected) - set(received))

        raise ValueError(
            f"Model omitted required adaptation indexes: {missing}"
        )

    adapted_directions = response.get("adapted_directions")

    if (
        not isinstance(adapted_directions, str)
        or not adapted_directions.strip()
    ):
        raise ValueError("Missing adapted_directions.")

    return {
        "recipe_id": int(recipe_id),
        "adaptations": received,
        "adapted_directions": adapted_directions.strip(),
    }


# ============================================================
# OPENROUTER API
# ============================================================

def adapt_recipe(
    client,
    recipe,
    all_ingredient_rows,
    required_rows,
):

    prompt = build_user_prompt(
        recipe,
        all_ingredient_rows,
        required_rows,
    )

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cost = 0.0

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            completion = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                temperature=0,
                max_tokens=MAX_TOKENS,
                response_format={"type": "json_object"},
                extra_body={
                    "chat_template_kwargs": {
                        "enable_thinking": False,
                    },
                    "reasoning": {
                        "effort": "none",
                    },
                },
                timeout=REQUEST_TIMEOUT,
            )

            usage = completion.usage

            if usage:
                usage_data = usage.model_dump()

                total_prompt_tokens += (
                    usage.prompt_tokens or 0
                )

                total_completion_tokens += (
                    usage.completion_tokens or 0
                )

                request_cost = usage_data.get("cost")

                if request_cost is not None:
                    total_cost += float(request_cost)

            if not completion.choices:
                raise ValueError("API returned no choices.")

            message = completion.choices[0].message
            content = message.content

            if not content:
                refusal = getattr(message, "refusal", None)

                if refusal:
                    raise ValueError(
                        f"Model refusal: {refusal}"
                    )

                raise ValueError("Empty model response.")

            response = parse_model_response(content)

            validated = validate_response(
                response,
                recipe["recipe_id"],
                required_rows,
            )

            validated["prompt_tokens"] = total_prompt_tokens
            validated["completion_tokens"] = total_completion_tokens
            validated["total_cost"] = total_cost

            return validated

        except Exception as error:

            print(
                f"Attempt {attempt}/{MAX_RETRIES} failed "
                f"for recipe {recipe['recipe_id']}: "
                f"{type(error).__name__}: {error}"
            )

            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"Failed to adapt recipe {recipe['recipe_id']}."
                ) from error

            error_text = str(error).lower()

            wait_time = min(2 ** attempt, 30)

            if "rate_limit" in error_text or "429" in error_text:
                wait_time = 60

            time.sleep(
                wait_time + random.uniform(0, 1)
            )

    raise RuntimeError("Unexpected adaptation failure.")


# ============================================================
# CHECKPOINT MANAGEMENT
# ============================================================

def load_checkpoint():

    if not CHECKPOINT_FILE.exists():
        return {}

    checkpoint = pd.read_csv(CHECKPOINT_FILE)
    results = {}

    for _, row in checkpoint.iterrows():

        recipe_id = str(row["recipe_id"])

        try:
            result = json.loads(row["result_json"])

            if not isinstance(result, dict):
                raise ValueError("Invalid checkpoint result.")

            adaptations = result.get("adaptations", {})

            if not isinstance(adaptations, dict):
                raise ValueError("Invalid checkpoint adaptations.")

            result["adaptations"] = {
                int(key): value
                for key, value in adaptations.items()
            }

            if recipe_id in results:
                raise ValueError(
                    "Duplicate recipe ID in checkpoint."
                )

            results[recipe_id] = result

        except (ValueError, TypeError, json.JSONDecodeError) as error:

            print(
                f"Invalid checkpoint for {recipe_id}: {error}. "
                "It will be reprocessed."
            )

    return results


def save_checkpoint(results):

    records = []

    for recipe_id, result in results.items():

        records.append({
            "recipe_id": str(recipe_id),
            "result_json": json.dumps(
                result,
                ensure_ascii=False,
            ),
        })

    atomic_write_csv(
        pd.DataFrame(
            records,
            columns=["recipe_id", "result_json"],
        ),
        CHECKPOINT_FILE,
    )


def validate_checkpoint_result(
    recipe_id,
    result,
    recipe,
    ingredient_rows,
):

    expected_signature = recipe_signature(
        recipe,
        ingredient_rows,
    )

    if result.get("input_signature") != expected_signature:
        raise ValueError(
            "Checkpoint input does not match current source data."
        )

    if str(result.get("recipe_id")) != str(recipe_id):
        raise ValueError("Checkpoint recipe ID mismatch.")

    adaptations = result.get("adaptations")

    if not isinstance(adaptations, dict):
        raise ValueError("Invalid checkpoint adaptations.")

    exclusion = get_exclusion_details(ingredient_rows)

    # --------------------------------------------------------
    # EXCLUDED CHECKPOINT
    # --------------------------------------------------------

    if result.get("excluded"):

        if not exclusion["excluded"]:
            raise ValueError(
                "Checkpoint excludes a recipe that should be retained."
            )

        if (
            result.get("exclusion_reason_code")
            != exclusion["exclusion_reason_code"]
        ):
            raise ValueError(
                "Checkpoint exclusion reason does not match current input."
            )

        if result.get("excluded_ingredients") != (
            exclusion["excluded_ingredients"]
        ):
            raise ValueError(
                "Checkpoint excluded ingredients do not match current input."
            )

        if adaptations:
            raise ValueError(
                "Excluded checkpoint contains adaptations."
            )

        if not safe_text(result.get("exclusion_reason")):
            raise ValueError(
                "Missing checkpoint exclusion reason."
            )

        if (
            result.get("adapted_directions")
            != safe_text(recipe.get("directions"))
        ):
            raise ValueError(
                "Excluded checkpoint directions do not match original."
            )

        return result

    # --------------------------------------------------------
    # RETAINED CHECKPOINT
    # --------------------------------------------------------

    if exclusion["excluded"]:
        raise ValueError(
            "Checkpoint retains a recipe that should be excluded."
        )

    required = {}

    for row in ingredient_rows:

        if row["matching_status"] != "COMPLETED":
            raise ValueError(
                "Checkpoint retains a recipe with an unresolved ingredient."
            )

        if row["match_type"] == "Acceptable Substitute":
            required[int(row["ingredient_index"])] = "SUBSTITUTE"

        elif (
            row["match_type"] == "No Match"
            and row["is_omittable"] == "Yes"
        ):
            required[int(row["ingredient_index"])] = "OMIT"

    if set(adaptations) != set(required):
        raise ValueError(
            "Checkpoint adaptation indexes do not match current input."
        )

    for index, expected_action in required.items():

        item = adaptations[index]

        if not isinstance(item, dict):
            raise ValueError(
                f"Invalid checkpoint adaptation at index {index}."
            )

        if item.get("action") != expected_action:
            raise ValueError(
                f"Invalid checkpoint action at index {index}."
            )

        if not safe_text(item.get("adaptation_reason")):
            raise ValueError(
                f"Missing checkpoint rationale at index {index}."
            )

        if expected_action == "SUBSTITUTE":

            quantity = item.get("replacement_quantity")
            unit = item.get("replacement_unit")

            if quantity is not None:

                if isinstance(quantity, bool):
                    raise ValueError(
                        f"Invalid checkpoint quantity at index {index}."
                    )

                try:
                    quantity = float(quantity)

                except (TypeError, ValueError):
                    raise ValueError(
                        f"Invalid checkpoint quantity at index {index}."
                    )

                if quantity <= 0:
                    raise ValueError(
                        f"Invalid checkpoint quantity at index {index}."
                    )

            if unit is not None and not isinstance(unit, str):
                raise ValueError(
                    f"Invalid checkpoint unit at index {index}."
                )

            if quantity is None and unit is not None:
                raise ValueError(
                    f"Checkpoint unit has no quantity at index {index}."
                )

    if required:

        directions = result.get("adapted_directions")

        if not safe_text(directions):
            raise ValueError(
                "Checkpoint has missing adapted directions."
            )

    else:

        original = safe_text(recipe.get("directions"))

        if result.get("adapted_directions") != original:
            raise ValueError(
                "Unchanged directions do not match the original."
            )

    return result


# ============================================================
# RECIPE INCLUSION AND EXCLUSION
# ============================================================

def process_recipe(recipe, ingredient_rows, client):

    recipe_id = int(recipe["recipe_id"])

    signature = recipe_signature(
        recipe,
        ingredient_rows,
    )

    exclusion = get_exclusion_details(ingredient_rows)

    # Excluded recipes never reach the LLM.
    if exclusion["excluded"]:

        return {
            "recipe_id": recipe_id,
            "input_signature": signature,
            "excluded": True,
            "exclusion_reason_code": (
                exclusion["exclusion_reason_code"]
            ),
            "exclusion_reason": exclusion["exclusion_reason"],
            "excluded_ingredients": (
                exclusion["excluded_ingredients"]
            ),
            "adaptations": {},
            "adapted_directions": safe_text(
                recipe.get("directions")
            ),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_cost": 0.0,
        }

    # Only substitutions and permitted omissions require LLM editing.
    required = [
        row for row in ingredient_rows
        if (
            row["matching_status"] == "COMPLETED"
            and (
                row["match_type"] == "Acceptable Substitute"
                or (
                    row["match_type"] == "No Match"
                    and row["is_omittable"] == "Yes"
                )
            )
        )
    ]

    # Exact Match and Equivalent Name remain unchanged.
    # No API call when nothing requires adaptation.
    if not required:

        return {
            "recipe_id": recipe_id,
            "input_signature": signature,
            "excluded": False,
            "exclusion_reason_code": None,
            "exclusion_reason": None,
            "excluded_ingredients": [],
            "adaptations": {},
            "adapted_directions": safe_text(
                recipe.get("directions")
            ),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_cost": 0.0,
        }

    print(
        f"Adapting recipe {recipe_id}: "
        f"{len(required)} ingredient(s) require adaptation."
    )

    result = adapt_recipe(
        client,
        recipe,
        ingredient_rows,
        required,
    )

    result["excluded"] = False
    result["exclusion_reason_code"] = None
    result["exclusion_reason"] = None
    result["excluded_ingredients"] = []
    result["input_signature"] = signature

    return result


# ============================================================
# BUILD ADAPTED INGREDIENT LIST
# ============================================================

def build_adapted_ingredients(ingredient_rows, result):

    adapted = []
    adaptations = result["adaptations"]

    for row in ingredient_rows:

        if row["matching_status"] != "COMPLETED":
            raise ValueError(
                "A retained recipe contains an unresolved ingredient."
            )

        index = int(row["ingredient_index"])
        match_type = row["match_type"]

        # Omit unmatched removable ingredients.
        if match_type == "No Match":

            if row["is_omittable"] != "Yes":
                raise ValueError(
                    "A retained recipe contains an unmatched "
                    "non-removable ingredient."
                )

            continue

        # Replace with the approved A-GOS ingredient.
        if match_type == "Acceptable Substitute":

            if index not in adaptations:
                raise ValueError(
                    f"Missing substitution at index {index}."
                )

            adaptation = adaptations[index]

            replacement = safe_text(
                row["agos_ingredient_name"]
            )

            adapted.append(
                ingredient_line(
                    adaptation["replacement_quantity"],
                    adaptation["replacement_unit"],
                    replacement,
                    safe_text(row.get("preparation")),
                )
            )

        # Exact and equivalent matches retain original lines.
        elif match_type in (
            "Exact Match",
            "Equivalent Name",
        ):

            adapted.append(
                safe_text(row["original_ingredient"])
            )

        else:
            raise ValueError(
                f"Unexpected match type: {match_type}"
            )

    return adapted


# ============================================================
# GENERATE OUTPUT FILES
# ============================================================

def generate_outputs(recipes, mapping, results):

    adaptation_log = []
    adapted_recipes = []
    exclusions = []

    recipe_lookup = {
        int(row["recipe_id"]): row
        for row in recipes.to_dict("records")
    }

    grouped = {
        int(recipe_id): group.to_dict("records")
        for recipe_id, group in mapping.groupby(
            "recipe_id",
            sort=False,
        )
    }

    for recipe_id, ingredient_rows in grouped.items():

        if str(recipe_id) not in results:
            raise ValueError(
                f"Missing completed result for recipe {recipe_id}."
            )

        recipe = recipe_lookup[recipe_id]
        result = results[str(recipe_id)]
        adaptations = result.get("adaptations", {})

        # ----------------------------------------------------
        # EXCLUDED RECIPES
        # ----------------------------------------------------

        if result["excluded"]:

            exclusion_record = dict(recipe)

            exclusion_record["exclusion_reason_code"] = (
                result["exclusion_reason_code"]
            )

            exclusion_record["exclusion_reason"] = (
                result["exclusion_reason"]
            )

            exclusion_record["excluded_ingredients"] = json.dumps(
                result["excluded_ingredients"],
                ensure_ascii=False,
            )

            exclusions.append(exclusion_record)

            for row in ingredient_rows:

                record = dict(row)

                is_unresolved = (
                    row["matching_status"] == "SKIPPED"
                )

                is_non_removable_no_match = (
                    row["matching_status"] == "COMPLETED"
                    and row["match_type"] == "No Match"
                    and row["is_omittable"] == "No"
                )

                is_trigger = (
                    (
                        result["exclusion_reason_code"]
                        == "UNRESOLVED_INGREDIENT"
                        and is_unresolved
                    )
                    or (
                        result["exclusion_reason_code"]
                        == "NO_MATCH_NOT_OMITTABLE"
                        and is_non_removable_no_match
                    )
                )

                if is_trigger:

                    record["action"] = "EXCLUDE_RECIPE"

                    if is_unresolved:
                        record["adaptation_reason"] = (
                            "Ingredient was skipped during M09 matching "
                            "and its identity/catalogue mapping is unresolved."
                        )
                    else:
                        record["adaptation_reason"] = (
                            "Ingredient has no A-GOS catalogue match "
                            "and cannot be omitted."
                        )

                else:

                    record["action"] = (
                        "NOT_PROCESSED_RECIPE_EXCLUDED"
                    )

                    record["adaptation_reason"] = (
                        "Recipe excluded because another ingredient "
                        "triggered the recipe exclusion rule."
                    )

                record["replacement_ingredient"] = None
                record["replacement_quantity"] = None
                record["replacement_unit"] = None
                record["adapted_directions"] = None
                record["directions_modified"] = False
                record["recipe_adaptation_cost"] = 0.0

                adaptation_log.append(record)

            continue

        # ----------------------------------------------------
        # RETAINED RECIPES
        # ----------------------------------------------------

        adapted_ingredients = build_adapted_ingredients(
            ingredient_rows,
            result,
        )

        adapted_directions = result["adapted_directions"]

        recipe_record = dict(recipe)

        recipe_record["adapted_ingredients"] = json.dumps(
            adapted_ingredients,
            ensure_ascii=False,
        )

        recipe_record["adapted_directions"] = (
            adapted_directions
        )

        adapted_recipes.append(recipe_record)

        directions_modified = (
            adapted_directions.strip()
            != safe_text(recipe.get("directions")).strip()
        )

        # ----------------------------------------------------
        # INGREDIENT-LEVEL ADAPTATION LOG
        # ----------------------------------------------------

        for row in ingredient_rows:

            record = dict(row)

            index = int(row["ingredient_index"])
            match_type = row["match_type"]

            record["replacement_ingredient"] = None
            record["replacement_quantity"] = None
            record["replacement_unit"] = None

            if match_type in (
                "Exact Match",
                "Equivalent Name",
            ):

                record["action"] = "KEEP"

                record["adaptation_reason"] = (
                    "Original ingredient retained based on "
                    "A-GOS catalogue matching. No LLM modification."
                )

            elif match_type == "Acceptable Substitute":

                adaptation = adaptations[index]

                record["action"] = "SUBSTITUTE"

                record["replacement_ingredient"] = (
                    row["agos_ingredient_name"]
                )

                record["replacement_quantity"] = (
                    adaptation["replacement_quantity"]
                )

                record["replacement_unit"] = (
                    adaptation["replacement_unit"]
                )

                record["adaptation_reason"] = (
                    adaptation["adaptation_reason"]
                )

            elif (
                match_type == "No Match"
                and row["is_omittable"] == "Yes"
            ):

                adaptation = adaptations[index]

                record["action"] = "OMIT"

                record["adaptation_reason"] = (
                    adaptation["adaptation_reason"]
                )

            else:
                raise ValueError(
                    f"Unexpected ingredient condition in "
                    f"retained recipe {recipe_id}."
                )

            record["adapted_directions"] = (
                adapted_directions
            )

            record["directions_modified"] = (
                directions_modified
            )

            record["recipe_adaptation_cost"] = result.get(
                "total_cost",
                0.0,
            )

            adaptation_log.append(record)

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    if len(adapted_recipes) + len(exclusions) != len(recipes):
        raise ValueError(
            "Output recipe counts do not match input recipe counts."
        )

    if len(adaptation_log) != len(mapping):
        raise ValueError(
            "Adaptation log record count does not match "
            "ingredient input record count."
        )

    if len(adapted_recipes) + len(exclusions) != len(grouped):
        raise ValueError(
            "Recipe output validation failed."
        )

    # --------------------------------------------------------
    # EXPORT
    # --------------------------------------------------------

    atomic_write_csv(
        pd.DataFrame(adaptation_log),
        ADAPTATION_LOG_FILE,
    )

    atomic_write_csv(
        pd.DataFrame(adapted_recipes),
        ADAPTED_RECIPES_FILE,
    )

    atomic_write_csv(
        pd.DataFrame(exclusions),
        EXCLUSIONS_FILE,
    )

    return {
        "adapted_count": len(adapted_recipes),
        "excluded_count": len(exclusions),
        "adaptation_log_count": len(adaptation_log),
    }


# ============================================================
# MAIN PIPELINE FUNCTION
# ============================================================

def adapt_hf_recipes():

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY was not found in .env."
        )

    HF_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 55)
    print("M10 HF RECIPE ADAPTATION")
    print("=" * 55)

    log_pipeline(
        "M10 Recipe Adaptation",
        "Decision",
        "Exclude recipes containing skipped/unresolved ingredients "
        "or non-omittable No Match ingredients. Adapt only "
        "Acceptable Substitute and omittable No Match ingredients. "
        "Preserve Exact Match and Equivalent Name ingredients unchanged.",
    )

    recipes, mapping = load_inputs()

    recipe_lookup = {
        int(row["recipe_id"]): row
        for row in recipes.to_dict("records")
    }

    grouped = {
        int(recipe_id): group.to_dict("records")
        for recipe_id, group in mapping.groupby(
            "recipe_id",
            sort=False,
        )
    }

    results = load_checkpoint()

    unexpected_ids = (
        {int(recipe_id) for recipe_id in results}
        - set(grouped)
    )

    if unexpected_ids:
        raise ValueError(
            "Checkpoint contains recipe IDs absent from "
            "the current input: "
            + ", ".join(map(str, sorted(unexpected_ids)))
        )

    # --------------------------------------------------------
    # VALIDATE EXISTING CHECKPOINT
    # --------------------------------------------------------

    invalid_checkpoint_ids = []

    for recipe_id in list(results):

        try:
            results[recipe_id] = validate_checkpoint_result(
                recipe_id,
                results[recipe_id],
                recipe_lookup[int(recipe_id)],
                grouped[int(recipe_id)],
            )

        except (ValueError, TypeError, KeyError) as error:

            print(
                f"Discarding checkpoint for {recipe_id}: {error}"
            )

            del results[recipe_id]
            invalid_checkpoint_ids.append(recipe_id)

    if invalid_checkpoint_ids:
        save_checkpoint(results)

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    pending = []

    for recipe_id, ingredient_rows in grouped.items():

        if str(recipe_id) in results:
            continue

        pending.append((
            recipe_lookup[recipe_id],
            ingredient_rows,
        ))

    print(f"\nTotal recipes: {len(grouped)}")
    print(f"Total ingredients: {len(mapping)}")
    print(f"Already checkpointed: {len(results)}")
    print(f"Recipes remaining: {len(pending)}")

    total_cost = sum(
        float(result.get("total_cost", 0) or 0)
        for result in results.values()
    )

    failed_recipe_ids = []
    completed = 0

    # --------------------------------------------------------
    # PROCESS RECIPES
    # --------------------------------------------------------

    if pending:

        with ThreadPoolExecutor(
            max_workers=MAX_WORKERS
        ) as executor:

            futures = {
                executor.submit(
                    process_recipe,
                    recipe,
                    ingredient_rows,
                    client,
                ): int(recipe["recipe_id"])
                for recipe, ingredient_rows in pending
            }

            for future in as_completed(futures):

                recipe_id = futures[future]

                try:
                    result = future.result()

                    results[str(recipe_id)] = result

                    total_cost += float(
                        result.get("total_cost", 0) or 0
                    )

                    save_checkpoint(results)

                    completed += 1

                    status = (
                        "EXCLUDED"
                        if result["excluded"]
                        else "RETAINED"
                    )

                    print(
                        f"Completed {recipe_id} "
                        f"({completed}/{len(pending)}) "
                        f"| {status} "
                        f"| Cumulative cost: ${total_cost:.6f}"
                    )

                except Exception as error:

                    print(
                        f"\nFAILED: {recipe_id}: "
                        f"{type(error).__name__}: {error}"
                    )

                    failed_recipe_ids.append(recipe_id)

    # --------------------------------------------------------
    # HANDLE FAILURES
    # --------------------------------------------------------

    if failed_recipe_ids:

        message = (
            "M10 incomplete. Failed recipe IDs: "
            + ", ".join(
                map(str, sorted(failed_recipe_ids))
            )
            + ". Successful results have been checkpointed. "
            "Rerun M10 to retry failed recipes."
        )

        log_pipeline(
            "M10 Recipe Adaptation",
            "Review",
            message,
        )

        raise RuntimeError(message)

    missing_results = set(grouped) - {
        int(recipe_id)
        for recipe_id in results
    }

    if missing_results:
        raise ValueError(
            "Missing recipe results: "
            + ", ".join(map(str, sorted(missing_results)))
        )

    # --------------------------------------------------------
    # FINAL CHECKPOINT VALIDATION
    # --------------------------------------------------------

    for recipe_id, ingredient_rows in grouped.items():

        validate_checkpoint_result(
            recipe_id,
            results[str(recipe_id)],
            recipe_lookup[recipe_id],
            ingredient_rows,
        )

    # --------------------------------------------------------
    # GENERATE OUTPUTS
    # --------------------------------------------------------

    output_summary = generate_outputs(
        recipes,
        mapping,
        results,
    )

    retained = output_summary["adapted_count"]
    excluded = output_summary["excluded_count"]

    total_substitutions = sum(
        1
        for result in results.values()
        for item in result.get("adaptations", {}).values()
        if item.get("action") == "SUBSTITUTE"
    )

    total_omissions = sum(
        1
        for result in results.values()
        for item in result.get("adaptations", {}).values()
        if item.get("action") == "OMIT"
    )

    unresolved_exclusions = sum(
        1
        for result in results.values()
        if result.get("exclusion_reason_code")
        == "UNRESOLVED_INGREDIENT"
    )

    non_removable_exclusions = sum(
        1
        for result in results.values()
        if result.get("exclusion_reason_code")
        == "NO_MATCH_NOT_OMITTABLE"
    )

    total_tokens = sum(
        int(result.get("prompt_tokens", 0) or 0)
        + int(result.get("completion_tokens", 0) or 0)
        for result in results.values()
    )

    print("\n" + "=" * 55)
    print("M10 COMPLETED")
    print("=" * 55)

    print(f"Total recipes: {len(recipes)}")
    print(f"Retained recipes: {retained}")
    print(f"Excluded recipes: {excluded}")
    print(f"  Unresolved ingredients: {unresolved_exclusions}")
    print(f"  Non-removable No Match: {non_removable_exclusions}")
    print(f"Total ingredient records: {len(mapping)}")
    print(f"Substitutions: {total_substitutions}")
    print(f"Omissions: {total_omissions}")
    print(f"LLM tokens: {total_tokens}")
    print(f"Total adaptation API cost: ${total_cost:.6f}")

    print("\nOUTPUT FILES")
    print(f"Adapted recipes: {ADAPTED_RECIPES_FILE}")
    print(f"Adaptation log: {ADAPTATION_LOG_FILE}")
    print(f"Exclusions: {EXCLUSIONS_FILE}")
    print(f"Checkpoint: {CHECKPOINT_FILE}")

    log_pipeline(
        "M10 Recipe Adaptation",
        "Decision",
        f"Processed {len(recipes)} recipes. "
        f"Retained {retained}, excluded {excluded}, "
        f"unresolved exclusions {unresolved_exclusions}, "
        f"non-removable exclusions {non_removable_exclusions}, "
        f"substitutions {total_substitutions}, "
        f"omissions {total_omissions}.",
    )

    log_pipeline(
        "M10 Recipe Adaptation",
        "Review",
        f"Validated {len(mapping)} ingredient records. "
        f"Output files generated successfully. "
        f"Total API cost: ${total_cost:.6f}.",
    )

    return output_summary
