
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import time

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from config import PROJECT_ROOT
from src.utils.pipeline_logger import log_pipeline


# ============================================================
# CONFIGURATION
# ============================================================

MILESTONE = "ORA Title Simplification"

ORA_DIR = PROJECT_ROOT / "data" / "processed" / "ora"

INPUT_FILE = ORA_DIR / "ora_recipes_adapted_13.csv"
OUTPUT_FILE = ORA_DIR / "ora_recipes_adapted_16.csv"

CHECKPOINT_FILE = (
    ORA_DIR / "ora_recipe_title_checkpoint_16.csv"
)

START_RECIPE_ID = 767

# OPENROUTER
PROVIDER = "OpenRouter"
MODEL = "openai/gpt-4.1"
API_BASE_URL = "https://openrouter.ai/api/v1"

BATCH_SIZE = 5
MAX_WORKERS = 3
MAX_RETRIES = 3

REQUEST_TIMEOUT = 120
MAX_TOKENS = 1000

CONTEXT_COLUMNS = [
    "culture",
    "category",
    "meal_type",
    "ingredients",
    "adapted_ingredients",
    "directions",
    "adapted_directions",
]


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError(
        "OPENROUTER_API_KEY is missing from the root .env file."
    )

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=API_KEY,
    timeout=REQUEST_TIMEOUT,
)


# ============================================================
# PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are an expert recipe editor working on a recipe
standardisation project.

Simplify each recipe title into a concise, accurate
display title.

RULES:

1. Remove promotional or subjective adjectives such as
   fast, quick, tasty, yummy, delicious, gourmet,
   amazing and best.

2. Remove cuisine adjectives when they add no meaningful
   distinction to the identity of the dish.

3. Remove or generalise ingredient names only when the
   dish remains accurately described without them.

4. Preserve defining ingredients, cooking methods
   and dish identities.

5. Never change a title merely to make it shorter if
   doing so makes the dish inaccurate or ambiguous.

6. Never invent a different dish or cooking method.

7. If the original title is already concise and accurate,
   return it unchanged.

8. Preserve cooking methods and preparation techniques
   that distinguish recipes.

9. Never remove cooking-method descriptors merely to
   shorten a title.

   Examples:
   - Baked Chicken with Garlic must not become Garlic Chicken.
   - Fried Chicken with Garlic must not become Garlic Chicken.
   - Grilled Chicken with Garlic must not become Garlic Chicken.

10. Preserve techniques including baking, frying, grilling,
    roasting, steaming, boiling, braising, smoking,
    stir-frying, slow-cooking, deep-frying and pan-frying.

11. Never infer or invent a cooking method that is not
    supported by the original title or recipe context.

12. Remove personal names, chef attributions, author names
    and promotional phrases when they do not identify
    a defining feature of the dish.

13. Preserve meaningful distinctions between recipes.
    Do not retain author names or promotional wording
    merely to make otherwise identical titles different.

14. Process every recipe independently.

15. Return exactly one result for every supplied recipe.

16. Preserve each recipe's source_recipe_id exactly.
    Never change, omit or invent an identifier.

OUTPUT REQUIREMENTS:

- Return exactly one valid JSON object.
- Do not include Markdown code fences.
- Do not include explanations or additional text.
- Do not include additional fields.
- The response must begin with { and end with }.
- The top-level object must contain a "results" array.
- Each result must contain only source_recipe_id and title.
- Return one result for every supplied recipe.

Use this exact JSON structure:

{
    "results": [
        {
            "source_recipe_id": "ORA_24869",
            "title": "Simplified recipe title"
        }
    ]
}
"""


# ============================================================
# CUSTOM EXCEPTION
# ============================================================

class FatalAPIError(Exception):
    """An API error that requires stopping the pipeline."""


# ============================================================
# HELPERS
# ============================================================

def safe_text(value):

    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)

    if pd.isna(value):
        return ""

    return str(value).strip()


def build_recipe_context(recipe):

    context = {}

    for column in CONTEXT_COLUMNS:

        if column in recipe.index:

            value = safe_text(recipe[column])

            if value:
                context[column] = value

    return context


def build_batch_prompt(batch):

    recipes = []

    for _, recipe in batch.iterrows():

        recipes.append({
            "source_recipe_id": safe_text(
                recipe["source_recipe_id"]
            ),
            "original_title": safe_text(recipe["title"]),
            "recipe_context": build_recipe_context(recipe),
        })

    return f"""
Simplify the titles of the following recipes.

Process every recipe independently.

Return exactly one result for each source_recipe_id.

Return only a valid JSON object.
Do not include Markdown fences or explanations.

Recipes:
{json.dumps(recipes, ensure_ascii=False, indent=2)}

Return the results using the required JSON structure.
"""


def extract_completion_cost(completion):
    """
    Extract cost from OpenRouter usage metadata when available.

    Returns None when the provider does not return cost data.
    """

    usage = getattr(completion, "usage", None)

    if usage is None:
        return None

    cost = None

    if isinstance(usage, dict):
        cost = usage.get("cost")

    else:
        cost = getattr(usage, "cost", None)

        if cost is None and hasattr(usage, "model_dump"):
            usage_data = usage.model_dump()
            cost = usage_data.get("cost")

    if cost is None:
        return None

    try:
        return float(cost)
    except (TypeError, ValueError):
        return None


def allocate_cost(total_cost, count):
    """
    Distribute a known batch cost equally across its recipes.

    If cost is unavailable, return None for every recipe.
    """

    if total_cost is None:
        return [None] * count

    per_recipe = total_cost / count

    allocations = [per_recipe] * count

    # Correct floating-point allocation differences.
    allocations[-1] = total_cost - sum(allocations[:-1])

    return allocations


# ============================================================
# RESPONSE VALIDATION
# ============================================================

def validate_batch_response(response, expected_ids):

    if not isinstance(response, dict):
        raise ValueError("Model response is not a JSON object.")

    results = response.get("results")

    if not isinstance(results, list):
        raise ValueError("Invalid results structure.")

    received = {}

    for item in results:

        if not isinstance(item, dict):
            raise ValueError("Invalid recipe result.")

        source_id = item.get("source_recipe_id")

        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("Missing source_recipe_id.")

        source_id = source_id.strip()

        if source_id in received:
            raise ValueError(
                f"Duplicate source_recipe_id: {source_id}"
            )

        if source_id not in expected_ids:
            raise ValueError(
                f"Unexpected source_recipe_id: {source_id}"
            )

        title = item.get("title")

        if not isinstance(title, str) or not title.strip():
            raise ValueError(
                f"Invalid title for {source_id}."
            )

        title = title.strip()

        if len(title) > 200:
            raise ValueError(
                f"Title is unusually long for {source_id}."
            )

        if "\n" in title or "\r" in title:
            raise ValueError(
                f"Title contains line breaks for {source_id}."
            )

        received[source_id] = title

    if set(received) != set(expected_ids):

        missing = sorted(set(expected_ids) - set(received))

        raise ValueError(
            f"Model omitted recipe IDs: {missing}"
        )

    return received


# ============================================================
# API ERROR CLASSIFICATION
# ============================================================

def is_fatal_api_error(error):

    status_code = getattr(error, "status_code", None)

    # Authentication, permission, payment, quota and rate-limit errors.
    if status_code in (401, 402, 403, 429):
        return True

    message = str(error).lower()

    fatal_messages = [
        "invalid api key",
        "authentication failed",
        "key limit exceeded",
        "quota exceeded",
        "insufficient quota",
        "insufficient credits",
        "payment required",
        "rate limit reached",
        "rate_limit_exceeded",
    ]

    return any(
        phrase in message
        for phrase in fatal_messages
    )


def get_api_error_details(error):

    details = str(error)

    body = getattr(error, "body", None)

    if body:
        details += f" | API response body: {body}"

    response = getattr(error, "response", None)

    if response is not None:

        try:
            response_body = response.json()

            details += (
                f" | API response JSON: "
                f"{json.dumps(response_body, ensure_ascii=False)}"
            )

        except Exception:
            pass

    return details


# ============================================================
# BATCH API REQUEST
# ============================================================

def simplify_recipe_batch(batch_number, batch):

    expected_ids = [
        safe_text(value)
        for value in batch["source_recipe_id"].tolist()
    ]

    prompt = build_batch_prompt(batch)

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cost = 0.0
    cost_was_returned = False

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
            )

            usage = completion.usage

            if usage:

                total_prompt_tokens += (
                    usage.prompt_tokens or 0
                )

                total_completion_tokens += (
                    usage.completion_tokens or 0
                )

            # Record cost whenever OpenRouter provides it.
            response_cost = extract_completion_cost(completion)

            if response_cost is not None:
                total_cost += response_cost
                cost_was_returned = True

            content = completion.choices[0].message.content

            if not content:
                raise ValueError("Empty model response.")

            # Parse and validate JSON locally.
            # JSON response mode is intentionally not enforced.
            response = json.loads(content)

            titles = validate_batch_response(
                response,
                expected_ids,
            )

            count = len(expected_ids)

            base_prompt = total_prompt_tokens // count
            base_completion = total_completion_tokens // count

            prompt_remainder = total_prompt_tokens % count
            completion_remainder = (
                total_completion_tokens % count
            )

            batch_cost = (
                total_cost if cost_was_returned else None
            )

            cost_allocations = allocate_cost(
                batch_cost,
                count,
            )

            results = []

            for position, (_, recipe) in enumerate(
                batch.iterrows()
            ):

                source_id = safe_text(
                    recipe["source_recipe_id"]
                )

                results.append({
                    "row_index": int(recipe["_row_index"]),
                    "source_recipe_id": source_id,
                    "original_title": safe_text(recipe["title"]),
                    "title": titles[source_id],
                    "status": "COMPLETED",
                    "error": "",
                    "prompt_tokens": (
                        base_prompt
                        + (1 if position < prompt_remainder else 0)
                    ),
                    "completion_tokens": (
                        base_completion
                        + (
                            1
                            if position < completion_remainder
                            else 0
                        )
                    ),
                    "cost_usd": cost_allocations[position],
                })

            return {
                "batch_number": batch_number,
                "results": results,
                "status": "COMPLETED",
            }

        except Exception as error:

            if is_fatal_api_error(error):

                raise FatalAPIError(
                    f"OpenRouter API error for batch {batch_number}. "
                    f"HTTP status: "
                    f"{getattr(error, 'status_code', 'unknown')}. "
                    f"Pipeline stopped. Check your OpenRouter API "
                    f"key, credits and rate limits. "
                    f"Error: {get_api_error_details(error)}"
                ) from error

            print(
                f"Batch {batch_number}: "
                f"attempt {attempt} failed: "
                f"{get_api_error_details(error)}"
            )

            if attempt < MAX_RETRIES:
                time.sleep(2 * attempt)

    # Preserve original titles if the batch fails after retries.

    results = []

    count = len(batch)

    base_prompt = total_prompt_tokens // count
    base_completion = total_completion_tokens // count

    prompt_remainder = total_prompt_tokens % count
    completion_remainder = total_completion_tokens % count

    batch_cost = total_cost if cost_was_returned else None

    cost_allocations = allocate_cost(
        batch_cost,
        count,
    )

    for position, (_, recipe) in enumerate(batch.iterrows()):

        results.append({
            "row_index": int(recipe["_row_index"]),
            "source_recipe_id": safe_text(
                recipe["source_recipe_id"]
            ),
            "original_title": safe_text(recipe["title"]),
            "title": safe_text(recipe["title"]),
            "status": "REVIEW_REQUIRED",
            "error": f"Batch failed after {MAX_RETRIES} attempts.",
            "prompt_tokens": (
                base_prompt
                + (1 if position < prompt_remainder else 0)
            ),
            "completion_tokens": (
                base_completion
                + (
                    1 if position < completion_remainder else 0
                )
            ),
            "cost_usd": cost_allocations[position],
        })

    return {
        "batch_number": batch_number,
        "results": results,
        "status": "REVIEW_REQUIRED",
    }


# ============================================================
# CHECKPOINT
# ============================================================

CHECKPOINT_COLUMNS = [
    "row_index",
    "source_recipe_id",
    "original_title",
    "title",
    "status",
    "error",
    "prompt_tokens",
    "completion_tokens",
    "cost_usd",
]


def load_checkpoint(df):

    if not CHECKPOINT_FILE.exists():
        return {}

    checkpoint = pd.read_csv(
        CHECKPOINT_FILE,
        encoding="utf-8-sig",
    )

    missing_columns = [
        column
        for column in CHECKPOINT_COLUMNS
        if column not in checkpoint.columns
    ]

    if missing_columns:
        raise ValueError(
            "Checkpoint has an incompatible schema. "
            f"Missing columns: {missing_columns}. "
            "Delete or back up the checkpoint before proceeding."
        )

    completed = {}

    for _, row in checkpoint.iterrows():

        if row["status"] != "COMPLETED":
            continue

        index = int(row["row_index"])

        if not 0 <= index < len(df):
            continue

        current_recipe = df.iloc[index]

        if (
            safe_text(row["source_recipe_id"])
            != safe_text(current_recipe["source_recipe_id"])
        ):
            continue

        if (
            safe_text(row["original_title"])
            != safe_text(current_recipe["title"])
        ):
            continue

        completed[index] = row.to_dict()

    return completed


def save_checkpoint(results):

    checkpoint = pd.DataFrame(
        list(results.values()),
        columns=CHECKPOINT_COLUMNS,
    )

    checkpoint = checkpoint.sort_values("row_index")

    checkpoint.to_csv(
        CHECKPOINT_FILE,
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# OUTPUT PREPARATION
# ============================================================

def prepare_output_columns(df):

    required_columns = [
        "recipe_id",
        "source_recipe_id",
        "title",
        "directions",
        "adapted_directions",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required input columns: {missing}"
        )

    if df["source_recipe_id"].isna().any():
        raise ValueError(
            "Missing source_recipe_id values."
        )

    if df["source_recipe_id"].duplicated().any():
        raise ValueError(
            "Duplicate source_recipe_id values found."
        )

    if df["title"].isna().any():
        raise ValueError(
            "Missing original recipe titles found."
        )

    df["original_title"] = df["title"]

    df = df.rename(
        columns={
            "adapted_directions": "steps"
        }
    )

    df["id"] = range(
        START_RECIPE_ID,
        START_RECIPE_ID + len(df),
    )

    df = df.drop(columns=["recipe_id"])

    return df


# ============================================================
# MAIN
# ============================================================

def main():

    print(f"\nStarting {MILESTONE}")
    print("=" * 60)

    print(f"Provider: {PROVIDER}")
    print(f"Model: {MODEL}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Concurrent batches: {MAX_WORKERS}")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    # --------------------------------------------------------
    # LOAD INPUT
    # --------------------------------------------------------

    input_df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig",
        low_memory=False,
    )

    original_input = input_df.copy()

    df = prepare_output_columns(input_df)

    total_recipes = len(df)

    print(f"\nInput recipes: {total_recipes}")
    print(f"First new recipe ID: {START_RECIPE_ID}")

    print(
        f"Last new recipe ID: "
        f"{START_RECIPE_ID + total_recipes - 1}"
    )

    df["_row_index"] = range(total_recipes)

    # --------------------------------------------------------
    # LOAD CHECKPOINT
    # --------------------------------------------------------

    checkpoint_results = load_checkpoint(df)

    remaining = [
        index
        for index in range(total_recipes)
        if index not in checkpoint_results
    ]

    print(
        f"\nAlready completed: "
        f"{len(checkpoint_results)}"
    )

    print(f"Remaining recipes: {len(remaining)}")

    # --------------------------------------------------------
    # CREATE BATCHES
    # --------------------------------------------------------

    remaining_df = df[
        df["_row_index"].isin(remaining)
    ].copy()

    batches = [
        remaining_df.iloc[start:start + BATCH_SIZE].copy()
        for start in range(0, len(remaining_df), BATCH_SIZE)
    ]

    print(f"Remaining batches: {len(batches)}")

    # --------------------------------------------------------
    # PROCESS BATCHES
    # --------------------------------------------------------

    if batches:

        with ThreadPoolExecutor(
            max_workers=MAX_WORKERS
        ) as executor:

            futures = {
                executor.submit(
                    simplify_recipe_batch,
                    batch_number,
                    batch,
                ): batch_number

                for batch_number, batch in enumerate(
                    batches,
                    start=1,
                )
            }

            completed_batches = 0

            for future in as_completed(futures):

                # Fatal API errors stop the pipeline here.
                # Already saved checkpoints remain intact.
                batch_result = future.result()

                completed_batches += 1

                for result in batch_result["results"]:

                    row_index = result["row_index"]

                    checkpoint_results[row_index] = result

                save_checkpoint(checkpoint_results)

                completed_in_batch = sum(
                    result["status"] == "COMPLETED"
                    for result in batch_result["results"]
                )

                print(
                    f"[Batch {completed_batches}/{len(batches)}] "
                    f"Recipes: {len(batch_result['results'])} | "
                    f"Completed: {completed_in_batch} | "
                    f"Status: {batch_result['status']}"
                )

    # --------------------------------------------------------
    # CHECKPOINT COMPLETENESS
    # --------------------------------------------------------

    missing_results = [
        index
        for index in range(total_recipes)
        if index not in checkpoint_results
    ]

    if missing_results:
        raise RuntimeError(
            f"Missing checkpoint results for rows: "
            f"{missing_results[:20]}"
        )

    results = pd.DataFrame(
        [
            checkpoint_results[index]
            for index in range(total_recipes)
        ]
    )

    results = results.sort_values("row_index")

    # --------------------------------------------------------
    # APPLY RESULTS
    # --------------------------------------------------------

    df["original_title"] = results[
        "original_title"
    ].values

    df["title"] = results["title"].values

    df["title_simplification_status"] = results[
        "status"
    ].values

    df = df.drop(columns=["_row_index"])

    # --------------------------------------------------------
    # SAVE OUTPUT
    # --------------------------------------------------------

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    completed = int(
        (results["status"] == "COMPLETED").sum()
    )

    review_required = int(
        (results["status"] == "REVIEW_REQUIRED").sum()
    )

    recorded_costs = pd.to_numeric(
        results["cost_usd"],
        errors="coerce",
    )

    known_cost_count = int(recorded_costs.notna().sum())

    recorded_cost = recorded_costs.sum(min_count=1)

    total_prompt_tokens = results[
        "prompt_tokens"
    ].sum()

    total_completion_tokens = results[
        "completion_tokens"
    ].sum()

    # --------------------------------------------------------
    # OUTPUT VALIDATION
    # --------------------------------------------------------

    output_df = pd.read_csv(
        OUTPUT_FILE,
        encoding="utf-8-sig",
        low_memory=False,
    )

    assert len(output_df) == total_recipes

    assert output_df["id"].tolist() == list(
        range(
            START_RECIPE_ID,
            START_RECIPE_ID + total_recipes,
        )
    )

    assert "recipe_id" not in output_df.columns
    assert "source_recipe_id" in output_df.columns
    assert "original_title" in output_df.columns
    assert "title" in output_df.columns
    assert "directions" in output_df.columns
    assert "steps" in output_df.columns
    assert "adapted_directions" not in output_df.columns

    assert output_df["original_title"].tolist() == (
        original_input["title"]
        .fillna("")
        .astype(str)
        .tolist()
    )

    assert output_df["directions"].fillna("").tolist() == (
        original_input["directions"].fillna("").tolist()
    )

    assert output_df["source_recipe_id"].tolist() == (
        original_input["source_recipe_id"].tolist()
    )

    assert output_df["steps"].fillna("").tolist() == (
        original_input["adapted_directions"]
        .fillna("")
        .tolist()
    )

    # --------------------------------------------------------
    # PIPELINE DECISION LOG
    # --------------------------------------------------------

    if recorded_cost is None:
        cost_description = (
            "OpenRouter did not return cost metadata."
        )
        cost_log_value = "not reported"
    else:
        cost_description = (
            f"Recorded OpenRouter API cost: "
            f"${recorded_cost:.6f}."
        )
        cost_log_value = f"${recorded_cost:.6f}"

    decision = (
        f"ORA title simplification processed using {PROVIDER} "
        f"with model {MODEL}, batches of {BATCH_SIZE} recipes "
        f"and {MAX_WORKERS} concurrent workers. "
        f"Completed checkpoint entries were retained when valid; "
        f"processing started from scratch if no checkpoint existed. "
        f"Original titles were preserved in original_title; "
        f"simplified titles were written to title. "
        f"adapted_directions was renamed to steps, while "
        f"original directions were preserved in directions. "
        f"New sequential A-GOS recipe IDs were generated "
        f"starting at {START_RECIPE_ID}. "
        f"JSON parsing and response validation were performed "
        f"locally in Python. "
        f"Total recipes: {total_recipes}; "
        f"completed: {completed}; "
        f"review required: {review_required}; "
        f"recorded API cost: {cost_log_value}. "
        f"{cost_description}"
    )

    log_pipeline(
        MILESTONE,
        "Decision",
        decision,
    )

    # --------------------------------------------------------
    # PRINT SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print(f"{MILESTONE} SUMMARY")
    print("=" * 60)

    print(f"Provider: {PROVIDER}")
    print(f"Model: {MODEL}")

    print(f"Total recipes: {total_recipes}")
    print(f"Completed: {completed}")
    print(f"Review required: {review_required}")

    print(f"Prompt tokens: {total_prompt_tokens}")
    print(f"Completion tokens: {total_completion_tokens}")

    if recorded_cost is None:
        print("Recorded API cost: Not returned by OpenRouter.")
    else:
        print(
            f"Recorded API cost: ${recorded_cost:.6f}"
        )

    print(
        f"Recipes with reported cost: "
        f"{known_cost_count}/{total_recipes}"
    )

    print("\nOutput:")
    print(OUTPUT_FILE)

    print("\nCheckpoint:")
    print(CHECKPOINT_FILE)

    if review_required:
        print(
            "\nWARNING: Some titles require review. "
            "Original titles were retained for those recipes."
        )
    else:
        print("\nAll recipe titles were successfully processed.")

    print("\nPipeline decision log updated.")

    print(f"\n{MILESTONE} finished.")
