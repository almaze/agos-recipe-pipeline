
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import time

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from config import HF_PROCESSED_DIR, PROJECT_ROOT


# ============================================================
# CONFIGURATION
# ============================================================

MILESTONE = " Title Simplification"

HF_DIR = HF_PROCESSED_DIR

INPUT_FILE = HF_DIR / "hf_recipes_adapted_8.csv"
OUTPUT_FILE = HF_DIR / "hf_recipes_adapted_9.csv"

CHECKPOINT_FILE = HF_DIR / "hf_recipe_title_checkpoint_9.csv"

START_RECIPE_ID = 444

MODEL = "openai/gpt-4.1"

MAX_WORKERS = 3
MAX_RETRIES = 3
REQUEST_TIMEOUT = 120
MAX_TOKENS = 300


CONTEXT_COLUMNS = [
    "category",
    "category_name",
    "cuisine",
    "cuisine_name",
    "description",
    "ingredients",
    "adapted_ingredients",
    "ingredient_list",
    "original_steps",
    "steps",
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
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY,
    timeout=REQUEST_TIMEOUT,
)


# ============================================================
# PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are an expert recipe editor working on a recipe standardisation
project.

Your task is to simplify recipe titles into concise, accurate display
titles.

Follow these rules:

1. Remove promotional or subjective adjectives such as:
   fast, quick, tasty, yummy, delicious, gourmet, amazing and best.

2. Remove a cuisine adjective when it adds no meaningful distinction
   to the identity of the dish.

3. Generalise or remove an ingredient name only when the dish remains
   accurately described without it.

4. Preserve defining ingredients, cooking methods and dish identities.

5. Do not change a title merely to make it shorter if doing so makes
   the dish inaccurate or ambiguous.

6. Do not invent a different dish or cooking method.

7. If the original title is already concise and accurate, return it
   unchanged.

8. Return only the simplified title. Do not include explanations.

9. CRITICAL: Preserve cooking methods and preparation techniques
   that distinguish one recipe from another.

   Never remove a cooking-method descriptor merely to shorten a title.

   Examples:
   - Baked Chicken with Garlic must not become Garlic Chicken.
   - Fried Chicken with Garlic must not become Garlic Chicken.
   - Grilled Chicken with Garlic must not become Garlic Chicken.

   Baked, fried and grilled chicken are distinct preparations.

10. Preserve meaningful distinctions in cooking techniques,
    including baking, frying, grilling, roasting, steaming,
    boiling, braising, smoking, stir-frying, slow-cooking,
    deep-frying and pan-frying.

11. When removing promotional adjectives or unnecessary wording,
    ensure that the resulting title still identifies the recipe's
    defining cooking method.

12. Cooking methods may appear anywhere in the original title.
    Preserve them regardless of their position in the title.

13. Never infer or invent a cooking method that is not supported
    by the original title or recipe context.

14. Remove personal names, chef attributions, recipe-author
    names and promotional phrases when they do not identify
    a defining feature of the dish.

15. Preserve meaningful recipe distinctions, but do not retain
    author names, promotional wording or subjective descriptions
    merely to make otherwise identical dish titles different.

Return valid JSON in this exact format:
{
    "title": "Simplified recipe title"
}
"""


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


def build_user_prompt(original_title, recipe_context):

    return f"""
Simplify the following recipe title according to the instructions.

Original title:
{original_title}

Recipe context:
{json.dumps(recipe_context, ensure_ascii=False, indent=2)}

Return the simplified title in the required JSON format.
"""


# ============================================================
# RESPONSE VALIDATION
# ============================================================

def validate_title_response(response):

    if not isinstance(response, dict):
        raise ValueError("Model response is not a JSON object.")

    title = response.get("title")

    if not isinstance(title, str) or not title.strip():
        raise ValueError("Model returned an empty or invalid title.")

    title = title.strip()

    if len(title) > 200:
        raise ValueError("Generated title is unusually long.")

    if "\n" in title or "\r" in title:
        raise ValueError("Generated title contains line breaks.")

    return title


# ============================================================
# OPENROUTER REQUEST
# ============================================================

def simplify_recipe_title(row_index, recipe):

    original_title = safe_text(recipe["original_title"])
    recipe_context = build_recipe_context(recipe)

    prompt = build_user_prompt(
        original_title,
        recipe_context,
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
            )

            usage = completion.usage

            if usage:

                usage_data = usage.model_dump()

                total_prompt_tokens += usage.prompt_tokens or 0

                total_completion_tokens += (
                    usage.completion_tokens or 0
                )

                request_cost = usage_data.get("cost")

                if request_cost is not None:
                    total_cost += float(request_cost)

            content = completion.choices[0].message.content

            if not content:
                raise ValueError("Empty model response.")

            response = json.loads(content)

            simplified_title = validate_title_response(response)

            return {
                "row_index": row_index,
                "original_title": original_title,
                "title": simplified_title,
                "status": "COMPLETED",
                "error": "",
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "cost_usd": total_cost,
            }

        except Exception as error:

            print(
                f"Row {row_index}: attempt {attempt} failed: {error}"
            )

            if attempt < MAX_RETRIES:
                time.sleep(2 * attempt)

    return {
        "row_index": row_index,
        "original_title": original_title,
        "title": original_title,
        "status": "REVIEW_REQUIRED",
        "error": f"Failed after {MAX_RETRIES} attempts",
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "cost_usd": total_cost,
    }


# ============================================================
# CHECKPOINT
# ============================================================

CHECKPOINT_COLUMNS = [
    "row_index",
    "original_title",
    "title",
    "status",
    "error",
    "prompt_tokens",
    "completion_tokens",
    "cost_usd",
]


def load_checkpoint():

    if not CHECKPOINT_FILE.exists():
        return {}

    checkpoint = pd.read_csv(CHECKPOINT_FILE)

    completed = {}

    for _, row in checkpoint.iterrows():

        if row["status"] == "COMPLETED":

            completed[int(row["row_index"])] = row.to_dict()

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
    if "title" not in df.columns:
        raise ValueError("Input file must contain a title column.")

    if "adapted_directions" not in df.columns:
        raise ValueError("Input file must contain adapted_directions.")

    # Preserve original title.
    df["original_title"] = df["title"]

    # Rename adapted directions for A-GOS.
    df = df.rename(columns={"adapted_directions": "steps"})

    # Generate new A-GOS recipe IDs.
    df["id"] = range(444, 444 + len(df))

    # Remove original source recipe IDs.
    if "recipe_id" in df.columns:
        df = df.drop(columns=["recipe_id"])

    return df


# ============================================================
# MAIN
# ============================================================

def main():

    print(f"\nStarting {MILESTONE}")
    print("=" * 60)
    print(f"Model: {MODEL}")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig",
        low_memory=False,
    )

    df = prepare_output_columns(df)

    total_recipes = len(df)

    print(f"Input recipes: {total_recipes}")
    print(f"First new recipe ID: {START_RECIPE_ID}")
    print(
        f"Last new recipe ID: "
        f"{START_RECIPE_ID + total_recipes - 1}"
    )

    checkpoint_results = load_checkpoint()

    # Reject checkpoint indices outside the current input range.
    checkpoint_results = {
        index: result
        for index, result in checkpoint_results.items()
        if 0 <= index < total_recipes
    }

    remaining = [
        index
        for index in range(total_recipes)
        if index not in checkpoint_results
    ]

    print(f"Already completed: {len(checkpoint_results)}")
    print(f"Remaining: {len(remaining)}")

    if remaining:

        with ThreadPoolExecutor(
            max_workers=MAX_WORKERS
        ) as executor:

            futures = {
                executor.submit(
                    simplify_recipe_title,
                    index,
                    df.iloc[index],
                ): index
                for index in remaining
            }

            for future in as_completed(futures):

                result = future.result()

                row_index = result["row_index"]

                checkpoint_results[row_index] = result

                save_checkpoint(checkpoint_results)

                print(
                    f"[{len(checkpoint_results)}/{total_recipes}] "
                    f"{result['original_title']} -> "
                    f"{result['title']} "
                    f"({result['status']})"
                )

    # ========================================================
    # APPLY RESULTS
    # ========================================================

    results = pd.DataFrame(
        [
            checkpoint_results[index]
            for index in range(total_recipes)
        ]
    )

    results = results.sort_values("row_index")

    df["original_title"] = results[
        "original_title"
    ].values

    df["title"] = results["title"].values

    df["title_simplification_status"] = results[
        "status"
    ].values

    # ========================================================
    # SAVE OUTPUT
    # ========================================================

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    completed = int(
        (results["status"] == "COMPLETED").sum()
    )

    review_required = int(
        (results["status"] == "REVIEW_REQUIRED").sum()
    )

    total_cost = results["cost_usd"].sum()

    total_prompt_tokens = results["prompt_tokens"].sum()

    total_completion_tokens = results[
        "completion_tokens"
    ].sum()

    # Validate output.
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
    assert "original_title" in output_df.columns
    assert "title" in output_df.columns
    assert "directions" in output_df.columns
    assert "steps" in output_df.columns
    assert "adapted_directions" not in output_df.columns

    assert output_df["id"].tolist() == list(range(444, 444 + len(output_df)))

    print("\n" + "=" * 60)
    print(f"{MILESTONE} SUMMARY")
    print("=" * 60)

    print(f"Total recipes: {total_recipes}")
    print(f"Completed: {completed}")
    print(f"Review required: {review_required}")
    print(f"Prompt tokens: {total_prompt_tokens}")
    print(f"Completion tokens: {total_completion_tokens}")
    print(f"Total API cost: ${total_cost:.6f}")

    print("\nOutput:")
    print(OUTPUT_FILE)

    print("\nCheckpoint:")
    print(CHECKPOINT_FILE)

    if review_required:
        print(
            "\nWARNING: Some titles require review. "
            "They retain their original titles in the output."
        )
    else:
        print("\nAll recipe titles were successfully processed.")

    print(f"\n{MILESTONE} finished.")