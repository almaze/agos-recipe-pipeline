
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Literal
import json
import os
import time

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL = "qwen/qwen3.5-27b"

BATCH_SIZE = 1
INGREDIENTS_PER_REQUEST = 5

MAX_CONCURRENT_REQUESTS = 1
MAX_RETRIES = 3
MAX_BATCHES_PER_RUN = None

MAX_TOKENS = 4000

DATA_DIR = ROOT_DIR / "data" / "processed" / "hf"

INPUT_FILE = DATA_DIR / "hf_cuisine_classified.csv"

STAGING_FILE = DATA_DIR / "hf_recipes_staging_1.csv"
RAW_INGREDIENTS_FILE = DATA_DIR / "hf_recipe_ingredients_raw_2.csv"

CHECKPOINT_FILE = DATA_DIR / "hf_parsing_checkpoint_3.csv"
PARSED_FILE = DATA_DIR / "hf_recipe_ingredients_parsed_3.csv"

load_dotenv(ROOT_DIR / ".env")


# ============================================================
# PYDANTIC RESPONSE SCHEMAS
# ============================================================

class IngredientResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ingredient_index: StrictInt = Field(ge=0)

    quantity: StrictInt | StrictFloat | None
    unit: str | None

    ingredient: str = Field(min_length=1)

    size: str | None
    preparation: str | None

    ingredient_status: Literal["Essential", "Removable"]

    status_reason: str = Field(min_length=1)


class RecipeResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recipe_id: str
    ingredients: list[IngredientResult]


class BatchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recipes: list[RecipeResult]


# ============================================================
# LLM SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are a professional culinary data extraction assistant.

Your task is to parse recipe ingredients into structured data.

You will receive:
1. A recipe title.
2. The complete recipe directions.
3. The complete original ingredient list for context.
4. A subset of ingredients that you must parse in this request.

IMPORTANT:
Only parse the ingredients listed under "ingredients_to_parse".
The complete ingredient list is provided for recipe context only.

Return valid JSON using this structure:

{
    "recipes": [
        {
            "recipe_id": "HF_001",
            "ingredients": [
                {
                    "ingredient_index": 0,
                    "quantity": 2,
                    "unit": "tablespoons",
                    "ingredient": "vegetable oil",
                    "size": null,
                    "preparation": null,
                    "ingredient_status": "Essential",
                    "status_reason": "Used to cook the main ingredients."
                }
            ]
        }
    ]
}

RULES:

1. Return the exact recipe_id provided.

2. Return the exact ingredient_index provided for each ingredient.
   Never change, invent, or omit an index.

3. Do not return original_ingredient.
   Python will restore the exact original ingredient string.

4. Parse quantity as a number.
   Use null when no quantity is specified.

5. Parse unit separately from quantity.
   Examples:
   - tablespoons
   - teaspoons
   - cups
   - pounds
   - grams
   - milliliters
   - cloves
   - whole

6. Do not convert units.
   Preserve the original measurement unit.

7. When both the number of items and the weight per item are
   explicitly stated, calculate the total weight.

   Examples:
   - "2 (2 pound) beef roasts" means quantity 4, unit "pounds".
   - "1 (3 pound) chicken" means quantity 3, unit "pounds".
   - "2 beef roasts, 2 pounds each" means quantity 4, unit "pounds".

8. Do not assume a weight that is not explicitly provided.

   Example:
   - "2 beef roasts" means quantity 2, unit "whole".

9. Convert common fractions into decimal numbers.

   Examples:
   - 1/2 = 0.5
   - 1/3 = 0.3333
   - 2/3 = 0.6667
   - 1 1/3 = 1.3333

10. The ingredient field must contain the normalized ingredient name.
    Do not include quantity, unit, size, or preparation in this field.

11. Put descriptive size information in the size field.

    Examples:
    - large
    - medium
    - small
    - finely grated, only if it describes size rather than preparation

12. Put preparation information in the preparation field.

    Examples:
    - minced
    - diced
    - chopped
    - sliced
    - peeled
    - crushed
    - cut into pieces

13. Use null for size or preparation when not specified.

14. Determine ingredient_status using the complete recipe context.

    Essential:
    The ingredient contributes meaningfully to the dish's identity,
    structure, flavour, or cooking process.

    Removable:
    The ingredient can reasonably be omitted without fundamentally
    changing the dish. Examples may include optional garnishes
    or decorative toppings.

15. Do not classify an ingredient as Removable merely because
    another ingredient has a similar flavour or function.

16. Provide a concise status_reason of no more than 12 words.

17. Do not invent ingredients, quantities, measurements,
    preparation methods, or other information.

18. Return every ingredient in ingredients_to_parse exactly once.

19. Do not return ingredients that are not in ingredients_to_parse.

20. Return only valid JSON. Do not include Markdown or explanations.
"""


# ============================================================
# STAGE 1: PREPARE RECIPES
# ============================================================

def prepare_recipes():

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "title",
        "ingredients",
        "steps",
        "cuisine_id",
        "category_id",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["cuisine_id"] = pd.to_numeric(
        df["cuisine_id"],
        errors="coerce",
    ).astype("Int64")

    df["category_id"] = pd.to_numeric(
        df["category_id"],
        errors="coerce",
    ).astype("Int64")

    original_count = len(df)

    # Only recipes with an identified cuisine are eligible.
    df = df[df["cuisine_id"].notna()].copy()

    # Required recipe information must be available.
    for column in ["title", "ingredients", "steps"]:

        missing = df[column].isna() | (
            df[column].astype(str).str.strip() == ""
        )

        if missing.any():
            raise ValueError(
                f"{missing.sum()} eligible recipes have missing "
                f"or empty values in '{column}'."
            )

    # Assign readable sequential recipe IDs.
    df.insert(
        0,
        "recipe_id",
        [f"HF_{i:03d}" for i in range(1, len(df) + 1)],
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(STAGING_FILE, index=False)

    print("\nStage 1 completed.")
    print(f"Original recipes: {original_count}")
    print(f"Eligible recipes: {len(df)}")
    print(f"Excluded recipes: {original_count - len(df)}")
    print(f"Output: {STAGING_FILE.name}")

    return df


# ============================================================
# STAGE 2: EXTRACT INDIVIDUAL INGREDIENTS
# ============================================================

def extract_ingredients():

    df = pd.read_csv(STAGING_FILE)

    records = []

    for _, recipe in df.iterrows():

        ingredients = str(recipe["ingredients"]).split(";")

        for ingredient in ingredients:

            ingredient = ingredient.strip()

            if not ingredient:
                continue

            records.append({
                "recipe_id": recipe["recipe_id"],
                "original_ingredient": ingredient,
            })

    ingredients_df = pd.DataFrame(records)

    if ingredients_df.empty:
        raise ValueError("No ingredients were extracted.")

    recipes_without_ingredients = (
        set(df["recipe_id"])
        - set(ingredients_df["recipe_id"])
    )

    if recipes_without_ingredients:
        raise ValueError(
            "Recipes without extracted ingredients: "
            f"{recipes_without_ingredients}"
        )

    ingredients_df.to_csv(
        RAW_INGREDIENTS_FILE,
        index=False,
    )

    print("\nStage 2 completed.")
    print(f"Recipes processed: {df['recipe_id'].nunique()}")
    print(f"Ingredients extracted: {len(ingredients_df)}")
    print(f"Output: {RAW_INGREDIENTS_FILE.name}")

    return ingredients_df


# ============================================================
# STAGE 3: BUILD RECIPE BATCHES
# ============================================================

def build_recipe_batches(batch_size=BATCH_SIZE):

    recipes_df = pd.read_csv(STAGING_FILE)

    ingredients_df = pd.read_csv(
        RAW_INGREDIENTS_FILE,
        dtype={"recipe_id": str},
    )

    known_recipe_ids = set(recipes_df["recipe_id"])

    unknown_recipe_ids = (
        set(ingredients_df["recipe_id"])
        - known_recipe_ids
    )

    if unknown_recipe_ids:
        raise ValueError(
            f"Unknown recipe IDs in ingredient data: "
            f"{unknown_recipe_ids}"
        )

    batches = []

    for _, recipe in recipes_df.iterrows():

        recipe_id = recipe["recipe_id"]

        recipe_ingredients = ingredients_df.loc[
            ingredients_df["recipe_id"] == recipe_id,
            "original_ingredient",
        ].tolist()

        if not recipe_ingredients:
            raise ValueError(
                f"No ingredients found for {recipe_id}"
            )

        recipe_record = {
            "recipe_id": recipe_id,
            "title": recipe["title"],
            "steps": recipe["steps"],

            "ingredients": [
                {
                    "ingredient_index": index,
                    "original_ingredient": ingredient,
                }
                for index, ingredient in enumerate(
                    recipe_ingredients
                )
            ],
        }

        batches.append(recipe_record)

    grouped_batches = [
        batches[i:i + batch_size]
        for i in range(0, len(batches), batch_size)
    ]

    all_recipe_ids = [
        recipe["recipe_id"]
        for batch in grouped_batches
        for recipe in batch
    ]

    if len(all_recipe_ids) != len(set(all_recipe_ids)):
        raise ValueError("Duplicate recipe IDs found in batches.")

    if set(all_recipe_ids) != known_recipe_ids:
        raise ValueError("Some recipes are missing from batches.")

    print("\nStage 3 completed.")
    print(f"Recipes prepared: {len(batches)}")
    print(f"Ingredient records: {len(ingredients_df)}")
    print(f"Batch size: {batch_size}")
    print(f"Total batches: {len(grouped_batches)}")

    return grouped_batches


# ============================================================
# STAGE 4: BUILD LLM REQUEST
# ============================================================

def build_user_prompt(recipe, ingredients_to_parse):

    request_data = {
        "recipe_id": recipe["recipe_id"],
        "title": recipe["title"],
        "steps": recipe["steps"],

        # Full list gives the model recipe context.
        "recipe_context_ingredients": recipe["ingredients"],

        # Only these ingredients should be parsed in this request.
        "ingredients_to_parse": ingredients_to_parse,
    }

    return json.dumps(
        request_data,
        ensure_ascii=False,
    )


# ============================================================
# STAGE 5: VALIDATE LLM RESPONSE
# ============================================================

def validate_batch_response(response, recipe, expected_indices):

    result = BatchResult.model_validate(response)

    if len(result.recipes) != 1:
        raise ValueError(
            "Expected exactly one recipe in the response."
        )

    returned_recipe = result.recipes[0]

    if returned_recipe.recipe_id != recipe["recipe_id"]:
        raise ValueError(
            f"Recipe ID mismatch. Expected "
            f"{recipe['recipe_id']}, received "
            f"{returned_recipe.recipe_id}."
        )

    expected = Counter(expected_indices)

    returned = Counter(
        ingredient.ingredient_index
        for ingredient in returned_recipe.ingredients
    )

    if expected != returned:

        missing = expected - returned
        unexpected = returned - expected

        raise ValueError(
            f"Ingredient index mismatch for "
            f"{recipe['recipe_id']}. "
            f"Missing: {list(missing.elements())}; "
            f"Unexpected: {list(unexpected.elements())}"
        )

    return returned_recipe


# ============================================================
# STAGE 6: PROCESS ONE INGREDIENT CHUNK
# ============================================================


def process_ingredient_chunk(client, recipe, ingredient_chunk):

    expected_indices = [
        ingredient["ingredient_index"]
        for ingredient in ingredient_chunk
    ]

    prompt = build_user_prompt(recipe, ingredient_chunk)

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
                },
            )


            # Capture usage before attempting response validation.
            usage = completion.usage

            if usage:
                usage_data = usage.model_dump()

                total_prompt_tokens += usage.prompt_tokens or 0
                total_completion_tokens += usage.completion_tokens or 0

                request_cost = usage_data.get("cost")

                if request_cost is not None:
                    total_cost += float(request_cost)

            choice = completion.choices[0]
            message = choice.message

            if not message.content:
                raise ValueError(
                    f"Empty response. "
                    f"Finish reason: {choice.finish_reason}. "
                    f"Response ID: {completion.id}"
                )

            response_data = json.loads(message.content)

            validated_recipe = validate_batch_response(
                response_data,
                recipe,
                expected_indices,
            )

            return (
                validated_recipe,
                total_prompt_tokens,
                total_completion_tokens,
                total_cost,
            )

        except Exception as error:

            print(
                f"Attempt {attempt}/{MAX_RETRIES} failed "
                f"for {recipe['recipe_id']}: {error}"
            )

            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"Failed to process ingredient chunk for "
                    f"{recipe['recipe_id']}. "
                    f"Tokens: {total_prompt_tokens + total_completion_tokens}, "
                    f"Cost: ${total_cost:.6f}"
                ) from error

            if "rate_limit_exceeded" in str(error).lower():
                time.sleep(60)
            else:
                time.sleep(2 ** attempt)

    raise RuntimeError("Unexpected processing failure.")

# ============================================================
# STAGE 7: PROCESS COMPLETE RECIPE BATCH
# ============================================================


def process_batch(batch, batch_number):

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY was not found in the environment."
        )

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    records = []

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cost = 0.0

    for recipe in batch:

        recipe_id = recipe["recipe_id"]

        print(f"\nProcessing {recipe_id}...")
        print(f"Original ingredients: {len(recipe['ingredients'])}")

        original_ingredients = {
            ingredient["ingredient_index"]: ingredient["original_ingredient"]
            for ingredient in recipe["ingredients"]
        }

        parsed_ingredients = []

        ingredient_chunks = [
            recipe["ingredients"][i:i + INGREDIENTS_PER_REQUEST]
            for i in range(
                0,
                len(recipe["ingredients"]),
                INGREDIENTS_PER_REQUEST,
            )
        ]

        print(f"Requests required: {len(ingredient_chunks)}")

        for chunk_number, ingredient_chunk in enumerate(
            ingredient_chunks,
            start=1,
        ):

            print(
                f"  Processing chunk {chunk_number}/"
                f"{len(ingredient_chunks)} "
                f"({len(ingredient_chunk)} ingredients)"
            )

            (
                validated_recipe,
                prompt_tokens,
                completion_tokens,
                request_cost,
            ) = process_ingredient_chunk(
                client,
                recipe,
                ingredient_chunk,
            )

            parsed_ingredients.extend(validated_recipe.ingredients)

            total_prompt_tokens += prompt_tokens
            total_completion_tokens += completion_tokens
            total_cost += request_cost

        expected_indices = Counter(original_ingredients.keys())

        returned_indices = Counter(
            ingredient.ingredient_index
            for ingredient in parsed_ingredients
        )

        if expected_indices != returned_indices:
            raise ValueError(
                f"Combined ingredient index mismatch for {recipe_id}."
            )

        for ingredient in parsed_ingredients:

            original_ingredient = original_ingredients[
                ingredient.ingredient_index
            ]

            records.append({
                "recipe_id": recipe_id,
                "original_ingredient": original_ingredient,
                "quantity": ingredient.quantity,
                "unit": ingredient.unit,
                "ingredient": ingredient.ingredient,
                "size": ingredient.size,
                "preparation": ingredient.preparation,
                "ingredient_status": ingredient.ingredient_status,
                "status_reason": ingredient.status_reason,
                "processing_status": "COMPLETED",
            })

        print(
            f"{recipe_id} completed: "
            f"{len(parsed_ingredients)} ingredients."
        )

    return (
        records,
        total_prompt_tokens,
        total_completion_tokens,
        total_cost,
        batch_number,
    )

# ============================================================
# STAGE 8: SAVE CHECKPOINT
# ============================================================

def save_checkpoint(records, batch_recipe_ids):

    new_df = pd.DataFrame(records)

    if CHECKPOINT_FILE.exists():

        existing_df = pd.read_csv(
            CHECKPOINT_FILE,
            dtype={"recipe_id": str},
        )

        # Replace existing records for the recipes being saved.
        existing_df = existing_df[
            ~existing_df["recipe_id"].isin(batch_recipe_ids)
        ]

        checkpoint_df = pd.concat(
            [existing_df, new_df],
            ignore_index=True,
        )

    else:
        checkpoint_df = new_df

    checkpoint_df.to_csv(
        CHECKPOINT_FILE,
        index=False,
    )

    print(
        f"Checkpoint saved for: {', '.join(batch_recipe_ids)}"
    )


# ============================================================
# STAGE 9: IDENTIFY COMPLETED RECIPES
# ============================================================

def get_completed_recipe_ids(batches):

    if not CHECKPOINT_FILE.exists():
        return set()

    checkpoint_df = pd.read_csv(
        CHECKPOINT_FILE,
        dtype={"recipe_id": str},
    )

    completed_ids = set()

    for batch in batches:

        for recipe in batch:

            recipe_id = recipe["recipe_id"]

            expected = Counter(
                ingredient["original_ingredient"]
                for ingredient in recipe["ingredients"]
            )

            recipe_checkpoint = checkpoint_df[
                checkpoint_df["recipe_id"] == recipe_id
            ]

            if recipe_checkpoint.empty:
                continue

            actual = Counter(
                recipe_checkpoint["original_ingredient"]
            )

            all_completed = (
                recipe_checkpoint["processing_status"]
                .eq("COMPLETED")
                .all()
            )

            if expected == actual and all_completed:
                completed_ids.add(recipe_id)

    return completed_ids


# ============================================================
# STAGE 10: PROCESS ALL BATCHES
# ============================================================


def process_all_batches(batches):

    completed_ids = get_completed_recipe_ids(batches)

    pending_batches = [
        batch
        for batch in batches
        if not all(
            recipe["recipe_id"] in completed_ids
            for recipe in batch
        )
    ]

    print("\nProcessing summary")
    print(f"Already completed: {len(completed_ids)}")
    print(f"Pending batches: {len(pending_batches)}")

    if not pending_batches:
        print("All recipes have already been processed.")
        return

    if MAX_BATCHES_PER_RUN is not None:
        pending_batches = pending_batches[:MAX_BATCHES_PER_RUN]

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cost = 0.0

    errors = []

    with ThreadPoolExecutor(
        max_workers=MAX_CONCURRENT_REQUESTS
    ) as executor:

        futures = {
            executor.submit(
                process_batch,
                batch,
                index,
            ): batch
            for index, batch in enumerate(
                pending_batches,
                start=1,
            )
        }

        for future in as_completed(futures):

            batch = futures[future]

            batch_recipe_ids = [
                recipe["recipe_id"]
                for recipe in batch
            ]

            try:

                (
                    records,
                    prompt_tokens,
                    completion_tokens,
                    batch_cost,
                    batch_number,
                ) = future.result()

                save_checkpoint(
                    records,
                    batch_recipe_ids,
                )

                total_prompt_tokens += prompt_tokens
                total_completion_tokens += completion_tokens
                total_cost += batch_cost

            except Exception as error:

                errors.append({
                    "recipe_ids": batch_recipe_ids,
                    "error": str(error),
                })

                print(
                    f"\nBatch failed for {batch_recipe_ids}: "
                    f"{error}"
                )

                print("Stopping pipeline to prevent further failed requests.")
                break

    print("\nProcessing run completed.")
    print(f"Prompt tokens: {total_prompt_tokens}")
    print(f"Completion tokens: {total_completion_tokens}")
    print(
        f"Total tokens: "
        f"{total_prompt_tokens + total_completion_tokens}"
    )
    print(f"Actual API cost: ${total_cost:.6f}")
    print(f"Failed batches: {len(errors)}")

    if errors:
        print("\nErrors:")
        for error in errors:
            print(error)

# ============================================================
# STAGE 11: EXPORT FINAL PARSED INGREDIENTS
# ============================================================

def export_parsed_ingredients():

    if not CHECKPOINT_FILE.exists():
        raise FileNotFoundError(
            "No checkpoint file exists. Process recipes first."
        )

    raw_df = pd.read_csv(
        RAW_INGREDIENTS_FILE,
        dtype={"recipe_id": str},
    )

    checkpoint_df = pd.read_csv(
        CHECKPOINT_FILE,
        dtype={"recipe_id": str},
    )

    required_columns = [
        "recipe_id",
        "original_ingredient",
        "quantity",
        "unit",
        "ingredient",
        "size",
        "preparation",
        "ingredient_status",
        "status_reason",
        "processing_status",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in checkpoint_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Checkpoint is missing columns: {missing_columns}"
        )

    if not checkpoint_df["processing_status"].eq("COMPLETED").all():
        raise ValueError(
            "Some ingredient records are not completed."
        )

    expected = Counter(
        zip(
            raw_df["recipe_id"],
            raw_df["original_ingredient"],
        )
    )

    actual = Counter(
        zip(
            checkpoint_df["recipe_id"],
            checkpoint_df["original_ingredient"],
        )
    )

    if expected != actual:

        missing = expected - actual
        unexpected = actual - expected

        raise ValueError(
            "Final ingredient coverage validation failed.\n"
            f"Missing records: {list(missing.elements())[:10]}\n"
            f"Unexpected records: {list(unexpected.elements())[:10]}"
        )

    final_columns = [
        "recipe_id",
        "original_ingredient",
        "quantity",
        "unit",
        "ingredient",
        "size",
        "preparation",
        "ingredient_status",
        "status_reason",
    ]

    parsed_df = checkpoint_df[final_columns].copy()

    parsed_df.to_csv(
        PARSED_FILE,
        index=False,
    )

    print("\nStage 11 completed.")
    print(f"Parsed ingredient records: {len(parsed_df)}")
    print(f"Recipes: {parsed_df['recipe_id'].nunique()}")
    print(f"Output: {PARSED_FILE.name}")


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    prepare_recipes()

    extract_ingredients()

    batches = build_recipe_batches()

    process_all_batches(batches)

    export_parsed_ingredients()
