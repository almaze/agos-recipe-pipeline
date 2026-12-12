import re
import pandas as pd

from ingredient_parser import parse_ingredient
from config import HF_PROCESSED_DIR
from src.utils.pipeline_logger import log_pipeline


# Configuration
START_RECIPE_ID = 444

INPUT_FILE = HF_PROCESSED_DIR / "hf_target_cuisines_3.csv"
RECIPE_OUTPUT_FILE = HF_PROCESSED_DIR / "hf_recipes_4.csv"
INGREDIENT_OUTPUT_FILE = HF_PROCESSED_DIR / "hf_ingredients_4.csv"


def extract_text(value):
    """Convert NLP parser output into readable text."""

    if value is None:
        return ""

    if isinstance(value, (list, tuple)):
        return ", ".join(
            str(getattr(item, "text", item))
            for item in value
        )

    return str(getattr(value, "text", value))


def extract_size(original, ingredient):
    """Extract common ingredient size descriptions."""

    size_pattern = (
        r"\b(extra[- ]large|extra[- ]small|"
        r"large|medium|small)\b"
    )

    match = re.search(size_pattern, original, re.IGNORECASE)

    if match:
        size = match.group(0)

        ingredient = re.sub(
            size_pattern,
            "",
            ingredient,
            count=1,
            flags=re.IGNORECASE
        ).strip()

        return size, ingredient

    weight_pattern = (
        r"\((\d+(?:\.\d+)?\s*"
        r"(?:pounds?|lbs?|ounces?|oz|kg|g))\)"
    )

    match = re.search(weight_pattern, original, re.IGNORECASE)

    if match:
        return match.group(1), ingredient

    return "", ingredient


def parse_single_ingredient(original_ingredient):

    parsed = parse_ingredient(original_ingredient)

    # Extract ingredient name
    ingredient = extract_text(
        getattr(parsed, "name", None)
    )

    # Extract quantity and unit
    amounts = getattr(parsed, "amount", None) or []

    quantity = ""
    unit = ""

    if amounts:
        amount = amounts[0]

        quantity_value = getattr(amount, "quantity", None)
        unit_value = getattr(amount, "unit", None)

        if quantity_value is not None:
            quantity = str(quantity_value)

        if unit_value is not None:
            unit = str(
                getattr(unit_value, "name", unit_value)
            )

    # Extract preparation
    preparation = extract_text(
        getattr(parsed, "preparation", None)
    )

    # Extract size
    size, ingredient = extract_size(
        original_ingredient,
        ingredient
    )

    return {
        "quantity": quantity,
        "unit": unit,
        "ingredient": ingredient,
        "size": size,
        "preparation": preparation
    }


def split_combined_ingredients(ingredients_df):

    rows = []

    for _, row in ingredients_df.iterrows():

        ingredient_name = str(row["ingredient"]).strip()

        # Split only the parsed ingredient field on commas or semicolons
        names = [
            name.strip()
            for name in re.split(r"[,;]", ingredient_name)
            if name.strip()
        ]

        # Preserve failed parsing records
        if not names:
            rows.append(row.copy())
            continue

        for name in names:

            new_row = row.copy()

            # Update only the parsed ingredient name
            new_row["ingredient"] = name

            # Preserve the complete original source ingredient line
            rows.append(new_row)

    result = pd.DataFrame(rows)

    # Recalculate ingredient index within each recipe
    result["ingredient_index"] = (
        result.groupby("recipe_id").cumcount() + 1
    )

    return result


def parse_hf_ingredients():

    print("\nStarting M07 - HF Ingredient Extraction and Parsing")

    # Check that the input file exists
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    # Load recipes
    df = pd.read_csv(INPUT_FILE)

    required_columns = ["ingredients"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    total_recipes = len(df)

    if total_recipes == 0:
        raise ValueError("M07 input contains no recipes.")

    # Assign recipe IDs
    if "recipe_id" not in df.columns:

        df.insert(
            0,
            "recipe_id",
            range(
                START_RECIPE_ID,
                START_RECIPE_ID + total_recipes
            )
        )

    else:
        df["recipe_id"] = df["recipe_id"].astype("Int64")

    # Validate recipe IDs
    if df["recipe_id"].isna().any():
        raise ValueError("Missing recipe_id values found.")

    if df["recipe_id"].duplicated().any():
        raise ValueError("Duplicate recipe_id values found.")

    expected_ids = list(
        range(
            START_RECIPE_ID,
            START_RECIPE_ID + total_recipes
        )
    )

    if df["recipe_id"].tolist() != expected_ids:
        raise ValueError(
            "Recipe IDs must be sequential, starting from 444."
        )

    # Save recipe records with assigned IDs
    RECIPE_OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        RECIPE_OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    ingredient_records = []

    total_ingredients = 0
    failed_ingredients = 0

    # Process recipes
    for _, recipe in df.iterrows():

        recipe_id = int(recipe["recipe_id"])

        ingredients_text = recipe["ingredients"]

        if pd.isna(ingredients_text):
            continue

        # Split ingredients using semicolons
        original_ingredients = [
            item.strip()
            for item in str(ingredients_text).split(";")
            if item.strip()
        ]

        for ingredient_index, original in enumerate(
            original_ingredients,
            start=1
        ):

            total_ingredients += 1

            try:
                parsed_data = parse_single_ingredient(original)

                ingredient_records.append({
                    "recipe_id": recipe_id,
                    "ingredient_index": ingredient_index,
                    "original_ingredient": original,
                    **parsed_data,
                    "parsing_status": "COMPLETED"
                })

            except Exception as error:

                failed_ingredients += 1

                ingredient_records.append({
                    "recipe_id": recipe_id,
                    "ingredient_index": ingredient_index,
                    "original_ingredient": original,
                    "quantity": "",
                    "unit": "",
                    "ingredient": "",
                    "size": "",
                    "preparation": "",
                    "parsing_status": "FAILED"
                })

                print(
                    f"Parsing failed for recipe {recipe_id}: "
                    f"{original} | {error}"
                )

    # Create output dataframe
    ingredient_columns = [
        "recipe_id",
        "ingredient_index",
        "original_ingredient",
        "quantity",
        "unit",
        "ingredient",
        "size",
        "preparation",
        "parsing_status"
    ]

    ingredients_df = pd.DataFrame(
        ingredient_records,
        columns=ingredient_columns
    )

    # Split combined ingredient names
    ingredients_df = split_combined_ingredients(
        ingredients_df
    )

    # Validate ingredient records
    if not ingredients_df.empty:

        if ingredients_df["recipe_id"].isna().any():
            raise ValueError(
                "Missing recipe_id in ingredient output."
            )

        if ingredients_df["original_ingredient"].isna().any():
            raise ValueError(
                "Missing original ingredient text."
            )

        invalid_recipe_ids = set(
            ingredients_df["recipe_id"]
        ) - set(df["recipe_id"])

        if invalid_recipe_ids:
            raise ValueError(
                "Ingredient output contains unknown recipe IDs."
            )

        # Confirm failed records were preserved
        output_failed = (
            ingredients_df["parsing_status"] == "FAILED"
        ).sum()

        if output_failed != failed_ingredients:
            raise ValueError(
                "Failed ingredient records were not preserved."
            )

    # Save ingredient records
    ingredients_df.to_csv(
        INGREDIENT_OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    successful = total_ingredients - failed_ingredients

    print("\nM07 INGREDIENT PARSING SUMMARY")
    print("=" * 45)
    print(f"Total recipes: {total_recipes}")
    print(f"Recipe ID range: {START_RECIPE_ID}–{START_RECIPE_ID + total_recipes - 1}")
    print(f"Total ingredients: {total_ingredients}")
    print(f"Successfully parsed: {successful}")
    print(f"Failed: {failed_ingredients}")
    print(f"Recipe output: {RECIPE_OUTPUT_FILE}")
    print(f"Ingredient output: {INGREDIENT_OUTPUT_FILE}")

    # Log decision
    log_pipeline(
        "M07 - HF Ingredient Extraction and Parsing",
        "Decision",
        (
            f"Processed {total_ingredients} ingredients from "
            f"{total_recipes} recipes. "
            f"Successfully parsed: {successful}. "
            f"Failed: {failed_ingredients}."
        )
    )

    # Log review
    log_pipeline(
        "M07 - HF Ingredient Extraction and Parsing",
        "Review",
        (
            "Review failed parsing records and verify that original "
            "ingredient text and recipe IDs are preserved."
        )
    )

    # Stop downstream processing if parsing failed
    if failed_ingredients:
        raise ValueError(
            f"M07 incomplete: {failed_ingredients} ingredients failed parsing."
        )

    print("\nM07 completed successfully.")

    return df, ingredients_df