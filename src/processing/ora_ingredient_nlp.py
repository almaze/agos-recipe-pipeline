
import re
import pandas as pd

from ingredient_parser import parse_ingredient
from config import PROCESSED_DATA_DIR
from src.utils.pipeline_logger import log_pipeline


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ORA_DIR = PROCESSED_DATA_DIR / "ora"

INPUT_FILE = ORA_DIR / "ora_ingredients_7.csv"
OUTPUT_FILE = ORA_DIR / "ora_nlp_ingredients_8.csv"


# --------------------------------------------------
# NLP OUTPUT EXTRACTION
# --------------------------------------------------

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


# --------------------------------------------------
# SIZE EXTRACTION
# --------------------------------------------------

def extract_size(original, ingredient):
    """Extract common ingredient size descriptions."""

    size_pattern = (
        r"\b(extra[- ]large|extra[- ]small|"
        r"large|medium|small)\b"
    )

    match = re.search(
        size_pattern,
        original,
        re.IGNORECASE
    )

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

    match = re.search(
        weight_pattern,
        original,
        re.IGNORECASE
    )

    if match:
        return match.group(1), ingredient

    return "", ingredient


# --------------------------------------------------
# SINGLE INGREDIENT NLP PARSING
# --------------------------------------------------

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

        quantity_value = getattr(
            amount,
            "quantity",
            None
        )

        unit_value = getattr(
            amount,
            "unit",
            None
        )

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


# --------------------------------------------------
# MAIN NLP PROCESSING FUNCTION
# --------------------------------------------------

def parse_ora_ingredients_nlp():

    print("\nStarting ORA M11 - NLP Ingredient Parsing")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    ingredients_df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "recipe_id",
        "ingredient_index",
        "original_ingredient"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in ingredients_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if ingredients_df.empty:
        raise ValueError("Ingredient input dataset is empty.")

    if ingredients_df["recipe_id"].isna().any():
        raise ValueError("Missing recipe_id values detected.")

    if ingredients_df["original_ingredient"].isna().any():
        raise ValueError(
            "Missing original_ingredient values detected."
        )

    if ingredients_df.duplicated(
        subset=["recipe_id", "ingredient_index"]
    ).any():
        raise ValueError(
            "Duplicate recipe_id and ingredient_index combinations found."
        )

    total_ingredients = len(ingredients_df)

    ingredient_records = []

    failed_ingredients = 0

    # --------------------------------------------------
    # PROCESS EACH EXTRACTED INGREDIENT
    # --------------------------------------------------

    for _, row in ingredients_df.iterrows():

        original = str(row["original_ingredient"])

        record = {
            "recipe_id": row["recipe_id"],
            "ingredient_index": row["ingredient_index"],
            "original_ingredient": original
        }

        try:

            parsed_data = parse_single_ingredient(original)

            record.update(parsed_data)

            record["parsing_status"] = "COMPLETED"

        except Exception as error:

            failed_ingredients += 1

            record.update({
                "quantity": "",
                "unit": "",
                "ingredient": "",
                "size": "",
                "preparation": "",
                "parsing_status": "FAILED"
            })

            print(
                f"Parsing failed for recipe "
                f"{row['recipe_id']}: "
                f"{original} | {error}"
            )

        ingredient_records.append(record)

    # --------------------------------------------------
    # CREATE OUTPUT DATAFRAME
    # --------------------------------------------------

    output_df = pd.DataFrame(ingredient_records)

    # --------------------------------------------------
    # VALIDATION
    # --------------------------------------------------

    if len(output_df) != total_ingredients:
        raise ValueError(
            "Output ingredient count does not match input count."
        )

    if output_df["recipe_id"].isna().any():
        raise ValueError(
            "Missing recipe_id values in NLP output."
        )

    if output_df["original_ingredient"].isna().any():
        raise ValueError(
            "Missing original ingredient text in NLP output."
        )

    if not output_df["original_ingredient"].equals(
        ingredients_df["original_ingredient"].reset_index(drop=True)
    ):
        raise ValueError(
            "Original ingredient wording or ordering was changed."
        )

    # --------------------------------------------------
    # SAVE OUTPUT
    # --------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------
    # RESULTS
    # --------------------------------------------------

    successful = total_ingredients - failed_ingredients

    print("\nORA M11 NLP PARSING SUMMARY")
    print("=" * 45)

    print(f"Total ingredients: {total_ingredients}")
    print(f"Successfully parsed: {successful}")
    print(f"Failed: {failed_ingredients}")

    print("\nParsing status distribution:")

    print(
        output_df["parsing_status"]
        .value_counts()
        .to_string()
    )

    print("\nSample NLP results:")

    print(
        output_df.head(15).to_string(index=False)
    )

    print(f"\nOutput saved to: {OUTPUT_FILE}")

    # --------------------------------------------------
    # PIPELINE LOG
    # --------------------------------------------------

    log_pipeline(
        "Ingredients Parsing",
        "Decision",
        (
            f"Applied the HF ingredient-parser NLP implementation "
            f"to {total_ingredients} ORA ingredient records. "
            f"Successfully parsed: {successful}. "
            f"Failed: {failed_ingredients}. "
            f"Python-based ingredient splitting and LLM correction "
            f"were deliberately excluded for separate validation."
        )
    )

    log_pipeline(
        "Ingredients Parsing",
        "Review",
        (
            "Review NLP parsing output before introducing "
            "Python-based ingredient splitting and corrections. "
            "Check quantities, units, ingredient names, sizes, "
            "preparation descriptions and failed records."
        )
    )

    print("\nORA M11 NLP parsing completed.")

    if failed_ingredients:
        raise ValueError(
            f"ORA M11 incomplete: {failed_ingredients} "
            f"ingredients failed NLP parsing. "
            "Review the saved output before proceeding."
        )

    return output_df
