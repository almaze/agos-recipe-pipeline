
import re
import pandas as pd

from config import PROCESSED_DATA_DIR
from src.utils.pipeline_logger import log_pipeline


# ============================================================
# CONFIGURATION
# ============================================================

ORA_DIR = PROCESSED_DATA_DIR / "ora"

INPUT_FILE = ORA_DIR / "ora_nlp_ingredients_8.csv"
OUTPUT_FILE = ORA_DIR / "ora_python_ingredients_9.csv"


# ============================================================
# MEASUREMENT UNIT DICTIONARY
# ============================================================

MEASUREMENT_UNITS = {
    "seer": "seer",
    "seers": "seer",
    "tola": "tola",
    "tolas": "tola",

    "ounce": "ounce",
    "ounces": "ounce",
    "oz": "ounce",

    "pound": "pound",
    "pounds": "pound",
    "lb": "pound",
    "lbs": "pound",

    "gram": "gram",
    "grams": "gram",
    "g": "gram",

    "kilogram": "kilogram",
    "kilograms": "kilogram",
    "kg": "kilogram",

    "milligram": "milligram",
    "milligrams": "milligram",
    "mg": "milligram",

    "cup": "cup",
    "cups": "cup",

    "pint": "pint",
    "pints": "pint",

    "quart": "quart",
    "quarts": "quart",

    "gallon": "gallon",
    "gallons": "gallon",

    "litre": "litre",
    "litres": "litre",
    "liter": "litre",
    "liters": "litre",
    "ml": "millilitre",
    "millilitre": "millilitre",
    "millilitres": "millilitre",

    "tablespoon": "tablespoon",
    "tablespoons": "tablespoon",
    "tbsp": "tablespoon",

    "teaspoon": "teaspoon",
    "teaspoons": "teaspoon",
    "tsp": "teaspoon",

    "piece": "piece",
    "pieces": "piece",

    "dozen": "dozen",
    "dozens": "dozen",

    "saltspoon": "saltspoon",
    "saltspoons": "saltspoon",
}


# ============================================================
# QUANTITY EXPRESSIONS
# ============================================================

# These are preserved as textual quantities for now.
FRACTION_WORDS = {
    "quarter": "quarter",
    "a quarter": "quarter",
    "half": "half",
    "a half": "half",
    "three quarters": "three quarters",
    "a third": "a third",
    "third": "third",
}


# ============================================================
# REGULAR EXPRESSIONS
# ============================================================

UNIT_PATTERN = "|".join(
    re.escape(unit)
    for unit in sorted(MEASUREMENT_UNITS, key=len, reverse=True)
)

NUMERIC_QUANTITY = (
    r"(?:"
    r"\d+\s+\d+/\d+"
    r"|\d+/\d+"
    r"|\d+(?:\.\d+)?"
    r")"
)

TEXT_QUANTITY = (
    r"(?:"
    r"three\s+quarters|"
    r"three\s+quarter|"
    r"a\s+quarter|"
    r"quarter|"
    r"a\s+half|"
    r"half|"
    r"a\s+third|"
    r"third"
    r")"
)

QUANTITY_PATTERN = (
    rf"(?:{NUMERIC_QUANTITY}|{TEXT_QUANTITY})"
)

# Examples:
# 1 seer
# 1/2 seer
# 2.5 tolas
# a quarter ounce
# half pound

TRAILING_UNIT_PATTERN = re.compile(
    rf"\s+{QUANTITY_PATTERN}\s+"
    rf"(?P<unit>{UNIT_PATTERN})\s*[.,;]?$",
    flags=re.IGNORECASE
)

# Examples:
# a quarter ounce of dried basil
# half pound of flour
# a half ounce dried herbs

FRACTIONAL_UNIT_PATTERN = re.compile(
    rf"^\s*(?:a\s+)?"
    rf"(?P<quantity>three\s+quarters|quarter|half|third)"
    rf"\s+(?P<unit>{UNIT_PATTERN})"
    rf"(?:\s+of\s+|\s+)"
    rf"(?P<ingredient>.+?)\s*$",
    flags=re.IGNORECASE
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def clean_text(value):
    if pd.isna(value):
        return ""

    return str(value).strip()


def normalize_quantity(value):
    """Preserve textual quantities and normalize whitespace."""

    value = clean_text(value).lower()
    value = re.sub(r"\s+", " ", value)

    return value


def normalize_unit(value):
    """Return the standardized unit spelling."""

    value = clean_text(value).lower()

    return MEASUREMENT_UNITS.get(value, value)


def extract_fractional_measurement(original_ingredient):
    """
    Extract textual fractional quantity, unit and ingredient
    from clearly structured original ingredient wording.
    """

    original = clean_text(original_ingredient)

    match = FRACTIONAL_UNIT_PATTERN.match(original)

    if not match:
        return None

    quantity = normalize_quantity(match.group("quantity"))
    unit = normalize_unit(match.group("unit"))
    ingredient = match.group("ingredient").strip()

    # Remove punctuation and normalize leading articles
    # only where they are part of the measurement phrase.
    ingredient = re.sub(
        r"^(?:of\s+)",
        "",
        ingredient,
        flags=re.IGNORECASE
    ).strip()

    return {
        "quantity": quantity,
        "unit": unit,
        "ingredient": ingredient
    }


def find_measurement_unit(original_ingredient):
    """
    Identify a measurement unit following a quantity at
    the end of the original ingredient.
    """

    original = clean_text(original_ingredient)

    if not original:
        return None

    match = TRAILING_UNIT_PATTERN.search(original)

    if not match:
        return None

    return normalize_unit(match.group("unit"))


def remove_unit_from_ingredient(ingredient, detected_unit):
    """
    Remove a confirmed measurement unit from the parsed
    ingredient name.
    """

    ingredient = clean_text(ingredient)

    if not ingredient or not detected_unit:
        return ingredient

    unit_spellings = [
        spelling
        for spelling, standard in MEASUREMENT_UNITS.items()
        if standard == detected_unit
    ]

    unit_pattern = "|".join(
        re.escape(unit)
        for unit in sorted(unit_spellings, key=len, reverse=True)
    )

    pattern = re.compile(
        rf"\s*,?\s*(?:{unit_pattern})\s*$",
        flags=re.IGNORECASE
    )

    return pattern.sub("", ingredient).rstrip(",").strip()


def cleanup_ingredient_row(row):
    """
    Apply deterministic corrections using original ingredient text.

    Priority:
    1. Recover clearly expressed fractional measurements.
    2. Recover units incorrectly appended to ingredient names.
    3. Leave unresolved cases unchanged for later processing.
    """

    original = clean_text(row["original_ingredient"])
    ingredient = clean_text(row["ingredient"])
    quantity = clean_text(row["quantity"])
    unit = clean_text(row["unit"])

    result = {
        "quantity": quantity,
        "unit": unit,
        "ingredient": ingredient,
        "python_cleanup_status": "UNCHANGED",
        "python_cleanup_note": ""
    }

    if not ingredient:
        result["python_cleanup_status"] = "REVIEW"
        result["python_cleanup_note"] = "Missing parsed ingredient"
        return result

    # --------------------------------------------------------
    # RULE 1: FRACTIONAL MEASUREMENTS
    # --------------------------------------------------------

    fractional = extract_fractional_measurement(original)

    if fractional:

        # Verify that the parsed ingredient contains the
        # same ingredient phrase, or that the original
        # provides a clear measurement structure.
        parsed_clean = ingredient.lower().strip(" ,")
        expected_clean = fractional["ingredient"].lower().strip(" ,")

        if (
            parsed_clean == expected_clean
            or parsed_clean in expected_clean
            or expected_clean in parsed_clean
        ):
            result["quantity"] = fractional["quantity"]
            result["unit"] = fractional["unit"]
            result["ingredient"] = fractional["ingredient"]
            result["python_cleanup_status"] = "CORRECTED"
            result["python_cleanup_note"] = (
                "Recovered fractional quantity and measurement unit"
            )

            return result

    # --------------------------------------------------------
    # RULE 2: UNIT APPENDED TO PARSED INGREDIENT
    # --------------------------------------------------------

    detected_unit = find_measurement_unit(original)

    if detected_unit:

        cleaned_ingredient = remove_unit_from_ingredient(
            ingredient,
            detected_unit
        )

        if cleaned_ingredient != ingredient:

            # Do not overwrite a conflicting existing unit.
            if unit:

                existing_standard = normalize_unit(unit)

                if existing_standard != detected_unit:
                    result["python_cleanup_status"] = "REVIEW"
                    result["python_cleanup_note"] = (
                        f"Existing unit '{unit}' conflicts with "
                        f"detected unit '{detected_unit}'"
                    )
                    return result

            result["unit"] = detected_unit
            result["ingredient"] = cleaned_ingredient
            result["python_cleanup_status"] = "CORRECTED"
            result["python_cleanup_note"] = (
                f"Recovered measurement unit: {detected_unit}"
            )

            return result

    # --------------------------------------------------------
    # RULE 3: MALFORMED UNIT DETECTION
    # --------------------------------------------------------

    if "*" in unit:
        result["python_cleanup_status"] = "REVIEW"
        result["python_cleanup_note"] = (
            "Malformed unit expression requires further review"
        )

    return result


# ============================================================
# MAIN PROCESSING FUNCTION
# ============================================================

def cleanup_ora_ingredients_python():

    print("\nStarting Python Ingredient Cleanup")
    print("=" * 55)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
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

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Input ingredient dataset is empty.")

    original_count = len(df)

    original_ingredients = (
        df["original_ingredient"].fillna("").tolist()
    )

    # --------------------------------------------------------
    # APPLY CLEANUP
    # --------------------------------------------------------

    results = df.apply(cleanup_ingredient_row, axis=1)

    result_df = pd.DataFrame(results.tolist(), index=df.index)

    df["quantity"] = result_df["quantity"]
    df["unit"] = result_df["unit"]
    df["ingredient"] = result_df["ingredient"]

    df["python_cleanup_status"] = (
        result_df["python_cleanup_status"]
    )

    df["python_cleanup_note"] = (
        result_df["python_cleanup_note"]
    )

    # --------------------------------------------------------
    # MARK LLM CANDIDATES
    # --------------------------------------------------------

    df["llm_required"] = df["ingredient"].apply(
        lambda value: (
            "Yes" if "," in clean_text(value) else "No"
        )
    )

    # Also flag malformed units for later review.
    df.loc[
        df["python_cleanup_status"] == "REVIEW",
        "llm_required"
    ] = "Yes"

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    if len(df) != original_count:
        raise ValueError(
            "Ingredient row count changed during cleanup."
        )

    if df["recipe_id"].isna().any():
        raise ValueError("Missing recipe_id values detected.")

    if df["ingredient_index"].isna().any():
        raise ValueError("Missing ingredient_index values detected.")

    if df["ingredient"].isna().any():
        raise ValueError("Missing ingredient values detected.")

    if df["original_ingredient"].fillna("").tolist() != (
        original_ingredients
    ):
        raise ValueError(
            "Original ingredient wording was modified."
        )

    if df.duplicated(
        subset=["recipe_id", "ingredient_index"]
    ).any():
        raise ValueError(
            "Duplicate recipe_id and ingredient_index combinations."
        )

    # --------------------------------------------------------
    # SAVE OUTPUT
    # --------------------------------------------------------

    df.to_csv(OUTPUT_FILE, index=False)

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    corrected = int(
        (df["python_cleanup_status"] == "CORRECTED").sum()
    )

    unchanged = int(
        (df["python_cleanup_status"] == "UNCHANGED").sum()
    )

    review = int(
        (df["python_cleanup_status"] == "REVIEW").sum()
    )

    llm_required = int(
        (df["llm_required"] == "Yes").sum()
    )

    print("\nORA M12 PYTHON CLEANUP SUMMARY")
    print("=" * 45)

    print(f"Total ingredients: {original_count}")
    print(f"Corrected: {corrected}")
    print(f"Unchanged: {unchanged}")
    print(f"Review required: {review}")
    print(f"Rows requiring LLM processing: {llm_required}")

    print("\nCleanup status distribution:")
    print(
        df["python_cleanup_status"].value_counts().to_string()
    )

    # --------------------------------------------------------
    # DISPLAY CORRECTED ROWS
    # --------------------------------------------------------

    corrected_rows = df[
        df["python_cleanup_status"] == "CORRECTED"
    ]

    if not corrected_rows.empty:

        print("\nSample corrected ingredients:")

        print(
            corrected_rows[
                [
                    "recipe_id",
                    "ingredient_index",
                    "original_ingredient",
                    "quantity",
                    "unit",
                    "ingredient"
                ]
            ].head(25).to_string(index=False)
        )

    # --------------------------------------------------------
    # DISPLAY LLM CANDIDATES
    # --------------------------------------------------------

    llm_rows = df[df["llm_required"] == "Yes"]

    if not llm_rows.empty:

        print("\nSample ingredients requiring LLM processing:")

        print(
            llm_rows[
                [
                    "recipe_id",
                    "ingredient_index",
                    "original_ingredient",
                    "quantity",
                    "unit",
                    "ingredient"
                ]
            ].head(25).to_string(index=False)
        )

    # --------------------------------------------------------
    # PIPELINE LOGGING
    # --------------------------------------------------------

    log_pipeline(
        "Python CleanUp",
        "Decision",
        (
            f"Python ingredient cleanup completed. "
            f"{corrected} corrected, {unchanged} unchanged, "
            f"{review} requiring review. "
            f"{llm_required} rows marked for LLM processing."
        )
    )

    if review > 0 or llm_required > 0:

        log_pipeline(
            "Python CleanUp",
            "Review",
            (
                f"{review} rows require review and "
                f"{llm_required} rows are marked for LLM processing."
            )
        )

    print("\nOutput saved:")
    print(OUTPUT_FILE)

    print("\nORA M12 completed successfully.")

    return df
