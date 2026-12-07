
import re
from fractions import Fraction

import pandas as pd

from config import PROCESSED_DATA_DIR, AGOS_RAW_DIR
from src.utils.pipeline_logger import log_pipeline


# ==========================================================
# PATHS AND CONSTANTS
# ==========================================================

ORA_DIR = PROCESSED_DATA_DIR / "ora"

INPUT_FILE = (
    ORA_DIR / "ora_quantity_conversion_input_17.csv"
)

OUTPUT_FILE = (
    ORA_DIR / "ora_ingredient_recipe_17.csv"
)

LOG_FILE = (
    ORA_DIR / "ora_quantity_conversion_log_17.csv"
)

INGREDIENTS_FILE = AGOS_RAW_DIR / "ingredients.csv"
UOMS_FILE = AGOS_RAW_DIR / "uoms.csv"
ALIASES_FILE = AGOS_RAW_DIR / "uom_aliases.csv"

CONVERSIONS_FILE = (
    AGOS_RAW_DIR / "ingredient_conversions.csv"
)

MANUAL_RULES_FILE = (
    AGOS_RAW_DIR / "manual_conversion_rules.csv"
)

US_CUP_TO_LITRES = 0.2365882365

# These are ORA source-unit conversions into the mass base unit.
# They are not A-GOS default UOMs.
ORA_SOURCE_UNITS = {
    "tola": {
        "factor_to_base": 0.0116638,
        "details": "1 tola = 0.0116638 kg",
    },
    "seer": {
        "factor_to_base": 0.9331,
        "details": "1 seer = 0.9331 kg",
    },
}


MANUAL_RULE_COLUMNS = [
    "rule_id",
    "ingredient_id",
    "source_unit",
    "reference_quantity",
    "reference_uom_id",
    "size",
    "preparation_state",
    "is_approximate",
    "source",
    "source_details",
    "review_status",
]


# ==========================================================
# TEXT AND UNIT HELPERS
# ==========================================================

def safe_text(value):

    if pd.isna(value):
        return ""

    return str(value).strip()


def normalize_unit(value):

    if pd.isna(value):
        return ""

    value = str(value).strip().lower()
    value = value.replace(".", "")
    value = re.sub(r"\s+", " ", value)

    aliases = {
        "tolas": "tola",
        "seers": "seer",
        "ser": "seer",
        "sers": "seer",
        "dozens": "dozen",
    }

    return aliases.get(value, value)


def parse_quantity(value):
    """
    Parse numeric, fractional and common written quantities.

    Ambiguous expressions such as 'few' and 'a little'
    deliberately remain unparsed for review.
    """

    if pd.isna(value):
        return None

    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip().lower()

    if not text:
        return None

    text = text.replace("-", " ")
    text = re.sub(r"\s+", " ", text)

    fractions = {
        "½": "1/2",
        "⅓": "1/3",
        "⅔": "2/3",
        "¼": "1/4",
        "¾": "3/4",
        "⅛": "1/8",
        "⅜": "3/8",
        "⅝": "5/8",
        "⅞": "7/8",
    }

    for symbol, replacement in fractions.items():
        text = text.replace(symbol, replacement)

    text = text.strip()

    # Direct numeric and fractional forms.
    try:
        parts = text.split()

        if len(parts) == 2:
            return (
                float(parts[0])
                + float(Fraction(parts[1]))
            )

        if len(parts) == 1:
            return float(Fraction(parts[0]))

    except (ValueError, ZeroDivisionError):
        pass

    # Common written quantities.
    direct_values = {
        "a": 1,
        "an": 1,
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
        "eleven": 11,
        "twelve": 12,
        "thirteen": 13,
        "fourteen": 14,
        "fifteen": 15,
        "sixteen": 16,
        "seventeen": 17,
        "eighteen": 18,
        "nineteen": 19,
        "twenty": 20,
        "half": 0.5,
        "a half": 0.5,
        "one half": 0.5,
        "quarter": 0.25,
        "a quarter": 0.25,
        "one quarter": 0.25,
        "third": 1 / 3,
        "a third": 1 / 3,
        "one third": 1 / 3,
        "two thirds": 2 / 3,
        "three quarters": 0.75,
        "a dozen": 12,
        "one dozen": 12,
        "dozen": 12,
        "half dozen": 6,
        "a half dozen": 6,
        "one and a half": 1.5,
        "one and half": 1.5,
        "one and a quarter": 1.25,
        "one and quarter": 1.25,
        "two and a half": 2.5,
        "two and half": 2.5,
        "two and a quarter": 2.25,
        "three and a half": 3.5,
    }

    if text in direct_values:
        return float(direct_values[text])

    # "two dozen", "three dozen", etc.
    dozen_match = re.fullmatch(
        r"(one|two|three|four|five|six|seven|eight|nine|ten)"
        r"\s+dozen",
        text,
    )

    if dozen_match:
        number = direct_values[dozen_match.group(1)]
        return float(number * 12)

    # "one and a half dozen"
    half_dozen_match = re.fullmatch(
        r"(one|two|three|four|five)\s+and\s+a\s+half\s+dozen",
        text,
    )

    if half_dozen_match:
        number = direct_values[half_dozen_match.group(1)]
        return float((number + 0.5) * 12)

    # Do not infer a number for imprecise quantities.
    return None


def is_true(value):

    if pd.isna(value):
        return False

    return str(value).strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
    }


# ==========================================================
# MANUAL CONVERSION RULES
# ==========================================================

def create_manual_rules_template():

    if not MANUAL_RULES_FILE.exists():

        pd.DataFrame(
            columns=MANUAL_RULE_COLUMNS
        ).to_csv(
            MANUAL_RULES_FILE,
            index=False,
        )

        print(
            "\nCreated manual conversion rules template:"
            f"\n{MANUAL_RULES_FILE}"
        )


def load_manual_rules():

    create_manual_rules_template()

    rules = pd.read_csv(MANUAL_RULES_FILE)

    missing = [
        column
        for column in MANUAL_RULE_COLUMNS
        if column not in rules.columns
    ]

    if missing:
        raise ValueError(
            f"Missing manual conversion rule columns: {missing}"
        )

    rules["ingredient_id"] = pd.to_numeric(
        rules["ingredient_id"],
        errors="coerce",
    )

    rules["reference_uom_id"] = pd.to_numeric(
        rules["reference_uom_id"],
        errors="coerce",
    )

    rules["reference_quantity"] = pd.to_numeric(
        rules["reference_quantity"],
        errors="coerce",
    )

    rules["source_unit_normalized"] = (
        rules["source_unit"].apply(normalize_unit)
    )

    rules["review_status_normalized"] = (
        rules["review_status"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    return rules


# ==========================================================
# A-GOS UOM LOOKUPS
# ==========================================================

def build_uom_lookup(uoms, aliases):

    required_alias_columns = [
        "uom_id",
        "alias",
        "normalized_alias",
        "is_active",
    ]

    missing = [
        column
        for column in required_alias_columns
        if column not in aliases.columns
    ]

    if missing:
        raise ValueError(
            f"Missing UOM alias columns: {missing}"
        )

    lookup = {}

    # UOM codes and names.
    for _, row in uoms.iterrows():

        uom_id = int(row["id"])

        for column in ["code", "name"]:

            value = normalize_unit(row[column])

            if value:
                lookup[value] = uom_id

    # Active A-GOS aliases.
    for _, row in aliases.iterrows():

        if not is_true(row["is_active"]):
            continue

        if pd.isna(row["uom_id"]):
            continue

        uom_id = int(row["uom_id"])

        for column in ["alias", "normalized_alias"]:

            value = normalize_unit(row[column])

            if value:
                lookup[value] = uom_id

    # Common recipe-unit forms used by the HF engine.
    explicit_aliases = {
        "pound": 4,
        "pounds": 4,
        "lb": 4,
        "lbs": 4,
        "ounce": 5,
        "ounces": 5,
        "oz": 5,
        "quart": 12,
        "quarts": 12,
        "us quart": 12,
        "us quarts": 12,
        "tablespoon": 15,
        "tablespoons": 15,
        "tbsp": 15,
        "teaspoon": 14,
        "teaspoons": 14,
        "tsp": 14,
        "piece": 16,
        "pieces": 16,
        "unit": 16,
        "units": 16,
        "pc": 16,
        "pcs": 16,
        "clove": 16,
        "cloves": 16,
        "head": 16,
        "heads": 16,
        "small head": 16,
        "small heads": 16,
        "medium head": 16,
        "medium heads": 16,
        "pod": 16,
        "pods": 16,
        "cube": 16,
        "cubes": 16,
        # Millilitres
        "milliliter": 8,
        "milliliters": 8,
        "millilitre": 8,
        "millilitres": 8,
        "ml": 8,

        # Teaspoons
        "teaspoonful": 14,
        "teaspoonfuls": 14,
        "tea spoonful": 14,
        "tea-spoonful": 14,
        "tea-spoonfuls": 14,
        "level teaspoon": 14,
        "level teaspoons": 14,

        # Tablespoons
        "tablespoonful": 15,
        "tablespoonfuls": 15,
        "table spoonful": 15,
        "table-spoonful": 15,
        "table-spoonfuls": 15,

        # Imperial pint
        "pint": 19,
        "pints": 19,
    }

    lookup.update(explicit_aliases)

    return lookup


def build_source_uom(
    source_unit,
    uom_lookup,
    uom_reference,
):
    """
    Resolve source UOM.

    ORA additions:
    - tola and seer are custom source measures, not A-GOS UOMs.
    - dozen represents 12 count units.
    """

    # ORA-specific South Asian mass measures.
    if source_unit in ORA_SOURCE_UNITS:

        rule = ORA_SOURCE_UNITS[source_unit]

        return (
            None,
            None,
            source_unit.title(),
            "MASS",
            float(rule["factor_to_base"]),
            "ORA agreed measurement conversion",
            rule["details"],
        )

    # A dozen is 12 count units.
    if source_unit == "dozen":

        return (
            None,
            None,
            "Dozen",
            "COUNT",
            12.0,
            "Standard count conversion",
            "1 dozen = 12 count units",
        )

    # US customary cup is not an A-GOS catalogue UOM.
    if source_unit in {"cup", "cups"}:

        return (
            None,
            None,
            "US customary cup",
            "VOLUME",
            US_CUP_TO_LITRES,
            "US customary measurement standard",
            "1 US customary cup = 0.2365882365 L",
        )

    source_uom_id = uom_lookup.get(source_unit)

    if source_uom_id is None:
        return None, None, "", None, None, "", ""

    source_uom = uom_reference.get(source_uom_id)

    if source_uom is None:
        return None, None, "", None, None, "", ""

    return (
        source_uom_id,
        source_uom,
        source_uom["name"],
        str(source_uom["dimension"]).upper(),
        float(source_uom["factor_to_base"]),
        "A-GOS UOM catalogue",
        f"UOM ID {source_uom_id}",
    )


def find_kg_uom(uoms):

    mass_uoms = uoms[
        uoms["dimension"]
        .astype(str)
        .str.upper()
        .eq("MASS")
    ].copy()

    for _, row in mass_uoms.iterrows():

        labels = {
            normalize_unit(row.get("code", "")),
            normalize_unit(row.get("name", "")),
        }

        if labels.intersection({
            "kg",
            "kilogram",
            "kilograms",
        }):
            return row

    return None


# ==========================================================
# MANUAL REFERENCE-WEIGHT LOOKUP
# ==========================================================

def find_manual_rule(
    rules,
    ingredient_id,
    source_unit,
    target_dimension,
    uom_reference,
):

    matching = rules[
        (rules["ingredient_id"] == ingredient_id)
        & (
            rules["source_unit_normalized"]
            == source_unit
        )
        & (
            rules["review_status_normalized"]
            == "approved"
        )
    ].copy()

    valid = []

    for _, rule in matching.iterrows():

        if pd.isna(rule["reference_quantity"]):
            continue

        if pd.isna(rule["reference_uom_id"]):
            continue

        if float(rule["reference_quantity"]) <= 0:
            continue

        reference_uom_id = int(rule["reference_uom_id"])

        reference_uom = uom_reference.get(
            reference_uom_id
        )

        if reference_uom is None:
            continue

        reference_dimension = str(
            reference_uom["dimension"]
        ).upper()

        if reference_dimension != target_dimension:
            continue

        valid.append((rule, reference_uom))

    if len(valid) == 1:
        return valid[0], ""

    if len(valid) > 1:
        return None, "Multiple approved manual rules match"

    return None, "No approved manual conversion rule"


# ==========================================================
# MAIN CONVERSION FUNCTION
# ==========================================================

def convert_ora_ingredient_quantities():

    print("\n" + "=" * 60)
    print("M17 ORA INGREDIENT QUANTITY CONVERSION")
    print("=" * 60)

    log_pipeline(
        "M17 Quantity Conversion",
        "Decision",
        "Convert retained ORA ingredient quantities using "
        "the HF conversion method, A-GOS UOM references, "
        "and documented ORA-specific source measures.",
    )

    # ------------------------------------------------------
    # LOAD DATA
    # ------------------------------------------------------

    data = pd.read_csv(INPUT_FILE)

    ingredients = pd.read_csv(INGREDIENTS_FILE)
    uoms = pd.read_csv(UOMS_FILE)
    aliases = pd.read_csv(ALIASES_FILE)
    conversions = pd.read_csv(CONVERSIONS_FILE)

    manual_rules = load_manual_rules()

    # ------------------------------------------------------
    # VALIDATE REQUIRED COLUMNS
    # ------------------------------------------------------

    required_input = [
        "recipe_id",
        "ingredient_index",
        "original_ingredient",
        "action",
        "agos_ingredient_id",
        "input_quantity",
        "input_unit",
    ]

    missing = [
        column
        for column in required_input
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing conversion input columns: {missing}"
        )

    required_ingredients = [
        "id",
        "default_uom_id",
    ]

    missing = [
        column
        for column in required_ingredients
        if column not in ingredients.columns
    ]

    if missing:
        raise ValueError(
            f"Missing ingredient catalogue columns: {missing}"
        )

    required_uoms = [
        "id",
        "code",
        "name",
        "dimension",
        "factor_to_base",
    ]

    missing = [
        column
        for column in required_uoms
        if column not in uoms.columns
    ]

    if missing:
        raise ValueError(
            f"Missing UOM columns: {missing}"
        )

    required_conversions = [
        "ingredient_id",
        "from_dimension",
        "to_dimension",
        "reference_from_uom_id",
        "reference_to_uom_id",
        "factor",
    ]

    missing = [
        column
        for column in required_conversions
        if column not in conversions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing ingredient conversion columns: {missing}"
        )

    # ------------------------------------------------------
    # NORMALISE IDENTIFIERS
    # ------------------------------------------------------

    data["recipe_id"] = pd.to_numeric(
        data["recipe_id"],
        errors="raise",
    ).astype("int64")

    data["ingredient_index"] = pd.to_numeric(
        data["ingredient_index"],
        errors="raise",
    ).astype("int64")

    data["agos_ingredient_id"] = pd.to_numeric(
        data["agos_ingredient_id"],
        errors="coerce",
    )

    if (
        data["agos_ingredient_id"].isna().any()
        or (
            data["agos_ingredient_id"] % 1 != 0
        ).any()
    ):
        raise ValueError(
            "Invalid or missing A-GOS ingredient IDs."
        )

    data["agos_ingredient_id"] = (
        data["agos_ingredient_id"].astype("int64")
    )

    ingredients["id"] = pd.to_numeric(
        ingredients["id"],
        errors="raise",
    ).astype("int64")

    ingredients["default_uom_id"] = pd.to_numeric(
        ingredients["default_uom_id"],
        errors="coerce",
    ).astype("Int64")

    uoms["id"] = pd.to_numeric(
        uoms["id"],
        errors="raise",
    ).astype("int64")

    # ------------------------------------------------------
    # GET AUTHORITATIVE DEFAULT UOM
    # ------------------------------------------------------

    ingredient_reference = ingredients[
        ["id", "default_uom_id"]
    ].rename(
        columns={
            "id": "agos_ingredient_id",
        }
    )

    data = data.drop(
        columns=["default_uom_id"],
        errors="ignore",
    )

    data = data.merge(
        ingredient_reference,
        on="agos_ingredient_id",
        how="left",
        validate="many_to_one",
    )

    # ------------------------------------------------------
    # PREPARE UOM REFERENCE DATA
    # ------------------------------------------------------

    uom_lookup = build_uom_lookup(
        uoms,
        aliases,
    )

    uom_reference = (
        uoms.set_index("id").to_dict("index")
    )

    kg_uom = find_kg_uom(uoms)

    kg_uom_id = (
        int(kg_uom["id"])
        if kg_uom is not None
        else None
    )

    kg_factor_to_base = (
        float(kg_uom["factor_to_base"])
        if kg_uom is not None
        else None
    )

    if (
        kg_factor_to_base is not None
        and kg_factor_to_base <= 0
    ):
        raise ValueError(
            "Invalid kilogram factor_to_base in A-GOS UOM catalogue."
        )

    for column in [
        "ingredient_id",
        "reference_from_uom_id",
        "reference_to_uom_id",
    ]:

        conversions[column] = pd.to_numeric(
            conversions[column],
            errors="coerce",
        )

    conversions["factor"] = pd.to_numeric(
        conversions["factor"],
        errors="coerce",
    )

    if "review_status" in conversions.columns:

        conversions = conversions[
            conversions["review_status"]
            .astype(str)
            .str.strip()
            .str.lower()
            .eq("approved")
        ].copy()

    # ------------------------------------------------------
    # CONVERSION PROCESS
    # ------------------------------------------------------

    staging_rows = []
    log_rows = []

    for _, row in data.iterrows():

        recipe_id = int(row["recipe_id"])
        ingredient_index = int(row["ingredient_index"])
        ingredient_id = int(row["agos_ingredient_id"])

        original_ingredient = row["original_ingredient"]

        quantity = parse_quantity(
            row["input_quantity"]
        )

        source_unit = normalize_unit(
            row["input_unit"]
        )

        target_uom_id = row["default_uom_id"]

        status = "REVIEW_REQUIRED"
        review_reason = ""

        method = ""
        rule_id = ""

        source_quantity = None
        converted_quantity = None

        source_uom_id = None
        source_uom_name = ""

        source_dimension = None
        source_factor = None

        target_uom = None
        target_dimension = None
        target_factor = None

        conversion_factor = None
        approximate = None

        conversion_source = ""
        conversion_details = ""

        reference_target_uom_id = None
        reference_uom_id = None
        reference_uom_name = ""
        reference_quantity = None

        # ----------------------------------------------
        # CHECK REQUIRED VALUES
        # ----------------------------------------------

        if quantity is None:

            review_reason = (
                "Missing or unparseable quantity"
            )

        elif quantity < 0:

            review_reason = (
                "Negative quantity is not supported"
            )

        elif not source_unit:

            review_reason = "Missing source unit"

        elif pd.isna(target_uom_id):

            review_reason = "Missing default UOM"

        else:

            target_uom_id = int(target_uom_id)

            target_uom = uom_reference.get(
                target_uom_id
            )

            if target_uom is None:

                review_reason = "Default UOM not found"

            else:

                target_dimension = str(
                    target_uom["dimension"]
                ).upper()

                target_factor = float(
                    target_uom["factor_to_base"]
                )

                if target_factor <= 0:
                    raise ValueError(
                        f"Invalid factor_to_base for UOM "
                        f"{target_uom_id}."
                    )

                # --------------------------------------
                # RESOLVE SOURCE UOM
                # --------------------------------------

                (
                    source_uom_id,
                    source_uom,
                    source_uom_name,
                    source_dimension,
                    source_factor,
                    source_definition,
                    source_definition_details,
                ) = build_source_uom(
                    source_unit,
                    uom_lookup,
                    uom_reference,
                )

                # --------------------------------------
                # HANDLE UNRECOGNISED SOURCE UNITS
                # --------------------------------------

                if source_dimension is None:

                    review_reason = (
                        f"Unrecognised source unit: {source_unit}"
                    )

                else:

                    # ----------------------------------
                    # SAME-DIMENSION CONVERSION
                    # ----------------------------------

                    if source_dimension == target_dimension:

                        source_quantity = (
                            quantity * source_factor
                        )

                        converted_quantity = (
                            source_quantity / target_factor
                        )

                        method = "STANDARD_UOM_CONVERSION"

                        conversion_factor = (
                            source_factor / target_factor
                        )

                        status = "COMPLETED"
                        approximate = False

                        conversion_source = source_definition

                        conversion_details = (
                            source_definition_details
                        )

                        reference_uom_name = (
                            f"Base unit of {source_dimension}"
                        )

                        reference_quantity = source_quantity

                    # ----------------------------------
                    # CROSS-DIMENSION CONVERSION
                    # ----------------------------------

                    else:

                        matching = conversions[
                            (
                                conversions["ingredient_id"]
                                == ingredient_id
                            )
                            & (
                                conversions["from_dimension"]
                                .astype(str)
                                .str.upper()
                                == source_dimension
                            )
                            & (
                                conversions["to_dimension"]
                                .astype(str)
                                .str.upper()
                                == target_dimension
                            )
                        ].copy()

                        valid_matches = []

                        for _, conversion in matching.iterrows():

                            if (
                                pd.isna(
                                    conversion[
                                        "reference_from_uom_id"
                                    ]
                                )
                                or pd.isna(
                                    conversion[
                                        "reference_to_uom_id"
                                    ]
                                )
                                or pd.isna(conversion["factor"])
                            ):
                                continue

                            ref_from_id = int(
                                conversion[
                                    "reference_from_uom_id"
                                ]
                            )

                            ref_to_id = int(
                                conversion[
                                    "reference_to_uom_id"
                                ]
                            )

                            ref_from = uom_reference.get(
                                ref_from_id
                            )

                            ref_to = uom_reference.get(
                                ref_to_id
                            )

                            if (
                                ref_from is None
                                or ref_to is None
                            ):
                                continue

                            if (
                                str(ref_from["dimension"]).upper()
                                != source_dimension
                            ):
                                continue

                            if (
                                str(ref_to["dimension"]).upper()
                                != target_dimension
                            ):
                                continue

                            factor = float(
                                conversion["factor"]
                            )

                            if factor <= 0:
                                continue

                            valid_matches.append(
                                (
                                    conversion,
                                    ref_from,
                                    ref_to,
                                )
                            )

                        # Prefer exact source UOM matches.
                        exact_matches = [
                            item
                            for item in valid_matches
                            if (
                                source_uom_id is not None
                                and int(
                                    item[0][
                                        "reference_from_uom_id"
                                    ]
                                ) == source_uom_id
                            )
                        ]

                        if exact_matches:
                            valid_matches = exact_matches

                        if len(valid_matches) == 1:

                            (
                                conversion,
                                ref_from,
                                ref_to,
                            ) = valid_matches[0]

                            factor = float(
                                conversion["factor"]
                            )

                            source_quantity = (
                                quantity
                                * source_factor
                                / float(
                                    ref_from["factor_to_base"]
                                )
                            )

                            reference_target_quantity = (
                                source_quantity * factor
                            )

                            converted_quantity = (
                                reference_target_quantity
                                * float(
                                    ref_to["factor_to_base"]
                                )
                                / target_factor
                            )

                            method = (
                                "INGREDIENT_SPECIFIC_CONVERSION"
                            )

                            conversion_factor = factor
                            status = "COMPLETED"

                            approximate = (
                                conversion["is_approximate"]
                                if "is_approximate"
                                in conversion.index
                                else None
                            )

                            if pd.isna(approximate):
                                approximate = None
                            else:
                                approximate = is_true(approximate)

                            conversion_source = safe_text(
                                conversion.get("source", "")
                            )

                            conversion_details = safe_text(
                                conversion.get(
                                    "source_details",
                                    "",
                                )
                            )

                            reference_uom_id = int(
                                conversion[
                                    "reference_from_uom_id"
                                ]
                            )

                            reference_uom_name = (
                                ref_from["name"]
                            )

                            reference_target_uom_id = int(
                                conversion[
                                    "reference_to_uom_id"
                                ]
                            )

                            reference_quantity = source_quantity

                        elif len(valid_matches) > 1:

                            review_reason = (
                                "Multiple ingredient conversions "
                                "found; manual selection required"
                            )

                        # ----------------------------------
                        # MANUAL REFERENCE-WEIGHT FALLBACK
                        # ----------------------------------

                        else:

                            manual_result, manual_reason = (
                                find_manual_rule(
                                    manual_rules,
                                    ingredient_id,
                                    source_unit,
                                    target_dimension,
                                    uom_reference,
                                )
                            )

                            if manual_result is None:

                                review_reason = (
                                    "No approved ingredient-specific "
                                    "or manual conversion rule"
                                )

                            else:

                                rule, ref_uom = manual_result

                                reference_quantity = float(
                                    rule["reference_quantity"]
                                )

                                reference_uom_id = int(
                                    rule["reference_uom_id"]
                                )

                                reference_uom_name = (
                                    ref_uom["name"]
                                )

                                source_quantity = (
                                    quantity * reference_quantity
                                )

                                converted_quantity = (
                                    source_quantity
                                    * float(
                                        ref_uom["factor_to_base"]
                                    )
                                    / target_factor
                                )

                                method = (
                                    "MANUAL_REFERENCE_CONVERSION"
                                )

                                conversion_factor = (
                                    reference_quantity
                                )

                                rule_id = safe_text(
                                    rule["rule_id"]
                                )

                                approximate = is_true(
                                    rule["is_approximate"]
                                )

                                conversion_source = safe_text(
                                    rule["source"]
                                )

                                conversion_details = safe_text(
                                    rule["source_details"]
                                )

                                status = "COMPLETED"

        # ----------------------------------------------
        # FINALISE CONVERSION STATUS
        # ----------------------------------------------

        if status != "COMPLETED":

            converted_quantity = None
            source_quantity = None

        # ----------------------------------------------
        # NORMALISE TO KILOGRAMS
        # ----------------------------------------------

        quantity_kg = None
        kg_status = "REVIEW_REQUIRED"
        kg_review_reason = ""

        if kg_uom_id is None:

            kg_review_reason = (
                "Kilogram UOM not found in A-GOS UOM catalogue"
            )

        elif quantity is None:

            kg_review_reason = (
                "Quantity could not be interpreted"
            )

        elif source_dimension == "MASS":

            # Mass source units can be expressed in kg directly
            # through their factor_to_base, including tola/seer.
            quantity_kg = (
                quantity * source_factor / kg_factor_to_base
            )

            kg_status = "COMPLETED"

        elif (
            status == "COMPLETED"
            and target_dimension == "MASS"
        ):

            # The converted amount is in the ingredient's
            # default mass UOM. Convert that amount to kg.
            quantity_kg = (
                converted_quantity
                * target_factor
                / kg_factor_to_base
            )

            kg_status = "COMPLETED"

        else:

            kg_review_reason = (
                "No justified mass conversion is available "
                "from the source and target UOM dimensions"
            )

        # ----------------------------------------------
        # A-GOS STAGING ROW
        # ----------------------------------------------

        staging_rows.append({
            "id": None,
            "recipe_id": recipe_id,
            "ingredient_id": ingredient_id,
            "quantity": converted_quantity,
            "note": original_ingredient,
            "created_at": None,
            "updated_at": None,
            "source_quantity": source_quantity,
            "source_uom_id": None,
            "normalized_quantity": None,
            "normalized_uom_id": None,
        })

        # ----------------------------------------------
        # CONVERSION LOG
        # ----------------------------------------------

        log_rows.append({

            "recipe_id": recipe_id,
            "ingredient_index": ingredient_index,
            "ingredient_id": ingredient_id,

            "ingredient_name": row.get(
                "agos_ingredient_name",
                "",
            ),

            "original_ingredient": original_ingredient,
            "action": row["action"],

            "input_quantity": row["input_quantity"],
            "input_unit": row["input_unit"],

            "parsed_quantity": quantity,

            "source_uom_id": source_uom_id,
            "source_uom_name": source_uom_name,

            "source_quantity": source_quantity,

            "reference_uom_id": reference_uom_id,
            "reference_uom_name": reference_uom_name,
            "reference_quantity": reference_quantity,

            "reference_target_uom_id": (
                reference_target_uom_id
            ),

            "default_uom_id": (
                target_uom_id
                if not pd.isna(row["default_uom_id"])
                else None
            ),

            "default_uom_name": (
                target_uom["name"]
                if target_uom is not None
                else ""
            ),

            "converted_quantity": converted_quantity,

            "quantity_kg": quantity_kg,
            "kg_uom_id": (
                kg_uom_id
                if quantity_kg is not None
                else None
            ),
            "kg_status": kg_status,
            "kg_review_reason": kg_review_reason,

            "conversion_method": method,
            "conversion_rule_id": rule_id,
            "conversion_factor": conversion_factor,

            "is_approximate": approximate,

            "conversion_source": conversion_source,
            "conversion_details": conversion_details,

            "conversion_status": status,
            "review_reason": review_reason,
        })

    # ------------------------------------------------------
    # CREATE OUTPUT DATAFRAMES
    # ------------------------------------------------------

    staging_columns = [
        "id",
        "recipe_id",
        "ingredient_id",
        "quantity",
        "note",
        "created_at",
        "updated_at",
        "source_quantity",
        "source_uom_id",
        "normalized_quantity",
        "normalized_uom_id",
    ]

    staging = pd.DataFrame(
        staging_rows,
        columns=staging_columns,
    )

    conversion_log = pd.DataFrame(log_rows)

    staging["recipe_id"] = (
        staging["recipe_id"].astype("int64")
    )

    staging["ingredient_id"] = (
        staging["ingredient_id"].astype("int64")
    )

    # ------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------

    if len(staging) != len(data):
        raise ValueError(
            "Staging row count does not match conversion input."
        )

    if staging["ingredient_id"].isna().any():
        raise ValueError(
            "Missing ingredient IDs in staging output."
        )

    completed = (
        conversion_log["conversion_status"] == "COMPLETED"
    )

    if staging.loc[completed, "quantity"].isna().any():
        raise ValueError(
            "Completed conversions contain missing quantities."
        )

    if staging.loc[~completed, "quantity"].notna().any():
        raise ValueError(
            "Review-required conversions must not have "
            "converted quantities."
        )

    # ------------------------------------------------------
    # EXPORT
    # ------------------------------------------------------

    staging.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    conversion_log.to_csv(
        LOG_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # ------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------

    print(f"\nTotal ingredients: {len(staging)}")

    print("\nConversion status:")
    print(
        conversion_log["conversion_status"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nKilogram status:")
    print(
        conversion_log["kg_status"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nConversion methods:")
    print(
        conversion_log["conversion_method"]
        .replace("", "Not converted")
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nConversion review reasons:")

    review_reasons = conversion_log.loc[
        conversion_log["conversion_status"]
        == "REVIEW_REQUIRED",
        "review_reason",
    ]

    if len(review_reasons):
        print(review_reasons.value_counts().to_string())
    else:
        print("None")

    print("\nKilogram review reasons:")

    kg_review_reasons = conversion_log.loc[
        conversion_log["kg_status"]
        == "REVIEW_REQUIRED",
        "kg_review_reason",
    ]

    if len(kg_review_reasons):
        print(kg_review_reasons.value_counts().to_string())
    else:
        print("None")

    print(f"\nA-GOS staging file: {OUTPUT_FILE}")
    print(f"Conversion log: {LOG_FILE}")
    print(f"Manual rules file: {MANUAL_RULES_FILE}")

    if (
        conversion_log["conversion_status"]
        == "REVIEW_REQUIRED"
    ).any():
        print(
            "\nWARNING: Some A-GOS quantities require review. "
            "Do not upload the staging file until resolved."
        )

    if (
        conversion_log["kg_status"]
        == "REVIEW_REQUIRED"
    ).any():
        print(
            "\nWARNING: Some kilogram values could not be "
            "justified and remain blank."
        )

    return {
        "total_ingredients": len(staging),
        "completed": int(completed.sum()),
        "review_required": int((~completed).sum()),
        "kg_completed": int(
            (conversion_log["kg_status"] == "COMPLETED").sum()
        ),
        "kg_review_required": int(
            (conversion_log["kg_status"] == "REVIEW_REQUIRED").sum()
        ),
        "output_file": OUTPUT_FILE,
        "log_file": LOG_FILE,
    }
