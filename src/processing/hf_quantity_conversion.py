import re
from fractions import Fraction
from pathlib import Path

import pandas as pd

from config import HF_PROCESSED_DIR, AGOS_RAW_DIR


# ==========================================================
# CONSTANTS
# ==========================================================

# Exact US customary liquid cup definition.
US_CUP_TO_LITRES = 0.2365882365

# Conversion rules maintained separately from the code.
MANUAL_RULES_FILE = AGOS_RAW_DIR / "manual_conversion_rules.csv"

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
# HELPERS
# ==========================================================

def normalize_unit(value):
    if pd.isna(value):
        return ""

    value = str(value).strip().lower()
    value = value.replace(".", "")
    value = re.sub(r"\s+", " ", value)

    return value


def parse_quantity(value):
    """Parse decimal, fraction, and mixed-fraction quantities."""

    if pd.isna(value):
        return None

    if isinstance(value, (int, float)):
        return float(value)

    value = str(value).strip()

    if not value:
        return None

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
        value = value.replace(symbol, replacement)

    try:
        parts = value.split()

        if len(parts) == 2:
            return float(parts[0]) + float(Fraction(parts[1]))

        if len(parts) == 1:
            return float(Fraction(parts[0]))

    except (ValueError, ZeroDivisionError):
        return None

    return None


def is_true(value):
    """Interpret common CSV boolean representations."""

    if pd.isna(value):
        return False

    return str(value).strip().lower() in {
        "1", "true", "yes", "y"
    }


def safe_text(value):
    if pd.isna(value):
        return ""

    return str(value).strip()


def create_manual_rules_template():
    """
    Create an empty manual conversion rules file if it does
    not exist. No conversion rules are automatically approved.
    """

    if not MANUAL_RULES_FILE.exists():

        template = pd.DataFrame(columns=MANUAL_RULE_COLUMNS)

        template.to_csv(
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


def build_uom_lookup(uoms, aliases):
    """
    Build lookup using the actual A-GOS alias schema.

    uom_aliases.uom_id -> uoms.id
    """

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

    # Explicit common recipe-unit forms.
    # Ounce means mass ounce, not fluid ounce.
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
    }

    lookup.update(explicit_aliases)

    return lookup


def build_source_uom(
    source_unit,
    uom_lookup,
    uom_reference,
):
    """
    Resolve source units.

    Returns:
        source_uom_id
        source_uom dictionary
        source_uom_name
        source_dimension
        source_factor_to_base
        conversion source
        conversion details
    """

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


def find_manual_rule(
    rules,
    ingredient_id,
    source_unit,
    target_dimension,
    uom_reference,
):
    """
    Find one approved manual rule.

    A manual rule is only applicable when:
    - ingredient ID matches;
    - source unit matches;
    - rule is approved;
    - reference UOM exists;
    - reference UOM dimension matches target dimension.

    Multiple matching rules are not automatically selected.
    """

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

        reference_uom = uom_reference.get(reference_uom_id)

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
# MAIN FUNCTION
# ==========================================================

def convert_hf_ingredient_quantities():

    # ------------------------------------------------------
    # FILE PATHS
    # ------------------------------------------------------

    input_file = (
        HF_PROCESSED_DIR / "hf_quantity_conversion_input_9.csv"
    )

    ingredients_file = AGOS_RAW_DIR / "ingredients.csv"
    uoms_file = AGOS_RAW_DIR / "uoms.csv"
    aliases_file = AGOS_RAW_DIR / "uom_aliases.csv"

    conversions_file = (
        AGOS_RAW_DIR / "ingredient_conversions.csv"
    )

    output_file = (
        HF_PROCESSED_DIR / "hf_ingredients_recipes_9.csv"
    )

    log_file = (
        HF_PROCESSED_DIR / "hf_quantity_conversion_log_9.csv"
    )

    # ------------------------------------------------------
    # LOAD DATA
    # ------------------------------------------------------

    data = pd.read_csv(input_file)
    ingredients = pd.read_csv(ingredients_file)
    uoms = pd.read_csv(uoms_file)
    aliases = pd.read_csv(aliases_file)
    conversions = pd.read_csv(conversions_file)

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
            f"Missing input columns: {missing}"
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
    # PREPARE REFERENCE LOOKUPS
    # ------------------------------------------------------

    uom_lookup = build_uom_lookup(
        uoms,
        aliases,
    )

    uom_reference = (
        uoms.set_index("id").to_dict("index")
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

        quantity = parse_quantity(row["input_quantity"])
        source_unit = normalize_unit(row["input_unit"])

        target_uom_id = row["default_uom_id"]

        status = "REVIEW_REQUIRED"
        review_reason = ""

        method = ""
        rule_id = ""

        source_quantity = None
        converted_quantity = None

        source_uom_id = None
        source_uom_name = ""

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

                review_reason = (
                    "Default UOM not found"
                )

            else:

                target_dimension = str(
                    target_uom["dimension"]
                ).upper()

                target_factor = float(
                    target_uom["factor_to_base"]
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

                        method = (
                            "STANDARD_UOM_CONVERSION"
                        )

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
                            "Base unit of "
                            f"{source_dimension}"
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

                            if ref_from is None or ref_to is None:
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

                        # Prefer an exact reference-source UOM match.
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

                            # Convert input into the reference
                            # source UOM.
                            source_quantity = (
                                quantity
                                * source_factor
                                / float(
                                    ref_from["factor_to_base"]
                                )
                            )

                            # Apply ingredient-specific factor.
                            reference_target_quantity = (
                                source_quantity * factor
                            )

                            # Convert into ingredient default UOM.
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
                                conversion["reference_from_uom_id"]
                            )

                            reference_uom_name = (
                                ref_from["name"]
                            )

                            reference_target_uom_id = int(
                                conversion["reference_to_uom_id"]
                            )

                            reference_quantity = (
                                source_quantity
                            )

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

                                # Reference quantity represents
                                # the amount in the reference UOM
                                # for one source unit.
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
        # FINALISE STAGING ROW
        # ----------------------------------------------

        if status != "COMPLETED":

            converted_quantity = None

            # Do not carry an intermediate quantity into
            # staging when the conversion has failed.
            source_quantity = None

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
    # VALIDATION BEFORE EXPORT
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
            "Review-required records must not have converted quantities."
        )

    # ------------------------------------------------------
    # EXPORT
    # ------------------------------------------------------

    staging.to_csv(
        output_file,
        index=False,
    )

    conversion_log.to_csv(
        log_file,
        index=False,
    )

    # ------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------

    print("\nHF QUANTITY CONVERSION SUMMARY")
    print("================================")

    print(f"Total ingredients: {len(staging)}")

    print("\nConversion status:")
    print(
        conversion_log["conversion_status"]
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

    print("\nReview reasons:")

    review_reasons = conversion_log.loc[
        conversion_log["conversion_status"]
        == "REVIEW_REQUIRED",
        "review_reason",
    ]

    if len(review_reasons):
        print(review_reasons.value_counts().to_string())
    else:
        print("None")

    print("\nApproximate conversions:")
    print(
        conversion_log["is_approximate"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nConversion sources:")
    print(
        conversion_log.loc[
            conversion_log["conversion_status"] == "COMPLETED",
            "conversion_source",
        ]
        .replace("", "[Not recorded]")
        .value_counts(dropna=False)
        .to_string()
    )

    print(f"\nStaging file: {output_file}")
    print(f"Conversion log: {log_file}")
    print(f"Manual rules file: {MANUAL_RULES_FILE}")

    if (
        conversion_log["conversion_status"]
        == "REVIEW_REQUIRED"
    ).any():

        print(
            "\nWARNING: Some quantities require review. "
            "Do not upload the staging file until resolved."
        )

    else:

        print(
            "\nAll ingredient quantities converted successfully."
        )
