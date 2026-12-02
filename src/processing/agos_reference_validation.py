
import pandas as pd

from config import AGOS_RAW_DIR
from src.utils.pipeline_logger import log_pipeline


# ==========================================================
# INPUT FILES
# ==========================================================

INGREDIENTS_PATH = AGOS_RAW_DIR / "ingredients.csv"
UOM_PATH = AGOS_RAW_DIR / "uoms.csv"
UOM_ALIAS_PATH = AGOS_RAW_DIR / "uom_aliases.csv"
INGREDIENT_CONVERSION_PATH = AGOS_RAW_DIR / "ingredient_conversions.csv"


# ==========================================================
# REQUIRED COLUMNS
# ==========================================================

REQUIRED_COLUMNS = {
    "ingredients": {
        "id",
        "title",
        "default_uom_id",
    },
    "uom": {
        "id",
        "code",
        "name",
        "dimension",
        "factor_to_base",
    },
    "uom_alias": {
        "id",
        "uom_id",
        "alias",
        "normalized_alias",
        "is_active",
    },
    "ingredient_conversion": {
        "id",
        "ingredient_id",
        "from_dimension",
        "to_dimension",
        "reference_from_uom_id",
        "reference_to_uom_id",
        "factor",
        "source",
        "confidence",
        "is_approximate",
        "review_status",
    },
}


# ==========================================================
# VALIDATION
# ==========================================================

def validate_agos_reference_data():

    print("\n" + "=" * 60)
    print("M11 – A-GOS REFERENCE DATA VALIDATION")
    print("=" * 60)

    paths = {
        "ingredients": INGREDIENTS_PATH,
        "uom": UOM_PATH,
        "uom_alias": UOM_ALIAS_PATH,
        "ingredient_conversion": INGREDIENT_CONVERSION_PATH,
    }

    tables = {}
    errors = []

    # ------------------------------------------------------
    # 1. Load files and validate required columns
    # ------------------------------------------------------

    for name, path in paths.items():

        if not path.exists():
            errors.append(f"{name}: file not found: {path}")
            continue

        try:
            df = pd.read_csv(path)
            tables[name] = df

            missing_columns = REQUIRED_COLUMNS[name] - set(df.columns)

            if missing_columns:
                errors.append(
                    f"{name}: missing columns {sorted(missing_columns)}"
                )

            print(f"\n{name.upper()}")
            print(f"File: {path}")
            print(f"Records: {len(df):,}")
            print(f"Columns: {len(df.columns)}")

        except Exception as exc:
            errors.append(f"{name}: could not read file: {exc}")

    if errors:
        for error in errors:
            print(f"ERROR: {error}")

        log_pipeline(
            "M11",
            "Review",
            f"Reference data validation failed: {len(errors)} issue(s)."
        )

        raise RuntimeError("M11 reference data validation failed.")

    # ------------------------------------------------------
    # 2. Check primary keys
    # ------------------------------------------------------

    primary_keys = {
        "ingredients": "id",
        "uom": "id",
        "uom_alias": "id",
        "ingredient_conversion": "id",
    }

    for name, key in primary_keys.items():

        df = tables[name]

        if df[key].isna().any():
            errors.append(f"{name}: {key} contains missing values.")

        if df[key].duplicated().any():
            duplicate_count = int(df[key].duplicated().sum())
            errors.append(
                f"{name}: {duplicate_count} duplicate {key} value(s)."
            )

    # ------------------------------------------------------
    # 3. Prepare ID sets
    # ------------------------------------------------------

    ingredients = tables["ingredients"]
    uom = tables["uom"]
    aliases = tables["uom_alias"]
    conversions = tables["ingredient_conversion"]

    ingredient_ids = set(
        pd.to_numeric(ingredients["id"], errors="coerce")
        .dropna()
        .astype("int64")
    )

    uom_ids = set(
        pd.to_numeric(uom["id"], errors="coerce")
        .dropna()
        .astype("int64")
    )

    # ------------------------------------------------------
    # 4. Validate ingredient default UOM references
    # ------------------------------------------------------

    default_uom_ids = pd.to_numeric(
        ingredients["default_uom_id"],
        errors="coerce"
    )

    missing_default_uom = ingredients[
        default_uom_ids.isna()
        | ~default_uom_ids.isin(uom_ids)
    ]

    print(
        "\nIngredients with missing or invalid default UOM:",
        len(missing_default_uom)
    )

    # These are reported for review rather than treated as
    # fatal because some catalogue ingredients may not yet
    # have a configured default UOM.

    # ------------------------------------------------------
    # 5. Validate UOM aliases
    # ------------------------------------------------------

    alias_uom_ids = pd.to_numeric(
        aliases["uom_id"],
        errors="coerce"
    )

    invalid_aliases = aliases[
        alias_uom_ids.isna()
        | ~alias_uom_ids.isin(uom_ids)
    ]

    if len(invalid_aliases):
        errors.append(
            f"UOM aliases: {len(invalid_aliases)} reference invalid UOM IDs."
        )

    active_aliases = aliases[
        aliases["is_active"].astype(str).str.strip().str.lower()
        .isin(["1", "true", "yes"])
    ]

    print(f"Active aliases: {len(active_aliases):,}")
    print(f"Aliases with invalid UOM references: {len(invalid_aliases):,}")

    # ------------------------------------------------------
    # 6. Validate ingredient conversion references
    # ------------------------------------------------------

    conversion_ingredient_ids = pd.to_numeric(
        conversions["ingredient_id"],
        errors="coerce"
    )

    invalid_conversion_ingredients = conversions[
        conversion_ingredient_ids.isna()
        | ~conversion_ingredient_ids.isin(ingredient_ids)
    ]

    from_uom_ids = pd.to_numeric(
        conversions["reference_from_uom_id"],
        errors="coerce"
    )

    to_uom_ids = pd.to_numeric(
        conversions["reference_to_uom_id"],
        errors="coerce"
    )

    invalid_from_uom = conversions[
        from_uom_ids.isna() | ~from_uom_ids.isin(uom_ids)
    ]

    invalid_to_uom = conversions[
        to_uom_ids.isna() | ~to_uom_ids.isin(uom_ids)
    ]

    print(
        "Conversion rows with invalid ingredient IDs:",
        len(invalid_conversion_ingredients)
    )
    print(
        "Conversion rows with invalid source UOM IDs:",
        len(invalid_from_uom)
    )
    print(
        "Conversion rows with invalid target UOM IDs:",
        len(invalid_to_uom)
    )

    if len(invalid_conversion_ingredients):
        errors.append("Ingredient conversions contain invalid ingredient IDs.")

    if len(invalid_from_uom):
        errors.append("Ingredient conversions contain invalid source UOM IDs.")

    if len(invalid_to_uom):
        errors.append("Ingredient conversions contain invalid target UOM IDs.")

    # ------------------------------------------------------
    # 7. Validate conversion factors
    # ------------------------------------------------------

    factors = pd.to_numeric(
        conversions["factor"],
        errors="coerce"
    )

    invalid_factors = factors.isna() | (factors <= 0)

    print(
        "Conversion rows with missing or non-positive factors:",
        int(invalid_factors.sum())
    )

    if invalid_factors.any():
        errors.append(
            f"{int(invalid_factors.sum())} conversion rows have invalid factors."
        )

    # ------------------------------------------------------
    # 8. Report default UOM coverage
    # ------------------------------------------------------

    print("\n" + "-" * 60)
    print("REFERENCE DATA SUMMARY")
    print("-" * 60)

    print(f"Ingredients: {len(ingredients):,}")
    print(f"Units of measure: {len(uom):,}")
    print(f"UOM aliases: {len(aliases):,}")
    print(f"Ingredient conversions: {len(conversions):,}")

    print("\nUOM dimensions:")
    print(uom["dimension"].value_counts(dropna=False).to_string())

    print("\nConversion review statuses:")
    print(
        conversions["review_status"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nApproximate conversion records:")
    print(
        conversions["is_approximate"]
        .value_counts(dropna=False)
        .to_string()
    )

    # ------------------------------------------------------
    # 9. Final result
    # ------------------------------------------------------

    if errors:

        print("\nVALIDATION FAILED")

        for error in errors:
            print(f"- {error}")

        log_pipeline(
            "M11",
            "Review",
            f"Reference data validation failed: {len(errors)} issue(s)."
        )

        raise RuntimeError("M11 reference data validation failed.")

    print("\nVALIDATION PASSED")
    print("All four reference tables loaded and key relationships checked.")

    log_pipeline(
        "M11",
        "Decision",
        "Validated the four A-GOS reference tables and their key relationships."
    )

    return tables
