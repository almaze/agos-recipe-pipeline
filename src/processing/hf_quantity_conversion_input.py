
import pandas as pd

from config import (
    HF_PROCESSED_DIR,
    AGOS_RAW_DIR,
)
from src.utils.pipeline_logger import log_pipeline


def prepare_hf_quantity_conversion_input():

    # --------------------------------------------------
    # INPUT FILES
    # --------------------------------------------------

    adaptation_log_file = (
        HF_PROCESSED_DIR / "hf_recipe_adaptation_log_8.csv"
    )

    ingredients_file = AGOS_RAW_DIR / "ingredients.csv"
    uoms_file = AGOS_RAW_DIR / "uoms.csv"

    output_file = (
        HF_PROCESSED_DIR / "hf_quantity_conversion_input_9.csv"
    )

    # --------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------

    log = pd.read_csv(adaptation_log_file)
    ingredients = pd.read_csv(ingredients_file)
    uoms = pd.read_csv(uoms_file)

    # --------------------------------------------------
    # VALIDATE REQUIRED COLUMNS
    # --------------------------------------------------

    required_log_columns = [
        "recipe_id",
        "ingredient_index",
        "original_ingredient",
        "action",
        "quantity",
        "unit",
        "replacement_quantity",
        "replacement_unit",
        "agos_ingredient_id",
        "agos_ingredient_name",
    ]

    missing = [
        col for col in required_log_columns
        if col not in log.columns
    ]

    if missing:
        raise ValueError(
            f"Missing adaptation log columns: {missing}"
        )

    required_ingredient_columns = [
        "id",
        "default_uom_id",
    ]

    missing = [
        col for col in required_ingredient_columns
        if col not in ingredients.columns
    ]

    if missing:
        raise ValueError(
            f"Missing A-GOS ingredient columns: {missing}"
        )

    required_uom_columns = [
        "id",
        "code",
        "name",
        "dimension",
        "factor_to_base",
    ]

    missing = [
        col for col in required_uom_columns
        if col not in uoms.columns
    ]

    if missing:
        raise ValueError(
            f"Missing UOM columns: {missing}"
        )

    # --------------------------------------------------
    # FILTER RETAINED INGREDIENTS
    # --------------------------------------------------

    log["action"] = log["action"].astype(str).str.upper()

    log = log[
        log["action"].isin(["KEEP", "SUBSTITUTE"])
    ].copy()

    # --------------------------------------------------
    # SELECT QUANTITY AND UNIT
    # --------------------------------------------------

    log["input_quantity"] = log["quantity"].astype(object)
    log["input_unit"] = log["unit"].astype(object)

    substitute_mask = log["action"] == "SUBSTITUTE"

    log.loc[substitute_mask, "input_quantity"] = (
        log.loc[substitute_mask, "replacement_quantity"].astype(object)
    )

    log.loc[substitute_mask, "input_unit"] = (
        log.loc[substitute_mask, "replacement_unit"].astype(object)
    )

    # --------------------------------------------------
    # NORMALISE INGREDIENT IDs
    # --------------------------------------------------

    ingredient_ids = pd.to_numeric(
        log["agos_ingredient_id"],
        errors="coerce",
    )

    invalid_ids = (
        ingredient_ids.isna()
        | (ingredient_ids % 1 != 0)
    )

    if invalid_ids.any():
        raise ValueError(
            f"{invalid_ids.sum()} retained ingredients have "
            "missing or invalid A-GOS ingredient IDs."
        )

    log["agos_ingredient_id"] = ingredient_ids.astype("int64")

    ingredients["id"] = pd.to_numeric(
        ingredients["id"], errors="raise"
    ).astype("int64")

    ingredients["default_uom_id"] = pd.to_numeric(
        ingredients["default_uom_id"], errors="coerce"
    ).astype("Int64")

    uoms["id"] = pd.to_numeric(
        uoms["id"], errors="raise"
    ).astype("int64")

    # --------------------------------------------------
    # GET DEFAULT UOM FROM A-GOS CATALOGUE
    # --------------------------------------------------

    ingredient_reference = ingredients[
        ["id", "default_uom_id"]
    ].rename(
        columns={
            "id": "agos_ingredient_id",
        }
    )

    log = log.drop(
        columns=["default_uom_id"],
        errors="ignore",
    )

    log = log.merge(
        ingredient_reference,
        on="agos_ingredient_id",
        how="left",
        validate="many_to_one",
    )

    if log["default_uom_id"].isna().any():
        raise ValueError(
            "Some ingredients have no default UOM in the A-GOS catalogue."
        )

    # --------------------------------------------------
    # GET TARGET UOM DETAILS
    # --------------------------------------------------

    uom_reference = uoms.rename(
        columns={
            "id": "default_uom_id",
            "code": "default_uom_code",
            "name": "default_uom_name",
            "dimension": "default_uom_dimension",
            "factor_to_base": "default_uom_factor_to_base",
        }
    )

    log = log.merge(
        uom_reference[
            [
                "default_uom_id",
                "default_uom_code",
                "default_uom_name",
                "default_uom_dimension",
                "default_uom_factor_to_base",
            ]
        ],
        on="default_uom_id",
        how="left",
        validate="many_to_one",
    )

    # --------------------------------------------------
    # SELECT OUTPUT COLUMNS
    # --------------------------------------------------

    output_columns = [
        "recipe_id",
        "ingredient_index",
        "original_ingredient",
        "action",
        "agos_ingredient_id",
        "agos_ingredient_name",
        "input_quantity",
        "input_unit",
        "default_uom_id",
        "default_uom_code",
        "default_uom_name",
        "default_uom_dimension",
        "default_uom_factor_to_base",
    ]

    output = log[output_columns].copy()

    output.to_csv(output_file, index=False)

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\nHF QUANTITY CONVERSION INPUT SUMMARY")
    print("====================================")
    print(f"Total ingredient rows: {len(output)}")

    print("\nAdaptation actions:")
    print(output["action"].value_counts().to_string())

    print("\nMissing input quantities:")
    print(output["input_quantity"].isna().sum())

    print("\nMissing input units:")
    print(output["input_unit"].isna().sum())

    print("\nTarget UOM distribution:")
    print(
        output["default_uom_name"]
        .value_counts(dropna=False)
        .to_string()
    )

    print(f"\nOutput saved: {output_file}")

    log_pipeline(
        "Quantity Conversion Input",
        "Decision",
        f"Prepared {len(output)} retained ingredient rows "
        "with A-GOS default UOM references.",
    )
