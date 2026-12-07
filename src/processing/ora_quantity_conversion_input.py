
import pandas as pd

from config import PROCESSED_DATA_DIR, AGOS_RAW_DIR
from src.utils.pipeline_logger import log_pipeline


ORA_DIR = PROCESSED_DATA_DIR / "ora"

ADAPTATION_LOG_FILE = (
    ORA_DIR / "ora_recipe_adaptation_log_16.csv"
)

ADAPTED_RECIPES_FILE = (
    ORA_DIR / "ora_recipes_adapted_16.csv"
)

CATALOGUE_FILE = AGOS_RAW_DIR / "ingredients.csv"

OUTPUT_FILE = (
    ORA_DIR / "ora_quantity_conversion_input_17.csv"
)


def prepare_ora_quantity_conversion_input():

    print("\n" + "=" * 60)
    print("M17 ORA QUANTITY CONVERSION INPUT")
    print("=" * 60)

    log_pipeline(
        "M17 Quantity Conversion Input",
        "Decision",
        "Prepare retained ORA KEEP and SUBSTITUTE ingredients "
        "for A-GOS quantity conversion.",
    )

    adaptation = pd.read_csv(
        ADAPTATION_LOG_FILE,
        dtype={"original_ingredient": "string"},
    )

    retained_recipes = pd.read_csv(
        ADAPTED_RECIPES_FILE
    )

    catalogue = pd.read_csv(CATALOGUE_FILE)

    required_log_columns = [
        "recipe_id",
        "ingredient_index",
        "original_ingredient",
        "action",
        "agos_ingredient_id",
        "quantity",
        "unit",
        "replacement_quantity",
        "replacement_unit",
    ]

    missing = [
        column
        for column in required_log_columns
        if column not in adaptation.columns
    ]

    if missing:
        raise ValueError(
            f"Missing M16 adaptation-log columns: {missing}"
        )

    if "recipe_id" not in retained_recipes.columns:
        raise ValueError(
            "ora_recipes_adapted_16.csv must contain recipe_id."
        )

    if "id" not in catalogue.columns:
        raise ValueError(
            "A-GOS ingredients.csv must contain id."
        )

    # ------------------------------------------------------
    # RETAINED RECIPES ONLY
    # ------------------------------------------------------

    retained_ids = set(
        pd.to_numeric(
            retained_recipes["recipe_id"],
            errors="coerce",
        ).dropna().astype("int64")
    )

    adaptation["recipe_id"] = pd.to_numeric(
        adaptation["recipe_id"],
        errors="coerce",
    )

    adaptation = adaptation[
        adaptation["recipe_id"].isin(retained_ids)
    ].copy()

    # ------------------------------------------------------
    # KEEP AND SUBSTITUTE ONLY
    # ------------------------------------------------------

    adaptation["action"] = (
        adaptation["action"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    data = adaptation[
        adaptation["action"].isin(["KEEP", "SUBSTITUTE"])
    ].copy()

    if data.empty:
        raise ValueError(
            "No KEEP or SUBSTITUTE ingredients were found "
            "for retained ORA recipes."
        )

    # ------------------------------------------------------
    # SELECT THE QUANTITY AND UNIT TO CONVERT
    # Use object arrays to avoid Arrow string assignment errors.
    # ------------------------------------------------------

    substitute_mask = data["action"].eq("SUBSTITUTE").to_numpy()

    quantity_values = (
        data["quantity"]
        .astype(object)
        .to_numpy(copy=True)
    )

    replacement_quantity_values = (
        data["replacement_quantity"]
        .astype(object)
        .to_numpy(copy=True)
    )

    quantity_values[substitute_mask] = (
        replacement_quantity_values[substitute_mask]
    )

    unit_values = (
        data["unit"]
        .astype(object)
        .to_numpy(copy=True)
    )

    replacement_unit_values = (
        data["replacement_unit"]
        .astype(object)
        .to_numpy(copy=True)
    )

    unit_values[substitute_mask] = (
        replacement_unit_values[substitute_mask]
    )

    data["input_quantity"] = pd.Series(
        quantity_values,
        index=data.index,
        dtype=object,
    )

    data["input_unit"] = pd.Series(
        unit_values,
        index=data.index,
        dtype=object,
    )

    # ------------------------------------------------------
    # VALIDATE A-GOS INGREDIENT IDS
    # ------------------------------------------------------

    data["agos_ingredient_id"] = pd.to_numeric(
        data["agos_ingredient_id"],
        errors="coerce",
    )

    if data["agos_ingredient_id"].isna().any():
        invalid = data[
            data["agos_ingredient_id"].isna()
        ][
            [
                "recipe_id",
                "ingredient_index",
                "original_ingredient",
                "action",
            ]
        ]

        raise ValueError(
            "Missing A-GOS ingredient IDs in conversion input:\n"
            + invalid.to_string(index=False)
        )

    data["agos_ingredient_id"] = (
        data["agos_ingredient_id"].astype("int64")
    )

    # ------------------------------------------------------
    # VALIDATE CATALOGUE IDS
    # ------------------------------------------------------

    catalogue["id"] = pd.to_numeric(
        catalogue["id"],
        errors="raise",
    ).astype("int64")

    catalogue_ids = set(catalogue["id"])

    invalid_ids = sorted(
        set(data["agos_ingredient_id"]) - catalogue_ids
    )

    if invalid_ids:
        raise ValueError(
            "The following A-GOS ingredient IDs do not exist "
            f"in ingredients.csv: {invalid_ids}"
        )

    # ------------------------------------------------------
    # VALIDATE RECORD IDENTIFIERS
    # ------------------------------------------------------

    data["recipe_id"] = data["recipe_id"].astype("int64")

    data["ingredient_index"] = pd.to_numeric(
        data["ingredient_index"],
        errors="coerce",
    )

    if data["ingredient_index"].isna().any():
        raise ValueError(
            "Missing ingredient_index in M16 adaptation log."
        )

    data["ingredient_index"] = (
        data["ingredient_index"].astype("int64")
    )

    duplicate_keys = data.duplicated(
        subset=["recipe_id", "ingredient_index"],
        keep=False,
    )

    if duplicate_keys.any():
        raise ValueError(
            "Duplicate recipe_id and ingredient_index pairs "
            "found in M16 conversion input:\n"
            + data.loc[
                duplicate_keys,
                ["recipe_id", "ingredient_index"],
            ].to_string(index=False)
        )

    # ------------------------------------------------------
    # BUILD CONVERSION INPUT
    # ------------------------------------------------------

    if "agos_ingredient_name" not in data.columns:
        data["agos_ingredient_name"] = ""

    output_columns = [
        "recipe_id",
        "ingredient_index",
        "original_ingredient",
        "action",
        "agos_ingredient_id",
        "agos_ingredient_name",
        "input_quantity",
        "input_unit",
    ]

    output = data[output_columns].copy()

    output.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # ------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------

    print(f"\nRetained recipes: {len(retained_ids)}")
    print(f"Ingredients prepared: {len(output)}")

    print("\nActions:")
    print(
        output["action"]
        .value_counts()
        .to_string()
    )

    print("\nMissing quantities:")
    print(output["input_quantity"].isna().sum())

    print("\nMissing units:")
    print(output["input_unit"].isna().sum())

    print(f"\nOutput: {OUTPUT_FILE}")

    return {
        "recipes": len(retained_ids),
        "ingredients": len(output),
        "output_file": OUTPUT_FILE,
    }
