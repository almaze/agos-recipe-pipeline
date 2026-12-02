from pathlib import Path

from config import (
    AGOS_PROCESSED_DIR,
    HF_PROCESSED_DIR,
    ORA_PROCESSED_DIR,
)

from src.ingestion.hf_data_load import hf_data_load
#from src.ingestion.ora_data_load import ora_data_load
#from src.ingestion.agos_db_data_load import agos_db_data_load

from src.processing.title_processing import process_titles
from src.processing.cuisine_processing import process_cuisines

from src.filtering.data_filtering import filter_hf_recipes
from src.standardization.agos_id_mapping import standardize_hf_recipes
from src.processing.hf_cuisine_candidates import filter_cuisine_candidates
from src.processing.hf_cuisine_classification import classify_hf_cuisines
from src.processing.hf_recipe_eligibility import filter_hf_recipe_eligibility
from src.processing.hf_ingredient_parsing import parse_hf_ingredients
from src.processing.hf_ingredient_parsing_correction import correct_hf_ingredient_parsing
from src.processing.hf_ingredient_classification import classify_hf_ingredients
from src.processing.hf_ingredient_mapping import match_hf_ingredients
from src.processing.hf_recipe_adaptation import adapt_hf_recipes
from src.processing.agos_reference_validation import validate_agos_reference_data
from src.processing.hf_quantity_conversion_audit import audit_hf_quantity_conversion_inputs
from src.processing.hf_quantity_conversion_input import prepare_hf_quantity_conversion_input
from src.processing.hf_quantity_conversion import convert_hf_ingredient_quantities





from src.cleaning.column_renaming import rename_recipe_columns

# --------------------------------------------------
# CONSTANTS
# --------------------------------------------------

ORA_REPO_URL = "https://github.com/adambouhmad/open-recipe-archive.git"


# --------------------------------------------------
# PIPELINE
# --------------------------------------------------


def pipeline():

    print("\nStarting recipe data pipeline...")

    # Create output directories
    AGOS_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    HF_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ORA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 1. DATA INGESTION
    # --------------------------------------------------

    # Hugging Face
    # hf_data_load("arya123321/recipes", "allrecipes")

    # Open Recipe Archive
    # ora_data_load(ORA_REPO_URL)

    # A-GOS database
    # agos_db_data_load()

    # --------------------------------------------------
    # 2. FILTER DATASETS
    # --------------------------------------------------

    print("\nFiltering recipe datasets...")

    # hf_filtered = filter_hf_recipes()

    # 3. - Standardize HF recipes
    # standardize_hf_recipes()

    # 4. - Filter by cuisine keywords
    # filter_cuisine_candidates()

    # 5. Classification cuisines and meal-type done by JEV
    # classify_hf_cuisines()

    # 6. MF Recipe Eligibility
    # filter_hf_recipe_eligibility()

    # 7 - HF Ingredient Extraction and Parsing
    # parse_hf_ingredients()

    # 7.5 - Parsing Completion with Qwen
    # correct_hf_ingredient_parsing()

    # 8 - HF Ingredient Classification -is_substitutable and is_omittable
    # classify_hf_ingredients()

    # 9 - HF Ingredient Mapping with A-GOS Catalogue
    # match_hf_ingredients()

    # 10 - Adapted ingredients, directions, and exclusions
    # adapt_hf_recipes()


    # validate_agos_reference_data()

    # 11 - Conversion Input Data
    # prepare_hf_quantity_conversion_input()

    # 12 – Quantity Conversion
    convert_hf_ingredient_quantities()
# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    pipeline()
