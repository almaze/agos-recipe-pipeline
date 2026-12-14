from pathlib import Path

from config import (
    AGOS_PROCESSED_DIR,
    HF_PROCESSED_DIR,
    ORA_PROCESSED_DIR,
)

from src.ingestion.hf_data_load import hf_data_load
from src.ingestion.ora_data_load import ora_data_load
from src.ingestion.agos_db_data_load import agos_db_data_load


# HF workflows
from src.filtering.data_filtering import filter_hf_recipes
from src.processing.hf_cuisine_classification import classify_hf_cuisines
from src.processing.hf_cuisine_filtering import filter_hf_target_cuisines
from src.processing.hf_ingredient_parsing import parse_hf_ingredients
from src.processing.hf_ingredient_parsing_correction import correct_hf_ingredient_parsing
from src.processing.hf_ingredient_classification import classify_hf_ingredients
from src.processing.hf_ingredient_mapping import match_hf_ingredients
from src.processing.hf_recipe_adaptation import adapt_hf_recipes
from src.processing.hf_quantity_conversion_input import prepare_hf_quantity_conversion_input
from src.processing.hf_quantity_conversion import convert_hf_ingredient_quantities
from src.processing.hf_recipe_titles_9 import main as hf_recipe_titles_9
from src.processing.hf_recipes_11 import hf_recipes_11
from src.processing.hf_ingredient_recipe_id_update import update_hf_ingredient_recipe_ids


# OAR Workflows
from src.filtering.ora_data_filtering import filter_ora_recipes
from src.standardization.ora_recipe_content import extract_ora_recipe_content
from src.standardization.ora_agos_id_mapping import map_ora_ids
from src.processing.ora_recipe_deduplication import deduplicate_ora_recipes
from src.processing.ora_cuisine_classification import classify_ora_recipes
from src.processing.ora_duplicate_removal import remove_ora_duplicates
from src.processing.ora_ingredient_extraction import extract_ora_ingredients
from src.processing.ora_ingredient_nlp import parse_ora_ingredients_nlp
from src.processing.ora_ingredient_python_cleanup import cleanup_ora_ingredients_python
from src.processing.ora_ingredient_llm_correction import correct_ora_ingredient_parsing
from src.processing.ora_ingredient_classification import classify_ora_ingredients
from src.processing.ora_ingredient_mapping import match_ora_ingredients
from src.processing.ora_recipe_adaptation import adapt_ora_recipes
from src.processing.ora_quantity_conversion_input import prepare_ora_quantity_conversion_input
from src.processing.ora_quantity_conversion import convert_ora_ingredient_quantities
from src.processing.ora_recipe_titles_18 import main as ora_recipe_titles_18
from src.processing.ora_recipes_19 import prepare_ora_recipes
from src.processing.ora_ingredient_recipe_id_update import update_ora_ingredient_recipe_ids


# Recipes Clustering Workflow
from src.clustering.extract_agos_clustering_data import main as extract_agos_data
from src.clustering.prepare_hf_clustering_data import main as prepare_hf_clustering_data
from src.clustering.prepare_ora_clustering_data import main as prepare_ora_clustering_data
from src.clustering.combine_clustering_data import main as combine_clustering_data
from src.clustering.generate_clustering_candidates import generate_clustering_candidates
from src.clustering.match_recipe_clusters import match_recipe_clusters
from src.clustering.build_recipe_clusters import build_recipe_clusters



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
    hf_data_load("arya123321/recipes", "allrecipes")

    # Open Recipe Archive
    ora_data_load(ORA_REPO_URL)

    # A-GOS database
    agos_db_data_load()

    # --------------------------------------------------
    # 2. FILTER DATASETS
    # --------------------------------------------------

    print("\nFiltering recipe datasets...")

    filter_hf_recipes()

    #2. Classification cuisines and meal-type done by JEV
    classify_hf_cuisines()

    #3. Remove recipes that falls outside the  Six cuisines classification
    filter_hf_target_cuisines()

    # 4 - HF Ingredient Extraction and Parsing
    parse_hf_ingredients()

    # 5 - Parsing Completion with GPT
    correct_hf_ingredient_parsing()

    # 6 - HF Ingredient Classification -is_substitutable and is_omittable
    classify_hf_ingredients()

    # 7 - HF Ingredient Mapping with A-GOS Catalogue
    match_hf_ingredients()

    # 8 - Adapted ingredients, directions, and exclusions
    adapt_hf_recipes()

    # 9 - Conversion Input Data
    prepare_hf_quantity_conversion_input()

    # 10 – Quantity Conversion
    convert_hf_ingredient_quantities()

    # 11 - Simplify Recipes Titles
    hf_recipe_titles_9()

    # 12 - Map into A-GOS Database Schema
    hf_recipes_11()

    # 13 - Removing intermediate recipe_id from ingredient_recipe
    update_hf_ingredient_recipe_ids()


    # 1 - ORA Data Filtering
    filter_ora_recipes()

    # 2 - Recipe Content Extraction
    extract_ora_recipe_content()

    # 3 - Mapping to agos id
    map_ora_ids()

    # 4 - Remove duplicate recipes
    deduplicate_ora_recipes()

    # 5 - JEV Classification into categories and meal_types
    classify_ora_recipes()

    # 6 Further deduplication process
    remove_ora_duplicates()

    # 7 - Ingredient extraction
    extract_ora_ingredients()

    # 8 - Ingredient NLP Parsing
    parse_ora_ingredients_nlp()

    # 9 - Python ingredient cleanup
    cleanup_ora_ingredients_python()

    # 10 - LLM ingredient correction
    correct_ora_ingredient_parsing()

    # 11 - Ingredient classification
    classify_ora_ingredients()

    # 12 - Ingredient catalogue matching
    match_ora_ingredients()

    # 13 - Recipe inclusion/exclusion and adaptation
    adapt_ora_recipes()

    # 14 - Quantity Conversion
    prepare_ora_quantity_conversion_input()
    convert_ora_ingredient_quantities()

    # 16 - Simplify Recipe Titles
    ora_recipe_titles_18()

    # 17 - Map to A-GOS database schema
    prepare_ora_recipes()

    # 18 - Removing intermediate recipe_id from ingredient_recipe
    update_ora_ingredient_recipe_ids()


    # This begins running after HF and ORA workflows
    # 1- Clustering preparation
    extract_agos_data()
    prepare_hf_clustering_data()
    prepare_ora_clustering_data()
    combine_clustering_data()
    generate_clustering_candidates()
    match_recipe_clusters()
    build_recipe_clusters()

# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    pipeline()
