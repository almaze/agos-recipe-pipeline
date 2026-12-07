
import numpy as np
import pandas as pd

from config import PROCESSED_DATA_DIR
from src.utils.pipeline_logger import log_pipeline


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ORA_DIR = PROCESSED_DATA_DIR / "ora"

INPUT_FILE = ORA_DIR / "ora_recipes_7.csv"
OUTPUT_FILE = ORA_DIR / "ora_selected_recipes_8.csv"

TARGET_RECIPES = 300
RANDOM_SEED = 42

DIMENSIONS = ["culture", "category", "meal_type"]


# --------------------------------------------------
# NORMALIZATION
# --------------------------------------------------

def normalize_value(value):
    """
    Normalize values for sampling without modifying
    the original dataframe columns.
    """
    if pd.isna(value):
        return "Unknown"

    value = str(value).strip()

    return value if value else "Unknown"


# --------------------------------------------------
# BALANCED TARGET ALLOCATION
# --------------------------------------------------

def calculate_balanced_targets(values, target_size):
    """
    Allocate approximately equal representation to each
    category, respecting the number of available recipes.
    """

    value_counts = pd.Series(values).value_counts().to_dict()

    categories = sorted(value_counts.keys())

    targets = {
        category: 0
        for category in categories
    }

    remaining = target_size

    # Allocate recipes as evenly as possible.
    while remaining > 0:

        eligible = [
            category
            for category in categories
            if targets[category] < value_counts[category]
        ]

        if not eligible:
            break

        lowest_allocation = min(
            targets[category]
            for category in eligible
        )

        categories_to_allocate = [
            category
            for category in eligible
            if targets[category] == lowest_allocation
        ]

        for category in categories_to_allocate:

            if remaining == 0:
                break

            targets[category] += 1
            remaining -= 1

    return targets


# --------------------------------------------------
# STRATIFIED RECIPE SELECTION
# --------------------------------------------------

def select_ora_recipes():

    print("\nStarting ORA stratified sampling...")

    # Load the deduplicated recipe dataset.
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    recipes = pd.read_csv(INPUT_FILE)

    required_columns = DIMENSIONS

    missing_columns = [
        column
        for column in required_columns
        if column not in recipes.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    total_recipes = len(recipes)

    print(f"Available recipes: {total_recipes}")
    print(f"Target sample size: {TARGET_RECIPES}")

    if total_recipes < TARGET_RECIPES:
        raise ValueError(
            f"Cannot select {TARGET_RECIPES} recipes "
            f"from only {total_recipes} available recipes."
        )

    if TARGET_RECIPES <= 0:
        raise ValueError("TARGET_RECIPES must be greater than zero.")

    # --------------------------------------------------
    # PREPARE STRATIFICATION VALUES
    # --------------------------------------------------

    normalized_values = {
        dimension: recipes[dimension].apply(normalize_value).tolist()
        for dimension in DIMENSIONS
    }

    # Calculate balanced targets independently for each dimension.
    targets = {
        dimension: calculate_balanced_targets(
            normalized_values[dimension],
            TARGET_RECIPES
        )
        for dimension in DIMENSIONS
    }

    # Track the number of selected recipes per category.
    selected_counts = {
        dimension: {
            category: 0
            for category in targets[dimension]
        }
        for dimension in DIMENSIONS
    }

    # --------------------------------------------------
    # GREEDY STRATIFIED SELECTION
    # --------------------------------------------------

    rng = np.random.default_rng(RANDOM_SEED)

    remaining_indices = np.arange(total_recipes)

    selected_indices = []

    for _ in range(TARGET_RECIPES):

        # Randomize candidate order to resolve equal scores
        # reproducibly using the configured random seed.
        candidate_indices = rng.permutation(remaining_indices)

        scores = []

        for index in candidate_indices:

            score = 0.0

            for dimension in DIMENSIONS:

                value = normalized_values[dimension][index]

                target = targets[dimension][value]
                current = selected_counts[dimension][value]

                if current < target and target > 0:
                    score += (target - current) / target

            scores.append(score)

        # Select the candidate with the highest stratification score.
        best_position = int(np.argmax(scores))
        best_index = int(candidate_indices[best_position])

        selected_indices.append(best_index)

        # Update selected counts across all dimensions.
        for dimension in DIMENSIONS:

            value = normalized_values[dimension][best_index]

            selected_counts[dimension][value] += 1

        # Remove the selected recipe from the remaining candidates.
        remaining_indices = remaining_indices[
            remaining_indices != best_index
        ]

    # Preserve the original ordering of the selected recipes.
    selected_indices.sort()

    selected_recipes = recipes.iloc[selected_indices].copy()

    # --------------------------------------------------
    # VALIDATION
    # --------------------------------------------------

    if len(selected_recipes) != TARGET_RECIPES:
        raise RuntimeError(
            f"Expected {TARGET_RECIPES} recipes, "
            f"but selected {len(selected_recipes)}."
        )

    if len(set(selected_indices)) != TARGET_RECIPES:
        raise RuntimeError("Duplicate recipe selections detected.")

    # --------------------------------------------------
    # SAVE OUTPUT
    # --------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    selected_recipes.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------
    # REPORT RESULTS
    # --------------------------------------------------

    print("\nSTRATIFIED SAMPLING RESULTS")
    print("=" * 50)

    print(f"Original recipes: {total_recipes}")
    print(f"Selected recipes: {len(selected_recipes)}")
    print(f"Excluded recipes: {total_recipes - len(selected_recipes)}")
    print(f"Random seed: {RANDOM_SEED}")

    for dimension in DIMENSIONS:

        print(f"\n{dimension.upper()} DISTRIBUTION")
        print("-" * 40)

        actual_counts = {
            value: 0
            for value in targets[dimension]
        }

        for value in normalized_values[dimension]:
            actual_counts[value] += 0

        for index in selected_indices:
            value = normalized_values[dimension][index]
            actual_counts[value] += 1

        for category in sorted(targets[dimension]):

            target = targets[dimension][category]
            actual = actual_counts[category]

            print(
                f"{category}: "
                f"Target = {target}, "
                f"Selected = {actual}"
            )

    # Combination breakdown.
    print("\nCULTURE / CATEGORY / MEAL TYPE COMBINATIONS")
    print("-" * 50)

    combination_data = pd.DataFrame({
        dimension: [
            normalized_values[dimension][index]
            for index in selected_indices
        ]
        for dimension in DIMENSIONS
    })

    combination_counts = (
        combination_data
        .groupby(DIMENSIONS)
        .size()
        .reset_index(name="recipe_count")
        .sort_values(DIMENSIONS)
    )

    print(combination_counts.to_string(index=False))

    # --------------------------------------------------
    # DECISION LOG
    # --------------------------------------------------

    log_pipeline(
        "ORA M08",
        "Decision",
        (
            f"Decision: Apply stratified sampling to reduce "
            f"the deduplicated ORA dataset from {total_recipes} "
            f"to {TARGET_RECIPES} recipes before recipe ID "
            f"assignment and ingredient parsing. The reduction "
            f"is intended to create a representative working "
            f"dataset, improve the quality and consistency of "
            f"downstream ingredient extraction, parsing, and "
            f"validation, and make processing more manageable. "
            f"Selection uses the established greedy stratified "
            f"sampling methodology across culture, category, "
            f"and meal_type, with random seed {RANDOM_SEED}."
        )
    )

    print("\nStratified sampling completed successfully.")
    print(f"Output saved to: {OUTPUT_FILE}")

    return selected_recipes
