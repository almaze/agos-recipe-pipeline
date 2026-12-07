
import os
import ast
import time
import requests
import pandas as pd

from concurrent.futures import ThreadPoolExecutor, as_completed

from pathlib import Path


from src.utils.pipeline_logger import log_pipeline


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data/processed/clustering/clustering_candidates.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data/processed/clustering/clustering_matches.csv"
)

API_URL = "https://openrouter.ai/api/alpha/decisions"
MODEL_NAME = "typesafe/jev-1.14"

MAX_RETRIES = 3
TIMEOUT = 120
MAX_CONCURRENT = 3

VALID_DECISIONS = {
    "Same Dish",
    "Different Dish",
    "Uncertain",
}


# ============================================================
# INGREDIENT PREPARATION
# ============================================================

def prepare_ingredients(value):
    """
    Convert ingredient data into a list for JEV.

    Preserve the original ingredient wording.
    """

    if isinstance(value, list):
        return value

    if pd.isna(value):
        return []

    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)

            if isinstance(parsed, list):
                return parsed

        except (ValueError, SyntaxError):
            pass

        return [value]

    return [str(value)]


# ============================================================
# JEV QUESTION
# ============================================================

def get_jev_decision(candidate):
    """
    Ask JEV whether two recipes represent the same
    specific dish.

    JEV receives only:
    - Recipe title
    - Complete ingredient list
    - Cooking methods

    No descriptions, cuisine labels, categories,
    similarity scores, or candidate metadata are supplied.
    """

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY environment variable is missing."
        )

    state = {
        "recipe_a": {
            "title": str(candidate["recipe_name_a"]),
            "ingredients": prepare_ingredients(
                candidate["ingredients_a"]
            ),
            "cooking_method": str(
                candidate["cooking_method_a"]
            ),
        },
        "recipe_b": {
            "title": str(candidate["recipe_name_b"]),
            "ingredients": prepare_ingredients(
                candidate["ingredients_b"]
            ),
            "cooking_method": str(
                candidate["cooking_method_b"]
            ),
        },
    }

    questions = {
        "dish_identity": {
            "type": "choice",

            "instructions": """
Compare Recipe A and Recipe B to determine whether
they represent the same specific dish or different dishes.

Base your decision exclusively on the following evidence
for each recipe:

- Recipe title
- Complete ingredient list
- Cooking methods

Evaluate the titles, ingredients, and cooking methods
together. Do not assess them in isolation.

INGREDIENT COMPARISON:

Carefully compare the complete ingredient lists.

Pay particular attention to differences in the primary,
defining, or characteristic ingredients that establish
the identity of each dish.

Defining ingredients are not limited to protein. They
may include vegetables, grains, legumes, fruits, dairy
products, spices, or any other ingredients that are
central to the identity of a particular dish.

A substantial difference in defining ingredients may
indicate different dishes, even when many other
ingredients are shared.

Do not confuse shared seasonings, sauces, spices, or
cooking ingredients with evidence that two recipes
represent the same dish.

Distinguish between a minor recipe variation and a
change that alters the identity of the dish.

Minor variations in quantities, optional ingredients,
seasonings, and preparation details may be acceptable
when the defining identity of the dish remains consistent.

However, replacing a primary, defining, or characteristic
ingredient with a substantially different ingredient
must not automatically be treated as a reasonable variation.

For example, a pork-based dish and a chicken-based dish
are not automatically the same dish simply because they
share a cooking method, sauce, or seasonings.

Apply this principle to all ingredient types, not only
meat or protein.

TITLE COMPARISON:

Use the recipe titles to understand the identity of
each dish.

Similar or identical titles alone do not establish that
two recipes represent the same dish.

A shared dish-family name does not necessarily mean
the recipes represent the same specific dish.

COOKING METHOD COMPARISON:

Compare the cooking methods to determine whether
the recipes use compatible preparation techniques.

Consider whether differences in preparation materially
change the identity of the dish.

FINAL DECISION:

Same Dish:
The titles, defining ingredients, and cooking methods
collectively indicate that both recipes represent the
same specific dish. Minor recipe variations are acceptable
provided the defining identity remains consistent.

Different Dish:
The recipes represent different specific dishes because
of material differences in their defining ingredients,
dish identity, or cooking methods.

Sharing ingredients, seasonings, sauces, or cooking
techniques is not sufficient evidence of the same dish.

Uncertain:
The available evidence is insufficient to determine
whether the recipes represent the same specific dish.

IMPORTANT:

Make the decision using only the supplied recipe titles,
complete ingredient lists, and cooking methods.

Do not use descriptions, cuisine labels, categories,
similarity scores, candidate reasons, or any other metadata.
""",

            "criteria": {
                "same_dish": """
The recipes represent the same specific dish based on
their titles, defining ingredients, and cooking methods.

Minor variations in ingredient quantities, optional
ingredients, seasonings, and preparation details are
acceptable, provided the defining ingredients and
identity of the dish remain consistent.

Replacing or changing a primary, defining, or
characteristic ingredient in a way that changes the
identity of the dish must not be treated as a reasonable
variation.

For example, a pork-based dish and a chicken-based
dish are not automatically the same dish simply because
they share a cooking method, sauce, or seasonings.
""",

                "different_dish": """
The recipes represent different specific dishes because
of material differences in their defining ingredients,
dish identity, or cooking methods.

A substantial change in a primary, defining, or
characteristic ingredient that changes the identity
of the dish indicates a different dish.

Shared ingredients, seasonings, sauces, or preparation
techniques alone do not establish that two recipes
represent the same dish.
""",

                "uncertain": """
There is insufficient evidence from the recipe titles,
complete ingredient lists, and cooking methods to
determine whether the recipes represent the same
specific dish.
"""
            },
        }
    }

    payload = {
        "model": MODEL_NAME,
        "state": state,
        "questions": questions,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    choice_mapping = {
        "same_dish": "Same Dish",
        "different_dish": "Different Dish",
        "uncertain": "Uncertain",
    }

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            response = requests.post(
                API_URL,
                headers=headers,
                json=payload,
                timeout=TIMEOUT,
            )

            # Do not retry malformed requests.
            if response.status_code == 400:
                raise RuntimeError(
                    f"JEV HTTP 400: {response.text}"
                )

            response.raise_for_status()

            result = response.json()

            answer = (
                result.get("answers", {})
                .get("dish_identity")
            )

            if not isinstance(answer, dict):
                raise ValueError(
                    f"Invalid JEV answer structure: {result}"
                )

            if answer.get("type") != "choice":
                raise ValueError(
                    f"Unexpected JEV answer type: {answer}"
                )

            choice = answer.get("choice")

            decision = choice_mapping.get(choice)

            if decision not in VALID_DECISIONS:
                raise ValueError(
                    f"Unexpected JEV choice: {choice}"
                )

            cost = result.get("cost", 0)

            return {
                "jev_decision": decision,
                "jev_status": "Completed",
                "jev_cost_usd": cost,
                "jev_error": None,
            }

        except Exception as error:

            if attempt == MAX_RETRIES:
                return {
                    "jev_decision": None,
                    "jev_status": "Failed",
                    "jev_cost_usd": 0,
                    "jev_error": str(error),
                }

            print(
                f"Retry {attempt}/{MAX_RETRIES} "
                f"after error: {error}"
            )

            time.sleep(2 * attempt)


# ============================================================
# PROCESS ONE CANDIDATE
# ============================================================

def process_candidate(candidate):
    """
    Process one candidate pair using JEV.
    """

    result = get_jev_decision(candidate)

    return {
        "candidate_id": candidate["candidate_id"],
        **result,
    }


# ============================================================
# VALIDATE RESULTS
# ============================================================

def validate_results(df):
    """
    Ensure all candidates have a valid processing status
    and all completed decisions are valid.
    """

    if df.empty:
        raise ValueError(
            "No clustering candidates were processed."
        )

    invalid_status = ~df["jev_status"].isin(
        ["Completed", "Failed"]
    )

    if invalid_status.any():
        raise ValueError(
            "Invalid JEV processing statuses detected."
        )

    completed = df[
        df["jev_status"] == "Completed"
    ]

    invalid_decisions = ~completed[
        "jev_decision"
    ].isin(VALID_DECISIONS)

    if invalid_decisions.any():
        raise ValueError(
            "Invalid JEV decisions detected."
        )

    failed = df[
        df["jev_status"] == "Failed"
    ]

    if not failed.empty:
        raise RuntimeError(
            f"{len(failed)} candidate(s) failed JEV verification. "
            "Resolve failures before building recipe clusters."
        )


# ============================================================
# MAIN MATCHING FUNCTION
# ============================================================

def match_recipe_clusters():
    """
    Verify Phase 1 clustering candidates with JEV.
    """

    print("\nStarting Phase 1 JEV recipe matching...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Candidate file not found: {INPUT_FILE}"
        )

    candidates_df = pd.read_csv(INPUT_FILE)

    if candidates_df.empty:
        raise ValueError(
            "The Phase 1 candidate file is empty."
        )

    required_columns = [
        "candidate_id",
        "recipe_name_a",
        "ingredients_a",
        "cooking_method_a",
        "recipe_name_b",
        "ingredients_b",
        "cooking_method_b",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in candidates_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if candidates_df["candidate_id"].duplicated().any():
        raise ValueError(
            "Duplicate candidate_id values detected."
        )

    # Ensure the recipe evidence required by JEV is present.
    evidence_columns = [
        "recipe_name_a",
        "ingredients_a",
        "cooking_method_a",
        "recipe_name_b",
        "ingredients_b",
        "cooking_method_b",
    ]

    missing_evidence = candidates_df[
        evidence_columns
    ].isna().any(axis=1)

    if missing_evidence.any():
        invalid_ids = candidates_df.loc[
            missing_evidence,
            "candidate_id"
        ].tolist()

        raise ValueError(
            "Candidates have missing recipe evidence: "
            f"{invalid_ids}"
        )

    total = len(candidates_df)

    print(f"Total candidates: {total}")
    print(f"Model: {MODEL_NAME}")
    print(f"Concurrency: {MAX_CONCURRENT}")

    results = []

    with ThreadPoolExecutor(
        max_workers=MAX_CONCURRENT
    ) as executor:

        futures = {
            executor.submit(
                process_candidate,
                candidate
            ): candidate["candidate_id"]

            for candidate in candidates_df.to_dict(
                orient="records"
            )
        }

        for index, future in enumerate(
            as_completed(futures),
            start=1
        ):

            candidate_id = futures[future]

            try:
                result = future.result()
                results.append(result)

                print(
                    f"[{index}/{total}] "
                    f"Candidate {candidate_id}: "
                    f"{result['jev_decision']} "
                    f"({result['jev_status']})"
                )

            except Exception as error:

                results.append({
                    "candidate_id": candidate_id,
                    "jev_decision": None,
                    "jev_status": "Failed",
                    "jev_cost_usd": 0,
                    "jev_error": str(error),
                })

                print(
                    f"[{index}/{total}] "
                    f"Candidate {candidate_id}: Failed - {error}"
                )

    results_df = pd.DataFrame(results)

    final_df = candidates_df.merge(
        results_df,
        on="candidate_id",
        how="left",
        validate="one_to_one",
    )

    # Preserve the original candidate ordering.
    final_df = final_df.sort_values(
        "candidate_id"
    ).reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    final_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    completed = (
        final_df["jev_status"] == "Completed"
    ).sum()

    failed = (
        final_df["jev_status"] == "Failed"
    ).sum()

    same = (
        final_df["jev_decision"] == "Same Dish"
    ).sum()

    different = (
        final_df["jev_decision"] == "Different Dish"
    ).sum()

    uncertain = (
        final_df["jev_decision"] == "Uncertain"
    ).sum()

    total_cost = pd.to_numeric(
        final_df["jev_cost_usd"],
        errors="coerce"
    ).sum()

    print("\nPHASE 1 JEV MATCHING SUMMARY")
    print("-" * 45)

    print(f"Total candidates: {total}")
    print(f"Completed: {completed}")
    print(f"Failed: {failed}")
    print(f"Same Dish: {same}")
    print(f"Different Dish: {different}")
    print(f"Uncertain: {uncertain}")
    print(f"Total API cost: ${total_cost:.6f}")

    print(f"\nOutput saved to: {OUTPUT_FILE}")

    # Log the completed run.
    log_pipeline(
        "Clustering Phase 1",
        "Decision",
        (
            f"JEV verified {completed}/{total} candidates. "
            f"Same Dish: {same}; "
            f"Different Dish: {different}; "
            f"Uncertain: {uncertain}; "
            f"Failed: {failed}; "
            f"Cost: ${total_cost:.6f}."
        )
    )

    if uncertain > 0:
        log_pipeline(
            "Clustering Phase 1",
            "Review",
            (
                f"{uncertain} candidate pairs received "
                "an Uncertain JEV decision."
            )
        )

    if failed > 0:
        log_pipeline(
            "Clustering Phase 1",
            "Review",
            (
                f"{failed} candidate pairs failed JEV "
                "verification. Cluster building must not proceed."
            )
        )

    # Stop downstream clustering if any candidates failed.
    validate_results(final_df)

    print("\nPhase 1 JEV matching completed successfully.")

    return final_df
