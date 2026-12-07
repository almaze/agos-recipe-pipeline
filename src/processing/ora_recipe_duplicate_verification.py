
import os
import time
import requests
import pandas as pd

from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

from config import PROCESSED_DATA_DIR, PROJECT_ROOT
from src.utils.pipeline_logger import log_pipeline


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("OPENROUTER_API_KEY")
API_URL = "https://openrouter.ai/api/alpha/decisions"
MODEL_NAME = "typesafe/jev-1.14"

REQUEST_TIMEOUT = 120
MAX_RETRIES = 3

BATCH_SIZE = 5
MAX_CONCURRENT = 3

# Pilot: process only 20 pairs.
# Change to None for the full run.
PILOT_LIMIT = None

ORA_DIR = PROCESSED_DATA_DIR / "ora"

RECIPE_FILE = ORA_DIR / "ora_recipes_6.csv"
CANDIDATE_FILE = ORA_DIR / "ora_recipe_candidates_7.csv"

CHECKPOINT_FILE = (
    ORA_DIR / "ora_recipe_duplicate_checkpoint_7.csv"
)

OUTPUT_FILE = (
    ORA_DIR / "ora_recipe_duplicate_decisions_7.csv"
)

VALID_DECISIONS = {
    "DUPLICATE",
    "NOT_DUPLICATE"
}


# ============================================================
# PREPARE RECIPE INFORMATION
# ============================================================

def prepare_recipe_context(row):

    return {
        "title": str(row["title"]),
        "culture": str(row["culture"]),
        "ingredients": str(row["ingredients"]),
        "directions": str(row["directions"])
    }


# ============================================================
# BUILD JEV PAYLOAD
# ============================================================

def build_jev_payload(batch):

    questions = {}

    state = {
        "task": (
            "Compare each pair of recipes independently. "
            "Determine whether both recipes represent the same "
            "underlying dish. Compare their titles, cultures, "
            "ingredients, and directions. Do not classify recipes "
            "as duplicates merely because their titles are similar. "
            "Consider their culinary identity and preparation."
        )
    }

    for item in batch:

        key = item["question_key"]

        state[key] = {
            "recipe_1": item["recipe_1"],
            "recipe_2": item["recipe_2"]
        }

        questions[f"{key}_duplicate"] = {
            "type": "choice",
            "instructions": (
                "Determine whether these two recipes represent "
                "the same underlying dish. Compare both titles, "
                "cultures, ingredients, and directions. Minor "
                "differences in spelling, wording, or quantities "
                "do not automatically make recipes different. "
                "Material differences in culinary identity, "
                "ingredients, or preparation indicate distinct recipes."
            ),
            "criteria": {
                "DUPLICATE": (
                    "Both recipes represent substantially the same "
                    "dish and preparation, with no material culinary "
                    "differences."
                ),
                "NOT_DUPLICATE": (
                    "The recipes represent distinct dishes or have "
                    "material differences in ingredients, preparation, "
                    "or culinary identity."
                )
            }
        }

    return {
        "model": MODEL_NAME,
        "state": state,
        "questions": questions
    }


# ============================================================
# PROCESS ONE BATCH
# ============================================================

def process_batch(batch, batch_number):

    payload = build_jev_payload(batch)

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            print(
                f"Batch {batch_number}: Sending "
                f"{len(batch)} pairs to JEV "
                f"(attempt {attempt}/{MAX_RETRIES})"
            )

            response = requests.post(
                API_URL,
                headers=headers,
                json=payload,
                timeout=REQUEST_TIMEOUT
            )

            response.raise_for_status()

            result = response.json()
            answers = result.get("answers")

            if not isinstance(answers, dict):
                raise ValueError(
                    "JEV response does not contain valid answers."
                )

            batch_results = []

            for item in batch:

                key = item["question_key"]

                answer = answers[
                    f"{key}_duplicate"
                ].get("choice")

                decision = str(answer).strip().upper()

                if decision not in VALID_DECISIONS:
                    raise ValueError(
                        f"Invalid decision for {key}: {answer}"
                    )

                batch_results.append({
                    "candidate_id": item["candidate_id"],
                    "recipe_index_1": item["recipe_index_1"],
                    "title_1": item["recipe_1"]["title"],
                    "recipe_index_2": item["recipe_index_2"],
                    "title_2": item["recipe_2"]["title"],
                    "culture": item["culture"],
                    "cuisine_id": item["cuisine_id"],
                    "title_similarity": item["title_similarity"],
                    "best_scorer": item["best_scorer"],
                    "decision": decision,
                    "verification_status": "COMPLETED"
                })

            return batch_results

        except Exception as error:

            print(
                f"Batch {batch_number} failed "
                f"(attempt {attempt}): {error}"
            )

            if attempt < MAX_RETRIES:
                time.sleep(2 * attempt)

    raise RuntimeError(
        f"Batch {batch_number} failed after {MAX_RETRIES} attempts."
    )


# ============================================================
# LOAD CHECKPOINT
# ============================================================

def load_checkpoint():

    if CHECKPOINT_FILE.exists():

        checkpoint = pd.read_csv(
            CHECKPOINT_FILE,
            dtype={"candidate_id": str}
        )

        checkpoint = checkpoint.drop_duplicates(
            subset=["candidate_id"],
            keep="last"
        )

        print(
            f"Previously completed decisions: {len(checkpoint)}"
        )

        return checkpoint

    return pd.DataFrame()


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(checkpoint, new_results):

    if new_results:
        checkpoint = pd.concat(
            [
                checkpoint,
                pd.DataFrame(new_results)
            ],
            ignore_index=True
        )

    checkpoint = checkpoint.drop_duplicates(
        subset=["candidate_id"],
        keep="last"
    )

    checkpoint.to_csv(
        CHECKPOINT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    return checkpoint


# ============================================================
# MAIN FUNCTION
# ============================================================

def verify_ora_duplicate_candidates():

    if not API_KEY:
        raise ValueError(
            "OPENROUTER_API_KEY is missing from .env."
        )

    print("\nStarting ORA M07.2 duplicate verification.")

    # --------------------------------------------------------
    # Load source data
    # --------------------------------------------------------

    recipes = pd.read_csv(
        RECIPE_FILE
    ).reset_index(drop=True)

    candidates = pd.read_csv(
        CANDIDATE_FILE,
        dtype={"candidate_id": str}
    )

    required_columns = {
        "candidate_id",
        "recipe_index_1",
        "recipe_index_2",
        "title_1",
        "title_2",
        "culture",
        "cuisine_id",
        "title_similarity",
        "best_scorer",
        "candidate_status"
    }

    missing = required_columns - set(candidates.columns)

    if missing:
        raise ValueError(
            f"Candidate file is missing columns: {sorted(missing)}"
        )

    # --------------------------------------------------------
    # Select only JEV candidates
    # --------------------------------------------------------

    candidates = candidates[
        candidates["candidate_status"] == "SENT_TO_JEV"
    ].copy()

    print(
        f"Candidate pairs requiring JEV verification: "
        f"{len(candidates)}"
    )

    checkpoint = load_checkpoint()

    completed_ids = set()

    if not checkpoint.empty:
        completed_ids = set(
            checkpoint["candidate_id"].astype(str)
        )

    candidates["candidate_id"] = (
        candidates["candidate_id"].astype(str)
    )

    pending = candidates[
        ~candidates["candidate_id"].isin(completed_ids)
    ].copy()

    # --------------------------------------------------------
    # Apply pilot limit
    # --------------------------------------------------------

    if PILOT_LIMIT is not None:
        pending = pending.head(PILOT_LIMIT)

    print(f"Previously completed: {len(completed_ids)}")
    print(f"Pairs to process this run: {len(pending)}")

    if pending.empty:
        print("No outstanding candidate pairs.")
        return

    # --------------------------------------------------------
    # Prepare candidate recipe pairs
    # --------------------------------------------------------

    jobs = []

    for _, candidate in pending.iterrows():

        index_1 = int(candidate["recipe_index_1"])
        index_2 = int(candidate["recipe_index_2"])

        if not (
            0 <= index_1 < len(recipes)
            and 0 <= index_2 < len(recipes)
        ):
            raise IndexError(
                f"Invalid recipe position for "
                f"{candidate['candidate_id']}"
            )

        recipe_1 = prepare_recipe_context(
            recipes.iloc[index_1]
        )

        recipe_2 = prepare_recipe_context(
            recipes.iloc[index_2]
        )

        jobs.append({
            "candidate_id": candidate["candidate_id"],
            "recipe_index_1": index_1,
            "recipe_index_2": index_2,
            "culture": candidate["culture"],
            "cuisine_id": candidate["cuisine_id"],
            "title_similarity": candidate["title_similarity"],
            "best_scorer": candidate["best_scorer"],
            "question_key": f"pair_{len(jobs) + 1}",
            "recipe_1": recipe_1,
            "recipe_2": recipe_2
        })

    # --------------------------------------------------------
    # Split into batches
    # --------------------------------------------------------

    batches = [
        jobs[i:i + BATCH_SIZE]
        for i in range(0, len(jobs), BATCH_SIZE)
    ]

    print(f"Number of batches: {len(batches)}")

    # --------------------------------------------------------
    # Concurrent processing
    # --------------------------------------------------------

    successful_results = []

    with ThreadPoolExecutor(
        max_workers=MAX_CONCURRENT
    ) as executor:

        futures = {
            executor.submit(
                process_batch,
                batch,
                batch_number
            ): batch_number

            for batch_number, batch in enumerate(
                batches,
                start=1
            )
        }

        for future in as_completed(futures):

            batch_number = futures[future]

            try:

                batch_results = future.result()

                successful_results.extend(batch_results)

                checkpoint = save_checkpoint(
                    checkpoint,
                    batch_results
                )

                print(
                    f"Completed batch {batch_number}. "
                    f"Total checkpointed decisions: "
                    f"{len(checkpoint)}"
                )

            except Exception as error:

                print(
                    f"ERROR in batch {batch_number}: {error}"
                )

                raise

    # --------------------------------------------------------
    # Save decisions
    # --------------------------------------------------------

    checkpoint = load_checkpoint()

    checkpoint = checkpoint.drop_duplicates(
        subset=["candidate_id"],
        keep="last"
    )

    checkpoint.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nM07.2 verification run completed.")

    print(f"Decisions saved: {len(checkpoint)}")
    print(f"Output: {OUTPUT_FILE}")

    print("\nDecision distribution:")

    print(
        checkpoint["decision"].value_counts()
    )

    log_pipeline(
        "M07.2",
        "Decision",
        (
            f"JEV duplicate verification completed "
            f"{len(successful_results)} pairs in this run."
        )
    )
