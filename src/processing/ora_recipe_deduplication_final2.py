
import pandas as pd

from config import PROCESSED_DATA_DIR
from src.utils.pipeline_logger import log_pipeline


# ============================================================
# CONFIGURATION
# ============================================================

ORA_DIR = PROCESSED_DATA_DIR / "ora"

RECIPE_FILE = ORA_DIR / "ora_recipes_6.csv"

DECISION_FILE = (
    ORA_DIR / "ora_recipe_duplicate_decisions_7.csv"
)

OUTPUT_FILE = ORA_DIR / "ora_recipes_7.csv"


# ============================================================
# UNION-FIND: DUPLICATE GROUPS
# ============================================================

class DuplicateGroups:

    def __init__(self, size):

        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item):

        if self.parent[item] != item:
            self.parent[item] = self.find(
                self.parent[item]
            )

        return self.parent[item]

    def union(self, item_1, item_2):

        root_1 = self.find(item_1)
        root_2 = self.find(item_2)

        if root_1 == root_2:
            return

        if self.rank[root_1] < self.rank[root_2]:
            root_1, root_2 = root_2, root_1

        self.parent[root_2] = root_1

        if self.rank[root_1] == self.rank[root_2]:
            self.rank[root_1] += 1


# ============================================================
# FINAL DEDUPLICATION
# ============================================================

def deduplicate_ora_recipes_final():

    print("\nStarting ORA M07.3 final deduplication...")

    # --------------------------------------------------------
    # Load original recipes and JEV decisions
    # --------------------------------------------------------

    recipes = pd.read_csv(
        RECIPE_FILE
    ).reset_index(drop=True)

    decisions = pd.read_csv(
        DECISION_FILE
    )

    required_columns = {
        "recipe_index_1",
        "recipe_index_2",
        "decision"
    }

    missing = required_columns - set(decisions.columns)

    if missing:
        raise ValueError(
            f"Decision file is missing columns: {sorted(missing)}"
        )

    if decisions["decision"].isna().any():
        raise ValueError(
            "Decision file contains missing decisions."
        )

    invalid_decisions = set(
        decisions["decision"].astype(str).str.upper()
    ) - {"DUPLICATE", "NOT_DUPLICATE"}

    if invalid_decisions:
        raise ValueError(
            f"Invalid JEV decisions: {invalid_decisions}"
        )

    # --------------------------------------------------------
    # Select confirmed duplicate pairs
    # --------------------------------------------------------

    duplicates = decisions[
        decisions["decision"].astype(str).str.upper()
        == "DUPLICATE"
    ].copy()

    print(f"Original recipes: {len(recipes)}")
    print(f"JEV decisions: {len(decisions)}")
    print(f"Confirmed duplicate pairs: {len(duplicates)}")

    # --------------------------------------------------------
    # Build duplicate groups
    # --------------------------------------------------------

    groups = DuplicateGroups(len(recipes))

    for _, pair in duplicates.iterrows():

        index_1 = int(pair["recipe_index_1"])
        index_2 = int(pair["recipe_index_2"])

        if not (
            0 <= index_1 < len(recipes)
            and 0 <= index_2 < len(recipes)
        ):
            raise IndexError(
                f"Invalid recipe indices: {index_1}, {index_2}"
            )

        if index_1 == index_2:
            raise ValueError(
                f"Self-duplicate decision at index {index_1}."
            )

        groups.union(index_1, index_2)

    # --------------------------------------------------------
    # Retain earliest recipe in each duplicate group
    # --------------------------------------------------------

    group_members = {}

    for index in range(len(recipes)):

        root = groups.find(index)

        group_members.setdefault(
            root, []
        ).append(index)

    retained_indices = []

    for members in group_members.values():

        # Original row order determines the representative.
        retained_indices.append(
            min(members)
        )

    retained_indices.sort()

    # --------------------------------------------------------
    # Create final dataset
    # --------------------------------------------------------

    final_recipes = recipes.iloc[
        retained_indices
    ].copy()

    final_recipes.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    removed = len(recipes) - len(final_recipes)

    if len(final_recipes) + removed != len(recipes):
        raise ValueError(
            "Final recipe count validation failed."
        )

    print("\nM07.3 deduplication completed.")
    print(f"Original recipes: {len(recipes)}")
    print(f"Retained recipes: {len(final_recipes)}")
    print(f"Removed recipes: {removed}")
    print(f"Output: {OUTPUT_FILE}")

    log_pipeline(
        "M07.3",
        "Decision",
        (
            f"ORA duplicate removal completed. "
            f"Original: {len(recipes)}, "
            f"retained: {len(final_recipes)}, "
            f"removed: {removed}."
        )
    )
