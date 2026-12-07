
import os
import json
import time
import requests
import pandas as pd

from pathlib import Path
from collections import defaultdict


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_FILE = (
    PROJECT_ROOT / "data/processed/clustering/combined_clustering_source.csv"
)

MATCHES_FILE = (
    PROJECT_ROOT / "data/processed/clustering/clustering_matches.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data/processed/clustering/recipe_clusters.csv"
)

API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL_NAME = "openai/gpt-4.1-mini"

MAX_RETRIES = 3
TIMEOUT = 120
MAX_TOKENS = 4000

OUTPUT_COLUMNS = [
    "source_dataset",
    "recipe_name",
    "unique_name",
]


# ============================================================
# VALIDATION HELPERS
# ============================================================

def normalize_id(value):
    """Normalize recipe IDs so values such as 1 and 1.0 match."""

    if pd.isna(value):
        raise ValueError("Recipe ID cannot be empty.")

    value = str(value).strip()

    try:
        number = float(value)

        if number.is_integer():
            return str(int(number))

    except (ValueError, TypeError):
        pass

    return value


def make_recipe_key(dataset, recipe_id):
    """Create a unique recipe identifier using dataset and recipe ID."""

    return (
        str(dataset).strip().lower(),
        normalize_id(recipe_id),
    )


def normalize_decision(value):
    if pd.isna(value):
        return ""

    return str(value).strip().lower()


# ============================================================
# GPT CANONICAL NAME GENERATION
# ============================================================

def generate_unique_name(recipe_titles):
    """
    Generate one canonical dish name using every title
    belonging to a confirmed cluster.
    """

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "OPENROUTER_API_KEY environment variable is missing."
        )

    titles = [
        str(title).strip()
        for title in recipe_titles
        if pd.notna(title) and str(title).strip()
    ]

    if not titles:
        raise ValueError(
            "Cannot generate a canonical name without recipe titles."
        )

    prompt = f"""
You are generating one canonical dish name for a confirmed
recipe cluster.

All the following recipe titles have already been confirmed
to represent the same dish.

RECIPE TITLES:
{json.dumps(titles, ensure_ascii=False, indent=2)}

TASK:
Generate one concise, neutral, recognizable canonical dish name
that represents the shared dish identity across all these titles.

RULES:
1. Consider all titles together.
2. Do not automatically prefer the first title or any particular source.
3. Remove generic words such as "easy", "best", "simple",
   "homemade", "delicious", and "recipe" when they add no
   meaningful dish identity.
4. Preserve defining dish distinctions.
5. Do not invent ingredients, cooking methods, origins, or cuisine.
6. Do not combine the titles into a long name.
7. Return one canonical name only.

Return valid JSON in exactly this structure:

{{
    "unique_name": "Canonical Dish Name"
}}
"""

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a precise recipe taxonomy specialist. "
                    "Generate canonical dish names from confirmed "
                    "recipe clusters. Follow the requested JSON schema."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "response_format": {
            "type": "json_object"
        },
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            response = requests.post(
                API_URL,
                headers=headers,
                json=payload,
                timeout=TIMEOUT,
            )

            response.raise_for_status()

            result = response.json()

            content = (
                result["choices"][0]["message"]["content"]
            )

            if not content:
                raise ValueError("GPT returned empty content.")

            parsed = json.loads(content)

            unique_name = parsed.get("unique_name")

            if not isinstance(unique_name, str):
                raise ValueError(
                    "GPT response does not contain a valid unique_name."
                )

            unique_name = unique_name.strip()

            if not unique_name:
                raise ValueError(
                    "GPT returned an empty canonical name."
                )

            print(
                f"Generated canonical name: {unique_name}"
            )

            return unique_name

        except Exception as error:

            print(
                f"Naming attempt {attempt}/{MAX_RETRIES} failed: "
                f"{error}"
            )

            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    "Canonical naming failed after all retries. "
                    "No output file will be generated."
                ) from error

            time.sleep(2 * attempt)


# ============================================================
# BUILD RECIPE CLUSTERS
# ============================================================

def build_recipe_clusters():

    print("\nBUILDING RECIPE CLUSTERS")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. CHECK INPUT FILES
    # --------------------------------------------------------

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Source file not found: {SOURCE_FILE}"
        )

    if not MATCHES_FILE.exists():
        raise FileNotFoundError(
            f"Matching results file not found: {MATCHES_FILE}"
        )

    source_df = pd.read_csv(SOURCE_FILE)
    matches_df = pd.read_csv(MATCHES_FILE)

    source_required = {
        "source_dataset",
        "source_recipe_id",
        "recipe_name",
    }

    matches_required = {
        "source_dataset_a",
        "source_recipe_id_a",
        "source_dataset_b",
        "source_recipe_id_b",
        "jev_status",
        "jev_decision",
    }

    missing_source = source_required - set(source_df.columns)
    missing_matches = matches_required - set(matches_df.columns)

    if missing_source:
        raise ValueError(
            f"Missing source columns: {sorted(missing_source)}"
        )

    if missing_matches:
        raise ValueError(
            f"Missing match columns: {sorted(missing_matches)}"
        )

    print(f"Source recipes: {len(source_df)}")
    print(f"JEV comparisons: {len(matches_df)}")

    # --------------------------------------------------------
    # 2. NORMALIZE SOURCE IDENTIFIERS
    # --------------------------------------------------------

    source_df = source_df.copy()

    source_df["source_dataset"] = (
        source_df["source_dataset"].astype(str).str.strip().str.lower()
    )

    source_df["_recipe_key"] = source_df.apply(
        lambda row: make_recipe_key(
            row["source_dataset"],
            row["source_recipe_id"],
        ),
        axis=1,
    )

    if source_df["_recipe_key"].duplicated().any():
        duplicates = source_df.loc[
            source_df["_recipe_key"].duplicated(keep=False),
            ["source_dataset", "source_recipe_id", "recipe_name"],
        ]

        raise ValueError(
            "Duplicate source recipe identifiers found:\n"
            f"{duplicates.to_string(index=False)}"
        )

    source_lookup = {
        row["_recipe_key"]: row
        for _, row in source_df.iterrows()
    }

    # --------------------------------------------------------
    # 3. VALIDATE JEV RESULTS
    # --------------------------------------------------------

    valid_decisions = {
        "same dish",
        "different dish",
        "uncertain",
    }

    invalid_rows = []

    for index, row in matches_df.iterrows():

        status = normalize_decision(row["jev_status"])
        decision = normalize_decision(row["jev_decision"])

        if status != "completed":
            invalid_rows.append(
                (index, row["jev_status"], row["jev_decision"])
            )
            continue

        if decision not in valid_decisions:
            invalid_rows.append(
                (index, row["jev_status"], row["jev_decision"])
            )

    if invalid_rows:
        raise ValueError(
            f"{len(invalid_rows)} matching records are incomplete "
            "or have invalid decisions. Resolve them before "
            "building clusters."
        )

    same_dish_df = matches_df[
        matches_df["jev_decision"].apply(normalize_decision)
        == "same dish"
    ].copy()

    if same_dish_df.empty:
        raise ValueError(
            "No confirmed Same Dish matches were found."
        )

    print(f"Confirmed Same Dish comparisons: {len(same_dish_df)}")

    # --------------------------------------------------------
    # 4. BUILD CLUSTERS USING A-GOS REFERENCES
    # --------------------------------------------------------

    # Each A-GOS recipe is the reference for one Phase 1 cluster.
    # Multiple HF and ORA recipes can belong to that cluster.

    clusters = defaultdict(set)

    # Track which cluster each non-A-GOS recipe belongs to.
    recipe_cluster_assignment = {}

    seen_pairs = set()

    for _, match in same_dish_df.iterrows():

        key_a = make_recipe_key(
            match["source_dataset_a"],
            match["source_recipe_id_a"],
        )

        key_b = make_recipe_key(
            match["source_dataset_b"],
            match["source_recipe_id_b"],
        )

        if key_a not in source_lookup:
            raise ValueError(
                f"Recipe not found in source dataset: {key_a}"
            )

        if key_b not in source_lookup:
            raise ValueError(
                f"Recipe not found in source dataset: {key_b}"
            )

        if key_a == key_b:
            raise ValueError(
                f"A recipe was matched against itself: {key_a}"
            )

        # Identify the A-GOS reference and external recipe.
        if key_a[0] == "agos" and key_b[0] != "agos":
            agos_key = key_a
            external_key = key_b

        elif key_b[0] == "agos" and key_a[0] != "agos":
            agos_key = key_b
            external_key = key_a

        else:
            raise ValueError(
                "Phase 1 matches must contain exactly one A-GOS "
                f"recipe and one external recipe. Invalid pair: "
                f"{key_a} vs {key_b}"
            )

        pair_key = (agos_key, external_key)

        if pair_key in seen_pairs:
            raise ValueError(
                f"Duplicate confirmed match found: {pair_key}"
            )

        seen_pairs.add(pair_key)

        # Prevent an external recipe from joining two different
        # A-GOS reference clusters.
        previous_cluster = recipe_cluster_assignment.get(
            external_key
        )

        if (
            previous_cluster is not None
            and previous_cluster != agos_key
        ):
            raise ValueError(
                "Cluster conflict: one external recipe has been "
                "matched to multiple A-GOS references.\n"
                f"Recipe: {external_key}\n"
                f"First cluster: {previous_cluster}\n"
                f"Second cluster: {agos_key}"
            )

        recipe_cluster_assignment[external_key] = agos_key

        clusters[agos_key].add(agos_key)
        clusters[agos_key].add(external_key)

    if not clusters:
        raise ValueError("No valid clusters could be constructed.")

    print(f"Confirmed clusters: {len(clusters)}")

    # --------------------------------------------------------
    # 5. GENERATE ONE CANONICAL NAME PER CLUSTER
    # --------------------------------------------------------

    output_rows = []
    canonical_names = {}

    for cluster_number, (agos_key, recipe_keys) in enumerate(
        sorted(clusters.items()),
        start=1,
    ):

        # Sort for deterministic input and output ordering.
        ordered_keys = sorted(
            recipe_keys,
            key=lambda key: (
                key[0],
                key[1],
            ),
        )

        cluster_recipes = [
            source_lookup[key]
            for key in ordered_keys
        ]

        titles = [
            str(recipe["recipe_name"]).strip()
            for recipe in cluster_recipes
        ]

        if any(not title for title in titles):
            raise ValueError(
                f"Cluster {cluster_number} contains an empty title."
            )

        print("\n" + "-" * 60)
        print(
            f"Cluster {cluster_number}/{len(clusters)}"
        )
        print(f"Recipes in cluster: {len(titles)}")

        for recipe in cluster_recipes:
            print(
                f"  {recipe['source_dataset']}: "
                f"{recipe['recipe_name']}"
            )

        # One GPT request using ALL titles in this cluster.
        unique_name = generate_unique_name(titles)

        normalized_name = unique_name.casefold()

        if normalized_name in canonical_names:
            raise ValueError(
                "Two separate clusters received the same canonical "
                "name.\n"
                f"Canonical name: {unique_name}\n"
                f"First cluster: {canonical_names[normalized_name]}\n"
                f"Second cluster: {agos_key}"
            )

        canonical_names[normalized_name] = agos_key

        # Every recipe in this cluster receives the same name.
        for recipe in cluster_recipes:

            output_rows.append({
                "source_dataset": recipe["source_dataset"],
                "recipe_name": str(recipe["recipe_name"]).strip(),
                "unique_name": unique_name,
            })

    # --------------------------------------------------------
    # 6. VALIDATE FINAL OUTPUT
    # --------------------------------------------------------

    final_df = pd.DataFrame(
        output_rows,
        columns=OUTPUT_COLUMNS,
    )

    if final_df.empty:
        raise ValueError("Final clustering output is empty.")

    if final_df.isnull().any().any():
        raise ValueError(
            "Final clustering output contains missing values."
        )

    if final_df["unique_name"].str.strip().eq("").any():
        raise ValueError(
            "Final clustering output contains empty canonical names."
        )

    # Every source recipe must appear only once.
    output_keys = [
        make_recipe_key(dataset, recipe_id)
        for dataset, recipe_id in zip(
            [
                source_lookup[key]["source_dataset"]
                for cluster in clusters.values()
                for key in sorted(cluster)
            ],
            [
                source_lookup[key]["source_recipe_id"]
                for cluster in clusters.values()
                for key in sorted(cluster)
            ],
        )
    ]

    if len(output_keys) != len(set(output_keys)):
        raise ValueError(
            "A source recipe has been assigned more than once."
        )

    # --------------------------------------------------------
    # 7. SAVE OUTPUT
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    final_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # --------------------------------------------------------
    # 8. SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("CLUSTER BUILDING COMPLETED")
    print("=" * 60)

    print(f"Confirmed clusters: {len(clusters)}")
    print(f"Recipes assigned: {len(final_df)}")
    print(
        f"Average recipes per cluster: "
        f"{len(final_df) / len(clusters):.2f}"
    )

    print("\nRecipes by source:")
    print(
        final_df["source_dataset"]
        .value_counts()
        .to_string()
    )

    print(f"\nOutput: {OUTPUT_FILE}")

    return final_df
