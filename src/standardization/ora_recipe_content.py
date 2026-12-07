
import re
import pandas as pd

from config import PROCESSED_DATA_DIR
from src.utils.pipeline_logger import log_pipeline


ORA_DIR = PROCESSED_DATA_DIR / "ora"


def extract_recipe_sections(body):
    """
    Extract ingredients and directions from a Markdown recipe body.

    Sections are identified by Markdown headings.
    Content is extracted until the next heading or end of body.
    """

    if pd.isna(body) or not str(body).strip():
        return pd.Series({
            "ingredients": pd.NA,
            "directions": pd.NA,
        })

    body = str(body)

    headings = list(
        re.finditer(
            r"(?im)^\s*#{1,6}\s*(.*?)\s*$",
            body,
        )
    )

    sections = {}

    for index, heading in enumerate(headings):

        heading_name = heading.group(1).strip().rstrip(":").lower()

        content_start = heading.end()

        if index + 1 < len(headings):
            content_end = headings[index + 1].start()
        else:
            content_end = len(body)

        content = body[content_start:content_end].strip()

        sections[heading_name] = content

    ingredients = sections.get("ingredients", pd.NA)

    direction_names = [
        "directions",
        "instructions",
        "method",
        "preparation",
        "steps",
    ]

    directions = pd.NA

    for name in direction_names:
        if name in sections:
            directions = sections[name]
            break

    if isinstance(ingredients, str) and not ingredients.strip():
        ingredients = pd.NA

    if isinstance(directions, str) and not directions.strip():
        directions = pd.NA

    return pd.Series({
        "ingredients": ingredients,
        "directions": directions,
    })


def extract_ora_recipe_content():

    print("\nStarting ORA recipe content extraction...")

    input_file = ORA_DIR / "ora_filtered_recipes_1.csv"
    output_file = ORA_DIR / "ora_recipes_2.csv"

    if not input_file.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_file}"
        )

    df = pd.read_csv(input_file)

    if "body" not in df.columns:
        raise ValueError(
            "ORA dataset must contain a 'body' column."
        )

    log_pipeline(
        "ORA M02",
        "Decision",
        f"Loaded {len(df)} filtered recipes for content extraction."
    )

    extracted_content = df["body"].apply(extract_recipe_sections)

    df["ingredients"] = extracted_content["ingredients"]
    df["directions"] = extracted_content["directions"]

    columns = list(df.columns)

    columns.remove("ingredients")
    columns.remove("directions")

    body_index = columns.index("body") + 1

    columns[body_index:body_index] = [
        "ingredients",
        "directions",
    ]

    df = df[columns]

    ORA_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig",
    )

    missing_ingredients = df["ingredients"].isna().sum()
    missing_directions = df["directions"].isna().sum()

    complete_recipes = (
        df["ingredients"].notna()
        & df["directions"].notna()
    ).sum()

    log_pipeline(
        "ORA M02",
        "Decision",
        f"Successfully extracted both sections from {complete_recipes} recipes."
    )

    if missing_ingredients > 0 or missing_directions > 0:

        log_pipeline(
            "ORA M02",
            "Review",
            f"Missing ingredients: {missing_ingredients}; "
            f"missing directions: {missing_directions}."
        )

    print("\nORA content extraction summary")
    print("--------------------------------")
    print(f"Total recipes: {len(df)}")
    print(f"Recipes with ingredients: {df['ingredients'].notna().sum()}")
    print(f"Recipes with directions: {df['directions'].notna().sum()}")
    print(f"Recipes with both sections: {complete_recipes}")
    print(f"Missing ingredients: {missing_ingredients}")
    print(f"Missing directions: {missing_directions}")
    print(f"Output saved to: {output_file}")

    return df
