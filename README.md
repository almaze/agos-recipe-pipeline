# A-GOS Recipe Data Pipeline

## Overview

This project processes recipe data from two external sources â€” Hugging Face (HF) Allrecipes and the Open Recipe Archive (ORA) â€” and prepares the data for integration into the A-GOS database.

The pipeline standardizes recipe information, classifies cuisines and meal types, extracts and processes ingredients, matches ingredients against the A-GOS ingredient catalogue, adapts recipes where necessary, and prepares database-compatible outputs.

It also includes a recipe clustering workflow to identify duplicate or equivalent recipes across the A-GOS, HF, and ORA datasets.

## Data Sources

- **Hugging Face:** Allrecipes dataset.
- **Open Recipe Archive:** Open-source recipe collections.
- **A-GOS:** Database reference data, including recipes, ingredients, cuisines, categories, units of measurement, and ingredient conversions.

## Main Workflows

### 1. Hugging Face (HF)

The HF workflow includes:

1. Data extraction and filtering.
2. Recipe category and cuisine mapping.
3. Cuisine and meal-type classification.
4. Ingredient extraction and parsing.
5. Ingredient classification and A-GOS catalogue matching.
6. Recipe adaptation and exclusion.
7. Quantity conversion preparation and processing.
8. Recipe title simplification and category mapping.
9. Final recipe export.

### 2. Open Recipe Archive (ORA)

The ORA workflow includes:

1. Data extraction and recipe filtering.
2. Recipe content standardization and A-GOS ID mapping.
3. Recipe deduplication and selection.
4. Cuisine and meal-type classification.
5. Ingredient extraction, parsing, and correction.
6. Ingredient classification and A-GOS catalogue matching.
7. Recipe adaptation and exclusion.
8. Quantity conversion preparation and processing.
9. Recipe title simplification and category mapping.
10. Final recipe export.

### 3. Recipe Clustering

The clustering workflow combines recipe data from A-GOS, HF, and ORA to identify potential duplicates and equivalent recipes.

It uses recipe title similarity and ingredient similarity to generate candidate pairs. Candidate pairs are then verified before confirmed recipes are grouped into clusters.

Each confirmed cluster receives a shared canonical name (`unique_name`), while the original recipe titles remain unchanged.

## Project Structure

```text
agos-recipe-pipeline/
â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ raw/
â”‚   â””â”€â”€ processed/
â”œâ”€â”€ deliverables/
â”œâ”€â”€ scripts/
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ ingestion/
â”‚   â”œâ”€â”€ filtering/
â”‚   â”œâ”€â”€ standardization/
â”‚   â”œâ”€â”€ processing/
â”‚   â””â”€â”€ clustering/
â”œâ”€â”€ tests/
â”œâ”€â”€ config.py
â”œâ”€â”€ pyproject.toml
â”œâ”€â”€ uv.lock
â”œâ”€â”€ .env.example
â””â”€â”€ README.md
```

## Requirements

- Python 3.11 or later
- [uv](https://docs.astral.sh/uv/)
- Access to the A-GOS MariaDB database
- OpenRouter API key for LLM-based processing

Install project dependencies:

```powershell
uv sync
```

Create a `.env` file in the project root using `.env.example` as a template. Add the required API and database credentials.

**Do not commit `.env` or expose API keys and database credentials.**

## Running the Pipeline

The pipeline is orchestrated through:

```text
src/pipeline.py
```

Run it using:

```powershell
uv run python -m src.pipeline
```

Individual stages can be enabled or skipped by commenting or uncommenting their respective function calls in the pipeline.

Stages should be executed in their required dependency order. Outputs from completed stages are used as inputs for subsequent stages.

## Data and Output Handling

Raw and processed datasets are stored under `data/` and are excluded from Git version control, except for directory placeholder files where required.

The final recipe outputs are structured to match the A-GOS database schema. Missing information is left empty rather than inferred or fabricated.

Original recipe ingredients and directions are preserved. Recipe adaptations are recorded separately from the original source data.