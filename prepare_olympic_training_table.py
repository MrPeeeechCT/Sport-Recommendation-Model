"""Prepare a full-schema Olympic training table.

This is the preprocessing layer. It reads raw Olympic data and sports_catalog,
normalizes fields, attaches sport categories, and saves a clean table for ML.
The ML training script should read this output instead of parsing raw files.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sport_recommender_schema import (
    CATEGORY_COLUMNS,
    FORBIDDEN_COLUMNS,
    FULL_SCHEMA_COLUMNS,
)


SPORT_ALIASES = {
    "soccer": "Football",
    "football": "Football",
    "association football": "Football",
    "track and field": "Athletics",
    "athletics": "Athletics",
    "table tennis": "Table Tennis",
    "ping pong": "Table Tennis",
    "weightlifting": "Weightlifting",
    "powerlifting": "Weightlifting",
    "olympic weightlifting": "Weightlifting",
    "workout": "Workout",
    "calisthenics": "Workout",
    "rowing": "Rowing",
    "crew": "Rowing",
    "crossfit": "Crossfit",
    "functional fitness": "Functional",
}


def clean_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def normalize_sport_name(value: Any, catalog_lookup: dict[str, str]) -> Any:
    if pd.isna(value):
        return np.nan
    text = re.sub(r"\s+", " ", str(value).strip())
    if not text:
        return np.nan
    alias = SPORT_ALIASES.get(text.lower())
    if alias:
        return alias
    return catalog_lookup.get(clean_key(text), text)


def first_existing(candidates: list[str | Path]) -> Path:
    for item in candidates:
        path = Path(item)
        if path.exists():
            return path
    raise FileNotFoundError("None of these paths exists: " + ", ".join(map(str, candidates)))


def normalize_sex(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .map({"m": "M", "male": "M", "f": "F", "female": "F"})
        .fillna(series)
    )


def add_full_schema_columns(df: pd.DataFrame) -> pd.DataFrame:
    for col in FULL_SCHEMA_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[FULL_SCHEMA_COLUMNS].copy()


def load_catalog_for_preprocessing(catalog_path: str | Path) -> pd.DataFrame:
    catalog = pd.read_excel(catalog_path, sheet_name="sports_catalog")
    for col in ["Sport", *CATEGORY_COLUMNS, *FORBIDDEN_COLUMNS]:
        if col not in catalog.columns:
            catalog[col] = np.nan

    catalog = catalog[["Sport", *CATEGORY_COLUMNS, *FORBIDDEN_COLUMNS]].copy()
    catalog["sport"] = catalog["Sport"].astype("string").str.strip()
    catalog["sport_key"] = catalog["sport"].map(clean_key)
    return catalog


def build_olympic_training_table(
    athletes_path: str | Path,
    catalog_path: str | Path,
    output_dir: str | Path = "data/processed/olympic_model",
) -> pd.DataFrame:
    """Create a full-schema table from Olympic athletes + sports_catalog."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    catalog = load_catalog_for_preprocessing(catalog_path)
    catalog_lookup = dict(zip(catalog["sport_key"], catalog["sport"]))

    usecols = [
        "Sex",
        "Age",
        "Height",
        "Weight",
        "Sport",
        "Event",
        "Medal",
        "Team",
        "NOC",
    ]
    athletes = pd.read_csv(athletes_path, usecols=usecols, low_memory=False)

    df = pd.DataFrame(
        {
            "row_id": np.arange(len(athletes)),
            "source_dataset": "olympic_athletes",
            "original_file": Path(athletes_path).name,
            "original_row_id": np.arange(len(athletes)),
            "label_source": "olympic_athletes",
            "sex": normalize_sex(athletes["Sex"]),
            "age": pd.to_numeric(athletes["Age"], errors="coerce"),
            "height_cm": pd.to_numeric(athletes["Height"], errors="coerce"),
            "weight_kg": pd.to_numeric(athletes["Weight"], errors="coerce"),
            "sport": athletes["Sport"],
            "sport_event": athletes["Event"],
            "medal": athletes["Medal"],
            "team": athletes["Team"],
            "noc": athletes["NOC"],
        }
    )

    height_m = df["height_cm"] / 100
    df["bmi"] = df["weight_kg"] / (height_m * height_m)
    df["bmi"] = df["bmi"].replace([np.inf, -np.inf], np.nan)

    df["sport"] = df["sport"].map(lambda value: normalize_sport_name(value, catalog_lookup))
    df = df.merge(
        catalog[["sport_key", "sport", *CATEGORY_COLUMNS, *FORBIDDEN_COLUMNS]],
        how="left",
        left_on=df["sport"].map(clean_key),
        right_on="sport_key",
        suffixes=("", "_catalog"),
    )
    df["sport"] = df["sport_catalog"].astype("object").combine_first(df["sport"].astype("object"))
    df = df.drop(columns=[col for col in ["key_0", "sport_key", "sport_catalog"] if col in df.columns])

    df["label_quality"] = np.where(
        df[CATEGORY_COLUMNS].notna().all(axis=1),
        "real_sport",
        "real_sport_no_catalog_match",
    )
    df["has_real_sport_label"] = df["sport"].notna()
    df["has_category_labels"] = df[CATEGORY_COLUMNS].notna().all(axis=1)
    df["has_physical_tests"] = False
    df["has_anthropometry"] = df[["height_cm", "weight_kg"]].notna().all(axis=1)
    df["usable_for_category_model"] = (
        df["has_category_labels"] & df["has_anthropometry"] & df["age"].notna()
    )
    df["usable_for_sport_matching"] = df["has_category_labels"] & df["sport"].notna()
    df["usable_for_normalization"] = df["has_anthropometry"]

    df = add_full_schema_columns(df)

    unmatched = (
        df.loc[df["sport"].notna() & ~df["has_category_labels"], "sport"]
        .value_counts()
        .rename_axis("sport")
        .reset_index(name="rows")
    )

    df.to_csv(output_dir / "olympic_training_table_full_schema.csv", index=False)
    unmatched.to_csv(output_dir / "olympic_unmatched_sports.csv", index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--athletes-path", default=None)
    parser.add_argument("--catalog-path", default=None)
    parser.add_argument("--output-dir", default="data/processed/olympic_model")
    args = parser.parse_args()

    athletes_path = Path(args.athletes_path) if args.athletes_path else first_existing(
        [
            "data/raw/athlete_events.csv",
            "datasets/athlete_events.csv",
            "/content/data/raw/athlete_events.csv",
            "/content/athlete_events.csv",
        ]
    )
    catalog_path = Path(args.catalog_path) if args.catalog_path else first_existing(
        [
            "data/reference/sports_catalog.xlsx",
            "datasets/sports_catalog.xlsx",
            "/content/data/reference/sports_catalog.xlsx",
            "/content/sports_catalog.xlsx",
        ]
    )

    table = build_olympic_training_table(
        athletes_path=athletes_path,
        catalog_path=catalog_path,
        output_dir=args.output_dir,
    )
    print(f"Saved full-schema Olympic table: {Path(args.output_dir) / 'olympic_training_table_full_schema.csv'}")
    print(f"Rows: {len(table)}")
    print(f"Rows usable for category model: {int(table['usable_for_category_model'].sum())}")


if __name__ == "__main__":
    main()
