"""ML-only training and inference pipeline for sport recommendation.

This file does not parse raw Olympic data. It expects a prepared full-schema
table produced by prepare_olympic_training_table.py and focuses only on:
- reading already-normalized fields;
- training category models;
- scoring a student profile;
- applying the medical filter;
- ranking sports from sports_catalog.xlsx.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sport_recommender_schema import (
    CATEGORY_COLUMNS,
    DEFAULT_CATEGORY_WEIGHTS,
    FORBIDDEN_COLUMNS,
    FULL_SCHEMA_COLUMNS,
    MEDICAL_COLUMNS,
    MODEL_FEATURE_COLUMNS,
)


def first_existing(candidates: list[str | Path]) -> Path:
    for item in candidates:
        path = Path(item)
        if path.exists():
            return path
    raise FileNotFoundError("None of these paths exists: " + ", ".join(map(str, candidates)))


def ensure_student_schema(df: pd.DataFrame) -> pd.DataFrame:
    for col in FULL_SCHEMA_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[FULL_SCHEMA_COLUMNS].copy()


def load_training_table(training_table_path: str | Path) -> pd.DataFrame:
    """Read the prepared table and validate that ML-required fields exist."""
    table = pd.read_csv(training_table_path, low_memory=False)
    required = [
        "usable_for_category_model",
        "sex",
        *MODEL_FEATURE_COLUMNS,
        *CATEGORY_COLUMNS,
    ]
    missing = sorted(set(required) - set(table.columns))
    if missing:
        raise ValueError(
            "Training table is missing required normalized columns: "
            + ", ".join(missing)
            + ". Run prepare_olympic_training_table.py first."
        )
    return table


def load_catalog_for_ranking(catalog_path: str | Path) -> tuple[pd.DataFrame, dict[str, float]]:
    """Read catalog fields used by ranking and medical filtering."""
    catalog_path = Path(catalog_path)
    catalog = pd.read_excel(catalog_path, sheet_name="sports_catalog")

    for col in ["Sport", *CATEGORY_COLUMNS, *FORBIDDEN_COLUMNS]:
        if col not in catalog.columns:
            catalog[col] = np.nan
    if "notes" not in catalog.columns:
        catalog["notes"] = ""

    catalog = catalog[["Sport", *CATEGORY_COLUMNS, *FORBIDDEN_COLUMNS, "notes"]].copy()

    weights = DEFAULT_CATEGORY_WEIGHTS.copy()
    try:
        raw_weights = pd.read_excel(catalog_path, sheet_name="recommendation_weights")
        for _, row in raw_weights.dropna(subset=["category", "weight"]).iterrows():
            category = str(row["category"]).strip()
            if category in weights:
                weights[category] = float(row["weight"])
    except Exception:
        pass

    total = sum(weights.values())
    weights = {key: value / total for key, value in weights.items()}
    return catalog, weights


def make_model_matrix(df: pd.DataFrame, feature_columns: list[str] | None = None) -> pd.DataFrame:
    """Prepare features for sklearn while preserving missing-field indicators."""
    if feature_columns is None:
        feature_columns = MODEL_FEATURE_COLUMNS

    work = pd.DataFrame(index=df.index)
    work["sex"] = df.get("sex", pd.Series(index=df.index, dtype="object")).fillna("unknown")

    numeric_cols = [col for col in feature_columns if col != "sex"]
    for col in numeric_cols:
        values = (
            pd.to_numeric(df[col], errors="coerce")
            if col in df.columns
            else pd.Series(np.nan, index=df.index)
        )
        work[col] = values.fillna(0.0)
        work[f"{col}_missing"] = values.isna().astype(int)
    return work


def safe_train_test_split(X: pd.DataFrame, y: pd.Series, test_size: float, random_state: int):
    from sklearn.model_selection import train_test_split

    counts = y.value_counts()
    stratify = y if len(counts) > 1 and counts.min() >= 2 else None
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)


def train_category_models(
    training_table: pd.DataFrame,
    catalog: pd.DataFrame,
    weights: dict[str, float],
    output_dir: str | Path = "data/processed/olympic_model",
    random_state: int = 42,
) -> dict[str, Any]:
    """Train one multiclass classifier for each sport category."""
    from joblib import dump
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = training_table.loc[training_table["usable_for_category_model"]].copy()
    X = make_model_matrix(train_df)

    categorical_features = ["sex"]
    numeric_features = [col for col in X.columns if col not in categorical_features]
    models = {}
    metrics = []

    for category in CATEGORY_COLUMNS:
        y = train_df[category].astype(str)
        if y.nunique() < 2:
            continue

        X_train, X_test, y_train, y_test = safe_train_test_split(
            X, y, test_size=0.20, random_state=random_state
        )
        preprocessor = ColumnTransformer(
            transformers=[
                ("sex", OneHotEncoder(handle_unknown="ignore"), categorical_features),
                ("num", "passthrough", numeric_features),
            ]
        )
        model = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=120,
                        max_depth=18,
                        min_samples_leaf=4,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        metrics.append(
            {
                "category": category,
                "rows_train": len(X_train),
                "rows_test": len(X_test),
                "classes": int(y.nunique()),
                "accuracy": float(accuracy_score(y_test, pred)),
                "macro_f1": float(f1_score(y_test, pred, average="macro")),
            }
        )
        models[category] = model

    catalog_values = {
        category: sorted(catalog[category].dropna().astype(str).unique().tolist())
        for category in CATEGORY_COLUMNS
    }
    bundle = {
        "models": models,
        "feature_columns": MODEL_FEATURE_COLUMNS,
        "matrix_columns": list(X.columns),
        "category_columns": CATEGORY_COLUMNS,
        "category_values": catalog_values,
        "catalog": catalog,
        "weights": weights,
    }

    dump(bundle, output_dir / "category_model_bundle.joblib", compress=3)
    pd.DataFrame(metrics).to_csv(output_dir / "model_metrics.csv", index=False)
    return bundle


def bounded_score(value: Any, low: float, high: float, higher_is_better: bool = True) -> float | None:
    if value is None or pd.isna(value):
        return None
    value = float(value)
    if math.isclose(high, low):
        return None
    score = (value - low) / (high - low)
    if not higher_is_better:
        score = 1.0 - score
    return float(np.clip(score, 0.0, 1.0))


def mean_present(values: list[float | None], default: float | None = None) -> float | None:
    present = [value for value in values if value is not None and not pd.isna(value)]
    if not present:
        return default
    return float(np.mean(present))


def physical_profile_scores(student: dict[str, Any]) -> dict[str, float | None]:
    """Heuristic scores from student physical tests."""
    weight = student.get("weight_kg")
    strength = mean_present(
        [
            bounded_score(student.get("grip_strength"), 15, 70),
            bounded_score(student.get("leg_strength"), 50, 250),
            bounded_score(student.get("push_up_count"), 0, 60),
            bounded_score(student.get("pull_up_count"), 0, 25),
            bounded_score(student.get("squat_kg"), 0.5 * weight, 2.0 * weight) if weight else None,
            bounded_score(student.get("bench_kg"), 0.3 * weight, 1.5 * weight) if weight else None,
            bounded_score(student.get("deadlift_kg"), 0.7 * weight, 2.5 * weight) if weight else None,
        ]
    )
    endurance = mean_present(
        [
            bounded_score(student.get("run_1000m_sec"), 420, 180, higher_is_better=False),
            bounded_score(student.get("vo2max"), 25, 60),
            bounded_score(student.get("aerobic_capacity"), 0, 100),
        ]
    )
    speed_power = mean_present(
        [
            bounded_score(student.get("standing_long_jump_cm"), 100, 280),
            bounded_score(student.get("short_run_50m_sec"), 12, 6, higher_is_better=False),
            bounded_score(student.get("shuttle_run_sec"), 14, 8, higher_is_better=False),
            bounded_score(student.get("sprint_score"), 0, 100),
        ]
    )
    flexibility = mean_present([bounded_score(student.get("flexibility_cm"), -10, 35)])
    coordination = mean_present(
        [
            bounded_score(student.get("shuttle_run_sec"), 14, 8, higher_is_better=False),
            bounded_score(student.get("agility_score"), 0, 100),
            bounded_score(student.get("balance_score"), 0, 100),
        ]
    )
    return {
        "strength": strength,
        "endurance": endurance,
        "speed_power": speed_power,
        "flexibility": flexibility,
        "coordination": coordination,
    }


def heuristic_category_scores(
    student: dict[str, Any],
    category_values: dict[str, list[str]],
) -> dict[str, dict[str, float]]:
    profile = physical_profile_scores(student)
    strength = profile["strength"]
    endurance = profile["endurance"]
    speed_power = profile["speed_power"]
    flexibility = profile["flexibility"]
    coordination = profile["coordination"]
    physical_avg = mean_present([strength, endurance, speed_power, flexibility, coordination], default=0.5)
    medical_any = int(student.get("BRT", 0) or student.get("HRT", 0) or student.get("KRT", 0))

    raw: dict[str, dict[str, float]] = {category: {} for category in CATEGORY_COLUMNS}
    raw["movement_type"] = {
        "endurance": endurance if endurance is not None else 0.5,
        "strength": strength if strength is not None else 0.5,
        "speed_power": speed_power if speed_power is not None else 0.5,
        "coordination": coordination if coordination is not None else 0.5,
        "flexibility_balance": flexibility if flexibility is not None else 0.5,
        "mixed": mean_present([strength, endurance, speed_power], default=0.5),
        "fighting": mean_present([strength, speed_power, coordination], default=0.45),
        "therapeutic": 0.70 if medical_any else 0.35,
        "intellectual": 0.55 if medical_any else 0.35,
        "endurance_strength": mean_present([endurance, strength], default=0.5),
    }
    raw["intensity_level"] = {
        "high": physical_avg * (0.5 if medical_any else 1.0),
        "medium": 1.0 - abs(physical_avg - 0.55),
        "low": (1.0 - physical_avg) + 0.25 * medical_any,
    }
    raw["body_load_focus"] = {
        "full_body": mean_present([strength, endurance, speed_power], default=0.5),
        "lower_body": mean_present([endurance, speed_power], default=0.5),
        "upper_body": strength if strength is not None else 0.45,
        "core": mean_present([strength, flexibility], default=0.45),
        "low_load": (1.0 - physical_avg) + 0.25 * medical_any,
    }
    raw["impact_level"] = {
        "high": (speed_power if speed_power is not None else 0.45) * (0.35 if student.get("KRT", 0) else 1.0),
        "medium": 0.65,
        "low": 0.55 + 0.30 * medical_any + 0.30 * int(student.get("KRT", 0)),
    }
    raw["activity_format"] = {"individual": 0.50, "team": 0.50, "pair": 0.50, "group": 0.50}
    raw["environment"] = {"indoor": 0.50, "outdoor": 0.50, "water": 0.45}
    raw["contact_level"] = {
        "none": 0.65 + 0.20 * medical_any,
        "limited": 0.45,
        "full": 0.40 * (0.45 if medical_any else 1.0),
    }
    raw["skill_complexity"] = {
        "low": 0.45,
        "medium": 0.60,
        "high": mean_present([coordination, flexibility], default=0.50),
    }

    out = {}
    for category, values in category_values.items():
        scores = {value: float(raw.get(category, {}).get(value, 0.05)) for value in values}
        total = sum(scores.values()) or 1.0
        out[category] = {value: score / total for value, score in scores.items()}
    return out


def normalize_score_dict(scores: dict[str, float]) -> dict[str, float]:
    clipped = {key: max(float(value), 0.0) for key, value in scores.items()}
    total = sum(clipped.values())
    if total <= 0:
        n = max(len(clipped), 1)
        return {key: 1.0 / n for key in clipped}
    return {key: value / total for key, value in clipped.items()}


def predict_category_scores(
    student: dict[str, Any],
    bundle: dict[str, Any],
    model_weight: float = 0.75,
) -> dict[str, dict[str, float]]:
    """Predict probability-like scores for every category value in the catalog."""
    student_df = ensure_student_schema(pd.DataFrame([student]))
    if (
        pd.isna(student_df.loc[0, "bmi"])
        and pd.notna(student_df.loc[0, "height_cm"])
        and pd.notna(student_df.loc[0, "weight_kg"])
    ):
        height_m = student_df.loc[0, "height_cm"] / 100
        student_df.loc[0, "bmi"] = student_df.loc[0, "weight_kg"] / (height_m * height_m)

    X = make_model_matrix(student_df, bundle["feature_columns"])
    heuristic = heuristic_category_scores(student, bundle["category_values"])
    category_scores = {}

    for category in CATEGORY_COLUMNS:
        values = bundle["category_values"].get(category, [])
        base = {value: 1e-6 for value in values}
        model = bundle["models"].get(category)
        if model is not None:
            proba = model.predict_proba(X)[0]
            for cls, score in zip(model.named_steps["classifier"].classes_, proba):
                if str(cls) in base:
                    base[str(cls)] = float(score)

        blended = {}
        for value in values:
            blended[value] = (
                model_weight * base.get(value, 0.0)
                + (1.0 - model_weight) * heuristic.get(category, {}).get(value, 0.0)
            )
        category_scores[category] = normalize_score_dict(blended)
    return category_scores


def apply_medical_filter(catalog: pd.DataFrame, student: dict[str, Any]) -> pd.DataFrame:
    allowed = catalog.copy()
    for flag in MEDICAL_COLUMNS:
        if int(student.get(flag, 0) or 0) == 1:
            forbidden_col = f"forbidden_{flag}"
            forbidden = pd.to_numeric(allowed[forbidden_col], errors="coerce").fillna(0).astype(int)
            allowed = allowed[forbidden != 1]
    return allowed


def rank_sports(
    student: dict[str, Any],
    bundle: dict[str, Any],
    top_n: int = 3,
    model_weight: float = 0.75,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    category_scores = predict_category_scores(student, bundle, model_weight=model_weight)
    catalog = apply_medical_filter(bundle["catalog"], student)
    weights = bundle["weights"]

    rows = []
    for _, sport in catalog.iterrows():
        score = 0.0
        parts = {}
        for category in CATEGORY_COLUMNS:
            value = sport.get(category)
            if pd.isna(value):
                continue
            value = str(value)
            part = weights.get(category, 0.0) * category_scores.get(category, {}).get(value, 0.0)
            parts[category] = part
            score += part
        rows.append(
            {
                "Sport": sport["Sport"],
                "recommendation_score": score,
                **{category: sport.get(category) for category in CATEGORY_COLUMNS},
                "notes": sport.get("notes", ""),
                "score_parts_json": json.dumps(parts, ensure_ascii=False),
            }
        )

    ranked = pd.DataFrame(rows).sort_values("recommendation_score", ascending=False)
    return ranked.head(top_n).reset_index(drop=True), category_scores


def demo_student() -> dict[str, Any]:
    return {
        "sex": "M",
        "age": 20,
        "height_cm": 178,
        "weight_kg": 72,
        "standing_long_jump_cm": 230,
        "push_up_count": 35,
        "pull_up_count": 10,
        "short_run_50m_sec": 7.4,
        "run_1000m_sec": 260,
        "flexibility_cm": 12,
        "BRT": 0,
        "HRT": 0,
        "KRT": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-table-path", default=None)
    parser.add_argument("--catalog-path", default=None)
    parser.add_argument("--output-dir", default="data/processed/olympic_model")
    args = parser.parse_args()

    training_table_path = Path(args.training_table_path) if args.training_table_path else first_existing(
        [
            "data/processed/olympic_model/olympic_training_table_full_schema.csv",
            "/content/data/processed/olympic_model/olympic_training_table_full_schema.csv",
            "/content/olympic_training_table_full_schema.csv",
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

    training_table = load_training_table(training_table_path)
    catalog, weights = load_catalog_for_ranking(catalog_path)
    print(f"Loaded training table: {training_table_path}")
    print(f"Rows: {len(training_table)}")
    print(f"Rows usable for category model: {int(training_table['usable_for_category_model'].sum())}")

    bundle = train_category_models(
        training_table=training_table,
        catalog=catalog,
        weights=weights,
        output_dir=args.output_dir,
    )
    print(f"Saved model bundle: {Path(args.output_dir) / 'category_model_bundle.joblib'}")
    print(f"Saved metrics: {Path(args.output_dir) / 'model_metrics.csv'}")

    top3, _ = rank_sports(demo_student(), bundle, top_n=3)
    top3.to_csv(Path(args.output_dir) / "demo_top3_recommendations.csv", index=False)
    print("\nDemo top-3 recommendations:")
    print(top3[["Sport", "recommendation_score"]].to_string(index=False))


if __name__ == "__main__":
    main()
