"""Shared schema constants for the sport recommendation project."""

CATEGORY_COLUMNS = [
    "movement_type",
    "intensity_level",
    "body_load_focus",
    "impact_level",
    "activity_format",
    "environment",
    "contact_level",
    "skill_complexity",
]

FORBIDDEN_COLUMNS = ["forbidden_BRT", "forbidden_HRT", "forbidden_KRT"]
MEDICAL_COLUMNS = ["BRT", "HRT", "KRT"]

PHYSICAL_TEST_COLUMNS = [
    "standing_long_jump_cm",
    "grip_strength",
    "leg_strength",
    "sit_up_count",
    "push_up_count",
    "shuttle_run_sec",
    "flexibility_cm",
    "run_1000m_sec",
    "pull_up_count",
    "short_run_50m_sec",
]

SPECIALIZED_COLUMNS = [
    "squat_kg",
    "bench_kg",
    "deadlift_kg",
    "powerlifting_total_kg",
    "aerobic_capacity",
    "vo2max",
    "balance_score",
    "agility_score",
    "sprint_score",
    "endurance_score",
    "strength_score",
    "flexibility_score",
    "speed_power_score",
    "coordination_score",
]

FULL_SCHEMA_COLUMNS = [
    "row_id",
    "source_dataset",
    "original_file",
    "original_row_id",
    "label_source",
    "label_quality",
    "sex",
    "age",
    "height_cm",
    "weight_kg",
    "bmi",
    "fat_percent",
    *PHYSICAL_TEST_COLUMNS,
    *SPECIALIZED_COLUMNS,
    *MEDICAL_COLUMNS,
    "sport",
    "sport_event",
    "medal",
    "team",
    "noc",
    "country",
    *CATEGORY_COLUMNS,
    *FORBIDDEN_COLUMNS,
    "has_real_sport_label",
    "has_category_labels",
    "has_physical_tests",
    "has_anthropometry",
    "usable_for_category_model",
    "usable_for_sport_matching",
    "usable_for_normalization",
]

MODEL_FEATURE_COLUMNS = [
    "sex",
    "age",
    "height_cm",
    "weight_kg",
    "bmi",
    "fat_percent",
    *PHYSICAL_TEST_COLUMNS,
    *SPECIALIZED_COLUMNS,
    *MEDICAL_COLUMNS,
]

DEFAULT_CATEGORY_WEIGHTS = {
    "movement_type": 0.30,
    "intensity_level": 0.20,
    "body_load_focus": 0.15,
    "impact_level": 0.12,
    "activity_format": 0.06,
    "environment": 0.05,
    "contact_level": 0.06,
    "skill_complexity": 0.06,
}
