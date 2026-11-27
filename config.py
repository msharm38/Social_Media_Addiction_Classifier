from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "social_media.csv"
FIGURES_DIR = ROOT / "results" / "figures"

# ---- Columns (edit to match your CSV) ----
TARGET = "data_usage_hours"

NUMERICAL_FEATURES = [
    "Age",
    "Platforms_Used_Count",
    "Posts_Per_Week",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Occupation",
    "Relationship_Status",
    "Primary_Platform",
    "Late_Night_Usage",
]

# ---- Buckets ----
# Ordered from lowest to highest usage.
LABELS = ["Not Addicted", "Somewhat Addicted", "Addicted", "Very Addicted"]

# N labels need N-1 cutoffs (hours/day).
# usage <  3        -> Not Addicted
# 3 <= usage < 5    -> Somewhat Addicted
# 5 <= usage < 7    -> Addicted
# usage >= 7        -> Very Addicted
CUTOFFS = [3.0, 5.0, 7.0]

# Alternative cutoff sets for the tipping-point sensitivity analysis.
CUTOFF_SETS_TO_COMPARE = {
    "Strict (2/4/6)": [2.0, 4.0, 6.0],
    "Default (3/5/7)": [3.0, 5.0, 7.0],
    "Normal (4/6/8)": [4.0, 6.0, 8.0],
    "Wide (2.5/5/7.5)": [2.5, 5.0, 7.5],
}

# ---- Split ----
TEST_SIZE = 0.2
RANDOM_STATE = 42