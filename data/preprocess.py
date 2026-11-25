"""Data loading, labelling, splitting and the preprocessing pipeline."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "social_media_addiction_mental_wellbeing.csv"

TARGET = "daily_usage_hours"

NUMERICAL_FEATURES = [
    "age",
    "platforms_used_count",
    "posts_per_week",
]

CATEGORICAL_FEATURES = [
    "gender",
    "occupation",
    "relationship_status",
    "primary_platform",
    "late_night_usage",
]

DEFAULT_THRESHOLD = 5.0                 # hours/day: the "tipping point"
THRESHOLDS_TO_TEST = [3, 4, 5, 6, 7]    # for the sensitivity analysis
TEST_SIZE = 0.2
RANDOM_STATE = 42                       # same split everywhere -> comparable results


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """'Daily Usage Hours ' -> 'daily_usage_hours'."""
    df = df.copy()
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    return df


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the CSV, standardise column names and validate required columns."""
    df = clean_column_names(pd.read_csv(path))

    required = [TARGET] + NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(
            f"These columns were not found in the CSV: {missing}\n"
            f"Columns available: {list(df.columns)}\n"
            "Update the constants at the top of src/preprocess.py."
        )

    # A row without a target cannot be used for training or evaluation.
    return df.dropna(subset=[TARGET]).reset_index(drop=True)


# ----------------------------------------------------------------------
# Labels and splitting
# ----------------------------------------------------------------------
def add_high_usage_label(df: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    """Add a 0/1 'high_usage' column (1 if usage >= threshold). Used for EDA."""
    df = df.copy()
    df["high_usage"] = (df[TARGET] >= threshold).astype(int)
    return df


def split_data(df: pd.DataFrame):
    """Return X_train, X_test, y_train, y_test."""
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )


# ----------------------------------------------------------------------
# Preprocessing pipeline
# ----------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """Impute + scale numeric columns, impute + one-hot encode categorical columns."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, NUMERICAL_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])