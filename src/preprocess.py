import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def encode_levels(series: pd.Series):
    """
    Map the text labels in Addiction_Level to integer codes 0..K-1 following config.LEVEL_ORDER. 
    Returns (codes, display_labels).
    """
    cleaned = series.astype(str).str.strip().str.lower()
    order = {name.lower(): i for i, name in enumerate(config.LEVEL_ORDER)}
    unknown = sorted(set(cleaned) - set(order))
    if unknown:
        raise ValueError(
            "Addiction_Level contains values that don't match LEVEL_ORDER in "
            f"src/config.py.\n  Values found in data : {sorted(series.astype(str).unique())}"
            f"\n  LEVEL_ORDER          : {config.LEVEL_ORDER}"
            "\nEdit LEVEL_ORDER so it lists YOUR labels from lowest to highest."
        )
    return cleaned.map(order).to_numpy(dtype=int), list(config.LEVEL_ORDER)


def load_data(path=config.DATA_PATH):
    """Returns (dataframe with Addiction_Code column, list of level labels)."""
    df = pd.read_csv(path)

    required = config.ALL_FEATURES + [config.TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Columns missing from CSV: {missing}\nFound: {list(df.columns)}"
        )

    df = df.dropna(subset=[config.TARGET]).reset_index(drop=True)

    for c in df.columns:  # True/False feature columns -> 0/1
        if is_bool_dtype(df[c]):
            df[c] = df[c].astype(int)

    codes, labels = encode_levels(df[config.TARGET])
    df[config.CODE_COL] = codes
    return df, labels


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Impute + scale numeric columns; impute + one-hot encode the rest."""
    num = [c for c in X.columns if is_numeric_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]),
                num,
            ),
            (
                "cat",
                Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat,
            ),
        ]
    )


def split_data(df: pd.DataFrame):
    """Train/test split of whole rows, stratified by addiction level."""
    y = df[config.CODE_COL]
    stratify = y if y.value_counts().min() >= 2 else None
    return train_test_split(
        df,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=stratify,
    )