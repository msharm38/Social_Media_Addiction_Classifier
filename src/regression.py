"""Stage 1: predict Daily_Usage_Hours (gives RMSE in hours)."""
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from .preprocess import build_preprocessor


def train_hours_regressor(X_train, y_hours) -> Pipeline:
    model = Pipeline(
        [
            ("preprocessor", build_preprocessor(X_train)),
            ("regressor", LinearRegression()),
        ]
    )
    return model.fit(X_train, y_hours)


def train_mean_baseline(X_train, y_hours) -> Pipeline:
    model = Pipeline(
        [
            ("preprocessor", build_preprocessor(X_train)),
            ("regressor", DummyRegressor(strategy="mean")),
        ]
    )
    return model.fit(X_train, y_hours)


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }