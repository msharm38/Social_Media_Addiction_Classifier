"""Stage 1: predict daily usage hours (regression) + baseline."""

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from src.preprocess import build_preprocessor


def train_linear_regression(X_train, y_train) -> Pipeline:
    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("regressor", LinearRegression()),
    ])
    return model.fit(X_train, y_train)


def train_baseline(X_train, y_train) -> Pipeline:
    """Always predicts the training-set mean. Your real model should beat this."""
    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("regressor", DummyRegressor(strategy="mean")),
    ])
    return model.fit(X_train, y_train)