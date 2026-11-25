"""Stage 2: tipping-point classification (threshold + direct classifiers)."""

import numpy as np
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.pipeline import Pipeline

from src.preprocess import RANDOM_STATE, build_preprocessor


def to_labels(hours, threshold: float) -> np.ndarray:
    """Convert hours to 1 (high usage) / 0 (low usage)."""
    return (np.asarray(hours) >= threshold).astype(int)


def threshold_classify(predicted_hours, threshold: float) -> np.ndarray:
    """Approach A: classify the regression model's predicted hours."""
    return to_labels(predicted_hours, threshold)


def train_logistic(X_train, y_train_class) -> Pipeline:
    """Approach B: direct classification with Logistic Regression."""
    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])
    return model.fit(X_train, y_train_class)


def train_perceptron(X_train, y_train_class) -> Pipeline:
    """Approach B: direct classification with a Perceptron."""
    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", Perceptron(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    return model.fit(X_train, y_train_class)