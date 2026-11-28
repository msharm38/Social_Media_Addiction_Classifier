"""Multinomial Logistic Regression predicting Addiction_Level."""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from src import config
from src.preprocess import build_preprocessor

def train_model(X_train, y_train) -> Pipeline:
    model = Pipeline(
        [
            ("preprocessor", build_preprocessor(X_train)),
            ("classifier", LogisticRegression(max_iter=config.MAX_ITER)),
        ]
    )
    return model.fit(X_train, y_train)