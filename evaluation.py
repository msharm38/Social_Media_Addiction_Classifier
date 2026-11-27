## `src/evaluation.py`

import matplotlib
matplotlib.use("Agg")  # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

from . import config
from .classification import regression_to_bucket, train_direct_classifiers
from .preprocess import hours_to_bucket

LABEL_IDS = list(range(len(config.LABELS)))


def _save(name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved figure: {path}")


# ---------------------------------------------------------------- metrics
def classification_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    diff = np.abs(y_true - y_pred)
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro_F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Weighted_F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        # Buckets are ordered, so "how far off" matters:
        "Within_One_Bucket": float(np.mean(diff <= 1)),
        "Mean_Bucket_Error": float(np.mean(diff)),
        "Quadratic_Kappa": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
    }


def print_classification_report(name, y_true, y_pred):
    print(f"\n===== {name} =====")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=LABEL_IDS,
            target_names=config.LABELS,
            zero_division=0,
        )
    )
    print("Confusion matrix (rows = actual, cols = predicted):")
    print(confusion_matrix(y_true, y_pred, labels=LABEL_IDS))


# ------------------------------------------------------------------ plots
def plot_usage_distribution(y, cutoffs=config.CUTOFFS):
    plt.figure(figsize=(9, 5))
    sns.histplot(y, bins=25, kde=True)
    for c, lab in zip(cutoffs, config.LABELS[1:]):
        plt.axvline(c, color="red", linestyle="--")
        plt.text(c + 0.05, plt.ylim()[1] * 0.9, f"{c:g}h", color="red")
    plt.xlabel("Daily Social Media Usage (Hours)")
    plt.ylabel("Number of Users")
    plt.title("Distribution of Usage with Bucket Cutoffs")
    _save("01_usage_distribution.png")


def plot_actual_vs_predicted(y_test, y_pred, cutoffs=config.CUTOFFS):
    plt.figure(figsize=(7, 7))
    plt.scatter(y_test, y_pred, alpha=0.5)
    lo = min(y_test.min(), y_pred.min())
    hi = max(y_test.max(), y_pred.max())
    plt.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction")
    for c in cutoffs:
        plt.axvline(c, color="gray", linestyle=":", alpha=0.6)
        plt.axhline(c, color="gray", linestyle=":", alpha=0.6)
    plt.xlabel("Actual Usage Hours")
    plt.ylabel("Predicted Usage Hours")
    plt.title("Actual vs. Predicted Social Media Usage")
    plt.legend()
    _save("02_actual_vs_predicted.png")


def plot_confusion_matrices(y_true, predictions: dict):
    n = len(predictions)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    axes = np.atleast_1d(axes)
    for ax, (name, y_pred) in zip(axes, predictions.items()):
        cm = confusion_matrix(y_true, y_pred, labels=LABEL_IDS)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=config.LABELS,
            yticklabels=config.LABELS,
            ax=ax,
            cbar=False,
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.tick_params(axis="x", rotation=30)
    _save("03_confusion_matrices.png")


def plot_threshold_sensitivity(results_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, metric in zip(axes, ["Accuracy", "Macro_F1"]):
        sns.barplot(
            data=results_df, x="Cutoff_Set", y=metric, hue="Model", ax=ax
        )
        ax.set_title(f"{metric} by Cutoff Set")
        ax.set_xlabel("Cutoff set (hours)")
        ax.tick_params(axis="x", rotation=20)
    _save("04_threshold_sensitivity.png")


# ------------------------------------------------- tipping-point analysis
def threshold_sensitivity(
    preprocessor, X_train, X_test, y_train, y_test, linear_pred_hours
) -> pd.DataFrame:
    """
    For each cutoff set: re-bucket train/test, re-train the direct classifiers,
    and re-threshold the regression predictions. Compare all models.
    """
    rows = []
    for set_name, cutoffs in config.CUTOFF_SETS_TO_COMPARE.items():
        y_test_bucket = hours_to_bucket(y_test, cutoffs)
        dist = np.bincount(y_test_bucket, minlength=len(config.LABELS)) / len(
            y_test_bucket
        )
        dist_str = " / ".join(f"{d:.0%}" for d in dist)

        preds = {
            "Linear Regression + Cutoffs": regression_to_bucket(
                linear_pred_hours, cutoffs
            )
        }
        models = train_direct_classifiers(preprocessor, X_train, y_train, cutoffs)
        for name, model in models.items():
            preds[name] = model.predict(X_test)

        for model_name, y_pred in preds.items():
            row = {
                "Cutoff_Set": set_name,
                "Model": model_name,
                "Test_Bucket_Distribution": dist_str,
            }
            row.update(classification_metrics(y_test_bucket, y_pred))
            rows.append(row)
    return pd.DataFrame(rows)