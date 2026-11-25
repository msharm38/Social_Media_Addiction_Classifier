"""Metrics, threshold sensitivity analysis and all plots."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from src.classification import (
    threshold_classify,
    to_labels,
    train_logistic,
    train_perceptron,
)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------
# Regression metrics
# ----------------------------------------------------------------------
def regression_metrics(name, y_true, y_pred) -> dict:
    return {
        "Model": name,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }


# ----------------------------------------------------------------------
# Classification metrics
# ----------------------------------------------------------------------
def classification_metrics(name, y_true, y_pred) -> dict:
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }


def print_classification_details(name, y_true, y_pred):
    print(f"\n=== {name} ===")
    print(classification_report(y_true, y_pred, zero_division=0))
    print("Confusion matrix (rows = actual, cols = predicted):")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))


# ----------------------------------------------------------------------
# Threshold sensitivity analysis (RQ4)
# ----------------------------------------------------------------------
def threshold_sweep(thresholds, X_train, X_test, y_train, y_test, y_pred_reg) -> pd.DataFrame:
    """Evaluate all three approaches at every threshold.

    Logistic Regression / Perceptron are retrained for each threshold because
    their training labels depend on it.
    """
    rows = []
    for t in thresholds:
        actual = to_labels(y_test, t)
        y_train_class = to_labels(y_train, t)

        row = {"Threshold": t, "High_Usage_Rate": actual.mean()}

        reg_labels = threshold_classify(y_pred_reg, t)
        row["LinReg_Accuracy"] = accuracy_score(actual, reg_labels)
        row["LinReg_F1"] = f1_score(actual, reg_labels, zero_division=0)

        can_train = np.unique(y_train_class).size == 2
        for prefix, trainer in (("LogReg", train_logistic), ("Perceptron", train_perceptron)):
            if can_train:
                preds = trainer(X_train, y_train_class).predict(X_test)
                row[f"{prefix}_Accuracy"] = accuracy_score(actual, preds)
                row[f"{prefix}_F1"] = f1_score(actual, preds, zero_division=0)
            else:  # training set contains only one class at this threshold
                row[f"{prefix}_Accuracy"] = np.nan
                row[f"{prefix}_F1"] = np.nan

        rows.append(row)

    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------
def plot_usage_distribution(usage, threshold, path):
    """Graph 1: histogram of daily usage with the threshold marked."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(usage, bins=20, kde=True, ax=ax)
    ax.axvline(threshold, color="red", linestyle="--", label=f"Threshold = {threshold} h")
    ax.set_xlabel("Daily Social Media Usage (Hours)")
    ax.set_ylabel("Number of Users")
    ax.set_title("Distribution of Social Media Usage")
    ax.legend()
    _save(fig, path)


def plot_actual_vs_predicted(y_true, y_pred, path):
    """Graph 2: actual vs predicted hours."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.5)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--")
    ax.set_xlabel("Actual Usage Hours")
    ax.set_ylabel("Predicted Usage Hours")
    ax.set_title("Actual vs. Predicted Social Media Usage")
    _save(fig, path)


def plot_confusion_matrices(actual, predictions: dict, path):
    """Graph 3: one confusion matrix per approach."""
    fig, axes = plt.subplots(1, len(predictions), figsize=(5 * len(predictions), 4))
    for ax, (name, preds) in zip(np.atleast_1d(axes), predictions.items()):
        ConfusionMatrixDisplay.from_predictions(
            actual, preds, labels=[0, 1],
            display_labels=["Low", "High"], ax=ax, colorbar=False,
        )
        ax.set_title(name)
    _save(fig, path)


def plot_threshold_sweep(results_df: pd.DataFrame, path):
    """Graph 4: accuracy, F1 and high-usage rate vs threshold."""
    models = [
        ("LinReg", "Linear Reg + Threshold"),
        ("LogReg", "Logistic Regression"),
        ("Perceptron", "Perceptron"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))

    for prefix, label in models:
        axes[0].plot(results_df["Threshold"], results_df[f"{prefix}_Accuracy"], marker="o", label=label)
        axes[1].plot(results_df["Threshold"], results_df[f"{prefix}_F1"], marker="o", label=label)

    axes[2].plot(results_df["Threshold"], results_df["High_Usage_Rate"], marker="o", color="gray")

    axes[0].set_title("Accuracy vs. Threshold")
    axes[1].set_title("F1 vs. Threshold")
    axes[2].set_title("Share of Users Labelled High-Usage")
    axes[0].set_ylabel("Score")
    axes[2].set_ylabel("Proportion")
    for ax in axes:
        ax.set_xlabel("Daily Usage Threshold (Hours)")
    axes[0].legend()
    axes[1].legend()
    _save(fig, path)