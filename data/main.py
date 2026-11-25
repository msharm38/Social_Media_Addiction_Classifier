"""Runs the full pipeline: regression -> threshold classification -> comparison."""

from pathlib import Path

import pandas as pd

from src.classification import (
    threshold_classify,
    to_labels,
    train_logistic,
    train_perceptron,
)
from src.evaluation import (
    classification_metrics,
    plot_actual_vs_predicted,
    plot_confusion_matrices,
    plot_threshold_sweep,
    plot_usage_distribution,
    print_classification_details,
    regression_metrics,
    threshold_sweep,
)
from src.preprocess import (
    DEFAULT_THRESHOLD,
    TARGET,
    THRESHOLDS_TO_TEST,
    load_data,
    split_data,
)
from src.regression import train_baseline, train_linear_regression

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    threshold = DEFAULT_THRESHOLD

    # 1. Load + explore -------------------------------------------------
    df = load_data()
    print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
    print(df[TARGET].describe())
    plot_usage_distribution(df[TARGET], threshold, FIG_DIR / "1_usage_distribution.png")

    # 2. Split (same split everywhere -> comparable results) -------------
    X_train, X_test, y_train, y_test = split_data(df)

    # 3. Regression (RQ1) ------------------------------------------------
    baseline = train_baseline(X_train, y_train)
    reg_model = train_linear_regression(X_train, y_train)

    y_pred = reg_model.predict(X_test)
    y_base = baseline.predict(X_test)

    reg_table = pd.DataFrame([
        regression_metrics("Baseline (training mean)", y_test, y_base),
        regression_metrics("Linear Regression", y_test, y_pred),
    ])
    print("\n=== Regression results ===")
    print(reg_table.round(3).to_string(index=False))
    reg_table.to_csv(RESULTS_DIR / "regression_metrics.csv", index=False)
    plot_actual_vs_predicted(y_test, y_pred, FIG_DIR / "2_actual_vs_predicted.png")

    # 4. Classification at the chosen threshold (RQ2 + RQ3) ---------------
    actual = to_labels(y_test, threshold)
    y_train_class = to_labels(y_train, threshold)

    if y_train_class.min() == y_train_class.max():
        raise ValueError(
            f"Threshold {threshold} puts every training user in one class. "
            "Pick a different DEFAULT_THRESHOLD in src/preprocess.py "
            "(check the histogram in results/figures)."
        )

    logistic = train_logistic(X_train, y_train_class)
    perceptron = train_perceptron(X_train, y_train_class)

    predictions = {
        "Linear Reg + Threshold": threshold_classify(y_pred, threshold),
        "Logistic Regression": logistic.predict(X_test),
        "Perceptron": perceptron.predict(X_test),
    }

    rows = []
    for name, preds in predictions.items():
        print_classification_details(name, actual, preds)
        rows.append(classification_metrics(name, actual, preds))

    clf_table = pd.DataFrame(rows)
    print(f"\n=== Classification comparison (threshold = {threshold} h) ===")
    print(clf_table.round(3).to_string(index=False))
    clf_table.to_csv(RESULTS_DIR / "classification_metrics.csv", index=False)
    plot_confusion_matrices(actual, predictions, FIG_DIR / "3_confusion_matrices.png")

    # 5. Threshold sensitivity (RQ4) --------------------------------------
    sweep_df = threshold_sweep(
        THRESHOLDS_TO_TEST, X_train, X_test, y_train, y_test, y_pred
    )
    print("\n=== Threshold sensitivity ===")
    print(sweep_df.round(3).to_string(index=False))
    sweep_df.to_csv(RESULTS_DIR / "threshold_sweep.csv", index=False)
    plot_threshold_sweep(sweep_df, FIG_DIR / "4_threshold_sweep.png")

    print(f"\nDone. Tables saved in {RESULTS_DIR}, figures in {FIG_DIR}")


if __name__ == "__main__":
    main()