"""Produces a summary table and per-model confusion matrices.
Run after (or instead of) main.py:  python report.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src import config
from src.classification import regression_to_bucket, train_direct_classifiers
from src.evaluation import classification_metrics
from src.preprocess import build_preprocessor, hours_to_bucket, load_data, split_data
from src.regression import regression_metrics, train_dummy_regressor, train_regression

LABEL_IDS = list(range(len(config.LABELS)))


def save_confusion_matrix(y_true, y_pred, model_name):
    """Two panels: raw counts and row-normalized (% of each actual level)."""
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_IDS)
    cm_pct = confusion_matrix(y_true, y_pred, labels=LABEL_IDS, normalize="true")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=config.LABELS, yticklabels=config.LABELS)
    axes[0].set_title(f"{model_name}: counts")

    sns.heatmap(cm_pct, annot=True, fmt=".0%", cmap="Blues", vmin=0, vmax=1,
                ax=axes[1], xticklabels=config.LABELS, yticklabels=config.LABELS)
    axes[1].set_title(f"{model_name}: % of each actual level")

    for ax in axes:
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.tick_params(axis="x", rotation=25)

    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fname = "cm_" + model_name.lower().replace(" ", "_").replace("+", "plus") + ".png"
    fig.savefig(config.FIGURES_DIR / fname, dpi=150)
    plt.close(fig)
    print(f"Saved {config.FIGURES_DIR / fname}")


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    pre = build_preprocessor()

    # --- Regression (source of RMSE) ---
    reg = train_regression(pre, X_train, y_train)
    dummy = train_dummy_regressor(pre, X_train, y_train)
    pred_hours = reg.predict(X_test)
    reg_m = regression_metrics(y_test, pred_hours)
    base_m = regression_metrics(y_test, dummy.predict(X_test))

    print("\n=== Regression (test set) ===")
    print(pd.DataFrame({"Linear Regression": reg_m, "Mean baseline": base_m}).round(3))

    # --- Classification (source of accuracy + confusion matrices) ---
    y_test_bucket = hours_to_bucket(y_test, config.CUTOFFS)
    preds = {"Linear Regression + Cutoffs": regression_to_bucket(pred_hours)}
    for name, model in train_direct_classifiers(pre, X_train, y_train, config.CUTOFFS).items():
        preds[name] = model.predict(X_test)

    rows = []
    for name, y_pred in preds.items():
        m = classification_metrics(y_test_bucket, y_pred)
        rows.append({
            "Model": name,
            "Accuracy": m["Accuracy"],
            "Within_One_Bucket": m["Within_One_Bucket"],
            "Macro_F1": m["Macro_F1"],
        })
        save_confusion_matrix(y_test_bucket, y_pred, name)

    summary = pd.DataFrame(rows).round(3)
    print("\n=== Classification (test set) ===")
    print(summary.to_string(index=False))

    print(f"\nRMSE (Linear Regression): {reg_m['RMSE']:.3f} hours  "
          f"(baseline: {base_m['RMSE']:.3f})")

    out = config.FIGURES_DIR.parent / "summary.csv"
    summary.to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
