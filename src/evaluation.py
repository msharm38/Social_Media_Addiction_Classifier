import matplotlib
matplotlib.use("Agg")  # save the figure instead of opening a window
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from src import config

def print_test_results(y_true, y_pred, labels):
    """Accuracy plus per-level precision/recall."""
    ids = list(range(len(labels)))
    print(f"Test accuracy: {accuracy_score(y_true, y_pred):.4f}\n")
    print(classification_report(y_true, y_pred, labels=ids, target_names=labels, zero_division=0))

def plot_confusion_matrix(y_true, y_pred, labels):
    ids = list(range(len(labels)))
    cm = confusion_matrix(y_true, y_pred, labels=ids)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, xticklabels=labels, yticklabels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix (test set)")
    ax.tick_params(axis="x", rotation=25)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / "confusion_matrix.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path