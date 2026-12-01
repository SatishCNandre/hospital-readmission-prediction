"""Create publication-friendly charts from the validated test predictions."""
from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay

def make_charts(output_dir="outputs", model_dir="models"):
    out = Path(output_dir); out.mkdir(exist_ok=True, parents=True)
    metrics = pd.read_csv(out/"model_comparison.csv")
    pred = pd.read_csv(out/"test_predictions.csv")
    prob_cols = {
        "Logistic Regression": "logistic_regression_probability",
        "Random Forest": "random_forest_probability",
        "Gradient Boosting": "gradient_boosting_probability",
    }

    # Model comparison: PR-AUC and ROC-AUC are the principal ranking metrics.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, metric, title in zip(
        axes, ["roc_auc", "pr_auc"], ["ROC-AUC comparison", "PR-AUC comparison"]
    ):
        ordered = metrics.sort_values(metric)
        ax.barh(ordered["model"], ordered[metric])
        ax.set_title(title, weight="bold")
        ax.set_xlabel(metric.upper())
        ax.grid(axis="x", alpha=.25)
        for y, val in enumerate(ordered[metric]):
            ax.text(val + .004, y, f"{val:.3f}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out/"model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ROC and precision-recall curves for all required models.
    y = pred["actual_readmit_30"].astype(int)
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, col in prob_cols.items():
        fpr, tpr, _ = roc_curve(y, pred[col])
        auc = metrics.loc[metrics.model == name, "roc_auc"].iloc[0]
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Chance")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curves")
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(out/"roc_curves.png", dpi=180, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, col in prob_cols.items():
        precision, recall, _ = precision_recall_curve(y, pred[col])
        ap = metrics.loc[metrics.model == name, "pr_auc"].iloc[0]
        ax.plot(recall, precision, label=f"{name} (AP={ap:.3f})")
    ax.axhline(y.mean(), linestyle="--", linewidth=1, label=f"Positive prevalence={y.mean():.3f}")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision–Recall Curves")
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(out/"precision_recall_curves.png", dpi=180, bbox_inches="tight"); plt.close(fig)

    # Confusion matrix for the PR-AUC champion at the default 0.50 threshold.
    champion = metrics.sort_values("validation_pr_auc", ascending=False).iloc[0]["model"]
    col = prob_cols[champion]
    yhat = (pred[col] >= 0.5).astype(int)
    cm = confusion_matrix(y, yhat, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay(cm, display_labels=["No 30-day readmission", "Readmitted <30 days"]).plot(
        ax=ax, cmap="Blues", values_format=",d", colorbar=False
    )
    ax.set_title(f"{champion}: confusion matrix (threshold=0.50)")
    fig.tight_layout(); fig.savefig(out/"champion_confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Random Forest feature importance with readable transformed feature names.
    bundle = joblib.load(Path(model_dir)/"random_forest.joblib")
    names = bundle["preprocessor"].get_feature_names_out()
    importances = bundle["model"].feature_importances_
    fi = pd.DataFrame({"feature": names, "importance": importances}).nlargest(20, "importance")
    fi.to_csv(out/"random_forest_feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 7))
    fi.sort_values("importance").plot.barh(x="feature", y="importance", ax=ax, legend=False)
    ax.set_title("Top 20 Random Forest Feature Importances")
    ax.set_xlabel("Importance"); ax.set_ylabel("Feature")
    fig.tight_layout(); fig.savefig(out/"feature_importance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Charts saved to", out.resolve())

if __name__ == "__main__":
    make_charts()
