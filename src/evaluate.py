"""
CreditWise — Model Evaluation
===============================
Computes, prints, and saves all evaluation metrics for every trained model.

Metrics computed
----------------
* Accuracy
* Precision (positive class)
* Recall (positive class)
* F1-score (positive class)
* ROC-AUC
* PR-AUC (Average Precision)
* Confusion matrix
* Brier score (probability quality)

Plots saved
-----------
* Confusion matrices (one per model)
* ROC curves (all models on one plot)
* Precision-Recall curves (all models on one plot)
* Calibration curves (if compare_calibration is called)
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import (
    APPROVAL_RATES,
    BOOTSTRAP_RESAMPLES,
    FIGURES_DIR,
    MODEL_COMPARISON_FILE,
    RANDOM_SEED,
)

logger = logging.getLogger(__name__)

# Consistent colour palette for models
MODEL_COLOURS = {
    "Logistic Regression": "#4C72B0",
    "Random Forest": "#55A868",
    "XGBoost": "#C44E52",
    "XGBoost (Unweighted)": "#8172B3",
    "LightGBM": "#DD8452",
}


# ---------------------------------------------------------------------------
# Credit-risk & bootstrap helper metrics
# ---------------------------------------------------------------------------

def compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Kolmogorov-Smirnov (KS) statistic: max(TPR - FPR)."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def compute_recall_at_approval_rates(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    approval_rates: tuple[float, ...] = APPROVAL_RATES,
) -> dict[str, float]:
    """Compute default recall (capture rate) when approving the lowest-risk r% of applicants."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)
    total_pos = float(y_true.sum())
    order_desc = np.argsort(-y_prob, kind="mergesort")

    out: dict[str, float] = {}
    for rate in approval_rates:
        pct = int(round(rate * 100))
        key = f"recall_at_{pct}_approved"
        if total_pos == 0 or n == 0:
            out[key] = 0.0
            continue
        n_reject = max(0, min(n, int(round((1.0 - rate) * n))))
        rejected_idx = order_desc[:n_reject]
        out[key] = round(float(y_true[rejected_idx].sum() / total_pos), 4)
    return out


def bootstrap_roc_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    random_seed: int = RANDOM_SEED,
) -> tuple[float, float]:
    """Compute 95% bootstrap confidence interval for ROC-AUC."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)
    if n == 0 or len(np.unique(y_true)) < 2:
        return (0.0, 0.0)

    rng = np.random.default_rng(random_seed)
    aucs = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, y_prob[idx]))

    if not aucs:
        val = float(roc_auc_score(y_true, y_prob))
        return (round(val, 4), round(val, 4))

    low, high = np.percentile(aucs, [2.5, 97.5])
    return (round(float(low), 4), round(float(high), 4))


# ---------------------------------------------------------------------------
# Single-model metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    compute_ci: bool = True,
    n_bootstrap: int = BOOTSTRAP_RESAMPLES,
) -> dict:
    """Compute the full set of classification & credit-risk metrics for one model."""
    roc_auc = float(roc_auc_score(y_true, y_prob))
    gini = 2.0 * roc_auc - 1.0
    ks_stat = compute_ks_statistic(y_true, y_prob)
    recall_appr = compute_recall_at_approval_rates(y_true, y_prob)

    if compute_ci:
        ci_low, ci_high = bootstrap_roc_auc_ci(y_true, y_prob, n_resamples=n_bootstrap)
    else:
        ci_low, ci_high = round(roc_auc, 4), round(roc_auc, 4)

    metrics = {
        "model": model_name,
        "roc_auc": round(roc_auc, 4),
        "roc_auc_ci_low": ci_low,
        "roc_auc_ci_high": ci_high,
        "gini": round(gini, 4),
        "ks": round(ks_stat, 4),
        "pr_auc": round(average_precision_score(y_true, y_prob), 4),
        "log_loss": round(log_loss(y_true, y_prob), 4),
        "brier_score": round(brier_score_loss(y_true, y_prob), 4),
        **recall_appr,
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
    }

    cm = confusion_matrix(y_true, y_pred)
    metrics["tn"] = int(cm[0, 0])
    metrics["fp"] = int(cm[0, 1])
    metrics["fn"] = int(cm[1, 0])
    metrics["tp"] = int(cm[1, 1])

    logger.info(
        "[%s]  AUC=%.4f [%.4f, %.4f]  Gini=%.4f  KS=%.4f  PR-AUC=%.4f  LogLoss=%.4f  Brier=%.4f",
        model_name,
        metrics["roc_auc"],
        metrics["roc_auc_ci_low"],
        metrics["roc_auc_ci_high"],
        metrics["gini"],
        metrics["ks"],
        metrics["pr_auc"],
        metrics["log_loss"],
        metrics["brier_score"],
    )
    return metrics


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

def build_comparison_table(all_metrics: list[dict]) -> pd.DataFrame:
    """Convert per-model metric dicts into a credit-risk comparison DataFrame."""
    raw_df = pd.DataFrame(all_metrics)
    if "roc_auc_ci_low" in raw_df.columns and "roc_auc_ci_high" in raw_df.columns:
        raw_df["roc_auc_ci"] = raw_df.apply(
            lambda r: f"[{r['roc_auc_ci_low']:.4f}, {r['roc_auc_ci_high']:.4f}]", axis=1
        )
    if "cv_roc_auc_mean" in raw_df.columns and "cv_roc_auc_std" in raw_df.columns:
        raw_df["cv_roc_auc"] = raw_df.apply(
            lambda r: f"{r['cv_roc_auc_mean']:.4f} ± {r['cv_roc_auc_std']:.4f}", axis=1
        )

    rename_map = {
        "model": "Model",
        "cv_roc_auc": "CV ROC-AUC",
        "roc_auc": "ROC-AUC",
        "roc_auc_ci": "ROC-AUC 95% CI",
        "gini": "Gini",
        "ks": "KS",
        "pr_auc": "PR-AUC",
        "log_loss": "Log Loss",
        "brier_score": "Brier Score",
        "recall_at_70_approved": "Recall@70%Appr",
        "recall_at_80_approved": "Recall@80%Appr",
        "recall_at_90_approved": "Recall@90%Appr",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "accuracy": "Accuracy",
    }
    ordered_cols = [c for c in rename_map if c in raw_df.columns]
    df = raw_df[ordered_cols].sort_values("roc_auc", ascending=False).rename(columns=rename_map)
    return df.reset_index(drop=True)


def save_comparison_table(df: pd.DataFrame, path: Path = MODEL_COMPARISON_FILE) -> None:
    """Save the comparison DataFrame to CSV."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Model comparison table saved to %s", path)


# ---------------------------------------------------------------------------
# Confusion matrix plot
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_dir: Path = FIGURES_DIR,
) -> None:
    """Plot and save a labelled confusion matrix for one model.

    Labels clearly identify TP / TN / FP / FN for the positive (default) class.
    """
    cm = confusion_matrix(y_true, y_pred)
    labels = [["TN\n(Predicted: No Default\nActual: No Default)",
                "FP\n(Predicted: Default\nActual: No Default)"],
               ["FN\n(Predicted: No Default\nActual: Default)",
                "TP\n(Predicted: Default\nActual: Default)"]]

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Predicted: No Default", "Predicted: Default"],
        yticklabels=["Actual: No Default", "Actual: Default"],
        ax=ax, linewidths=0.5,
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, pad=12)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    fname = save_dir / f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Confusion matrix saved: %s", fname)


# ---------------------------------------------------------------------------
# ROC curve (all models on one plot)
# ---------------------------------------------------------------------------

def plot_roc_curves(
    results: dict[str, dict],
    y_true: np.ndarray,
    save_dir: Path = FIGURES_DIR,
) -> None:
    """Plot ROC curves for all models on a single axis.

    Parameters
    ----------
    results : dict
        Mapping of model_name → {'y_prob': array, 'roc_auc': float, ...}
    y_true : array-like
        True labels (shared across all models — same test set).
    save_dir : Path
        Directory to save the figure.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_true, res["y_prob"])
        auc = res.get("roc_auc", roc_auc_score(y_true, res["y_prob"]))
        colour = MODEL_COLOURS.get(name, None)
        ax.plot(fpr, tpr, lw=2, label=f"{name}  (AUC = {auc:.4f})", color=colour)

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curves — Model Comparison", fontsize=13)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    fname = save_dir / "roc_curves_comparison.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("ROC curves saved: %s", fname)


# ---------------------------------------------------------------------------
# Precision-Recall curve (all models)
# ---------------------------------------------------------------------------

def plot_pr_curves(
    results: dict[str, dict],
    y_true: np.ndarray,
    save_dir: Path = FIGURES_DIR,
) -> None:
    """Plot Precision-Recall curves for all models.

    PR-AUC is particularly informative for imbalanced datasets because it
    focuses on the minority (default) class performance.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    baseline = y_true.mean()
    ax.axhline(baseline, color="k", linestyle="--", lw=1,
               label=f"Baseline (class freq = {baseline:.3f})")

    for name, res in results.items():
        prec, rec, _ = precision_recall_curve(y_true, res["y_prob"])
        pr_auc = res.get("pr_auc", average_precision_score(y_true, res["y_prob"]))
        colour = MODEL_COLOURS.get(name, None)
        ax.plot(rec, prec, lw=2, label=f"{name}  (PR-AUC = {pr_auc:.4f})", color=colour)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Model Comparison", fontsize=13)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    save_dir = Path(save_dir)
    fname = save_dir / "pr_curves_comparison.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("PR curves saved: %s", fname)


# ---------------------------------------------------------------------------
# Calibration curve
# ---------------------------------------------------------------------------

def plot_calibration_curves(
    results: dict[str, dict],
    y_true: np.ndarray,
    n_bins: int = 10,
    save_dir: Path = FIGURES_DIR,
) -> None:
    """Plot reliability (calibration) curves for one or more models.

    A well-calibrated model's curve should closely follow the diagonal.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly Calibrated")

    for name, res in results.items():
        prob_true, prob_pred = calibration_curve(
            y_true, res["y_prob"], n_bins=n_bins, strategy="uniform"
        )
        colour = MODEL_COLOURS.get(name, None)
        ax.plot(prob_pred, prob_true, marker="o", lw=2, label=name, color=colour)

    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Calibration Curves", fontsize=13)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    save_dir = Path(save_dir)
    fname = save_dir / "calibration_curves.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Calibration curves saved: %s", fname)
