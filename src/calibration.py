"""
CreditWise — Probability Calibration
=======================================
Evaluates whether the best model's predicted probabilities are well-calibrated
(i.e., a predicted probability of 0.7 corresponds to a 70% observed default rate).

Techniques evaluated
--------------------
* Platt scaling (sigmoid calibration)
* Isotonic regression

Metrics
-------
* Brier score (lower is better — 0 = perfect, 0.25 = random for balanced data)
* Reliability curve (calibration curve)

Academic note
-------------
Calibration improves interpretability of probabilities but may not
improve discrimination metrics (ROC-AUC / PR-AUC). If calibration does
not improve performance, that result is reported honestly — it is not
forced into the final pipeline.
"""

import logging
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, log_loss

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:  # sklearn < 1.6
    FrozenEstimator = None

from src.config import CALIBRATED_MODEL_FILE, FIGURES_DIR

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def calibrate_model(
    model,
    X_val: np.ndarray,
    y_val: np.ndarray,
    method: str = "isotonic",
) -> object:
    """Wrap an already-fitted model with Platt scaling or isotonic regression.

    Parameters
    ----------
    model : fitted estimator
        The already-fitted best model from training.
    X_val : np.ndarray
        Held-out calibration/validation features (NEVER the training or test set).
    y_val : np.ndarray
        True labels for the calibration set.
    method : str
        'sigmoid' (Platt scaling) or 'isotonic'.

    Returns
    -------
    CalibratedClassifierCV
        Fitted calibration wrapper.
    """
    if FrozenEstimator is not None:
        calibrated = CalibratedClassifierCV(FrozenEstimator(model), method=method)
    else:
        calibrated = CalibratedClassifierCV(model, method=method, cv="prefit")
    calibrated.fit(X_val, y_val)
    logger.info("Calibration complete (%s). Returning calibrated model.", method)
    return calibrated


def compare_calibration(
    model,
    calibrated_model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str = "Model",
    n_bins: int = 10,
    save_dir: Path = FIGURES_DIR,
) -> Dict:
    """Compare raw vs calibrated probabilities on the test set.

    Parameters
    ----------
    model : fitted estimator
        The raw (uncalibrated) model.
    calibrated_model : fitted estimator
        The calibrated wrapper from calibrate_model().
    X_test, y_test : arrays
        Held-out test data.
    model_name : str
    n_bins : int
        Number of bins for the calibration curve.
    save_dir : Path

    Returns
    -------
    dict with:
        - 'brier_raw'        : float
        - 'brier_calibrated' : float
        - 'improvement'      : float (positive = calibration helped)
        - 'conclusion'       : str
    """
    prob_raw = model.predict_proba(X_test)[:, 1]
    prob_cal = calibrated_model.predict_proba(X_test)[:, 1]

    brier_raw = float(brier_score_loss(y_test, prob_raw))
    brier_cal = float(brier_score_loss(y_test, prob_cal))
    ll_raw = float(log_loss(y_test, prob_raw))
    ll_cal = float(log_loss(y_test, prob_cal))
    improvement = brier_raw - brier_cal   # positive = calibration helped

    if improvement > 0.001:
        conclusion = (
            f"Calibration improved Brier score by {improvement:.4f} "
            f"({brier_raw:.4f} → {brier_cal:.4f}). Using calibrated model."
        )
    else:
        conclusion = (
            f"Calibration did not meaningfully improve Brier score "
            f"({brier_raw:.4f} → {brier_cal:.4f}). "
            "Raw model probabilities are already well-behaved."
        )

    logger.info(conclusion)

    # Plot calibration curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, prob, label in [
        (axes[0], prob_raw, "Raw"),
        (axes[1], prob_cal, "Calibrated"),
    ]:
        frac_pos, mean_pred = calibration_curve(y_test, prob, n_bins=n_bins, strategy="uniform")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly Calibrated")
        ax.plot(mean_pred, frac_pos, marker="o", lw=2, color="#4C72B0", label=label)
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title(f"{model_name} — {label} (Brier = {brier_score_loss(y_test, prob):.4f})")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Calibration Comparison", fontsize=13)
    plt.tight_layout()

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    fname = save_dir / "calibration_comparison.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Calibration comparison plot saved: %s", fname)

    return {
        "brier_raw": round(brier_raw, 4),
        "brier_calibrated": round(brier_cal, 4),
        "log_loss_raw": round(ll_raw, 4),
        "log_loss_calibrated": round(ll_cal, 4),
        "improvement": round(improvement, 4),
        "conclusion": conclusion,
    }


def compare_calibration_methods(
    model,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str = "Model",
    n_bins: int = 10,
    save_dir: Path = FIGURES_DIR,
) -> Tuple[object, Dict]:
    """Fit Platt scaling (sigmoid) and Isotonic Regression on X_cal, select the
    method on X_cal via 3-fold CV Brier score (without touching X_test), and
    evaluate on the isolated X_test set.
    """
    from sklearn.model_selection import StratifiedKFold

    # Select best calibration method on X_cal only (zero test-set selection)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    cv_brier = {"sigmoid": [], "isotonic": []}
    for tr_idx, va_idx in cv.split(X_cal, y_cal):
        for m in ("sigmoid", "isotonic"):
            c_m = calibrate_model(model, X_cal[tr_idx], y_cal[tr_idx], method=m)
            p_va = c_m.predict_proba(X_cal[va_idx])[:, 1]
            cv_brier[m].append(float(brier_score_loss(y_cal[va_idx], p_va)))

    best_method = "isotonic" if np.mean(cv_brier["isotonic"]) <= np.mean(cv_brier["sigmoid"]) else "sigmoid"

    cal_sigmoid = calibrate_model(model, X_cal, y_cal, method="sigmoid")
    cal_isotonic = calibrate_model(model, X_cal, y_cal, method="isotonic")

    prob_raw = model.predict_proba(X_test)[:, 1]
    prob_sig = cal_sigmoid.predict_proba(X_test)[:, 1]
    prob_iso = cal_isotonic.predict_proba(X_test)[:, 1]

    brier_raw = float(brier_score_loss(y_test, prob_raw))
    brier_sig = float(brier_score_loss(y_test, prob_sig))
    brier_iso = float(brier_score_loss(y_test, prob_iso))

    ll_raw = float(log_loss(y_test, prob_raw))
    ll_sig = float(log_loss(y_test, prob_sig))
    ll_iso = float(log_loss(y_test, prob_iso))

    if best_method == "isotonic":
        best_cal = cal_isotonic
        brier_best = brier_iso
        ll_best = ll_iso
    else:
        best_cal = cal_sigmoid
        brier_best = brier_sig
        ll_best = ll_sig

    improvement = brier_raw - brier_best
    calibration_applied = improvement > 0.001

    if calibration_applied:
        conclusion = (
            f"{best_method.capitalize()} calibration improved Brier score by {improvement:.4f} "
            f"({brier_raw:.4f} -> {brier_best:.4f}) and Log Loss ({ll_raw:.4f} -> {ll_best:.4f}). "
            f"Using {best_method} calibrated model."
        )
    else:
        conclusion = (
            f"Calibration did not meaningfully improve Brier score "
            f"({brier_raw:.4f} -> {brier_best:.4f}). Raw model probabilities retained."
        )

    logger.info(conclusion)

    # Plot 3-panel reliability diagram (Raw, Platt/Sigmoid, Isotonic)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    panels = [
        (axes[0], prob_raw, "Raw (Uncalibrated)", "#64748b", brier_raw, ll_raw),
        (axes[1], prob_sig, "Platt Scaling (Sigmoid)", "#2563eb", brier_sig, ll_sig),
        (axes[2], prob_iso, "Isotonic Regression", "#10b981", brier_iso, ll_iso),
    ]
    for ax, prob, label, color, b_val, l_val in panels:
        frac_pos, mean_pred = calibration_curve(y_test, prob, n_bins=n_bins, strategy="uniform")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly Calibrated")
        ax.plot(mean_pred, frac_pos, marker="o", lw=2, color=color, label=label)
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title(f"{label}\nBrier={b_val:.4f} | LogLoss={l_val:.4f}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle(f"{model_name} — Probability Calibration Comparison (Test Set)", fontsize=13)
    plt.tight_layout()

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    fname = save_dir / "calibration_comparison.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Calibration comparison plot saved: %s", fname)

    results = {
        "best_method": best_method,
        "calibration_applied": calibration_applied,
        "brier_raw": round(brier_raw, 4),
        "brier_sigmoid": round(brier_sig, 4),
        "brier_isotonic": round(brier_iso, 4),
        "brier_calibrated": round(brier_best, 4),
        "log_loss_raw": round(ll_raw, 4),
        "log_loss_sigmoid": round(ll_sig, 4),
        "log_loss_isotonic": round(ll_iso, 4),
        "log_loss_calibrated": round(ll_best, 4),
        "improvement": round(improvement, 4),
        "conclusion": conclusion,
    }
    return (best_cal if calibration_applied else model), results


def save_calibrated_model(calibrated_model, path: Path = CALIBRATED_MODEL_FILE) -> None:
    """Persist the calibrated model with joblib."""
    joblib.dump(calibrated_model, path)
    logger.info("Calibrated model saved: %s", path)
