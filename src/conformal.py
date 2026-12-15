"""
CreditWise — Split-Conformal Prediction
=======================================
Calibrates finite-sample split-conformal non-conformity quantiles on the
held-out calibration split and evaluates empirical coverage on the test set.
"""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from src.config import CONFORMAL_QUANTILES_FILE

DEFAULT_CONFORMAL_QUANTILE_90 = 0.23
DEFAULT_CONFORMAL_QUANTILE_95 = 0.65


def calibrate_conformal_quantiles(
    y_cal: np.ndarray,
    y_prob_cal: np.ndarray,
    confidence_levels: Iterable[float] = (0.90, 0.95),
) -> dict[str, float]:
    """Compute finite-sample split-conformal quantiles on calibration residuals."""
    y_cal = np.asarray(y_cal, dtype=float)
    y_prob_cal = np.asarray(y_prob_cal, dtype=float)
    residuals = np.abs(y_cal - y_prob_cal)
    n = len(residuals)

    quantiles: dict[str, float] = {}
    for cl in confidence_levels:
        alpha = 1.0 - float(cl)
        q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / max(n, 1)))
        q_val = float(np.quantile(residuals, q_level, method="higher"))
        quantiles[f"{int(round(cl * 100))}"] = round(q_val, 4)
    return quantiles


def evaluate_conformal_coverage(
    y_test: np.ndarray,
    y_prob_test: np.ndarray,
    quantiles: dict[str, float],
) -> dict[str, Any]:
    """Evaluate empirical coverage and average interval width on the test set."""
    y_test = np.asarray(y_test, dtype=float)
    y_prob_test = np.asarray(y_prob_test, dtype=float)
    residuals = np.abs(y_test - y_prob_test)

    report: dict[str, Any] = {}
    for key, q in quantiles.items():
        lower = np.clip(y_prob_test - float(q), 0.0, 1.0)
        upper = np.clip(y_prob_test + float(q), 0.0, 1.0)
        report[key] = {
            "target_confidence": int(key) / 100.0,
            "quantile": round(float(q), 4),
            "empirical_coverage": round(float(np.mean(residuals <= float(q))), 4),
            "avg_interval_width": round(float(np.mean(upper - lower)), 4),
        }
    return report


def save_conformal_quantiles(
    quantiles: dict[str, float],
    coverage: dict[str, Any] | None = None,
    path: Path = CONFORMAL_QUANTILES_FILE,
    cal_sample_size: int | None = None,
    test_sample_size: int | None = None,
) -> None:
    """Persist calibrated conformal quantiles and coverage report to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "quantiles": quantiles,
        "coverage": coverage or {},
        "cal_sample_size": cal_sample_size,
        "test_sample_size": test_sample_size,
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def load_conformal_quantiles(path: Path = CONFORMAL_QUANTILES_FILE) -> dict[str, float]:
    """Load calibrated conformal quantiles from disk, or return defaults."""
    path = Path(path)
    if path.exists():
        try:
            with open(path) as f:
                data = json.load(f)
            if "quantiles" in data:
                return data["quantiles"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            pass
    return {"90": DEFAULT_CONFORMAL_QUANTILE_90, "95": DEFAULT_CONFORMAL_QUANTILE_95}


def calculate_conformal_interval(
    probability: float,
    confidence_level: float = 0.95,
    custom_quantile: float | None = None,
) -> dict[str, Any]:
    """Compute split-conformal prediction interval for a predicted probability."""
    prob = max(0.0, min(1.0, float(probability)))
    if custom_quantile is not None:
        q = max(0.001, min(1.0, float(custom_quantile)))
    else:
        quantiles = load_conformal_quantiles()
        key = "90" if confidence_level <= 0.92 else "95"
        default_q = DEFAULT_CONFORMAL_QUANTILE_90 if key == "90" else DEFAULT_CONFORMAL_QUANTILE_95
        q = float(quantiles.get(key, default_q))

    lower = max(0.0, prob - q)
    upper = min(1.0, prob + q)
    width = upper - lower

    return {
        "point_probability": round(prob, 4),
        "lower_bound": round(lower, 4),
        "upper_bound": round(upper, 4),
        "lower_bound_pct": round(lower * 100.0, 2),
        "upper_bound_pct": round(upper * 100.0, 2),
        "interval_width": round(width, 4),
        "confidence_level": float(confidence_level),
        "confidence_percentage": round(float(confidence_level) * 100.0, 1),
        "margin_of_error": round(q, 4),
    }
