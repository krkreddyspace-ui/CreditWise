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


class QuantilesUnavailable(RuntimeError):
    """The serving model has no usable quantile for the requested level."""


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
        if not 0 < cl < 1 or not n:
            raise ValueError("Expected calibration observations and a level between zero and one.")
        rank = int(np.ceil((n + 1) * cl))
        # Binary residuals are bounded by one. Preserve precision at the boundary.
        q_val = float(np.partition(residuals, rank - 1)[rank - 1]) if rank <= n else 1.0
        quantiles[f"{int(round(cl * 100))}"] = q_val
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
    """Load only quantiles measured for the selected model."""
    path = Path(path)
    if path.exists():
        try:
            with open(path) as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("quantiles"), dict):
                return data["quantiles"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            pass
    raise QuantilesUnavailable("No conformal calibration available for this model.")


def calculate_conformal_interval(
    probability: float,
    confidence_level: float = 0.95,
    custom_quantile: float | None = None,
    path: Path = CONFORMAL_QUANTILES_FILE,
) -> dict[str, Any]:
    """Compute split-conformal prediction interval for a predicted probability."""
    prob = max(0.0, min(1.0, float(probability)))
    if confidence_level not in (0.90, 0.95):
        raise ValueError("Supported confidence levels are 0.90 and 0.95.")
    q = custom_quantile
    if q is None:
        q = load_conformal_quantiles(path).get(str(round(confidence_level * 100)))
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not 0 <= q <= 1:
        raise QuantilesUnavailable("No valid quantile for the requested level.")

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
