"""
CreditWise — Cost-Based Decision Threshold Optimization
========================================================
Optimizes approve / manual-review / decline probability thresholds by
maximizing expected profit on the calibration split (never X_test), then
compares against the documented 0.30 / 0.60 baseline on the isolated test set.

All unit-economic parameters in config.DECISION_ASSUMPTIONS are explicit
academic ASSUMPTIONS for decision-support illustration.
"""

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    DECISION_ASSUMPTIONS,
    DECISION_COMPARISON_FILE,
    FIGURES_DIR,
    RISK_THRESHOLDS,
)

logger = logging.getLogger(__name__)


def expected_profit_per_applicant(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    t_approve: float,
    t_decline: float,
    assumptions: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute expected profit per applicant and decision-band rates."""
    a = assumptions or DECISION_ASSUMPTIONS
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    n = max(len(y), 1)

    gain = a["loan_amount"] * a["interest_margin"]
    loss = a["loan_amount"] * a["lgd"]
    rev_cost = a["review_cost"]
    cap_rate = a["review_capture_rate"]

    approve_mask = p < t_approve
    review_mask = (p >= t_approve) & (p < t_decline)
    decline_mask = p >= t_decline

    # Approve band: performing earns +gain, default loses -loss
    profit_approve = np.where(y[approve_mask] == 0, gain, -loss).sum()
    # Review band: incur review_cost; review catches cap_rate of defaults (preventing loss)
    profit_review = (
        np.where(y[review_mask] == 0, gain, -loss * (1.0 - cap_rate)).sum() - review_mask.sum() * rev_cost
    )
    total_profit = float(profit_approve + profit_review)

    return {
        "expected_profit_per_applicant": round(total_profit / n, 2),
        "total_profit": round(total_profit, 2),
        "approve_rate": round(float(approve_mask.mean()), 4),
        "review_rate": round(float(review_mask.mean()), 4),
        "decline_rate": round(float(decline_mask.mean()), 4),
        "approved_default_rate": round(float(y[approve_mask].mean()), 4) if approve_mask.any() else 0.0,
    }


def optimize_decision_thresholds(
    y_cal: np.ndarray,
    y_prob_cal: np.ndarray,
    assumptions: dict[str, float] | None = None,
    save_dir: Path = FIGURES_DIR,
) -> tuple[float, float, pd.DataFrame]:
    """Grid-search (t_approve, t_decline) on the calibration split ONLY."""
    a = assumptions or DECISION_ASSUMPTIONS
    approve_grid = np.round(np.arange(0.05, 0.41, 0.025), 4)
    decline_grid = np.round(np.arange(0.15, 0.76, 0.05), 4)

    rows = []
    best_profit = -np.inf
    best_pair = (RISK_THRESHOLDS["low_max"], RISK_THRESHOLDS["medium_max"])

    for ta in approve_grid:
        for td in decline_grid:
            if td <= ta + 0.02:
                continue
            res = expected_profit_per_applicant(y_cal, y_prob_cal, float(ta), float(td), a)
            rows.append(
                {
                    "t_approve": float(ta),
                    "t_decline": float(td),
                    **res,
                }
            )
            if res["expected_profit_per_applicant"] > best_profit:
                best_profit = res["expected_profit_per_applicant"]
                best_pair = (float(ta), float(td))

    df_curve = pd.DataFrame(rows)

    # Plot profit vs t_approve (at optimal t_decline)
    best_td = best_pair[1]
    sub = df_curve[df_curve["t_decline"] == best_td].sort_values("t_approve")
    if not sub.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(sub["t_approve"], sub["expected_profit_per_applicant"], marker="o", lw=2, color="#2563EB")
        ax.axvline(
            best_pair[0],
            color="#16A34A",
            linestyle="--",
            label=f"Optimal Approve Cutoff ({best_pair[0]:.3f})",
        )
        ax.axvline(
            RISK_THRESHOLDS["low_max"],
            color="#94A3B8",
            linestyle=":",
            label=f"Baseline Cutoff ({RISK_THRESHOLDS['low_max']:.2f})",
        )
        ax.set_xlabel("Approve Threshold (t_approve)")
        ax.set_ylabel("Expected Profit / Applicant ($)")
        ax.set_title(f"Calibration-Set Profit Curve (at t_decline={best_td:.2f})", fontsize=12)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_dir / "profit_curve_calibration.png", dpi=150, bbox_inches="tight")
        plt.close()

    return best_pair[0], best_pair[1], df_curve


def compare_thresholds_on_test(
    y_test: np.ndarray,
    y_prob_test: np.ndarray,
    opt_t_approve: float,
    opt_t_decline: float,
    assumptions: dict[str, float] | None = None,
    save_path: Path = DECISION_COMPARISON_FILE,
) -> pd.DataFrame:
    """Compare baseline (0.30 / 0.60) vs calibration-optimized thresholds on isolated test set."""
    a = assumptions or DECISION_ASSUMPTIONS
    base_ta = RISK_THRESHOLDS["low_max"]
    base_td = RISK_THRESHOLDS["medium_max"]

    base_res = expected_profit_per_applicant(y_test, y_prob_test, base_ta, base_td, a)
    opt_res = expected_profit_per_applicant(y_test, y_prob_test, opt_t_approve, opt_t_decline, a)

    df = pd.DataFrame(
        [
            {"Policy": "Baseline (0.30 / 0.60)", "t_approve": base_ta, "t_decline": base_td, **base_res},
            {
                "Policy": "Cost-Optimized (Calibrated)",
                "t_approve": opt_t_approve,
                "t_decline": opt_t_decline,
                **opt_res,
            },
        ]
    )
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    logger.info("Decision threshold comparison saved: %s\n%s", save_path, df.to_string(index=False))
    return df
