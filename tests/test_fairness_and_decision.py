"""
CreditWise — Phase 4 Cost-Based Decision & Fairness Audit Tests
===============================================================
"""

import numpy as np
import pandas as pd

from src.decision import (
    compare_thresholds_on_test,
    expected_profit_per_applicant,
    optimize_decision_thresholds,
)
from src.fairness import compute_fairness_summary, compute_group_metrics


def test_cost_based_threshold_optimization(tmp_path):
    rng = np.random.default_rng(42)
    n = 500
    y_prob = rng.uniform(0.0, 0.8, size=n)
    y_true = (rng.random(n) < y_prob).astype(int)

    ta, td, df_curve = optimize_decision_thresholds(y_true, y_prob, save_dir=tmp_path)
    assert 0.0 < ta < td <= 1.0
    assert not df_curve.empty

    opt_res = expected_profit_per_applicant(y_true, y_prob, ta, td)
    base_res = expected_profit_per_applicant(y_true, y_prob, 0.30, 0.60)
    assert opt_res["expected_profit_per_applicant"] >= base_res["expected_profit_per_applicant"]

    df_comp = compare_thresholds_on_test(y_true, y_prob, ta, td, save_path=tmp_path / "dec.csv")
    assert len(df_comp) == 2
    assert (tmp_path / "dec.csv").exists()


def test_fairness_consistent_threshold_ratio_and_cis():
    rng = np.random.default_rng(42)
    n = 300
    y_true = rng.integers(0, 2, size=n)
    y_prob = rng.uniform(0.0, 1.0, size=n)
    # Pass intentionally mismatched y_pred (at 0.5) to prove compute_group_metrics uses threshold=0.30
    y_pred_mismatched = (y_prob >= 0.50).astype(int)
    groups = pd.Series(["Under 30"] * 100 + ["30-60"] * 100 + ["Over 60"] * 100)

    df_g = compute_group_metrics(
        y_true, y_pred_mismatched, y_prob, groups, "Age Group", threshold=0.30, n_bootstrap=50
    )
    assert (df_g["threshold"] == 0.30).all()
    assert "sel_rate_95_ci" in df_g.columns
    assert "tpr_95_ci" in df_g.columns

    # Verify selection_rate matches (y_prob >= 0.30) for "Under 30"
    expected_sel_u30 = round(float((y_prob[:100] >= 0.30).mean()), 4)
    actual_sel_u30 = float(df_g.loc[df_g["Age Group"] == "Under 30", "selection_rate"].iloc[0])
    assert abs(actual_sel_u30 - expected_sel_u30) < 1e-4

    summary = compute_fairness_summary(df_g)
    assert "demographic_parity_ratio" in summary
    assert "equal_opportunity_difference" in summary
    assert 0.0 <= summary["demographic_parity_ratio"] <= 1.0
