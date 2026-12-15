"""
CreditWise — Scorecard, WoE/IV, PSI & Monotonicity Tests
========================================================
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.feature_engineering import engineer_features, get_all_feature_names
from src.scorecard import (
    CreditScorecard,
    compute_psi,
    compute_woe_iv,
    get_monotone_constraints,
)


def test_woe_iv_hand_computed():
    # 10 samples: 5 low (1 bad, 4 good), 5 high (4 bad, 1 good)
    x = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1, 1, 0])

    bin_df, iv_val, _ = compute_woe_iv(x, y, n_bins=2, smoothing=0.5)
    assert len(bin_df) == 2

    # Hand-computed with smoothing=0.5, total_good=5, total_bad=5, k=2 -> denom=6.0
    # Bin 1 (4 good, 1 bad): dist_good = 4.5/6.0 = 0.75, dist_bad = 1.5/6.0 = 0.25
    # Bin 2 (1 good, 4 bad): dist_good = 1.5/6.0 = 0.25, dist_bad = 4.5/6.0 = 0.75
    expected_woe = np.log(0.75 / 0.25)
    expected_iv = (0.75 - 0.25) * expected_woe + (0.25 - 0.75) * (-expected_woe)
    assert abs(iv_val - expected_iv) < 1e-6


def test_psi_identical_and_shifted_distributions():
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=1000)

    assert compute_psi(ref, ref) < 1e-9
    assert compute_psi(ref, ref + 2.0) > 0.1


def test_monotonic_xgboost_utilization_non_decreasing():
    rng = np.random.default_rng(42)
    n = 400
    df = pd.DataFrame(
        {
            "RevolvingUtilizationOfUnsecuredLines": rng.uniform(0.0, 2.0, size=n),
            "age": rng.integers(22, 75, size=n),
            "NumberOfTime30-59DaysPastDueNotWorse": rng.integers(0, 3, size=n),
            "DebtRatio": rng.uniform(0.0, 2.0, size=n),
            "MonthlyIncome": rng.uniform(2000, 12000, size=n),
            "NumberOfOpenCreditLinesAndLoans": rng.integers(1, 15, size=n),
            "NumberOfTimes90DaysLate": rng.integers(0, 2, size=n),
            "NumberRealEstateLoansOrLines": rng.integers(0, 3, size=n),
            "NumberOfTime60-89DaysPastDueNotWorse": rng.integers(0, 2, size=n),
            "NumberOfDependents": rng.integers(0, 4, size=n),
        }
    )
    y = (rng.random(n) < (0.1 + 0.3 * (df["RevolvingUtilizationOfUnsecuredLines"] > 0.8))).astype(int)

    df_eng = engineer_features(df)
    feature_names = get_all_feature_names()
    X = df_eng[feature_names].values

    constraints = get_monotone_constraints(feature_names)
    clf = XGBClassifier(
        n_estimators=25,
        max_depth=3,
        learning_rate=0.1,
        monotone_constraints=constraints,
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
    )
    clf.fit(X, y)

    # Hold all base columns fixed and sweep utilization from 0.0 to 2.0
    base_row = {
        "RevolvingUtilizationOfUnsecuredLines": 0.0,
        "age": 40,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "DebtRatio": 0.3,
        "MonthlyIncome": 5000.0,
        "NumberOfOpenCreditLinesAndLoans": 6,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 1,
    }
    grid = [dict(base_row, RevolvingUtilizationOfUnsecuredLines=u) for u in np.linspace(0.0, 2.0, 21)]
    grid_eng = engineer_features(pd.DataFrame(grid))[feature_names].values
    probs = clf.predict_proba(grid_eng)[:, 1]
    assert np.all(np.diff(probs) >= -1e-7)


def test_credit_scorecard_fit_and_score_single():
    rng = np.random.default_rng(42)
    n = 300
    df = pd.DataFrame(
        {
            "RevolvingUtilizationOfUnsecuredLines": rng.uniform(0.0, 1.5, size=n),
            "age": rng.integers(22, 75, size=n),
            "NumberOfTime30-59DaysPastDueNotWorse": rng.integers(0, 3, size=n),
            "DebtRatio": rng.uniform(0.0, 1.5, size=n),
            "MonthlyIncome": rng.uniform(2000, 12000, size=n),
            "NumberOfOpenCreditLinesAndLoans": rng.integers(1, 15, size=n),
            "NumberOfTimes90DaysLate": rng.integers(0, 2, size=n),
            "NumberRealEstateLoansOrLines": rng.integers(0, 3, size=n),
            "NumberOfTime60-89DaysPastDueNotWorse": rng.integers(0, 2, size=n),
            "NumberOfDependents": rng.integers(0, 4, size=n),
        }
    )
    y = pd.Series((df["RevolvingUtilizationOfUnsecuredLines"] > 0.7).astype(int))
    df_eng = engineer_features(df)
    feature_names = get_all_feature_names()

    sc = CreditScorecard(n_bins=5).fit(df_eng[feature_names], y)
    assert not sc.iv_table.empty
    out = sc.score_single(df.iloc[0].to_dict())
    assert "score" in out
    assert 0.0 <= out["prob_default"] <= 1.0
