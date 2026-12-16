"""
CreditWise — Credit Risk Scorecard, WoE/IV, PSI & Monotonic XGBoost
====================================================================
Implements industry-standard credit-risk analytics:
1. Quantile binning, Weight of Evidence (WoE), and Information Value (IV)
   with Laplace smoothing for empty bins.
2. Logistic Regression Scorecard on WoE features scaled to points
   (Base Score = 600, PDO = 20, Odds = 50:1 good:bad).
3. Population Stability Index (PSI) for feature/score drift monitoring.
4. Monotonic-constrained XGBoost comparison against unconstrained XGBoost.

Usage:
    python -m src.scorecard
"""

import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from src.config import (
    CALIBRATION_SIZE,
    CV_FOLDS,
    FIGURES_DIR,
    IV_TABLE_FILE,
    MONOTONIC_COMPARISON_FILE,
    MONOTONIC_MODEL_FILE,
    PREPROCESSING_PIPELINE_FILE,
    RANDOM_SEED,
    SCORECARD_BASE_ODDS,
    SCORECARD_BASE_SCORE,
    SCORECARD_COMPARISON_FILE,
    SCORECARD_FILE,
    SCORECARD_PDO,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.evaluate import compute_ks_statistic, compute_metrics

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Weight of Evidence (WoE) & Information Value (IV)
# ---------------------------------------------------------------------------


def compute_woe_iv(
    feature: pd.Series,
    target: pd.Series,
    n_bins: int = 10,
    smoothing: float = 0.5,
) -> tuple[pd.DataFrame, float, np.ndarray]:
    """Compute quantile bins, smoothed WoE, and IV for a single numeric feature.

    Convention: WoE = ln(P(Good | bin) / P(Bad | bin)), where Good = (y == 0)
    and Bad = (y == 1). Higher WoE indicates lower default risk.
    """
    s = pd.to_numeric(feature, errors="coerce")
    y = pd.Series(target).reset_index(drop=True)
    s = s.reset_index(drop=True)

    non_null = s.dropna()
    if non_null.nunique() <= 1:
        bin_edges = np.array([-np.inf, np.inf])
        binned = pd.Series(["All"] * len(s), index=s.index)
    else:
        _, bin_edges = pd.qcut(non_null, q=min(n_bins, non_null.nunique()), retbins=True, duplicates="drop")
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf
        binned = pd.cut(s, bins=bin_edges, include_lowest=True).astype(object)

    if s.isna().any():
        binned = binned.fillna("Missing")
    binned = binned.astype(str)

    df_tmp = pd.DataFrame({"bin": binned, "y": y})
    grouped = (
        df_tmp.groupby("bin", observed=False)["y"]
        .agg(
            total="count",
            bad="sum",
        )
        .reset_index()
    )
    grouped["good"] = grouped["total"] - grouped["bad"]

    total_good = float(grouped["good"].sum())
    total_bad = float(grouped["bad"].sum())
    k = len(grouped)

    # Laplace smoothing prevents division by zero or log(0) on empty bins
    grouped["dist_good"] = (grouped["good"] + smoothing) / (total_good + smoothing * k)
    grouped["dist_bad"] = (grouped["bad"] + smoothing) / (total_bad + smoothing * k)
    grouped["woe"] = np.log(grouped["dist_good"] / grouped["dist_bad"])
    grouped["iv_bin"] = (grouped["dist_good"] - grouped["dist_bad"]) * grouped["woe"]

    total_iv = float(grouped["iv_bin"].sum())
    return grouped, total_iv, bin_edges


def fit_woe_binner(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_names: list[str],
    n_bins: int = 10,
    smoothing: float = 0.5,
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Fit quantile bin edges and WoE maps on training data only."""
    binner: dict[str, dict[str, Any]] = {}
    iv_rows = []

    for col in feature_names:
        bin_df, iv_val, edges = compute_woe_iv(X_train[col], y_train, n_bins=n_bins, smoothing=smoothing)
        woe_map = dict(zip(bin_df["bin"], bin_df["woe"], strict=False))
        binner[col] = {
            "edges": edges,
            "woe_map": woe_map,
            "default_woe": 0.0,
        }
        if iv_val < 0.02:
            strength = "Not predictive"
        elif iv_val < 0.10:
            strength = "Weak"
        elif iv_val < 0.30:
            strength = "Medium"
        elif iv_val <= 0.50:
            strength = "Strong"
        else:
            strength = "Very Strong (check leakage)"

        iv_rows.append(
            {
                "feature": col,
                "iv": round(iv_val, 4),
                "n_bins": len(bin_df),
                "predictive_power": strength,
            }
        )

    iv_df = pd.DataFrame(iv_rows).sort_values("iv", ascending=False).reset_index(drop=True)
    return binner, iv_df


def transform_woe(X: pd.DataFrame, binner: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Transform a feature DataFrame into WoE values using a fitted binner."""
    out = pd.DataFrame(index=X.index)
    for col, spec in binner.items():
        s = pd.to_numeric(X[col], errors="coerce")
        edges = spec["edges"]
        if len(edges) <= 2:
            binned = pd.Series(["All"] * len(s), index=s.index)
        else:
            binned = pd.cut(s, bins=edges, include_lowest=True).astype(object)
        if s.isna().any():
            binned = binned.fillna("Missing")
        binned = binned.astype(str)
        out[col] = binned.map(spec["woe_map"]).fillna(spec["default_woe"]).astype(float)
    return out


def plot_iv_chart(iv_df: pd.DataFrame, save_dir: Path = FIGURES_DIR) -> Path:
    """Save horizontal bar chart of feature Information Value (IV)."""
    df_plot = iv_df.sort_values("iv", ascending=True)
    fig, ax = plt.subplots(figsize=(9, max(5, len(df_plot) * 0.35)))
    colors = ["#2563EB" if v >= 0.10 else "#94A3B8" for v in df_plot["iv"]]
    ax.barh(df_plot["feature"], df_plot["iv"], color=colors)
    ax.axvline(0.02, color="#CBD5E1", linestyle="--", lw=1, label="0.02 (Weak)")
    ax.axvline(0.10, color="#F59E0B", linestyle="--", lw=1, label="0.10 (Medium)")
    ax.axvline(0.30, color="#16A34A", linestyle="--", lw=1, label="0.30 (Strong)")
    ax.set_xlabel("Information Value (IV)")
    ax.set_title("Feature Information Value (IV) — Training Split", fontsize=12)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    fname = save_dir / "iv_importance.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    return fname


# ---------------------------------------------------------------------------
# Credit Scorecard (Logistic Regression on WoE -> Points)
# ---------------------------------------------------------------------------


class CreditScorecard:
    """Standard points-based credit scorecard built on WoE logistic regression."""

    def __init__(
        self,
        base_score: float = SCORECARD_BASE_SCORE,
        pdo: float = SCORECARD_PDO,
        base_odds: float = SCORECARD_BASE_ODDS,
        n_bins: int = 10,
    ) -> None:
        self.base_score = float(base_score)
        self.pdo = float(pdo)
        self.base_odds = float(base_odds)
        self.n_bins = int(n_bins)

        self.factor = self.pdo / np.log(2.0)
        self.offset = self.base_score - self.factor * np.log(self.base_odds)

        self.binner: dict[str, dict[str, Any]] = {}
        self.iv_table: pd.DataFrame = pd.DataFrame()
        self.lr = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
        self.feature_names: list[str] = []

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "CreditScorecard":
        self.feature_names = list(X_train.columns)
        self.binner, self.iv_table = fit_woe_binner(X_train, y_train, self.feature_names, n_bins=self.n_bins)
        X_woe = transform_woe(X_train, self.binner)
        self.lr.fit(X_woe, y_train)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_woe = transform_woe(X[self.feature_names], self.binner)
        return self.lr.predict_proba(X_woe)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Compute credit score points (higher = lower default risk)."""
        X_woe = transform_woe(X[self.feature_names], self.binner)
        # lr models P(Bad=1), so log(P(Good)/P(Bad)) = -(intercept + X_woe @ coef)
        log_odds_bad = self.lr.intercept_[0] + X_woe.values @ self.lr.coef_[0]
        log_odds_good = -log_odds_bad
        return np.round(self.offset + self.factor * log_odds_good, 1)

    def score_single(self, raw_input: dict[str, Any]) -> dict[str, Any]:
        """Score a single applicant dict (with feature engineering applied)."""
        from src.feature_engineering import engineer_features

        df_eng = engineer_features(pd.DataFrame([raw_input]))[self.feature_names]
        X_woe = transform_woe(df_eng, self.binner)
        prob_default = float(self.lr.predict_proba(X_woe)[0, 1])

        base_points = float(self.offset - self.factor * self.lr.intercept_[0])
        feature_points = {
            feat: round(float(-self.factor * coef * X_woe[feat].iloc[0]), 2)
            for feat, coef in zip(self.feature_names, self.lr.coef_[0], strict=False)
        }
        total_score = round(base_points + sum(feature_points.values()), 1)
        return {
            "score": total_score,
            "base_points": round(base_points, 1),
            "feature_points": feature_points,
            "prob_default": round(prob_default, 4),
        }


# ---------------------------------------------------------------------------
# Population Stability Index (PSI)
# ---------------------------------------------------------------------------


def compute_psi(
    expected: np.ndarray | pd.Series,
    actual: np.ndarray | pd.Series,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index (PSI) between reference and actual arrays.

    Rules of thumb: PSI < 0.10 (no shift), 0.10–0.25 (moderate), >= 0.25 (major).
    """
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[~np.isnan(exp)]
    act = act[~np.isnan(act)]

    if len(exp) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) <= 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    exp_pct = np.clip(exp_counts / max(len(exp), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(act), 1), eps, None)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi, 6)


# ---------------------------------------------------------------------------
# Monotonic-Constrained XGBoost
# ---------------------------------------------------------------------------


def get_monotone_constraints(feature_names: list[str]) -> tuple[int, ...]:
    """Return XGBoost monotone_constraints tuple (+1, -1, 0) for CreditWise features."""
    non_decreasing = {
        "RevolvingUtilizationOfUnsecuredLines",
        "DebtRatio",
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTime60-89DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
        "log_revolving_utilization",
        "log_debt_ratio",
        "total_past_due",
        "has_past_due",
    }
    non_increasing = {
        "MonthlyIncome",
        "log_monthly_income",
        "income_per_dependent",
    }
    constraints = []
    for f in feature_names:
        if f in non_decreasing:
            constraints.append(1)
        elif f in non_increasing:
            constraints.append(-1)
        else:
            constraints.append(0)
    return tuple(constraints)


def run_scorecard_and_monotonic_analysis() -> None:
    """Train WoE scorecard, save IV table/chart, and compare monotonic vs unconstrained XGBoost."""
    from src.data_loader import clean_raw_data, load_raw_data
    from src.feature_engineering import engineer_features, get_all_feature_names

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    df = clean_raw_data(load_raw_data())
    df_eng = engineer_features(df)
    feature_names = get_all_feature_names()

    X = df_eng[feature_names]
    y = df_eng[TARGET_COLUMN]

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    X_train, _, y_train, _ = train_test_split(
        X_train_full,
        y_train_full,
        test_size=CALIBRATION_SIZE,
        random_state=RANDOM_SEED,
        stratify=y_train_full,
    )

    # 1. Fit WoE + IV + Logistic Regression Scorecard on X_train only
    scorecard = CreditScorecard().fit(X_train, y_train)
    IV_TABLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    scorecard.iv_table.to_csv(IV_TABLE_FILE, index=False)
    plot_iv_chart(scorecard.iv_table)
    SCORECARD_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scorecard, SCORECARD_FILE)
    logger.info("IV table saved: %s\n%s", IV_TABLE_FILE, scorecard.iv_table.to_string(index=False))

    # Evaluate scorecard on isolated X_test
    sc_prob = scorecard.predict_proba(X_test)[:, 1]
    sc_pred = (sc_prob >= 0.5).astype(int)
    sc_metrics = compute_metrics("WoE Scorecard (LR)", y_test.values, sc_pred, sc_prob, compute_ci=False)
    pd.DataFrame([sc_metrics]).to_csv(SCORECARD_COMPARISON_FILE, index=False)

    # 2. Monotonic vs Unconstrained XGBoost comparison
    pipeline = joblib.load(PREPROCESSING_PIPELINE_FILE)
    # The overall champion may be a different algorithm or use tuned parameters.

    X_train_tf = pipeline.transform(X_train)
    X_test_tf = pipeline.transform(X_test)

    constraints = get_monotone_constraints(feature_names)
    constrained = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        scale_pos_weight=1,
        monotone_constraints=constraints,
        eval_metric="logloss",
        random_state=RANDOM_SEED,
        verbosity=0,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    unconstrained = clone(constrained).set_params(monotone_constraints=None)
    cv_unc = cross_val_score(
        make_pipeline(pipeline, unconstrained),
        X_train,
        y_train.values,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    cv_con = cross_val_score(
        make_pipeline(pipeline, constrained), X_train, y_train.values, cv=cv, scoring="roc_auc", n_jobs=-1
    )

    unconstrained.fit(X_train_tf, y_train.values)
    constrained.fit(X_train_tf, y_train.values)
    joblib.dump(constrained, MONOTONIC_MODEL_FILE)

    rows = []
    for label, est, cv_sc in [
        ("XGBoost (Unconstrained)", unconstrained, cv_unc),
        ("XGBoost (Monotonic)", constrained, cv_con),
    ]:
        yp = est.predict_proba(X_test_tf)[:, 1]
        y_hat = (yp >= 0.5).astype(int)
        m = compute_metrics(label, y_test.values, y_hat, yp, compute_ci=False)
        rows.append(
            {
                "Model": label,
                "CV_ROC_AUC_Mean": round(float(cv_sc.mean()), 4),
                "CV_ROC_AUC_Std": round(float(cv_sc.std()), 4),
                "Test_ROC_AUC": m["roc_auc"],
                "KS": round(compute_ks_statistic(y_test.values, yp), 4),
                "Brier_Score": m["brier_score"],
                "Log_Loss": m["log_loss"],
            }
        )

    df_mono = pd.DataFrame(rows)
    df_mono.to_csv(MONOTONIC_COMPARISON_FILE, index=False)
    logger.info(
        "Monotonic vs Unconstrained comparison saved: %s\n%s",
        MONOTONIC_COMPARISON_FILE,
        df_mono.to_string(index=False),
    )


if __name__ == "__main__":
    from src.scorecard import run_scorecard_and_monotonic_analysis as _run

    _run()
