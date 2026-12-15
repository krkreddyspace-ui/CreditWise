"""
CreditWise — Fairness Analysis
================================
Computes group-level performance metrics to identify whether the model
exhibits measurable prediction disparities across subgroups.

IMPORTANT LIMITATIONS AND DISCLAIMERS
--------------------------------------
1. This analysis does NOT prove the model is fair or unfair.
2. Disparities measured here are model-level statistical observations.
3. The Give Me Some Credit dataset contains limited demographic attributes.
   We use 'age' (grouped into brackets) and 'NumberOfDependents' as
   available proxy attributes.
4. Neither age nor dependents directly represent protected characteristics
   in all jurisdictions, but age IS a protected attribute in lending
   contexts (Equal Credit Opportunity Act in the USA, for example).
5. NOTE: In the primary CreditWise model, 'age' (and derived
   'credit_line_density') ARE included as model input features. See
   age_ablation_comparison.csv for the performance vs. disparity trade-off
   when age and age-derived features are removed.
6. Correlation between these proxies and the true protected characteristics
   is unknown — interpret all results with appropriate caution.

Metrics reported (per group)
----------------------------
* Recall (True Positive Rate): how often actual defaults are caught
* False Negative Rate (FNR): defaults the model misses (= 1 - Recall)
* False Positive Rate (FPR): non-defaults incorrectly flagged as risky
* Selection Rate: fraction predicted as high-risk (using chosen threshold)
* ROC-AUC (if group is large enough)
"""

import contextlib
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
)

from src.config import (
    AGE_ABLATION_FILE,
    AGE_BINS,
    AGE_LABELS,
    DEPENDENTS_BINS,
    DEPENDENTS_LABELS,
    FAIRNESS_MITIGATION_FILE,
    FIGURES_DIR,
    RANDOM_SEED,
)

logger = logging.getLogger(__name__)

# Minimum group size to compute AUC meaningfully
MIN_GROUP_SIZE = 100


# ---------------------------------------------------------------------------
# Group metric computation
# ---------------------------------------------------------------------------


def _bootstrap_group_ci(
    yt: np.ndarray,
    yp: np.ndarray,
    n_bootstrap: int = 200,
    seed: int = RANDOM_SEED,
) -> tuple[float, float, float, float]:
    """Bootstrap 95% CIs for selection_rate and recall (TPR) within a subgroup."""
    n = len(yt)
    if n == 0:
        return (0.0, 0.0, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    sels, tprs = [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb = yt[idx]
        pb = yp[idx]
        sels.append(float(pb.mean()))
        pos = yb == 1
        if pos.any():
            tprs.append(float(pb[pos].mean()))
    sel_lo, sel_hi = np.percentile(sels, [2.5, 97.5])
    if tprs:
        tpr_lo, tpr_hi = np.percentile(tprs, [2.5, 97.5])
    else:
        tpr_lo, tpr_hi = 0.0, 0.0
    return (
        round(float(sel_lo), 4),
        round(float(sel_hi), 4),
        round(float(tpr_lo), 4),
        round(float(tpr_hi), 4),
    )


def compute_group_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    groups: pd.Series,
    group_name: str,
    threshold: float = 0.30,
    n_bootstrap: int = 200,
    use_y_pred_directly: bool = False,
) -> pd.DataFrame:
    """Compute subgroup performance metrics using ONE consistent decision threshold.

    When use_y_pred_directly is False (default), binary predictions are derived from
    (y_prob >= threshold) so TPR/FPR/FNR and selection_rate share the exact same cutoff.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = np.asarray(y_pred) if use_y_pred_directly else (y_prob >= threshold).astype(int)
    groups = pd.Series(groups).reset_index(drop=True)

    records = []
    for grp in groups.unique():
        mask = groups == grp
        n = mask.sum()
        yt = y_true[mask]
        yp = y_pred[mask]
        ypr = y_prob[mask]

        if n < 10:
            logger.warning("Group '%s' has only %d samples — skipping.", grp, n)
            continue

        cm = confusion_matrix(yt, yp, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

        recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        fnr = fn / (tp + fn) if (tp + fn) > 0 else np.nan
        fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan
        selection_rate = float(yp.mean())
        sel_lo, sel_hi, tpr_lo, tpr_hi = _bootstrap_group_ci(yt, yp, n_bootstrap=n_bootstrap)

        auc = np.nan
        if n >= MIN_GROUP_SIZE and len(np.unique(yt)) == 2:
            with contextlib.suppress(Exception):
                auc = roc_auc_score(yt, ypr)

        records.append(
            {
                group_name: grp,
                "n_samples": int(n),
                "threshold": threshold,
                "default_rate": round(float(yt.mean()), 4),
                "recall (TPR)": round(recall, 4) if not np.isnan(recall) else None,
                "tpr_95_ci": f"[{tpr_lo:.4f}, {tpr_hi:.4f}]",
                "FNR": round(fnr, 4) if not np.isnan(fnr) else None,
                "FPR": round(fpr, 4) if not np.isnan(fpr) else None,
                "selection_rate": round(selection_rate, 4),
                "sel_rate_95_ci": f"[{sel_lo:.4f}, {sel_hi:.4f}]",
                "roc_auc": round(auc, 4) if not np.isnan(auc) else None,
            }
        )

    df = pd.DataFrame(records)
    logger.info("Fairness metrics computed for attribute: %s\n%s", group_name, df.to_string())
    return df


# ---------------------------------------------------------------------------
# Grouping helpers
# ---------------------------------------------------------------------------


def create_age_groups(age_series: pd.Series) -> pd.Series:
    """Bin continuous age values into categorical brackets."""
    return pd.cut(
        age_series,
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False,
    ).astype(str)


def create_dependent_groups(dep_series: pd.Series) -> pd.Series:
    """Bin NumberOfDependents into 'No Dependents' / 'Has Dependents'."""
    dep_filled = dep_series.fillna(0)
    return pd.cut(
        dep_filled,
        bins=DEPENDENTS_BINS,
        labels=DEPENDENTS_LABELS,
        right=False,
    ).astype(str)


# ---------------------------------------------------------------------------
# Full fairness report
# ---------------------------------------------------------------------------


def run_fairness_analysis(
    X_test_raw: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.30,
    save_dir=FIGURES_DIR,
) -> dict[str, pd.DataFrame]:
    """Run fairness analysis for age and dependents groups.

    Parameters
    ----------
    X_test_raw : pd.DataFrame
        Raw (un-engineered, un-scaled) test features so we can access
        'age' and 'NumberOfDependents' for grouping without using them
        as model inputs.
    y_true, y_pred, y_prob : arrays
        Predictions from the best model on the test set.
    threshold : float
        Risk threshold for selection rate computation.
    save_dir : Path

    Returns
    -------
    dict : attribute_name → pd.DataFrame of per-group metrics.
    """
    results = {}

    # --- Age groups ---
    if "age" in X_test_raw.columns:
        age_groups = create_age_groups(X_test_raw["age"])
        df_age = compute_group_metrics(
            y_true,
            y_pred,
            y_prob,
            groups=age_groups,
            group_name="Age Group",
            threshold=threshold,
        )
        results["age"] = df_age
        _plot_group_metrics(df_age, "Age Group", save_dir)
    else:
        logger.warning("'age' column not found in X_test_raw — skipping age fairness.")

    # --- Dependents groups ---
    if "NumberOfDependents" in X_test_raw.columns:
        dep_groups = create_dependent_groups(X_test_raw["NumberOfDependents"])
        df_dep = compute_group_metrics(
            y_true,
            y_pred,
            y_prob,
            groups=dep_groups,
            group_name="Dependents Group",
            threshold=threshold,
        )
        results["dependents"] = df_dep
        _plot_group_metrics(df_dep, "Dependents Group", save_dir)
    else:
        logger.warning("'NumberOfDependents' not found — skipping dependents fairness.")

    return results


def compute_fairness_summary(df_group: pd.DataFrame) -> dict[str, float | None]:
    """Compute aggregate disparity metrics across subgroups in a fairness table.

    Returns demographic parity difference, equal opportunity difference,
    FPR difference, and FNR difference.
    """
    if df_group is None or df_group.empty:
        return {}

    def _range(col: str) -> float | None:
        if col not in df_group.columns:
            return None
        vals = df_group[col].dropna()
        if len(vals) < 2:
            return 0.0
        return round(float(vals.max() - vals.min()), 4)

    sel_vals = (
        df_group["selection_rate"].dropna()
        if "selection_rate" in df_group.columns
        else pd.Series(dtype=float)
    )
    dp_ratio = (
        round(float(sel_vals.min() / sel_vals.max()), 4)
        if len(sel_vals) >= 2 and sel_vals.max() > 0
        else None
    )

    return {
        "demographic_parity_difference": _range("selection_rate"),
        "demographic_parity_ratio": dp_ratio,
        "equal_opportunity_difference": _range("recall (TPR)"),
        "fpr_difference": _range("FPR"),
        "fnr_difference": _range("FNR"),
    }


def run_age_ablation(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    primary_model,
    primary_pipeline,
    feature_names: list[str],
    threshold: float = 0.30,
    save_path=AGE_ABLATION_FILE,
) -> pd.DataFrame:
    """Compare primary model (with age) vs a variant trained WITHOUT age and credit_line_density."""
    from xgboost import XGBClassifier

    from src.evaluate import compute_ks_statistic, compute_metrics
    from src.preprocessing import build_preprocessing_pipeline

    age_cols = {"age", "credit_line_density"}
    no_age_feats = [f for f in feature_names if f not in age_cols]

    X_test_tf = primary_pipeline.transform(X_test[feature_names])
    y_prob_with = primary_model.predict_proba(X_test_tf)[:, 1]
    y_pred_with = (y_prob_with >= threshold).astype(int)

    pipe_no_age = build_preprocessing_pipeline(scale_features=True)
    X_train_no_age_tf = pipe_no_age.fit_transform(X_train[no_age_feats])
    X_test_no_age_tf = pipe_no_age.transform(X_test[no_age_feats])

    model_no_age = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        scale_pos_weight=1,
        eval_metric="logloss",
        random_state=RANDOM_SEED,
        verbosity=0,
    )
    model_no_age.fit(X_train_no_age_tf, y_train)
    y_prob_no = model_no_age.predict_proba(X_test_no_age_tf)[:, 1]
    y_pred_no = (y_prob_no >= threshold).astype(int)

    age_groups = create_age_groups(X_test["age"].reset_index(drop=True))
    rows = []
    for label, yp, ypr in [
        (f"With Age ({len(feature_names)} features)", y_pred_with, y_prob_with),
        (f"Without Age ({len(no_age_feats)} features)", y_pred_no, y_prob_no),
    ]:
        m = compute_metrics(label, y_test, yp, ypr, compute_ci=False)
        df_g = compute_group_metrics(
            y_test, yp, ypr, age_groups, "Age Group", threshold=threshold, n_bootstrap=50
        )
        summary = compute_fairness_summary(df_g)
        rows.append(
            {
                "Variant": label,
                "ROC_AUC": m["roc_auc"],
                "KS": round(compute_ks_statistic(y_test, ypr), 4),
                "Brier_Score": m["brier_score"],
                "DP_Diff": summary.get("demographic_parity_difference"),
                "DP_Ratio": summary.get("demographic_parity_ratio"),
                "EO_Diff": summary.get("equal_opportunity_difference"),
            }
        )

    df_ablation = pd.DataFrame(rows)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    df_ablation.to_csv(save_path, index=False)
    logger.info("Age ablation comparison saved: %s\n%s", save_path, df_ablation.to_string(index=False))
    return df_ablation


def run_fairlearn_mitigation(
    model,
    X_cal_tf: np.ndarray,
    y_cal: np.ndarray,
    age_groups_cal: pd.Series,
    X_test_tf: np.ndarray,
    y_test: np.ndarray,
    age_groups_test: pd.Series,
    threshold: float = 0.30,
    save_path=FAIRNESS_MITIGATION_FILE,
) -> pd.DataFrame:
    """Fit Fairlearn ThresholdOptimizer on calibration data ONLY and report before/after on test."""
    from fairlearn.postprocessing import ThresholdOptimizer

    try:
        from sklearn.frozen import FrozenEstimator

        est = FrozenEstimator(model)
        mitigator = ThresholdOptimizer(
            estimator=est,
            constraints="demographic_parity",
            predict_method="predict_proba",
            prefit=True,
        )
    except (ValueError, RuntimeError):
        mitigator = ThresholdOptimizer(
            estimator=model,
            constraints="demographic_parity",
            predict_method="predict_proba",
            prefit=True,
        )

    mitigator.fit(X_cal_tf, y_cal, sensitive_features=age_groups_cal.values)

    y_prob_test = model.predict_proba(X_test_tf)[:, 1]
    y_pred_before = (y_prob_test >= threshold).astype(int)
    y_pred_after = mitigator.predict(
        X_test_tf, sensitive_features=age_groups_test.values, random_state=RANDOM_SEED
    )

    df_before = compute_group_metrics(
        y_test,
        y_pred_before,
        y_prob_test,
        age_groups_test,
        "Age Group",
        threshold=threshold,
        n_bootstrap=50,
        use_y_pred_directly=True,
    )
    df_before.insert(0, "Stage", "Before Mitigation")
    sum_before = compute_fairness_summary(df_before)

    df_after = compute_group_metrics(
        y_test,
        y_pred_after,
        y_prob_test,
        age_groups_test,
        "Age Group",
        threshold=threshold,
        n_bootstrap=50,
        use_y_pred_directly=True,
    )
    df_after.insert(0, "Stage", "After ThresholdOptimizer")
    sum_after = compute_fairness_summary(df_after)

    df_before["DP_Diff"] = sum_before.get("demographic_parity_difference")
    df_before["DP_Ratio"] = sum_before.get("demographic_parity_ratio")
    df_before["EO_Diff"] = sum_before.get("equal_opportunity_difference")

    df_after["DP_Diff"] = sum_after.get("demographic_parity_difference")
    df_after["DP_Ratio"] = sum_after.get("demographic_parity_ratio")
    df_after["EO_Diff"] = sum_after.get("equal_opportunity_difference")

    df_out = pd.concat([df_before, df_after], ignore_index=True)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(save_path, index=False)
    logger.info("Fairlearn mitigation before/after saved: %s\n%s", save_path, df_out.to_string(index=False))
    return df_out


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------


def _plot_group_metrics(df: pd.DataFrame, group_col: str, save_dir) -> None:
    """Bar chart of key fairness metrics across groups."""
    save_dir = __import__("pathlib").Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    metric_cols = ["recall (TPR)", "FNR", "FPR", "selection_rate"]
    available = [c for c in metric_cols if c in df.columns]
    if not available:
        return

    fig, axes = plt.subplots(1, len(available), figsize=(4 * len(available), 5))
    if len(available) == 1:
        axes = [axes]

    for ax, metric in zip(axes, available, strict=False):
        sns.barplot(data=df, x=group_col, y=metric, ax=ax, palette="muted")
        ax.set_title(metric, fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(True, axis="y", alpha=0.3)

    plt.suptitle(f"Fairness Metrics by {group_col}", fontsize=13)
    plt.tight_layout()

    slug = group_col.lower().replace(" ", "_")
    fname = save_dir / f"fairness_{slug}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Fairness plot saved: %s", fname)
