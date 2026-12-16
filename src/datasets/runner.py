"""
CreditWise — Dataset-Agnostic Training, Calibration & Fairness Runner
=====================================================================
Runs the exact same leak-free protocol on any registered DatasetConfig
(Give Me Some Credit or UCI Statlog German Credit).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import make_pipeline

from src.calibration import compare_calibration_methods
from src.config import CALIBRATION_SIZE, FIGURES_DIR, RANDOM_SEED, RESULTS_DIR, TEST_SIZE
from src.datasets import get_dataset_config
from src.datasets.german_credit import extract_german_sex_group
from src.evaluate import build_comparison_table, compute_metrics
from src.fairness import compute_fairness_summary, compute_group_metrics, run_fairness_analysis
from src.registry import compute_dataset_hash

logger = logging.getLogger(__name__)


def run_dataset_pipeline(
    dataset_name: str = "german_credit",
    data_path: Path | None = None,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Run CV selection, isolated test evaluation, calibration, and fairness on a DatasetConfig."""
    from src.train import get_baseline_models, select_best_model_by_cv

    cfg = get_dataset_config(dataset_name)
    df = cfg.loader_fn(data_path)
    dataset_hash = compute_dataset_hash(df)

    X = df[cfg.feature_columns].copy()
    y = df[cfg.target_column].astype(int)

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_train_full,
        y_train_full,
        test_size=CALIBRATION_SIZE,
        random_state=RANDOM_SEED,
        stratify=y_train_full,
    )

    preprocessor = cfg.preprocessor_fn()
    X_train_tf = np.asarray(preprocessor.fit_transform(X_train))
    X_cal_tf = np.asarray(preprocessor.transform(X_cal))
    X_test_tf = np.asarray(preprocessor.transform(X_test))

    if cfg.cv_repeats > 1:
        cv = RepeatedStratifiedKFold(
            n_splits=cfg.cv_folds, n_repeats=cfg.cv_repeats, random_state=RANDOM_SEED
        )
    else:
        cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=RANDOM_SEED)

    models = get_baseline_models()
    cv_results: dict[str, dict[str, float]] = {}
    for name, est in models.items():
        scores = cross_val_score(
            make_pipeline(cfg.preprocessor_fn(), est),
            X_train,
            y_train.values,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
        )
        cv_results[name] = {
            "mean": round(float(scores.mean()), 4),
            "std": round(float(scores.std()), 4),
        }
        logger.info("[%s] %s CV ROC-AUC = %.4f ± %.4f", cfg.name, name, scores.mean(), scores.std())

    best_name = select_best_model_by_cv(cv_results)
    logger.info("[%s] Champion selected by CV only: %s", cfg.name, best_name)

    all_metrics = []
    for name, est in models.items():
        est.fit(X_train_tf, y_train.values)
        y_pred = est.predict(X_test_tf)
        y_prob = est.predict_proba(X_test_tf)[:, 1]
        m = compute_metrics(name, y_test.values, y_pred, y_prob, compute_ci=True)
        m["cv_roc_auc_mean"] = cv_results[name]["mean"]
        m["cv_roc_auc_std"] = cv_results[name]["std"]
        all_metrics.append(m)

    comp_df = build_comparison_table(all_metrics)
    results_dir.mkdir(parents=True, exist_ok=True)
    comp_path = results_dir / f"{cfg.name}_comparison.csv"
    comp_df.to_csv(comp_path, index=False)

    best_model = models[best_name]
    best_cal, cal_report = compare_calibration_methods(
        best_model,
        X_cal_tf,
        y_cal.values,
        X_test_tf,
        y_test.values,
        model_name=f"{cfg.name}-{best_name}",
        save_dir=figures_dir,
    )
    cal_df = pd.DataFrame([cal_report])
    cal_df.to_csv(results_dir / f"{cfg.name}_calibration.csv", index=False)

    y_prob_test = best_cal.predict_proba(X_test_tf)[:, 1]
    y_pred_test = (y_prob_test >= 0.30).astype(int)

    fairness_out = run_fairness_analysis(
        X_test, y_test.values, y_pred_test, y_prob_test, threshold=0.30, save_dir=figures_dir
    )
    fairness_rows = []
    for attr_key, df_g in fairness_out.items():
        summ = compute_fairness_summary(df_g)
        fairness_rows.append({"attribute": attr_key, **summ})

    if "personal_status_sex" in X_test.columns:
        sex_groups = extract_german_sex_group(X_test["personal_status_sex"])
        df_sex = compute_group_metrics(
            y_test.values, y_pred_test, y_prob_test, sex_groups, "Sex_Marital_Code", threshold=0.30
        )
        if not df_sex.empty:
            fairness_rows.append({"attribute": "personal_status_sex", **compute_fairness_summary(df_sex)})

    pd.DataFrame(fairness_rows).to_csv(results_dir / f"{cfg.name}_fairness.csv", index=False)
    best_metrics = next(m for m in all_metrics if m["model"] == best_name)
    return {
        "dataset": cfg.name,
        "dataset_hash": dataset_hash,
        "n_rows": len(df),
        "n_features_transformed": X_train_tf.shape[1],
        "best_model_name": best_name,
        "best_metrics": best_metrics,
        "calibration_report": cal_report,
        "fairness": fairness_rows,
        "comparison_df": comp_df,
    }
