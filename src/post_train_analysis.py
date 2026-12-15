"""
CreditWise — Post-Training Analysis
=====================================
Generates SHAP global explanations, probability calibration, and fairness
analysis for the best model selected by train.py.

Run AFTER src/train.py has completed successfully.

Usage:
    python -m src.post_train_analysis
"""

import json
import logging
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    BEST_MODEL_FILE, CALIBRATED_MODEL_FILE, CALIBRATION_RESULTS_FILE,
    CALIBRATION_SIZE, FAIRNESS_SUMMARY_FILE,
    FEATURE_LIST_FILE, FIGURES_DIR, MODEL_METADATA_FILE,
    PREPROCESSING_PIPELINE_FILE, RANDOM_SEED, RESULTS_DIR, TARGET_COLUMN, TEST_SIZE,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


def run_post_train_analysis() -> None:
    import joblib
    from sklearn.model_selection import train_test_split

    from src.calibration import compare_calibration_methods, save_calibrated_model
    from src.data_loader import clean_raw_data, load_raw_data
    from src.explainability import (
        build_explainer, compute_shap_values,
        global_feature_importance, plot_shap_bar_importance, plot_shap_summary,
    )
    from src.fairness import compute_fairness_summary, run_fairness_analysis
    from src.feature_engineering import engineer_features, get_all_feature_names

    # -----------------------------------------------------------------------
    # 1. Reload data with exact same Train / Calibration / Test split
    # -----------------------------------------------------------------------
    logger.info("Reloading data …")
    df = clean_raw_data(load_raw_data())
    df_eng = engineer_features(df)
    feature_names = get_all_feature_names()

    X = df_eng[feature_names]
    y = df_eng[TARGET_COLUMN]

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_train_full, y_train_full,
        test_size=CALIBRATION_SIZE, random_state=RANDOM_SEED, stratify=y_train_full,
    )

    pipeline = joblib.load(PREPROCESSING_PIPELINE_FILE)
    model    = joblib.load(BEST_MODEL_FILE)

    X_train_tf = pipeline.transform(X_train)
    X_cal_tf   = pipeline.transform(X_cal)
    X_test_tf  = pipeline.transform(X_test)

    with open(MODEL_METADATA_FILE) as f:
        meta = json.load(f)
    model_name = meta.get("best_model_name", "Best Model")
    logger.info(
        "Best model: %s | Cal rows: %d | Test rows: %d",
        model_name, len(X_cal), len(X_test),
    )

    # -----------------------------------------------------------------------
    # 2. Probability Calibration (fit on X_cal, evaluate on isolated X_test)
    # -----------------------------------------------------------------------
    logger.info("Comparing Platt scaling (sigmoid) vs Isotonic Regression on calibration split …")
    final_model, cal_results = compare_calibration_methods(
        model, X_cal_tf, y_cal.values, X_test_tf, y_test.values, model_name=model_name
    )
    cal_results["cal_sample_size"] = len(X_cal)
    cal_results["test_sample_size"] = len(X_test)

    if cal_results["calibration_applied"]:
        save_calibrated_model(final_model)
        logger.info("Calibrated model saved (%s, Brier improved by %.4f).",
                    cal_results["best_method"], cal_results["improvement"])
    else:
        logger.info("Calibration did not improve Brier score — raw model probabilities retained.")

    CALIBRATION_RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CALIBRATION_RESULTS_FILE, "w") as f:
        json.dump(cal_results, f, indent=2, default=str)

    # Use final model (calibrated if applied, else raw) for downstream fairness
    y_prob_test = final_model.predict_proba(X_test_tf)[:, 1]
    y_pred_test = (y_prob_test >= 0.5).astype(int)

    # -----------------------------------------------------------------------
    # 4. SHAP Global Explainability
    # -----------------------------------------------------------------------
    logger.info("Building SHAP explainer …")
    np.random.seed(RANDOM_SEED)
    n_shap = min(3000, len(X_test_tf))
    idx = np.random.choice(len(X_test_tf), size=n_shap, replace=False)
    X_shap = X_test_tf[idx]

    explainer   = build_explainer(model, X_train_tf, feature_names, model_name=model_name)
    shap_values = compute_shap_values(explainer, X_shap, model_name=model_name)

    importance_df = global_feature_importance(shap_values, feature_names)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    imp_out = RESULTS_DIR / "shap_importance.csv"
    importance_df.to_csv(imp_out, index=False)
    logger.info("Top 10 SHAP features:\n%s", importance_df.head(10).to_string(index=False))

    plot_shap_bar_importance(shap_values, feature_names, model_name=model_name)
    plot_shap_summary(shap_values, X_shap, feature_names, model_name=model_name)

    # -----------------------------------------------------------------------
    # 5. Fairness Analysis
    # -----------------------------------------------------------------------
    logger.info("Running fairness analysis …")
    X_test_raw = X_test.reset_index(drop=True)
    fairness = run_fairness_analysis(
        X_test_raw, y_test.values, y_pred_test, y_prob_test
    )
    fairness_summary = {}
    for attr, df_f in fairness.items():
        out = RESULTS_DIR / f"fairness_{attr}.csv"
        df_f.to_csv(out, index=False)
        fairness_summary[attr] = compute_fairness_summary(df_f)
        logger.info("Fairness (%s):\n%s", attr, df_f.to_string())
        logger.info("Fairness summary (%s): %s", attr, fairness_summary[attr])

    with open(FAIRNESS_SUMMARY_FILE, "w") as f:
        json.dump(fairness_summary, f, indent=2)

    logger.info("Post-training analysis complete.")


if __name__ == "__main__":
    run_post_train_analysis()
