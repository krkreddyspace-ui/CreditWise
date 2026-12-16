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

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

from src.config import (
    BEST_MODEL_FILE,
    CALIBRATED_MODEL_FILE,
    CALIBRATION_COMPARISON_CSV,
    CALIBRATION_RESULTS_FILE,
    CALIBRATION_SIZE,
    CONFORMAL_QUANTILES_FILE,
    FAIRNESS_SUMMARY_FILE,
    MODEL_METADATA_FILE,
    MODELS_DIR,
    PREPROCESSING_PIPELINE_FILE,
    RANDOM_SEED,
    REFERENCE_STATS_FILE,
    RESULTS_DIR,
    RISK_THRESHOLDS,
    TARGET_COLUMN,
    TEST_SIZE,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


def run_post_train_analysis() -> None:
    import joblib
    from sklearn.model_selection import train_test_split

    from src.calibration import compare_calibration_methods, save_calibrated_model
    from src.conformal import (
        calibrate_conformal_quantiles,
        evaluate_conformal_coverage,
        save_conformal_quantiles,
    )
    from src.data_loader import clean_raw_data, load_raw_data
    from src.decision import compare_thresholds_on_test, optimize_decision_thresholds
    from src.explainability import (
        build_explainer,
        compute_shap_values,
        global_feature_importance,
        plot_shap_bar_importance,
        plot_shap_summary,
    )
    from src.fairness import (
        compute_fairness_summary,
        create_age_groups,
        run_age_ablation,
        run_fairlearn_mitigation,
        run_fairness_analysis,
    )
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
        X_train_full,
        y_train_full,
        test_size=CALIBRATION_SIZE,
        random_state=RANDOM_SEED,
        stratify=y_train_full,
    )

    # Freeze the probability predictor before scoring the conformal holdout.
    X_cal, X_conf, y_cal, y_conf = train_test_split(
        X_cal, y_cal, test_size=0.5, random_state=RANDOM_SEED, stratify=y_cal
    )
    pipeline = joblib.load(PREPROCESSING_PIPELINE_FILE)
    model = joblib.load(BEST_MODEL_FILE)

    X_train_tf = pipeline.transform(X_train)
    X_cal_tf = pipeline.transform(X_cal)
    X_test_tf = pipeline.transform(X_test)

    with open(MODEL_METADATA_FILE) as f:
        meta = json.load(f)
    model_name = meta.get("best_model_name", "Best Model")
    logger.info(
        "Best model: %s | Cal rows: %d | Test rows: %d",
        model_name,
        len(X_cal),
        len(X_test),
    )

    # -----------------------------------------------------------------------
    # 2. Apples-to-Apples Probability Calibration (fit on X_cal, eval on X_test)
    # -----------------------------------------------------------------------
    all_models_path = MODELS_DIR / "all_models.joblib"
    all_models = joblib.load(all_models_path) if all_models_path.exists() else {model_name: model}

    logger.info(
        "Comparing Platt scaling (sigmoid) vs Isotonic Regression across all models on calibration split …"
    )
    cal_rows = []
    final_model = model
    cal_results = {}

    for m_name, m_est in all_models.items():
        m_final, m_res = compare_calibration_methods(
            m_est, X_cal_tf, y_cal.values, X_test_tf, y_test.values, model_name=m_name
        )
        cal_rows.append(
            {
                "Model": m_name,
                "Selected_Method": m_res["best_method"],
                "Brier_Raw": m_res["brier_raw"],
                "Brier_Platt": m_res["brier_sigmoid"],
                "Brier_Isotonic": m_res["brier_isotonic"],
                "LogLoss_Raw": m_res["log_loss_raw"],
                "LogLoss_Platt": m_res["log_loss_sigmoid"],
                "LogLoss_Isotonic": m_res["log_loss_isotonic"],
                "Calibration_Applied": m_res["calibration_applied"],
            }
        )
        if m_name == model_name:
            final_model = m_final
            cal_results = m_res

    # Re-render calibration_comparison.png specifically for the champion model
    final_model, cal_results = compare_calibration_methods(
        model, X_cal_tf, y_cal.values, X_test_tf, y_test.values, model_name=model_name
    )
    cal_results["cal_sample_size"] = len(X_cal)
    cal_results["test_sample_size"] = len(X_test)

    df_cal_comp = pd.DataFrame(cal_rows)
    CALIBRATION_COMPARISON_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_cal_comp.to_csv(CALIBRATION_COMPARISON_CSV, index=False)
    logger.info(
        "Apples-to-apples calibration comparison saved: %s\n%s",
        CALIBRATION_COMPARISON_CSV,
        df_cal_comp.to_string(index=False),
    )

    if cal_results["calibration_applied"]:
        save_calibrated_model(final_model, path=CALIBRATED_MODEL_FILE)
        logger.info(
            "Calibrated model saved (%s, CV Brier gain %.4f).",
            cal_results["best_method"],
            cal_results["cv_brier_gain"],
        )
    else:
        if CALIBRATED_MODEL_FILE.exists():
            CALIBRATED_MODEL_FILE.unlink()
        logger.info("Calibration did not improve Brier score — raw model probabilities retained.")

    CALIBRATION_RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CALIBRATION_RESULTS_FILE, "w") as f:
        json.dump(cal_results, f, indent=2, default=str)

    # -----------------------------------------------------------------------
    # 3. Cost-Based Decision Thresholds & Split-Conformal (on X_cal, eval on X_test)
    # -----------------------------------------------------------------------
    y_prob_cal = final_model.predict_proba(X_cal_tf)[:, 1]
    opt_ta, opt_td, _ = optimize_decision_thresholds(y_cal.values, y_prob_cal)
    y_prob_test = final_model.predict_proba(X_test_tf)[:, 1]
    compare_thresholds_on_test(y_test.values, y_prob_test, opt_ta, opt_td)

    y_prob_conf = final_model.predict_proba(pipeline.transform(X_conf))[:, 1]
    conf_quantiles = calibrate_conformal_quantiles(y_conf.values, y_prob_conf)
    conf_coverage = evaluate_conformal_coverage(y_test.values, y_prob_test, conf_quantiles)
    save_conformal_quantiles(
        conf_quantiles,
        conf_coverage,
        CONFORMAL_QUANTILES_FILE,
        cal_sample_size=len(X_conf),
        test_sample_size=len(X_test),
    )
    logger.info("Split-conformal quantiles: %s | Test coverage: %s", conf_quantiles, conf_coverage)

    # Use ONE consistent decision threshold across all fairness metrics
    consistent_thresh = float(RISK_THRESHOLDS["low_max"])
    y_pred_test = (y_prob_test >= consistent_thresh).astype(int)

    # -----------------------------------------------------------------------
    # 4. SHAP Global Explainability
    # -----------------------------------------------------------------------
    logger.info("Building SHAP explainer …")
    np.random.seed(RANDOM_SEED)
    n_shap = min(3000, len(X_test_tf))
    idx = np.random.choice(len(X_test_tf), size=n_shap, replace=False)
    X_shap = X_test_tf[idx]

    explainer = build_explainer(model, X_train_tf, feature_names, model_name=model_name)
    shap_values = compute_shap_values(explainer, X_shap, model_name=model_name)

    importance_df = global_feature_importance(shap_values, feature_names)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    imp_out = RESULTS_DIR / "shap_importance.csv"
    importance_df.to_csv(imp_out, index=False)
    logger.info("Top 10 SHAP features:\n%s", importance_df.head(10).to_string(index=False))

    plot_shap_bar_importance(shap_values, feature_names, model_name=model_name)
    plot_shap_summary(shap_values, X_shap, feature_names, model_name=model_name)

    # -----------------------------------------------------------------------
    # 5. Fairness Analysis, Age Ablation & Fairlearn Mitigation
    # -----------------------------------------------------------------------
    logger.info("Running fairness analysis (threshold=%.2f) …", consistent_thresh)
    X_test_raw = X_test.reset_index(drop=True)
    fairness = run_fairness_analysis(
        X_test_raw, y_test.values, y_pred_test, y_prob_test, threshold=consistent_thresh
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

    logger.info("Running age ablation (with vs without age & credit_line_density) …")
    run_age_ablation(
        X_train,
        y_train.values,
        X_test,
        y_test.values,
        final_model,
        pipeline,
        feature_names,
        threshold=consistent_thresh,
    )

    logger.info("Running Fairlearn ThresholdOptimizer mitigation (fit on X_cal, eval on X_test) …")
    age_cal = create_age_groups(X_cal["age"].reset_index(drop=True))
    age_test = create_age_groups(X_test_raw["age"])
    run_fairlearn_mitigation(
        final_model,
        X_cal_tf,
        y_cal.values,
        age_cal,
        X_test_tf,
        y_test.values,
        age_test,
        threshold=consistent_thresh,
    )

    if meta.get("model_version"):
        from src.monitoring import save_reference

        save_reference(X_train, final_model.predict_proba(X_train_tf)[:, 1], REFERENCE_STATS_FILE)
        from shutil import copyfile

        from src.registry import get_champion_pointer, promote_version, register_model_version

        version = meta["model_version"]
        version_dir = register_model_version(
            version=version,
            model=model,
            calibrated_model=final_model if cal_results["calibration_applied"] else None,
            pipeline=pipeline,
            feature_names=feature_names,
            metadata=meta,
            metrics=meta.get("all_metrics", []),
            make_champion=False,
        )
        for report in (CALIBRATION_RESULTS_FILE, CONFORMAL_QUANTILES_FILE, REFERENCE_STATS_FILE):
            copyfile(report, version_dir / report.name)
        current = (get_champion_pointer() or {}).get("champion_version")
        if current in (None, version, f"{version}-raw"):
            promote_version(version)

    logger.info("Post-training analysis complete.")


if __name__ == "__main__":
    run_post_train_analysis()
