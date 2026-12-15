"""
pytest configuration for CreditWise tests.
Adds the project root to sys.path and provisions a session-scoped temporary
models directory with synthetic trained artefacts so tests run cleanly in CI
without requiring Kaggle data or pre-trained model binaries.
"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

# Ensure project root is on the path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_TEMP_MODELS_DIR: Path | None = None


def pytest_configure(config) -> None:
    """Point CREDITWISE_MODELS_DIR to a fresh temp directory before test collection."""
    global _TEMP_MODELS_DIR
    if "CREDITWISE_MODELS_DIR" not in os.environ:
        _TEMP_MODELS_DIR = Path(tempfile.mkdtemp(prefix="creditwise_test_models_"))
        os.environ["CREDITWISE_MODELS_DIR"] = str(_TEMP_MODELS_DIR)


def pytest_unconfigure(config) -> None:
    """Clean up the temporary models directory after the test session."""
    if _TEMP_MODELS_DIR is not None and _TEMP_MODELS_DIR.exists():
        shutil.rmtree(_TEMP_MODELS_DIR, ignore_errors=True)


@pytest.fixture(scope="session", autouse=True)
def synthetic_model_artefacts():
    """Train a lightweight seeded model on ~2,000 synthetic rows into CREDITWISE_MODELS_DIR."""
    from xgboost import XGBClassifier

    from src.calibration import calibrate_model, save_calibrated_model
    from src.config import (
        BEST_MODEL_FILE,
        CALIBRATED_MODEL_FILE,
        CALIBRATION_RESULTS_FILE,
        CONFORMAL_QUANTILES_FILE,
        FEATURE_LIST_FILE,
        MODEL_METADATA_FILE,
        MODELS_DIR,
        PREPROCESSING_PIPELINE_FILE,
        RANDOM_SEED,
        SHAP_BACKGROUND_FILE,
        TARGET_COLUMN,
    )
    from src.evaluate import compute_metrics
    from src.feature_engineering import engineer_features, get_all_feature_names
    from src.preprocessing import build_preprocessing_pipeline

    if BEST_MODEL_FILE.exists() and PREPROCESSING_PIPELINE_FILE.exists():
        yield MODELS_DIR
        return

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)
    n_rows = 2000

    # Generate synthetic dataset matching Give Me Some Credit schema
    late_30 = rng.choice([0, 1, 2, 3], size=n_rows, p=[0.82, 0.11, 0.05, 0.02])
    late_60 = rng.choice([0, 1, 2], size=n_rows, p=[0.92, 0.06, 0.02])
    late_90 = rng.choice([0, 1, 2], size=n_rows, p=[0.93, 0.05, 0.02])
    util = np.clip(rng.beta(1.5, 4.0, size=n_rows) * 1.5, 0.0, 2.5)
    debt_ratio = np.clip(rng.exponential(0.35, size=n_rows), 0.0, 5.0)
    income = np.where(rng.random(n_rows) < 0.10, np.nan, rng.uniform(1800, 15000, size=n_rows))
    age = rng.integers(21, 80, size=n_rows)
    dependents = np.where(rng.random(n_rows) < 0.03, np.nan, rng.integers(0, 5, size=n_rows))

    # Realistic delinquency signal so model & counterfactuals behave sensibly
    logit = -3.0 + 1.8 * util + 0.9 * (late_30 + late_60 + 2 * late_90) + 0.4 * debt_ratio - 0.02 * age
    prob_true = 1.0 / (1.0 + np.exp(-logit))
    target = (rng.random(n_rows) < prob_true).astype(int)

    df = pd.DataFrame({
        "RevolvingUtilizationOfUnsecuredLines": util,
        "age": age,
        "NumberOfTime30-59DaysPastDueNotWorse": late_30,
        "DebtRatio": debt_ratio,
        "MonthlyIncome": income,
        "NumberOfOpenCreditLinesAndLoans": rng.integers(1, 20, size=n_rows),
        "NumberOfTimes90DaysLate": late_90,
        "NumberRealEstateLoansOrLines": rng.integers(0, 4, size=n_rows),
        "NumberOfTime60-89DaysPastDueNotWorse": late_60,
        "NumberOfDependents": dependents,
        TARGET_COLUMN: target,
    })

    df_eng = engineer_features(df)
    feature_names = get_all_feature_names()
    X = df_eng[feature_names]
    y = df_eng[TARGET_COLUMN].values

    # Train / cal / test split (60 / 20 / 20)
    X_train, y_train = X.iloc[:1200], y[:1200]
    X_cal, y_cal = X.iloc[1200:1600], y[1200:1600]
    X_test, y_test = X.iloc[1600:], y[1600:]

    pipeline = build_preprocessing_pipeline(scale_features=True)
    X_train_tf = pipeline.fit_transform(X_train)
    X_cal_tf = pipeline.transform(X_cal)
    X_test_tf = pipeline.transform(X_test)

    model = XGBClassifier(
        n_estimators=30,
        max_depth=3,
        learning_rate=0.1,
        scale_pos_weight=5,
        eval_metric="logloss",
        random_state=RANDOM_SEED,
        verbosity=0,
    )
    model.fit(X_train_tf, y_train)

    calibrated = calibrate_model(model, X_cal_tf, y_cal, method="isotonic")

    y_pred_test = model.predict(X_test_tf)
    y_prob_test = model.predict_proba(X_test_tf)[:, 1]
    xgb_metrics = compute_metrics("XGBoost", y_test, y_pred_test, y_prob_test)

    all_metrics = [
        xgb_metrics,
        {**xgb_metrics, "model": "LightGBM"},
        {**xgb_metrics, "model": "Logistic Regression"},
        {**xgb_metrics, "model": "Random Forest"},
    ]

    joblib.dump(pipeline, PREPROCESSING_PIPELINE_FILE)
    joblib.dump(model, BEST_MODEL_FILE)
    save_calibrated_model(calibrated, path=CALIBRATED_MODEL_FILE)
    joblib.dump(X_train_tf[:50], SHAP_BACKGROUND_FILE)

    with open(FEATURE_LIST_FILE, "w") as f:
        json.dump(feature_names, f, indent=2)

    metadata = {
        "all_metrics": all_metrics,
        "roc_auc": xgb_metrics["roc_auc"],
        "pr_auc": xgb_metrics["pr_auc"],
        "log_loss": xgb_metrics["log_loss"],
        "brier_score": xgb_metrics["brier_score"],
        "dataset_size": n_rows,
        "train_set_size": len(X_train),
        "cal_set_size": len(X_cal),
        "test_set_size": len(X_test),
        "n_features": len(feature_names),
        "random_seed": RANDOM_SEED,
        "best_model_name": "XGBoost",
    }
    with open(MODEL_METADATA_FILE, "w") as f:
        json.dump(metadata, f, indent=2)

    from src.conformal import calibrate_conformal_quantiles, evaluate_conformal_coverage, save_conformal_quantiles

    y_prob_cal = calibrated.predict_proba(X_cal_tf)[:, 1]
    conf_q = calibrate_conformal_quantiles(y_cal, y_prob_cal, confidence_levels=(0.90, 0.95))
    conf_cov = evaluate_conformal_coverage(y_test, y_prob_test, conf_q)
    save_conformal_quantiles(conf_q, conf_cov, CONFORMAL_QUANTILES_FILE, len(X_cal), len(X_test))

    with open(CALIBRATION_RESULTS_FILE, "w") as f:
        json.dump({"best_method": "isotonic", "calibration_applied": True}, f, indent=2)

    # Clear module caches so tests load from this temp directory
    from src import api, predict
    predict._artefact_cache.clear()
    api._artefacts_cache.clear()

    yield MODELS_DIR
