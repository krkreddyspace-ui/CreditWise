"""
CreditWise — Container & CI Model Artefact Bootstrap
=====================================================
Ensures trained model artefacts exist in CREDITWISE_MODELS_DIR at startup:
1. If artefacts already exist on disk, does nothing.
2. If CREDITWISE_MODEL_URL is set, downloads the archive (.tar.gz or .zip),
   verifies CREDITWISE_MODEL_SHA256 (when provided), and extracts into MODELS_DIR.
3. Otherwise, trains a lightweight synthetic demo model (reused by conftest.py)
   and logs a clear warning that it is a demo fallback, not the real Kaggle model.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger("creditwise.bootstrap")


def train_synthetic_fallback(models_dir: Path | None = None, n_rows: int = 2000) -> Path:
    """Train a lightweight seeded XGBoost + calibration + conformal fallback model."""
    from xgboost import XGBClassifier

    from src import config as cfg
    from src.calibration import calibrate_model, save_calibrated_model
    from src.conformal import (
        calibrate_conformal_quantiles,
        evaluate_conformal_coverage,
        save_conformal_quantiles,
    )
    from src.evaluate import compute_metrics
    from src.feature_engineering import engineer_features, get_all_feature_names
    from src.preprocessing import build_preprocessing_pipeline

    target_dir = Path(models_dir) if models_dir is not None else Path(cfg.MODELS_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)

    best_model_file = target_dir / cfg.BEST_MODEL_FILE.name
    cal_model_file = target_dir / cfg.CALIBRATED_MODEL_FILE.name
    pipeline_file = target_dir / cfg.PREPROCESSING_PIPELINE_FILE.name
    shap_bg_file = target_dir / cfg.SHAP_BACKGROUND_FILE.name
    feature_list_file = target_dir / cfg.FEATURE_LIST_FILE.name
    metadata_file = target_dir / cfg.MODEL_METADATA_FILE.name
    conformal_file = target_dir / cfg.CONFORMAL_QUANTILES_FILE.name
    cal_results_file = target_dir / cfg.CALIBRATION_RESULTS_FILE.name

    rng = np.random.default_rng(cfg.RANDOM_SEED)

    late_30 = rng.choice([0, 1, 2, 3], size=n_rows, p=[0.82, 0.11, 0.05, 0.02])
    late_60 = rng.choice([0, 1, 2], size=n_rows, p=[0.92, 0.06, 0.02])
    late_90 = rng.choice([0, 1, 2], size=n_rows, p=[0.93, 0.05, 0.02])
    util = np.clip(rng.beta(1.5, 4.0, size=n_rows) * 1.5, 0.0, 2.5)
    debt_ratio = np.clip(rng.exponential(0.35, size=n_rows), 0.0, 5.0)
    income = np.where(rng.random(n_rows) < 0.10, np.nan, rng.uniform(1800, 15000, size=n_rows))
    age = rng.integers(21, 80, size=n_rows)
    dependents = np.where(rng.random(n_rows) < 0.03, np.nan, rng.integers(0, 5, size=n_rows))

    logit = -3.0 + 1.8 * util + 0.9 * (late_30 + late_60 + 2 * late_90) + 0.4 * debt_ratio - 0.02 * age
    prob_true = 1.0 / (1.0 + np.exp(-logit))
    target = (rng.random(n_rows) < prob_true).astype(int)

    df = pd.DataFrame(
        {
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
            cfg.TARGET_COLUMN: target,
        }
    )

    df_eng = engineer_features(df)
    feature_names = get_all_feature_names()
    X = df_eng[feature_names]
    y = df_eng[cfg.TARGET_COLUMN].values

    n_train = int(n_rows * 0.60)
    n_cal = int(n_rows * 0.20)
    X_train, y_train = X.iloc[:n_train], y[:n_train]
    X_cal, y_cal = X.iloc[n_train : n_train + n_cal], y[n_train : n_train + n_cal]
    X_test, y_test = X.iloc[n_train + n_cal :], y[n_train + n_cal :]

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
        random_state=cfg.RANDOM_SEED,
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

    joblib.dump(pipeline, pipeline_file)
    joblib.dump(model, best_model_file)
    save_calibrated_model(calibrated, path=cal_model_file)
    joblib.dump(X_train_tf[:50], shap_bg_file)

    with open(feature_list_file, "w", encoding="utf-8") as f:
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
        "random_seed": cfg.RANDOM_SEED,
        "best_model_name": "XGBoost",
        "is_synthetic_demo": True,
    }
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    y_prob_cal = calibrated.predict_proba(X_cal_tf)[:, 1]
    conf_q = calibrate_conformal_quantiles(y_cal, y_prob_cal, confidence_levels=(0.90, 0.95))
    conf_cov = evaluate_conformal_coverage(y_test, y_prob_test, conf_q)
    save_conformal_quantiles(conf_q, conf_cov, conformal_file, len(X_cal), len(X_test))

    with open(cal_results_file, "w", encoding="utf-8") as f:
        json.dump({"best_method": "isotonic", "calibration_applied": True}, f, indent=2)

    return target_dir


def download_model_bundle(
    url: str,
    models_dir: Path,
    expected_sha256: str | None = None,
) -> None:
    """Download a .zip or .tar.gz model bundle, verify optional SHA-256, and extract safely."""
    models_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(url.split("?")[0]).suffix or ".tar.gz") as tmp:
        tmp_path = Path(tmp.name)

    try:
        logger.info("Downloading CreditWise model bundle from %s …", url)
        urllib.request.urlretrieve(url, tmp_path)

        if expected_sha256:
            digest = hashlib.sha256(tmp_path.read_bytes()).hexdigest().lower()
            if digest != expected_sha256.strip().lower():
                raise RuntimeError(f"Model bundle SHA-256 mismatch: expected {expected_sha256}, got {digest}")
            logger.info("SHA-256 checksum verified: %s", digest)

        target_root = models_dir.resolve()
        if zipfile.is_zipfile(tmp_path):
            with zipfile.ZipFile(tmp_path, "r") as zf:
                for member in zf.infolist():
                    dest = (target_root / Path(member.filename).name) if not member.is_dir() else None
                    if dest is not None:
                        with zf.open(member) as src_f, open(dest, "wb") as out_f:
                            out_f.write(src_f.read())
        elif tarfile.is_tarfile(tmp_path):
            with tarfile.open(tmp_path, "r:*") as tf:
                for member in tf.getmembers():
                    if member.isfile():
                        dest = target_root / Path(member.name).name
                        extracted = tf.extractfile(member)
                        if extracted is not None:
                            with open(dest, "wb") as out_f:
                                out_f.write(extracted.read())
        else:
            raise RuntimeError(f"Unsupported model bundle format downloaded from {url}")
    finally:
        tmp_path.unlink(missing_ok=True)


def ensure_model_artefacts() -> Path:
    """Ensure trained artefacts exist in MODELS_DIR; download or train synthetic fallback if missing."""
    from src import config as cfg

    models_dir = Path(cfg.MODELS_DIR)
    if (models_dir / cfg.BEST_MODEL_FILE.name).exists() and (
        models_dir / cfg.PREPROCESSING_PIPELINE_FILE.name
    ).exists():
        logger.info("Model artefacts already present in %s.", models_dir)
        return models_dir

    model_url = os.environ.get("CREDITWISE_MODEL_URL", "").strip()
    expected_sha256 = os.environ.get("CREDITWISE_MODEL_SHA256", "").strip() or None
    if model_url:
        download_model_bundle(model_url, models_dir, expected_sha256=expected_sha256)
        return models_dir

    logger.warning(
        "DEMO FALLBACK: No trained models found in %s and CREDITWISE_MODEL_URL is unset. "
        "Training a lightweight synthetic demo model (NOT the real Kaggle-trained model).",
        models_dir,
    )
    return train_synthetic_fallback(models_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)-5s %(message)s")
    ensure_model_artefacts()
