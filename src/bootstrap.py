"""
CreditWise — Container & CI Model Artefact Bootstrap
=====================================================
Ensures trained model artefacts exist in CREDITWISE_MODELS_DIR at startup:
1. If required artefacts already exist on disk, verifies integrity/compatibility.
2. If CREDITWISE_MODEL_URL is set, downloads the archive (.tar.gz or .zip),
   verifies CREDITWISE_MODEL_SHA256, extracts safely, and verifies.
3. In development/testing (CREDITWISE_ENV != 'production'), falls back to a
   lightweight synthetic demo model if no actual artefacts exist.
4. In production (CREDITWISE_ENV == 'production'), fails loudly if actual trained
   artefacts are missing or only synthetic demo artefacts are present.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger("creditwise.bootstrap")

REQUIRED_ARTEFACTS = (
    "best_model.joblib",
    "preprocessing_pipeline.joblib",
    "feature_list.json",
    "model_metadata.json",
)

OPTIONAL_ARTEFACTS = (
    "calibrated_model.joblib",
    "reference_distribution.json",
    "scorecard.joblib",
    "monotonic_xgboost.joblib",
    "calibration_results.json",
    "conformal_quantiles.json",
    "risk_thresholds.json",
)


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

    # Reserve independent observations for conformal residuals.
    split = n_cal // 2
    calibrated = calibrate_model(model, X_cal_tf[:split], y_cal[:split], method="isotonic")

    y_pred_test = calibrated.predict(X_test_tf)
    y_prob_test = calibrated.predict_proba(X_test_tf)[:, 1]
    xgb_metrics = compute_metrics("XGBoost", y_test, y_pred_test, y_prob_test)

    all_metrics = [xgb_metrics]

    joblib.dump(pipeline, pipeline_file)
    joblib.dump(model, best_model_file)
    save_calibrated_model(calibrated, path=cal_model_file)
    joblib.dump(X_train_tf.mean(axis=0, keepdims=True), shap_bg_file)
    from src.monitoring import save_reference

    save_reference(
        X_train, calibrated.predict_proba(X_train_tf)[:, 1], target_dir / cfg.REFERENCE_STATS_FILE.name
    )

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
        "cal_set_size": split,
        "conformal_set_size": n_cal - split,
        "test_set_size": len(X_test),
        "n_features": len(feature_names),
        "random_seed": cfg.RANDOM_SEED,
        "best_model_name": "XGBoost",
        "is_synthetic_demo": True,
    }
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    y_prob_cal = calibrated.predict_proba(X_cal_tf[split:])[:, 1]
    conf_q = calibrate_conformal_quantiles(y_cal[split:], y_prob_cal, confidence_levels=(0.90, 0.95))
    conf_cov = evaluate_conformal_coverage(y_test, y_prob_test, conf_q)
    save_conformal_quantiles(conf_q, conf_cov, conformal_file, n_cal - split, len(X_test))

    with open(cal_results_file, "w", encoding="utf-8") as f:
        json.dump({"best_method": "isotonic", "calibration_applied": True}, f, indent=2)

    return target_dir


def verify_model_artefacts(models_dir: Path, fail_on_synthetic: bool = False) -> dict[str, Any]:
    """Validate required artefacts, compatibility, and production safety."""
    missing = [name for name in REQUIRED_ARTEFACTS if not (models_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required model artefacts in {models_dir}: {missing}. "
            "Upload your trained model bundle and configure CREDITWISE_MODEL_URL."
        )

    with open(models_dir / "model_metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)

    if fail_on_synthetic and metadata.get("is_synthetic_demo", False):
        raise RuntimeError(
            "PRODUCTION SAFETY FAILURE: Loaded model metadata marks 'is_synthetic_demo=True'. "
            "Synthetic demonstration models are forbidden when CREDITWISE_ENV=production."
        )

    with open(models_dir / "feature_list.json", encoding="utf-8") as f:
        feature_names = json.load(f)
    if not isinstance(feature_names, list) or len(feature_names) == 0:
        raise RuntimeError("Invalid feature_list.json: expected a non-empty list of feature names.")

    pipeline = joblib.load(models_dir / "preprocessing_pipeline.joblib")
    model_path = (
        models_dir / "calibrated_model.joblib"
        if (models_dir / "calibrated_model.joblib").exists()
        else models_dir / "best_model.joblib"
    )
    model = joblib.load(model_path)

    n_expected = getattr(pipeline, "n_features_in_", len(feature_names))
    if int(n_expected) != len(feature_names):
        raise RuntimeError(
            f"Pipeline feature mismatch: pipeline expects {n_expected}, feature_list has {len(feature_names)}."
        )
    if not hasattr(model, "predict_proba"):
        raise RuntimeError(f"Loaded model {type(model).__name__} does not implement predict_proba().")

    # Smoke inference check to ensure pipeline + model execute together without error
    dummy_df = pd.DataFrame(np.zeros((1, len(feature_names))), columns=feature_names)
    probs = model.predict_proba(pipeline.transform(dummy_df))[:, 1]
    if not (0.0 <= float(probs[0]) <= 1.0):
        raise RuntimeError(f"Model smoke inference produced out-of-range probability: {probs[0]}")

    present_optional = [name for name in OPTIONAL_ARTEFACTS if (models_dir / name).exists()]
    logger.info(
        "Model artefacts verified in %s | champion=%s | version=%s | features=%d | optional=%s",
        models_dir,
        metadata.get("best_model_name", "Unknown"),
        metadata.get("model_version", "1.0.0"),
        len(feature_names),
        present_optional,
    )
    return metadata


def _resolve_bundle_destination(rel_path: str, models_root: Path, reports_root: Path | None) -> Path | None:
    """Safely map archive member paths into models_root or reports_root (preventing path traversal)."""
    normalized = Path(rel_path.replace("\\", "/"))
    parts = [p for p in normalized.parts if p not in ("", ".")]
    if not parts or ".." in parts:
        return None
    filename = parts[-1]
    if reports_root is not None and "reports" in parts:
        idx = parts.index("reports")
        subparts = parts[idx + 1 :]
        if subparts and subparts[0] in ("results", "figures"):
            dest = (reports_root / Path(*subparts)).resolve()
            if reports_root.resolve() in dest.parents:
                dest.parent.mkdir(parents=True, exist_ok=True)
                return dest
        return None
    if filename in REQUIRED_ARTEFACTS or filename in OPTIONAL_ARTEFACTS:
        dest = (models_root.resolve() / filename).resolve()
        if dest.parent == models_root.resolve():
            return dest
    return None


def download_model_bundle(
    url: str,
    models_dir: Path,
    reports_dir: Path | None = None,
    expected_sha256: str | None = None,
) -> None:
    """Download a .zip or .tar.gz model bundle, verify SHA-256, and extract safely."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("CREDITWISE_MODEL_URL must use HTTPS.")
    digest_expected = (expected_sha256 or "").strip().lower()
    if len(digest_expected) != 64 or any(c not in "0123456789abcdef" for c in digest_expected):
        raise ValueError("CREDITWISE_MODEL_SHA256 must contain a trusted 64-digit SHA-256 digest.")

    models_dir.mkdir(parents=True, exist_ok=True)
    if reports_dir is not None:
        reports_dir.mkdir(parents=True, exist_ok=True)

    suffix = Path(parsed.path).suffix or ".zip"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = Path(tmp.name)

    try:
        logger.info("Downloading CreditWise model bundle from %s …", parsed.hostname)
        urllib.request.urlretrieve(url, tmp_path)  # noqa: S310 — scheme validated above

        digest = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
        if digest != digest_expected:
            raise RuntimeError("Model bundle SHA-256 mismatch.")
        logger.info("SHA-256 checksum verified: %s", digest)

        extracted_count = 0
        if zipfile.is_zipfile(tmp_path):
            with zipfile.ZipFile(tmp_path, "r") as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    dest = _resolve_bundle_destination(member.filename, models_dir, reports_dir)
                    if dest is not None:
                        with zf.open(member) as src_f, open(dest, "wb") as out_f:
                            out_f.write(src_f.read())
                        extracted_count += 1
        elif tarfile.is_tarfile(tmp_path):
            with tarfile.open(tmp_path, "r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    dest = _resolve_bundle_destination(member.name, models_dir, reports_dir)
                    if dest is not None:
                        extracted = tf.extractfile(member)
                        if extracted is not None:
                            with open(dest, "wb") as out_f:
                                out_f.write(extracted.read())
                            extracted_count += 1
        else:
            raise RuntimeError("Unsupported model bundle format")
        logger.info("Extracted %d artefacts into %s.", extracted_count, models_dir)
    finally:
        tmp_path.unlink(missing_ok=True)


def ensure_model_artefacts() -> Path:
    """Ensure trained artefacts exist in MODELS_DIR; fail in production if missing."""
    from src import config as cfg

    models_dir = Path(cfg.MODELS_DIR)
    reports_dir = Path(cfg.REPORTS_DIR)
    prod_mode = os.environ.get("CREDITWISE_ENV", cfg.CREDITWISE_ENV).strip().lower() == "production"

    has_required = all((models_dir / name).exists() for name in REQUIRED_ARTEFACTS)
    if has_required:
        verify_model_artefacts(models_dir, fail_on_synthetic=prod_mode)
        return models_dir

    model_url = os.environ.get("CREDITWISE_MODEL_URL", "").strip()
    expected_sha256 = os.environ.get("CREDITWISE_MODEL_SHA256", "").strip() or None
    if model_url:
        download_model_bundle(
            model_url,
            models_dir,
            reports_dir=reports_dir,
            expected_sha256=expected_sha256,
        )
        verify_model_artefacts(models_dir, fail_on_synthetic=prod_mode)
        return models_dir

    if prod_mode:
        raise RuntimeError(
            f"PRODUCTION STARTUP ABORTED: Required trained model artefacts are missing in {models_dir} "
            "and CREDITWISE_MODEL_URL is unset. Synthetic fallback is disabled when CREDITWISE_ENV=production. "
            "Package your trained models with `python -m src.package_bundle`, upload the ZIP to a GitHub Release, "
            "and set CREDITWISE_MODEL_URL + CREDITWISE_MODEL_SHA256 in Render Environment Variables."
        )

    logger.warning(
        "DEMO FALLBACK: No trained models found in %s and CREDITWISE_MODEL_URL is unset. "
        "Training a lightweight synthetic demo model (NOT the real Kaggle-trained model).",
        models_dir,
    )
    return train_synthetic_fallback(models_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)-5s %(message)s")
    try:
        ensure_model_artefacts()
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        logger.error("Bootstrap failed: %s", exc)
        sys.exit(1)
