"""
CreditWise — Model Training
=============================
Trains all four ML models using a consistent pipeline and saves the best
model to disk. Cross-validation is used for model comparison; the test
set is held out until final evaluation.

Models trained
--------------
1. Logistic Regression  — linear baseline
2. Random Forest        — ensemble baseline
3. XGBoost              — gradient boosting
4. LightGBM             — efficient gradient boosting

Class imbalance handling
------------------------
* All tree-based models support `class_weight='balanced'` or
  `scale_pos_weight` natively.
* SMOTE is applied inside the CV loop (not before splitting) using an
  imbalanced-learn Pipeline so no test-set leakage occurs.

Usage (standalone)
------------------
    python -m src.train

This will:
  1. Load the dataset.
  2. Engineer features.
  3. Split into train / test.
  4. Build the preprocessing pipeline.
  5. Train all 4 models with cross-validation.
  6. Evaluate on the held-out test set.
  7. Select the best model by ROC-AUC.
  8. Save artefacts to models/.
"""

import json
import logging
import time

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    BEST_MODEL_FILE,
    CALIBRATION_SIZE,
    CV_FOLDS,
    CV_SCORING,
    FEATURE_LIST_FILE,
    FIGURES_DIR,
    IMBALANCE_COMPARISON_FILE,
    IMBALANCE_STRATEGIES,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_METADATA_FILE,
    MODELS_DIR,
    OPTUNA_TRIALS,
    PREPROCESSING_PIPELINE_FILE,
    RANDOM_SEED,
    REFERENCE_STATS_FILE,
    SHAP_BACKGROUND_FILE,
    SHAP_BACKGROUND_SAMPLES,
    TEST_SIZE,
)
from src.data_loader import load_raw_data
from src.evaluate import (
    build_comparison_table,
    compute_metrics,
    plot_confusion_matrix,
    plot_pr_curves,
    plot_roc_curves,
    save_comparison_table,
)
from src.feature_engineering import engineer_features, get_all_feature_names
from src.preprocessing import build_preprocessing_pipeline, fit_pipeline

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model definitions — baseline configurations
# ---------------------------------------------------------------------------


def get_baseline_models() -> dict:
    """Return unfitted baseline model instances.

    These are sensible defaults before hyperparameter tuning. Each model
    uses a fixed random_state for reproducibility.

    Returns
    -------
    dict : name → sklearn estimator
    """
    return {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="lbfgs",
            class_weight="balanced",
            random_state=RANDOM_SEED,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            scale_pos_weight=10,  # approximate imbalance ratio
            eval_metric="logloss",
            random_state=RANDOM_SEED,
            verbosity=0,
        ),
        "XGBoost (Unweighted)": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            scale_pos_weight=1,
            eval_metric="logloss",
            random_state=RANDOM_SEED,
            verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            num_leaves=63,
            learning_rate=0.1,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            verbosity=-1,
        ),
    }


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------


def cross_validate_models(
    models: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_folds: int = CV_FOLDS,
    scoring: str = CV_SCORING,
) -> dict[str, dict[str, float]]:
    """Run stratified cross-validation for each model on training data only."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
    cv_results: dict[str, dict[str, float]] = {}

    for name, model in models.items():
        logger.info("Cross-validating %s (%d-fold CV) …", name, cv_folds)
        t0 = time.time()
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        elapsed = time.time() - t0
        cv_results[name] = {
            "mean": round(float(scores.mean()), 4),
            "std": round(float(scores.std()), 4),
        }
        logger.info(
            "  %s  CV %s = %.4f ± %.4f  (%.1fs)",
            name,
            scoring,
            scores.mean(),
            scores.std(),
            elapsed,
        )

    return cv_results


def select_best_model_by_cv(cv_results: dict[str, dict[str, float]]) -> str:
    """Select the best model strictly from training CV scores (never X_test)."""
    if not cv_results:
        raise ValueError("cv_results cannot be empty.")
    return max(cv_results, key=lambda name: cv_results[name]["mean"])


def compare_imbalance_strategies(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_folds: int = CV_FOLDS,
    scoring: str = CV_SCORING,
) -> pd.DataFrame:
    """Compare none, class_weight/scale_pos_weight, SMOTE, and RandomOverSampler
    strictly inside stratified CV on the training split (zero test leakage).
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
    rows = []

    for strategy in IMBALANCE_STRATEGIES:
        if strategy == "none":
            est = XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                scale_pos_weight=1,
                eval_metric="logloss",
                random_state=RANDOM_SEED,
                verbosity=0,
            )
        elif strategy == "class_weight":
            est = XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                scale_pos_weight=10,
                eval_metric="logloss",
                random_state=RANDOM_SEED,
                verbosity=0,
            )
        elif strategy == "smote":
            est = ImbPipeline(
                [
                    ("sampler", SMOTE(random_state=RANDOM_SEED)),
                    (
                        "clf",
                        XGBClassifier(
                            n_estimators=100,
                            max_depth=5,
                            learning_rate=0.1,
                            eval_metric="logloss",
                            random_state=RANDOM_SEED,
                            verbosity=0,
                        ),
                    ),
                ]
            )
        elif strategy == "random_oversample":
            est = ImbPipeline(
                [
                    ("sampler", RandomOverSampler(random_state=RANDOM_SEED)),
                    (
                        "clf",
                        XGBClassifier(
                            n_estimators=100,
                            max_depth=5,
                            learning_rate=0.1,
                            eval_metric="logloss",
                            random_state=RANDOM_SEED,
                            verbosity=0,
                        ),
                    ),
                ]
            )
        else:
            continue

        scores = cross_val_score(est, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append(
            {
                "strategy": strategy,
                "cv_roc_auc_mean": round(float(scores.mean()), 4),
                "cv_roc_auc_std": round(float(scores.std()), 4),
            }
        )
        logger.info(
            "Imbalance strategy [%s]: CV %s = %.4f ± %.4f", strategy, scoring, scores.mean(), scores.std()
        )

    df_imb = pd.DataFrame(rows).sort_values("cv_roc_auc_mean", ascending=False).reset_index(drop=True)
    IMBALANCE_COMPARISON_FILE.parent.mkdir(parents=True, exist_ok=True)
    df_imb.to_csv(IMBALANCE_COMPARISON_FILE, index=False)
    logger.info("Imbalance comparison saved: %s", IMBALANCE_COMPARISON_FILE)
    return df_imb


# ---------------------------------------------------------------------------
# Hyperparameter tuning
# ---------------------------------------------------------------------------


def tune_model(
    name: str,
    model,
    param_grid: dict | None,
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = OPTUNA_TRIALS,
) -> tuple[object, dict]:
    """Tune hyperparameters using Optuna (CV on training split only) and log trials to MLflow."""
    import mlflow
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    logger.info("Tuning %s with Optuna (%d trials, 3-fold CV) …", name, n_trials)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)

    def _build_estimator(trial: optuna.Trial):
        if "Logistic Regression" in name:
            return LogisticRegression(
                C=trial.suggest_float("C", 1e-3, 10.0, log=True),
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_SEED,
            )
        if "Random Forest" in name:
            return RandomForestClassifier(
                n_estimators=trial.suggest_int("n_estimators", 80, 250),
                max_depth=trial.suggest_int("max_depth", 6, 24),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 5),
                class_weight="balanced",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            )
        if "LightGBM" in name:
            return LGBMClassifier(
                n_estimators=trial.suggest_int("n_estimators", 80, 300),
                num_leaves=trial.suggest_int("num_leaves", 15, 127),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                subsample=trial.suggest_float("subsample", 0.7, 1.0),
                class_weight="balanced",
                random_state=RANDOM_SEED,
                verbosity=-1,
            )
        # XGBoost (Weighted or Unweighted)
        spw = 10 if name == "XGBoost" else 1
        return XGBClassifier(
            n_estimators=trial.suggest_int("n_estimators", 80, 300),
            max_depth=trial.suggest_int("max_depth", 3, 7),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            subsample=trial.suggest_float("subsample", 0.7, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.7, 1.0),
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=RANDOM_SEED,
            verbosity=0,
        )

    def objective(trial: optuna.Trial) -> float:
        est = _build_estimator(trial)
        score = float(cross_val_score(est, X_train, y_train, cv=cv, scoring=CV_SCORING, n_jobs=-1).mean())
        if mlflow.active_run() is not None:
            with mlflow.start_run(run_name=f"{name}_trial_{trial.number}", nested=True):
                mlflow.log_params({"model": name, **trial.params})
                mlflow.log_metric(f"cv_{CV_SCORING}", score)
        return score

    t0 = time.time()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    elapsed = time.time() - t0

    best_params = study.best_params
    best_est = _build_estimator(optuna.trial.FixedTrial(best_params))
    best_est.fit(X_train, y_train)
    logger.info(
        "  %s Optuna best CV %s = %.4f  params = %s  (%.1fs)",
        name,
        CV_SCORING,
        study.best_value,
        best_params,
        elapsed,
    )
    return best_est, best_params


# ---------------------------------------------------------------------------
# Save artefacts
# ---------------------------------------------------------------------------


def save_artefacts(
    pipeline: Pipeline,
    best_model,
    best_model_name: str,
    feature_names: list,
    metadata: dict,
) -> None:
    """Persist the preprocessing pipeline, best model, and metadata to disk.

    Parameters
    ----------
    pipeline : sklearn Pipeline
        Fitted preprocessing pipeline.
    best_model : estimator
        The winning trained model.
    best_model_name : str
        Human-readable name of the winning model.
    feature_names : list of str
        Ordered feature names corresponding to the pipeline output.
    metadata : dict
        Metrics, params, and selection rationale to store in JSON.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, PREPROCESSING_PIPELINE_FILE)
    logger.info("Preprocessing pipeline saved: %s", PREPROCESSING_PIPELINE_FILE)

    joblib.dump(best_model, BEST_MODEL_FILE)
    logger.info("Best model (%s) saved: %s", best_model_name, BEST_MODEL_FILE)

    with open(FEATURE_LIST_FILE, "w") as f:
        json.dump(feature_names, f, indent=2)
    logger.info("Feature list saved: %s", FEATURE_LIST_FILE)

    metadata["best_model_name"] = best_model_name
    with open(MODEL_METADATA_FILE, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    logger.info("Model metadata saved: %s", MODEL_METADATA_FILE)


# ---------------------------------------------------------------------------
# Full training pipeline
# ---------------------------------------------------------------------------


def run_training_pipeline(tune_hyperparams: bool = False, version: str | None = None) -> None:
    """Execute the complete training pipeline end-to-end.

    Sequence
    --------
    1. Load raw data.
    2. Engineer features.
    3. Stratified train/test split.
    4. Fit preprocessing pipeline on training data.
    5. Train all 4 baseline models with CV.
    6. Optionally tune top model(s) with RandomizedSearchCV.
    7. Evaluate all models on held-out test set.
    8. Select best model by ROC-AUC.
    9. Save all artefacts.

    Parameters
    ----------
    tune_hyperparams : bool
        If True, run RandomizedSearchCV on all models before final
        evaluation. This significantly increases runtime.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    # 1. Load and clean (EDA-driven cleaning: drop duplicates, fix delinquency codes)
    from src.data_loader import clean_raw_data

    df = load_raw_data()
    df = clean_raw_data(df)
    logger.info("After cleaning: %d rows", len(df))

    # 2. Feature engineering
    logger.info("Engineering features …")
    df_eng = engineer_features(df)
    feature_names = get_all_feature_names()

    # 3. Split
    from src.config import TARGET_COLUMN

    X = df_eng[feature_names]
    y = df_eng[TARGET_COLUMN]

    from sklearn.model_selection import train_test_split

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_train_full,
        y_train_full,
        test_size=CALIBRATION_SIZE,
        random_state=RANDOM_SEED,
        stratify=y_train_full,
    )
    logger.info(
        "Split — Train: %d rows | Calibration: %d rows | Test (isolated): %d rows",
        len(X_train),
        len(X_cal),
        len(X_test),
    )

    # 4. Preprocessing — fit on train only
    # Use scaling so Logistic Regression works; tree models are unaffected
    preprocessing = build_preprocessing_pipeline(scale_features=True)
    X_train_tf, X_test_tf, fitted_preprocessing = fit_pipeline(preprocessing, X_train, X_test)

    # 5. Cross-validate all models on X_train_tf ONLY (never X_test)
    models = get_baseline_models()
    cv_results = cross_validate_models(models, X_train_tf, y_train.values)

    # Select best model strictly by mean CV ROC-AUC on training split
    best_name = select_best_model_by_cv(cv_results)
    logger.info(
        "Best model selected by CV %s: %s (%.4f ± %.4f)",
        CV_SCORING,
        best_name,
        cv_results[best_name]["mean"],
        cv_results[best_name]["std"],
    )

    # Imbalance strategy comparison inside CV on X_train_tf
    compare_imbalance_strategies(X_train_tf, y_train.values)

    if tune_hyperparams:
        tuned_models = {}
        tuned_params = {}
        for name, model in models.items():
            best_m, best_p = tune_model(name, model, None, X_train_tf, y_train.values)
            tuned_models[name] = best_m
            tuned_params[name] = best_p
        models = tuned_models
    else:
        tuned_params = {}
        for name, model in models.items():
            logger.info("Training %s on full training split …", name)
            t0 = time.time()
            model.fit(X_train_tf, y_train)
            logger.info("  Done in %.1fs", time.time() - t0)

    best_model = models[best_name]

    # 6. Final evaluation ONCE on isolated held-out test set (reporting only)
    all_metrics = []
    results_for_plots = {}

    for name, model in models.items():
        y_pred = model.predict(X_test_tf)
        y_prob = model.predict_proba(X_test_tf)[:, 1]

        metrics = compute_metrics(name, y_test.values, y_pred, y_prob)
        metrics["cv_roc_auc_mean"] = cv_results[name]["mean"]
        metrics["cv_roc_auc_std"] = cv_results[name]["std"]
        all_metrics.append(metrics)
        results_for_plots[name] = {"y_prob": y_prob, **metrics}

        plot_confusion_matrix(name, y_test, y_pred)

    # 7. Comparison table
    comparison_df = build_comparison_table(all_metrics)
    save_comparison_table(comparison_df)
    logger.info("\n%s", comparison_df.to_string(index=False))

    plot_roc_curves(results_for_plots, y_test)
    plot_pr_curves(results_for_plots, y_test)

    best_metrics = next(m for m in all_metrics if m["model"] == best_name)

    # Save SHAP background sample from training data
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)
    bg_n = min(SHAP_BACKGROUND_SAMPLES, len(X_train_tf))
    bg_idx = rng.choice(len(X_train_tf), size=bg_n, replace=False)
    joblib.dump(X_train_tf[bg_idx], SHAP_BACKGROUND_FILE)
    logger.info("SHAP background sample (%d rows) saved: %s", bg_n, SHAP_BACKGROUND_FILE)

    # Save all fitted models for downstream apples-to-apples calibration comparison
    joblib.dump(models, MODELS_DIR / "all_models.joblib")

    # Save reference distribution sample for PSI monitoring (raw features + train probs)
    ref_n = min(5000, len(X_train))
    ref_idx = rng.choice(len(X_train), size=ref_n, replace=False)
    ref_payload = {
        "features": X_train.iloc[ref_idx].reset_index(drop=True),
        "probabilities": best_model.predict_proba(X_train_tf[ref_idx])[:, 1],
    }
    joblib.dump(ref_payload, REFERENCE_STATS_FILE)
    logger.info("Reference distribution (%d rows) saved: %s", ref_n, REFERENCE_STATS_FILE)

    # 9. Save & register versioned model artefact
    import datetime as _dt

    from src.registry import compute_dataset_hash, register_model_version

    model_version = version or _dt.datetime.now(tz=_dt.UTC).strftime("v%Y%m%d_%H%M%S")
    dataset_hash = compute_dataset_hash(df)

    metadata = {
        "all_metrics": all_metrics,
        "cv_results": cv_results,
        "selection_criterion": f"mean_{CV_FOLDS}fold_cv_{CV_SCORING}",
        "training_date": _dt.datetime.now(tz=_dt.UTC).isoformat(),
        "model_version": model_version,
        "dataset_hash": dataset_hash,
        "roc_auc": best_metrics["roc_auc"],
        "roc_auc_ci": [best_metrics["roc_auc_ci_low"], best_metrics["roc_auc_ci_high"]],
        "gini": best_metrics["gini"],
        "ks": best_metrics["ks"],
        "pr_auc": best_metrics["pr_auc"],
        "log_loss": best_metrics["log_loss"],
        "brier_score": best_metrics["brier_score"],
        "dataset_size": len(df),
        "train_set_size": len(X_train),
        "cal_set_size": len(X_cal),
        "test_set_size": len(X_test),
        "n_features": len(feature_names),
        "tuned_params": tuned_params,
        "hyperparams_tuned": tune_hyperparams,
        "random_seed": RANDOM_SEED,
        "test_size": TEST_SIZE,
        "calibration_size": CALIBRATION_SIZE,
        "cv_folds": CV_FOLDS,
        "cv_scoring": CV_SCORING,
    }
    save_artefacts(fitted_preprocessing, best_model, best_name, feature_names, metadata)
    reg_dir = register_model_version(
        version=model_version,
        model=best_model,
        calibrated_model=best_model,
        pipeline=fitted_preprocessing,
        feature_names=feature_names,
        metadata={**metadata, "best_model_name": best_name},
        metrics=all_metrics,
        make_champion=True,
    )
    logger.info("Registered model version %s at %s", model_version, reg_dir)

    # 10. Log run to MLflow
    try:
        import mlflow
        import mlflow.sklearn

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
        with mlflow.start_run(run_name=f"train_{best_name.lower().replace(' ', '_')}"):
            mlflow.log_params(
                {
                    "best_model_name": best_name,
                    "random_seed": RANDOM_SEED,
                    "test_size": TEST_SIZE,
                    "calibration_size": CALIBRATION_SIZE,
                    "cv_folds": CV_FOLDS,
                    "hyperparams_tuned": tune_hyperparams,
                    "n_features": len(feature_names),
                }
            )
            mlflow.log_metrics(
                {
                    "cv_roc_auc_mean": cv_results[best_name]["mean"],
                    "cv_roc_auc_std": cv_results[best_name]["std"],
                    "test_roc_auc": best_metrics["roc_auc"],
                    "test_gini": best_metrics["gini"],
                    "test_ks": best_metrics["ks"],
                    "test_pr_auc": best_metrics["pr_auc"],
                    "test_log_loss": best_metrics["log_loss"],
                    "test_brier_score": best_metrics["brier_score"],
                }
            )
            if FIGURES_DIR.exists():
                mlflow.log_artifacts(str(FIGURES_DIR), artifact_path="figures")
            mlflow.sklearn.log_model(best_model, name="model")
            logger.info("MLflow run logged to %s", MLFLOW_TRACKING_URI)
    except Exception as ex_mlflow:  # noqa: BLE001 — optional MLflow tracking must not abort training
        logger.warning("MLflow logging skipped: %s", ex_mlflow)

    logger.info("Training pipeline complete.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CreditWise training pipeline")
    parser.add_argument(
        "--dataset",
        default="give_me_some_credit",
        choices=["give_me_some_credit", "german_credit"],
        help="Dataset to train & evaluate on.",
    )
    parser.add_argument(
        "--tune", action="store_true", help="Run Optuna hyperparameter tuning (30 trials, slower)."
    )
    parser.add_argument(
        "--version", default=None, help="Optional explicit semantic/timestamp version tag for registry."
    )
    args = parser.parse_args()
    if args.dataset == "german_credit":
        from src.datasets.runner import run_dataset_pipeline

        run_dataset_pipeline("german_credit")
    else:
        run_training_pipeline(tune_hyperparams=args.tune, version=args.version)
