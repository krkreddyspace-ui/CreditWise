"""
CreditWise Configuration
========================
Central configuration for all paths, constants, model settings, and
risk thresholds. Modify values here rather than in individual modules.

All paths are constructed relative to the project root so the project
is portable across machines.
"""

import os
import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Environment / Deployment Mode
# ---------------------------------------------------------------------------
CREDITWISE_ENV = os.environ.get("CREDITWISE_ENV", "development").strip().lower()


def is_production_env() -> bool:
    """Return True when running with CREDITWISE_ENV=production."""
    return os.environ.get("CREDITWISE_ENV", CREDITWISE_ENV).strip().lower() == "production"


def get_api_url() -> str | None:
    """Return normalized CREDITWISE_API_URL if configured (avoids localhost in production)."""
    raw = os.environ.get("CREDITWISE_API_URL", "").strip().rstrip("/")
    if not raw:
        return None
    if not raw.startswith(("http://", "https://")):
        return f"http://{raw}"
    return raw


# ---------------------------------------------------------------------------
# Project root (one level above src/)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Data paths (overridable via environment variables)
# ---------------------------------------------------------------------------
DATA_DIR = Path(os.environ.get("CREDITWISE_DATA_DIR", str(PROJECT_ROOT / "data")))
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Primary dataset file — place cs-training.csv here
RAW_DATA_FILE = RAW_DATA_DIR / "cs-training.csv"

# ---------------------------------------------------------------------------
# Output paths (overridable via environment variables)
# ---------------------------------------------------------------------------
MODELS_DIR = Path(os.environ.get("CREDITWISE_MODELS_DIR", str(PROJECT_ROOT / "models")))
REPORTS_DIR = Path(os.environ.get("CREDITWISE_REPORTS_DIR", str(PROJECT_ROOT / "reports")))
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_DIR = REPORTS_DIR / "results"

# Saved artefact filenames
PREPROCESSING_PIPELINE_FILE = MODELS_DIR / "preprocessing_pipeline.joblib"
BEST_MODEL_FILE = MODELS_DIR / "best_model.joblib"
CALIBRATED_MODEL_FILE = MODELS_DIR / "calibrated_model.joblib"
FEATURE_LIST_FILE = MODELS_DIR / "feature_list.json"
MODEL_METADATA_FILE = MODELS_DIR / "model_metadata.json"
RISK_THRESHOLDS_FILE = MODELS_DIR / "risk_thresholds.json"
AGE_ABLATION_FILE = RESULTS_DIR / "age_ablation_comparison.csv"
CALIBRATION_RESULTS_FILE = MODELS_DIR / "calibration_results.json"
CALIBRATION_COMPARISON_CSV = RESULTS_DIR / "calibration_comparison.csv"
CONFORMAL_QUANTILES_FILE = MODELS_DIR / "conformal_quantiles.json"
DECISION_COMPARISON_FILE = RESULTS_DIR / "decision_threshold_comparison.csv"
FAIRNESS_MITIGATION_FILE = RESULTS_DIR / "fairness_mitigation_comparison.csv"
FAIRNESS_SUMMARY_FILE = RESULTS_DIR / "fairness_summary.json"
IMBALANCE_COMPARISON_FILE = RESULTS_DIR / "imbalance_comparison.csv"
IV_TABLE_FILE = RESULTS_DIR / "iv_table.csv"
MODEL_COMPARISON_FILE = RESULTS_DIR / "model_comparison.csv"
_DEFAULT_MONITORING_DB = (
    Path(tempfile.gettempdir()) / "monitoring.db"
    if CREDITWISE_ENV == "production"
    else MODELS_DIR / "monitoring.db"
)
MONITORING_DB_FILE = Path(os.environ.get("CREDITWISE_MONITORING_DB", str(_DEFAULT_MONITORING_DB)))
MONOTONIC_COMPARISON_FILE = RESULTS_DIR / "monotonic_comparison.csv"
MONOTONIC_MODEL_FILE = MODELS_DIR / "monotonic_xgboost.joblib"
REFERENCE_STATS_FILE = MODELS_DIR / "reference_distribution.joblib"
SCORECARD_COMPARISON_FILE = RESULTS_DIR / "scorecard_comparison.csv"
SCORECARD_FILE = MODELS_DIR / "scorecard.joblib"
SHAP_BACKGROUND_FILE = MODELS_DIR / "shap_background.joblib"
WEB_RESULTS_FILE = Path(
    os.environ.get("CREDITWISE_WEB_RESULTS_FILE", str(PROJECT_ROOT / "web" / "shared" / "results.json"))
)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Dataset schema — Give Me Some Credit
# ---------------------------------------------------------------------------
TARGET_COLUMN = "SeriousDlqin2yrs"

# Original feature columns (as they appear in the raw CSV).
# The first unnamed index column is dropped automatically on load.
EXPECTED_FEATURE_COLUMNS = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]

# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------
TEST_SIZE = 0.20  # 80 / 20 split
CALIBRATION_SIZE = 0.20  # 20% of training split held out for probability calibration
STRATIFY_SPLIT = True  # stratify on target

# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------
CV_FOLDS = 5
CV_SCORING = "roc_auc"  # primary CV metric
BOOTSTRAP_RESAMPLES = 1000
APPROVAL_RATES = (0.70, 0.80, 0.90)

# ---------------------------------------------------------------------------
# Credit Scorecard parameters (Base 600, PDO 20, Odds 50:1 good:bad)
# ---------------------------------------------------------------------------
SCORECARD_BASE_SCORE = 600
SCORECARD_PDO = 20
SCORECARD_BASE_ODDS = 50.0

# ---------------------------------------------------------------------------
# Cost-based decision threshold parameters (ASSUMPTIONS — academic unit economics)
# ---------------------------------------------------------------------------
DECISION_ASSUMPTIONS = {
    "loan_amount": 10000.0,  # ASSUMPTION: average unsecured loan size ($)
    "interest_margin": 0.12,  # ASSUMPTION: net interest margin on performing loan
    "lgd": 0.60,  # ASSUMPTION: loss given default
    "review_cost": 150.0,  # ASSUMPTION: manual underwriting review cost ($)
    "review_capture_rate": 0.40,  # ASSUMPTION: fraction of defaults prevented by manual review
}

# ---------------------------------------------------------------------------
# API hardening defaults (overridable via environment variables)
# ---------------------------------------------------------------------------
MAX_BATCH_SIZE = 1000
DEFAULT_CORS_ORIGINS = [
    "http://localhost:8501",
    "http://127.0.0.1:8501",
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
DEFAULT_RATE_LIMIT_PER_MIN = 120

# ---------------------------------------------------------------------------
# Risk probability thresholds
# Configurable — adjust based on experimental results.
# These are documented defaults; they are NOT universal banking thresholds.
# ---------------------------------------------------------------------------
RISK_THRESHOLDS = {
    "low_max": 0.30,  # [0.00, 0.30)  → Low Risk
    "medium_max": 0.60,  # [0.30, 0.60)  → Medium Risk
    # >= 0.60           → High Risk
}

RISK_LABELS = {
    "low": "Low Risk",
    "medium": "Medium Risk",
    "high": "High Risk",
}

DECISION_SUPPORT_LABELS = {
    "low": "Favorable",
    "medium": "Review Recommended",
    "high": "High Risk — Further Review Required",
}

# ---------------------------------------------------------------------------
# Class imbalance strategies to compare
# ---------------------------------------------------------------------------
IMBALANCE_STRATEGIES = ["class_weight", "smote", "random_oversample", "none"]

# ---------------------------------------------------------------------------
# Model hyperparameter search spaces (for RandomizedSearchCV)
# ---------------------------------------------------------------------------
LR_PARAM_GRID = {
    "C": [0.001, 0.01, 0.1, 1.0, 10.0],
    "solver": ["lbfgs", "saga"],
    "max_iter": [500, 1000],
}

RF_PARAM_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "class_weight": ["balanced", None],
}

XGB_PARAM_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "subsample": [0.7, 0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0],
    "scale_pos_weight": [1, 5, 10],  # handles imbalance natively
}

LGBM_PARAM_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [-1, 10, 20],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "num_leaves": [31, 63, 127],
    "subsample": [0.7, 0.8, 1.0],
    "class_weight": ["balanced", None],
}

OPTUNA_TRIALS = 30

# ---------------------------------------------------------------------------
# MLflow experiment tracking & Monitoring PSI thresholds
# ---------------------------------------------------------------------------
MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI", f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
)
MLFLOW_EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "CreditWise")

PSI_WARN_THRESHOLD = 0.10
PSI_ALERT_THRESHOLD = 0.25

# ---------------------------------------------------------------------------
# SHAP settings
# ---------------------------------------------------------------------------
SHAP_BACKGROUND_SAMPLES = 100  # samples for KernelExplainer background
SHAP_MAX_DISPLAY = 15  # max features shown in summary plot

# ---------------------------------------------------------------------------
# Fairness analysis settings
# ---------------------------------------------------------------------------
# Age brackets used for group-level fairness analysis
AGE_BINS = [0, 30, 60, 120]
AGE_LABELS = ["Under 30", "30-60", "Over 60"]

# Dependents grouping
DEPENDENTS_BINS = [0, 1, 100]
DEPENDENTS_LABELS = ["No Dependents", "Has Dependents"]

# ---------------------------------------------------------------------------
# Application disclaimer (shown in UI)
# ---------------------------------------------------------------------------
APP_DISCLAIMER = (
    "CreditWise is an academic decision-support prototype. "
    "Predictions are estimates based on historical data and should NOT be "
    "treated as financial advice or an automated lending decision. "
    "SHAP values explain the model's prediction, not real-world causation."
)
