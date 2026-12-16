"""Tests for Phase 6 MLOps features: SQLite monitoring, PSI drift detection, Optuna + MLflow."""

import sqlite3

import mlflow
import numpy as np
import pandas as pd

from src.config import (
    EXPECTED_FEATURE_COLUMNS,
    PSI_ALERT_THRESHOLD,
    RANDOM_SEED,
)
from src.monitoring import (
    compute_drift_report,
    init_monitoring_db,
    load_logged_predictions,
    log_prediction,
    log_predictions_batch,
    prediction_count,
    simulate_income_drift,
)
from src.train import tune_model


def _make_sample_features(n: int = 200, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "RevolvingUtilizationOfUnsecuredLines": rng.uniform(0.05, 0.85, n),
            "age": rng.integers(22, 72, n),
            "NumberOfTime30-59DaysPastDueNotWorse": rng.integers(0, 2, n),
            "DebtRatio": rng.uniform(0.05, 0.90, n),
            "MonthlyIncome": rng.normal(6000.0, 1200.0, n).clip(1000.0, 25000.0),
            "NumberOfOpenCreditLinesAndLoans": rng.integers(1, 12, n),
            "NumberOfTimes90DaysLate": rng.integers(0, 2, n),
            "NumberRealEstateLoansOrLines": rng.integers(0, 3, n),
            "NumberOfTime60-89DaysPastDueNotWorse": rng.integers(0, 2, n),
            "NumberOfDependents": rng.integers(0, 3, n),
        }
    )


def test_sqlite_prediction_logging_and_loading(tmp_path):
    db_path = tmp_path / "monitoring.db"
    init_monitoring_db(db_path)

    sample = {col: 1.0 for col in EXPECTED_FEATURE_COLUMNS}
    log_prediction(
        sample,
        probability=0.18,
        risk_category="Low Risk",
        model_version="v1",
        db_path=db_path,
    )
    log_predictions_batch(
        [sample, sample],
        probabilities=[0.22, 0.71],
        risk_categories=["Low Risk", "High Risk"],
        model_version="v1",
        db_path=db_path,
    )

    df = load_logged_predictions(db_path=db_path)
    assert prediction_count(df) == 3
    assert set(df.columns) == {"model_version", "signal", "bucket", "n"}
    assert set(df.signal) == {*EXPECTED_FEATURE_COLUMNS, "probability"}
    with sqlite3.connect(db_path) as db:
        db.execute("INSERT INTO daily_counts_v1 VALUES ('2000-01-01','v1','probability',0,999)")
    assert prediction_count(load_logged_predictions(db_path)) == 3
    log_prediction({"MonthlyIncome": 12345.67, "private": "ignore"}, 0.12345, "Low Risk", "v2", db_path)
    assert prediction_count(load_logged_predictions(db_path, "v2")) == 1
    assert prediction_count(load_logged_predictions(db_path, "v1")) == 3
    with sqlite3.connect(db_path) as db:
        columns = [r[1] for r in db.execute("PRAGMA table_info(daily_counts_v1)")]
        assert columns == ["day", "model_version", "signal", "bucket", "n"]
        assert db.execute("SELECT count(*) FROM daily_counts_v1 WHERE signal='private'").fetchone()[0] == 0


def test_psi_drift_detects_income_shift(tmp_path):
    ref_features = _make_sample_features(n=600, seed=42)
    rng = np.random.default_rng(42)
    ref_probs = rng.uniform(0.02, 0.45, len(ref_features))

    # Stable sample: same distribution -> MonthlyIncome PSI should be low
    stable_df = ref_features.copy()
    stable_df["probability"] = ref_probs
    stable_report = compute_drift_report(ref_features, ref_probs, stable_df)
    income_stable = stable_report.loc[stable_report["Feature / Signal"] == "MonthlyIncome", "PSI"].iloc[0]
    assert income_stable < PSI_ALERT_THRESHOLD

    # Drifted sample helper check (returns 11-row PSI drift report)
    sim_report = simulate_income_drift(income_multiplier=0.80, n_samples=500)
    assert set(["Feature / Signal", "PSI", "Status"]).issubset(sim_report.columns)
    assert len(sim_report) == len(EXPECTED_FEATURE_COLUMNS) + 1

    # Severe 50% shift guarantees ALERT threshold crossing
    severe_df = ref_features.copy()
    severe_df["MonthlyIncome"] = severe_df["MonthlyIncome"] * 0.50
    severe_df["probability"] = np.clip(ref_probs * 1.6, 0.0, 1.0)
    drift_report = compute_drift_report(ref_features, ref_probs, severe_df)
    income_row = drift_report.loc[drift_report["Feature / Signal"] == "MonthlyIncome"].iloc[0]
    assert income_row["PSI"] >= PSI_ALERT_THRESHOLD
    assert income_row["Status"] == "ALERT"


def test_optuna_tune_model_logs_to_mlflow(tmp_path, monkeypatch):
    db_file = tmp_path / "mlflow.db"
    tracking_uri = f"sqlite:///{db_file.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    monkeypatch.setattr("src.train.MLFLOW_TRACKING_URI", tracking_uri)

    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 6))
    y = (X[:, 0] + rng.normal(scale=0.5, size=120) > 0).astype(int)

    mlflow.set_experiment("CreditWise-Test")
    with mlflow.start_run(run_name="test_optuna_parent"):
        best_model, best_params = tune_model(
            "XGBoost (Unweighted)",
            None,
            None,
            X,
            y,
            n_trials=2,
        )
    assert hasattr(best_model, "predict_proba")
    assert "n_estimators" in best_params
    assert db_file.exists()
    runs = mlflow.search_runs(search_all_experiments=True)
    assert len(runs) >= 2
