"""
CreditWise — Production Prediction Logging & PSI Drift Monitoring
=================================================================
Logs every API prediction (features, probability, timestamp, model version)
to an SQLite database and computes per-feature and prediction-score PSI
against the training reference distribution.

Usage (drift simulation):
    python -m src.monitoring --simulate-drift
"""

import datetime
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    EXPECTED_FEATURE_COLUMNS,
    MONITORING_DB_FILE,
    PSI_ALERT_THRESHOLD,
    PSI_WARN_THRESHOLD,
    REFERENCE_STATS_FILE,
)
from src.scorecard import compute_psi

logger = logging.getLogger(__name__)


def init_monitoring_db(db_path: Path = MONITORING_DB_FILE) -> Path:
    """Create the SQLite predictions table if it does not exist."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model_version TEXT NOT NULL,
                probability REAL NOT NULL,
                risk_category TEXT NOT NULL,
                features_json TEXT NOT NULL
            )
            """
        )
        conn.commit()
    return db_path


def log_prediction(
    features: dict[str, Any],
    probability: float,
    risk_category: str,
    model_version: str = "1.0.0",
    db_path: Path = MONITORING_DB_FILE,
) -> None:
    """Log a single prediction event to SQLite."""
    init_monitoring_db(db_path)
    ts = datetime.datetime.now(tz=datetime.UTC).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO predictions (timestamp, model_version, probability, risk_category, features_json) VALUES (?, ?, ?, ?, ?)",
            (ts, model_version, float(probability), str(risk_category), json.dumps(features, default=str)),
        )
        conn.commit()


def log_predictions_batch(
    rows: list[dict[str, Any]],
    probabilities: list[float],
    risk_categories: list[str],
    model_version: str = "1.0.0",
    db_path: Path = MONITORING_DB_FILE,
) -> None:
    """Log a batch of prediction events to SQLite in a single transaction."""
    init_monitoring_db(db_path)
    ts = datetime.datetime.now(tz=datetime.UTC).isoformat()
    payload = [
        (ts, model_version, float(p), str(c), json.dumps(r, default=str))
        for r, p, c in zip(rows, probabilities, risk_categories, strict=False)
    ]
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            "INSERT INTO predictions (timestamp, model_version, probability, risk_category, features_json) VALUES (?, ?, ?, ?, ?)",
            payload,
        )
        conn.commit()


def load_logged_predictions(
    db_path: Path = MONITORING_DB_FILE,
    limit: int = 5000,
) -> pd.DataFrame:
    """Load recent logged predictions from SQLite into a flat DataFrame."""
    db_path = Path(db_path)
    if not db_path.exists():
        return pd.DataFrame()
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(
            f"SELECT id, timestamp, model_version, probability, risk_category, features_json FROM predictions ORDER BY id DESC LIMIT {int(limit)}",
            conn,
        )
    if df.empty:
        return df
    feats_df = pd.json_normalize(df["features_json"].apply(json.loads))
    return pd.concat([df.drop(columns=["features_json"]), feats_df], axis=1)


def _psi_status(psi_val: float) -> str:
    if psi_val >= PSI_ALERT_THRESHOLD:
        return "ALERT"
    if psi_val >= PSI_WARN_THRESHOLD:
        return "WARNING"
    return "OK"


def compute_drift_report(
    ref_features: pd.DataFrame,
    ref_probs: np.ndarray,
    current_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute per-feature PSI and prediction-score PSI against reference distribution."""
    rows = []

    if "probability" in current_df.columns and len(ref_probs) > 0:
        cur_p = pd.to_numeric(current_df["probability"], errors="coerce").dropna().values
        score_psi = compute_psi(ref_probs, cur_p) if len(cur_p) > 0 else 0.0
        rows.append(
            {
                "Feature / Signal": "prediction_probability",
                "PSI": score_psi,
                "Status": _psi_status(score_psi),
            }
        )

    for col in EXPECTED_FEATURE_COLUMNS:
        if col in ref_features.columns and col in current_df.columns:
            ref_vals = pd.to_numeric(ref_features[col], errors="coerce").dropna().values
            cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().values
            psi_val = compute_psi(ref_vals, cur_vals) if len(ref_vals) > 0 and len(cur_vals) > 0 else 0.0
            rows.append(
                {
                    "Feature / Signal": col,
                    "PSI": psi_val,
                    "Status": _psi_status(psi_val),
                }
            )

    return pd.DataFrame(rows).sort_values("PSI", ascending=False).reset_index(drop=True)


def simulate_income_drift(
    income_multiplier: float = 0.80,
    n_samples: int = 500,
    ref_path: Path = REFERENCE_STATS_FILE,
) -> pd.DataFrame:
    """Simulate a -20% MonthlyIncome shift (plus utilization pressure) and check PSI alerts."""
    from src.predict import predict_batch

    if Path(ref_path).exists():
        ref = joblib.load(ref_path)
        ref_features = ref["features"]
        ref_probs = ref["probabilities"]
    else:
        rng = np.random.default_rng(42)
        ref_features = pd.DataFrame(
            {
                "RevolvingUtilizationOfUnsecuredLines": rng.uniform(0.05, 0.8, 500),
                "age": rng.integers(25, 70, 500),
                "NumberOfTime30-59DaysPastDueNotWorse": rng.integers(0, 2, 500),
                "DebtRatio": rng.uniform(0.1, 0.8, 500),
                "MonthlyIncome": rng.uniform(4000, 12000, 500),
                "NumberOfOpenCreditLinesAndLoans": rng.integers(2, 14, 500),
                "NumberOfTimes90DaysLate": np.zeros(500, dtype=int),
                "NumberRealEstateLoansOrLines": rng.integers(0, 3, 500),
                "NumberOfTime60-89DaysPastDueNotWorse": np.zeros(500, dtype=int),
                "NumberOfDependents": rng.integers(0, 3, 500),
            }
        )
        ref_probs = predict_batch(ref_features, use_calibrated=True)["default_probability"].values

    drifted = ref_features.sample(n=min(n_samples, len(ref_features)), random_state=42).copy()
    drifted["MonthlyIncome"] = drifted["MonthlyIncome"] * income_multiplier
    drifted["DebtRatio"] = drifted["DebtRatio"] / max(income_multiplier, 0.1)
    drifted["RevolvingUtilizationOfUnsecuredLines"] = np.clip(
        drifted["RevolvingUtilizationOfUnsecuredLines"] * 1.4, 0.0, 2.5
    )

    scored = predict_batch(drifted, use_calibrated=True)
    drifted["probability"] = scored["default_probability"].values

    report = compute_drift_report(ref_features, ref_probs, drifted)
    return report


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    parser = argparse.ArgumentParser(description="CreditWise Monitoring & Drift Simulation")
    parser.add_argument(
        "--simulate-drift", action="store_true", help="Simulate -20% income drift and print PSI alerts."
    )
    args = parser.parse_args()

    if args.simulate_drift:
        df_rep = simulate_income_drift()
        print("\n=== CreditWise Drift Simulation (-20% MonthlyIncome + Credit Pressure) ===")
        print(df_rep.to_string(index=False))
        alerts = df_rep[df_rep["Status"] == "ALERT"]
        print(f"\nAlerts fired (PSI >= {PSI_ALERT_THRESHOLD}): {len(alerts)}")
