"""Privacy-minimized monitoring using daily marginal counts and fixed PSI bins."""

import datetime
import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import MONITORING_DB_FILE, PSI_ALERT_THRESHOLD, PSI_WARN_THRESHOLD

logger = logging.getLogger(__name__)
POSTGRES_URL = os.environ.get("CREDITWISE_DATABASE_URL", "").strip()

# Public cutoffs keep the bucket definitions independent of individual records.
# The last bin is reserved for missing values. Change schema when changing cutoffs.
SCHEMA = "creditwise-bins-v1"
RETENTION_DAYS = 30
BINS = {
    "probability": (0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.6, 0.8),
    "MonthlyIncome": (1000, 2000, 3000, 4000, 5000, 6000, 8000, 10000, 15000),
    "age": (25, 35, 45, 55, 65, 75),
    "DebtRatio": (0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1, 2),
    "RevolvingUtilizationOfUnsecuredLines": (0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1),
    "NumberOfOpenCreditLinesAndLoans": (2, 5, 8, 12, 16, 20),
    "NumberRealEstateLoansOrLines": (1, 2, 3),
    "NumberOfDependents": (1, 2, 3, 4),
    "NumberOfTime30-59DaysPastDueNotWorse": (1, 2, 3),
    "NumberOfTime60-89DaysPastDueNotWorse": (1, 2, 3),
    "NumberOfTimes90DaysLate": (1, 2, 3),
}


def histogram(signal, values):
    values = np.asarray(values, dtype=float)
    cuts = BINS[signal]
    bins = np.searchsorted(cuts, values, side="right")
    bins[~np.isfinite(values)] = len(cuts) + 1
    return np.bincount(bins, minlength=len(cuts) + 2).tolist()


def save_reference(features, probabilities, path: Path):
    counts = {k: histogram(k, probabilities if k == "probability" else features[k]) for k in BINS}
    path.write_text(json.dumps({"schema": SCHEMA, "counts": counts}), encoding="utf-8")


def load_reference(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"schema", "counts"} or data["schema"] != SCHEMA:
        raise ValueError("Unsupported monitoring reference")
    counts = data["counts"]
    if not isinstance(counts, dict) or counts.keys() != BINS.keys():
        raise ValueError("Unexpected monitoring signals")
    for name, values in counts.items():
        if (
            not isinstance(values, list)
            or len(values) != len(BINS[name]) + 2
            or any(type(v) is not int or v < 0 for v in values)
            or not sum(values)
        ):
            raise ValueError("Invalid monitoring counts")
    return counts


def init_monitoring_db(db_path: Path = MONITORING_DB_FILE) -> Path:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS daily_counts_v1 (
            day TEXT NOT NULL, model_version TEXT NOT NULL, signal TEXT NOT NULL,
            bucket INTEGER NOT NULL, n INTEGER NOT NULL,
            PRIMARY KEY(day, model_version, signal, bucket))""")
        cutoff = datetime.datetime.now(datetime.UTC).date() - datetime.timedelta(days=RETENTION_DAYS - 1)
        conn.execute("DELETE FROM daily_counts_v1 WHERE day < ?", (cutoff.isoformat(),))
    return db_path


@contextmanager
def postgres_monitoring():
    import psycopg

    with psycopg.connect(POSTGRES_URL, connect_timeout=5) as conn:
        table = conn.execute("SELECT to_regclass('daily_counts_v1')").fetchone()
        if table is None or table[0] is None:
            conn.execute("SELECT pg_advisory_xact_lock(730181)")
            conn.execute("""CREATE TABLE IF NOT EXISTS daily_counts_v1 (
                day DATE NOT NULL, model_version TEXT NOT NULL, signal TEXT NOT NULL,
                bucket INTEGER NOT NULL, n BIGINT NOT NULL,
                PRIMARY KEY(day, model_version, signal, bucket))""")
        cutoff = datetime.datetime.now(datetime.UTC).date() - datetime.timedelta(days=RETENTION_DAYS - 1)
        conn.execute("DELETE FROM daily_counts_v1 WHERE day < %s", (cutoff,))
        yield conn


def log_prediction(
    features: dict[str, Any],
    probability: float,
    risk_category: str,
    model_version: str = "1.0.0",
    db_path: Path = MONITORING_DB_FILE,
) -> None:
    log_predictions_batch([features], [probability], [risk_category], model_version, db_path)


def log_predictions_batch(
    rows, probabilities, risk_categories, model_version="1.0.0", db_path=MONITORING_DB_FILE
):
    if len(rows) != len(probabilities) or len(rows) != len(risk_categories):
        raise ValueError("Mismatched prediction counts")
    day = datetime.datetime.now(datetime.UTC).date().isoformat()
    payload = []
    for signal in BINS:
        values = probabilities if signal == "probability" else [r.get(signal) for r in rows]
        for bucket, n in enumerate(histogram(signal, values)):
            if n:
                payload.append((day, model_version, signal, bucket, n))
    if POSTGRES_URL and db_path == MONITORING_DB_FILE:
        with postgres_monitoring() as pg, pg.cursor() as cursor:
            cursor.executemany(
                """INSERT INTO daily_counts_v1 VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT(day, model_version, signal, bucket)
                DO UPDATE SET n=daily_counts_v1.n+excluded.n""",
                payload,
            )
            pg.execute("NOTIFY creditwise_monitoring")
        return
    with sqlite3.connect(init_monitoring_db(db_path)) as conn:
        conn.executemany(
            """INSERT INTO daily_counts_v1 VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(day, model_version, signal, bucket) DO UPDATE SET n=n+excluded.n""",
            payload,
        )


def load_logged_predictions(db_path: Path = MONITORING_DB_FILE, model_version: str | None = None):
    """Read aggregate bins only. Legacy applicant tables are never queried."""
    if POSTGRES_URL and db_path == MONITORING_DB_FILE:
        with postgres_monitoring() as pg:
            rows = pg.execute(
                """SELECT model_version, signal, bucket, SUM(n)::bigint FROM daily_counts_v1
                   WHERE (%s::text IS NULL OR model_version = %s) GROUP BY model_version, signal, bucket""",
                (model_version, model_version),
            ).fetchall()
        return pd.DataFrame(rows, columns=["model_version", "signal", "bucket", "n"])
    with sqlite3.connect(init_monitoring_db(db_path)) as conn:
        return pd.read_sql_query(
            """SELECT model_version, signal, bucket, SUM(n) AS n FROM daily_counts_v1
               WHERE (? IS NULL OR model_version = ?) GROUP BY model_version, signal, bucket""",
            conn,
            params=(model_version, model_version),
        )


def prediction_count(frame):
    return int(frame.loc[frame.signal == "probability", "n"].sum())


def aggregate_drift(reference, frame):
    rows = []
    for name, expected in reference.items():
        subset = frame[frame.signal == name]
        if subset.empty:
            continue
        actual = np.zeros(len(expected))
        np.add.at(actual, subset.bucket.to_numpy(dtype=int), subset.n)
        p = np.maximum(np.asarray(expected) / sum(expected), 1e-6)
        q = np.maximum(actual / actual.sum(), 1e-6)
        psi = float(np.sum((q - p) * np.log(q / p)))
        rows.append(
            {
                "Feature / Signal": "prediction_probability" if name == "probability" else name,
                "PSI": psi,
                "Status": _psi_status(psi),
            }
        )
    return pd.DataFrame(rows, columns=["Feature / Signal", "PSI", "Status"]).sort_values(
        "PSI", ascending=False
    )


def _psi_status(psi_val: float) -> str:
    if psi_val >= PSI_ALERT_THRESHOLD:
        return "ALERT"
    if psi_val >= PSI_WARN_THRESHOLD:
        return "WARNING"
    return "OK"


def compute_drift_report(ref_features, ref_probs, current_df):
    """Compare in-memory cohorts without writing individual records."""
    reference = {}
    rows = []
    for name in BINS:
        if name not in current_df or (name != "probability" and name not in ref_features):
            continue
        reference[name] = histogram(name, ref_probs if name == "probability" else ref_features[name])
        for bucket, n in enumerate(histogram(name, current_df[name])):
            if n:
                rows.append((name, bucket, n))
    return aggregate_drift(reference, pd.DataFrame(rows, columns=["signal", "bucket", "n"]))


def simulate_income_drift(
    income_multiplier: float = 0.80,
    n_samples: int = 500,
) -> pd.DataFrame:
    """Simulate a -20% MonthlyIncome shift (plus utilization pressure) and check PSI alerts."""
    from src.predict import predict_batch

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
