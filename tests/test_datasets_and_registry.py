"""Tests for Phase 8E: German Credit dataset generalization and model versioning/registry."""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import api, config
from src.datasets import get_dataset_config
from src.datasets.german_credit import (
    GERMAN_CATEGORICAL_FEATURES,
    GERMAN_NUMERIC_FEATURES,
    extract_german_sex_group,
    load_german_credit,
)
from src.datasets.runner import run_dataset_pipeline
from src.monitoring import load_logged_predictions
from src.promote import main as promote_cli
from src.registry import get_champion_pointer, promote_version, register_model_version


def _write_mock_german_data(path: Path, n_rows: int = 120) -> Path:
    rng = np.random.default_rng(42)
    lines = []
    for i in range(n_rows):
        chk = rng.choice(["A11", "A12", "A13", "A14"])
        dur = int(rng.integers(6, 48))
        hist = rng.choice(["A30", "A31", "A32", "A33", "A34"])
        purp = rng.choice(["A40", "A41", "A42", "A43"])
        amt = int(rng.integers(500, 10000))
        sav = rng.choice(["A61", "A62", "A65"])
        emp = rng.choice(["A71", "A72", "A73", "A75"])
        inst = int(rng.integers(1, 5))
        sex = rng.choice(["A91", "A92", "A93", "A94"])
        oth = rng.choice(["A101", "A103"])
        res = int(rng.integers(1, 5))
        prop = rng.choice(["A121", "A122", "A123"])
        age = int(rng.integers(20, 72))
        plan = rng.choice(["A141", "A143"])
        hous = rng.choice(["A151", "A152", "A153"])
        ex = int(rng.integers(1, 4))
        job = rng.choice(["A171", "A172", "A173", "A174"])
        dep = int(rng.integers(1, 3))
        tel = rng.choice(["A191", "A192"])
        fgn = rng.choice(["A201", "A202"])
        # UCI raw target: 1 = good, 2 = bad (~30% bad)
        raw_target = 2 if (i < 36) else 1
        row = [
            chk,
            dur,
            hist,
            purp,
            amt,
            sav,
            emp,
            inst,
            sex,
            oth,
            res,
            prop,
            age,
            plan,
            hous,
            ex,
            job,
            dep,
            tel,
            fgn,
            raw_target,
        ]
        lines.append(" ".join(str(x) for x in row))
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_german_credit_loader_and_pipeline(tmp_path):
    mock_file = _write_mock_german_data(tmp_path / "german.data", n_rows=120)
    df = load_german_credit(mock_file)
    assert len(df) == 120
    assert set(df[config.TARGET_COLUMN].unique()) == {0, 1}
    assert df[config.TARGET_COLUMN].sum() == 36
    assert set(GERMAN_NUMERIC_FEATURES + GERMAN_CATEGORICAL_FEATURES).issubset(df.columns)

    sex_mapped = extract_german_sex_group(df["personal_status_sex"])
    assert set(sex_mapped.unique()).issubset({"Male (A91/A93/A94)", "Female (A92/A95)", "Unknown"})

    cfg = get_dataset_config("german_credit")
    assert cfg.cv_repeats == 5

    res = run_dataset_pipeline(
        "german_credit",
        data_path=mock_file,
        results_dir=tmp_path / "results",
        figures_dir=tmp_path / "figures",
    )
    assert res["dataset"] == "german_credit"
    assert 0.0 <= res["best_metrics"]["roc_auc"] <= 1.0
    assert (tmp_path / "results" / "german_credit_comparison.csv").exists()
    assert (tmp_path / "results" / "german_credit_calibration.csv").exists()
    assert (tmp_path / "results" / "german_credit_fairness.csv").exists()


def test_model_registry_promotion_updates_version_endpoint_and_monitoring(tmp_path, monkeypatch):
    # Register two distinct versions into session MODELS_DIR/registry
    rng = np.random.default_rng(42)
    X = rng.normal(
        size=(80, len(config.ALL_FEATURE_COLUMNS) if hasattr(config, "ALL_FEATURE_COLUMNS") else 17)
    )
    y = (X[:, 0] > 0).astype(int)
    pipe = Pipeline([("scaler", StandardScaler())]).fit(X)
    clf = LogisticRegression(random_state=42).fit(pipe.transform(X), y)

    from src.feature_engineering import get_all_feature_names

    feats = get_all_feature_names()
    ptr_file = config.MODELS_DIR / "registry" / "champion.json"
    try:
        register_model_version(
            version="v1.0.0-test",
            model=clf,
            calibrated_model=clf,
            pipeline=pipe,
            feature_names=feats,
            metadata={"best_model_name": "LogisticRegression-V1", "dataset_hash": "hash1111"},
            metrics=[{"model": "LogisticRegression-V1", "roc_auc": 0.81}],
            make_champion=True,
        )
        register_model_version(
            version="v2.0.0-test",
            model=clf,
            calibrated_model=clf,
            pipeline=pipe,
            feature_names=feats,
            metadata={"best_model_name": "XGBoost-V2", "dataset_hash": "hash2222"},
            metrics=[{"model": "XGBoost-V2", "roc_auc": 0.86}],
            make_champion=False,
        )

        client = TestClient(api.app)
        r1 = client.get("/version")
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["model_version"] == "v1.0.0-test"
        assert d1["dataset_hash"] == "hash1111"
        assert isinstance(d1["metrics"], list) and len(d1["metrics"]) == 1

        # Promote v2 via CLI main and verify /version updates
        monkeypatch.setattr("sys.argv", ["src.promote", "--version", "v2.0.0-test"])
        promote_cli()
        assert get_champion_pointer()["champion_version"] == "v2.0.0-test"

        r2 = client.get("/version")
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["model_version"] == "v2.0.0-test"
        assert d2["model_name"] == "XGBoost-V2"
        assert d2["dataset_hash"] == "hash2222"

        # Verify /predict logs model_version into SQLite monitoring
        db_path = tmp_path / "mon_ver.db"
        monkeypatch.setattr(
            "src.api.log_prediction", lambda *a, **kw: _log_with_db(*a, db_path=db_path, **kw)
        )
        payload = {
            "RevolvingUtilizationOfUnsecuredLines": 0.35,
            "age": 42,
            "NumberOfTime30-59DaysPastDueNotWorse": 0,
            "DebtRatio": 0.25,
            "MonthlyIncome": 5500.0,
            "NumberOfOpenCreditLinesAndLoans": 6,
            "NumberOfTimes90DaysLate": 0,
            "NumberRealEstateLoansOrLines": 1,
            "NumberOfTime60-89DaysPastDueNotWorse": 0,
            "NumberOfDependents": 1,
        }
        # A promoted model must never borrow another version's uncertainty report.
        assert client.post("/conformal", json=payload).status_code == 503
        assert client.get("/model/performance").json()["conformal"] == {}
        pred_r = client.post("/predict", json=payload)
        assert pred_r.status_code == 200
        logged = load_logged_predictions(db_path=db_path)
        assert logged.iloc[0]["model_version"] == "v2.0.0-test"

        with pytest.raises(FileNotFoundError):
            promote_version("nonexistent-v99")
    finally:
        if ptr_file.exists():
            ptr_file.unlink()
        from src import predict

        predict._artefact_cache.clear()
        api._artefacts_cache.clear()


def _log_with_db(*args, **kwargs):
    from src.monitoring import log_prediction

    return log_prediction(*args, **kwargs)
