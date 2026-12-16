"""Phase 9B tests: UI data exporter, new read-only endpoints, demo flag, and UI error shapes."""

import json

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src import api as api_mod
from src.config import EXPECTED_FEATURE_COLUMNS
from src.export_ui_data import build_ui_results, export_ui_results
from src.monitoring import log_prediction

client = TestClient(api_mod.app)


def test_export_ui_data_handles_missing_files_honestly(tmp_path):
    empty_models = tmp_path / "models"
    empty_results = tmp_path / "results"
    empty_models.mkdir()
    empty_results.mkdir()
    out_file = tmp_path / "web" / "shared" / "results.json"

    written = export_ui_results(
        models_dir=empty_models,
        results_dir=empty_results,
        output_path=out_file,
        repo_root=tmp_path,
    )
    assert written == out_file
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["blocks"] == {}
    assert data["results_belong_to_real_model"] is False
    missing_keys = {item["key"] for item in data["missing"]}
    assert {
        "champion",
        "dataset",
        "model_comparison",
        "imbalance_comparison",
        "calibration",
        "fairness",
        "conformal",
        "cost_thresholds",
        "drift_simulation",
        "load_test",
        "german_credit",
    }.issubset(missing_keys)


def test_export_ui_data_provenance_on_generated_files(tmp_path):
    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    models_dir.mkdir()
    results_dir.mkdir()

    (models_dir / "model_metadata.json").write_text(
        json.dumps(
            {
                "best_model_name": "XGBoost (Unweighted)",
                "model_version": "v_test",
                "is_synthetic_demo": False,
                "roc_auc": 0.86,
                "gini": 0.72,
                "ks": 0.57,
                "pr_auc": 0.39,
                "brier_score": 0.05,
                "log_loss": 0.18,
                "all_metrics": [
                    {"model": "XGBoost (Unweighted)", "cv_roc_auc_mean": 0.861, "cv_roc_auc_std": 0.004}
                ],
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame([{"Feature": "age", "Type": "int64"}]).to_csv(results_dir / "eda_summary.csv", index=False)

    payload = build_ui_results(models_dir=models_dir, results_dir=results_dir, repo_root=tmp_path)
    assert payload["is_demo_model"] is False
    assert payload["results_belong_to_real_model"] is True
    assert "champion" in payload["blocks"]
    prov = payload["blocks"]["champion"]["provenance"]
    assert prov["command"] == "python -m src.train"
    assert prov["source_file"].endswith("models/model_metadata.json")
    assert prov["generated_at"]


def test_health_and_version_expose_is_demo_model_flag(monkeypatch):
    # Under the synthetic session fixture (conftest.py), metadata carries is_synthetic_demo=True
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["is_demo_model"] is True

    v = client.get("/version")
    assert v.status_code == 200
    assert v.json()["is_demo_model"] is True

    # Simulate real non-demo metadata in cached artefacts
    arts = api_mod.get_system_artefacts()
    monkeypatch.setitem(arts["metadata"], "is_synthetic_demo", False)
    assert client.get("/health").json()["is_demo_model"] is False
    assert client.get("/version").json()["is_demo_model"] is False


def test_results_summary_endpoint_present_and_missing(tmp_path, monkeypatch):
    # Committed web/shared/results.json exists and belongs to the real Kaggle-trained model
    resp = client.get("/results/summary")
    assert resp.status_code == 200
    body = resp.json()
    assert body["results_belong_to_real_model"] is True
    assert body["serving_is_demo_model"] is True
    assert "real Kaggle-trained model" in body["results_note"]
    assert "champion" in body["blocks"]

    # Missing file path returns 404 cleanly
    monkeypatch.setattr(api_mod, "WEB_RESULTS_FILE", tmp_path / "does_not_exist.json")
    missing_resp = client.get("/results/summary")
    assert missing_resp.status_code == 404


def test_decision_thresholds_present_and_missing(tmp_path, monkeypatch):
    dec_csv = tmp_path / "decision_threshold_comparison.csv"
    pd.DataFrame(
        [
            {
                "Policy": "Baseline (0.30 / 0.60)",
                "t_approve": 0.30,
                "t_decline": 0.60,
                "expected_profit_per_applicant": 790.0,
            }
        ]
    ).to_csv(dec_csv, index=False)
    monkeypatch.setattr(api_mod, "DECISION_COMPARISON_FILE", dec_csv)

    r_ok = client.get("/decision/thresholds")
    assert r_ok.status_code == 200
    d_ok = r_ok.json()
    assert d_ok["active_risk_thresholds"]["low_max"] == 0.30
    assert d_ok["cost_comparison_available"] is True
    assert len(d_ok["cost_comparison"]) == 1

    monkeypatch.setattr(api_mod, "DECISION_COMPARISON_FILE", tmp_path / "missing.csv")
    r_miss = client.get("/decision/thresholds")
    assert r_miss.status_code == 200
    assert r_miss.json()["cost_comparison_available"] is False
    assert r_miss.json()["cost_comparison"] == []


def test_monitoring_drift_empty_and_populated(tmp_path, monkeypatch):
    db_file = tmp_path / "monitoring.db"
    ref_file = tmp_path / "reference_distribution.joblib"
    monkeypatch.setattr(api_mod, "MONITORING_DB_FILE", db_file)
    monkeypatch.setattr(api_mod, "REFERENCE_STATS_FILE", ref_file)

    empty_resp = client.get("/monitoring/drift")
    assert empty_resp.status_code == 200
    empty_data = empty_resp.json()
    assert empty_data["has_drift_data"] is False
    assert empty_data["items"] == []

    rng = np.random.default_rng(42)
    ref_df = pd.DataFrame({col: rng.uniform(1.0, 50.0, 200) for col in EXPECTED_FEATURE_COLUMNS})
    ref_probs = rng.uniform(0.02, 0.45, 200)
    joblib.dump({"features": ref_df, "probabilities": ref_probs}, ref_file)

    sample = {col: 10.0 for col in EXPECTED_FEATURE_COLUMNS}
    for _ in range(15):
        log_prediction(
            sample, probability=0.25, risk_category="Low Risk", model_version="v1", db_path=db_file
        )

    full_resp = client.get("/monitoring/drift")
    assert full_resp.status_code == 200
    full_data = full_resp.json()
    assert full_data["has_drift_data"] is True
    assert full_data["logged_predictions_count"] == 15
    assert len(full_data["items"]) == len(EXPECTED_FEATURE_COLUMNS) + 1
    assert {"signal", "psi", "status"} <= set(full_data["items"][0].keys())


def test_fairness_and_scorecard_summary_present_and_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(api_mod, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(api_mod, "FAIRNESS_SUMMARY_FILE", tmp_path / "fairness_summary.json")
    monkeypatch.setattr(api_mod, "FAIRNESS_MITIGATION_FILE", tmp_path / "fairness_mitigation_comparison.csv")
    monkeypatch.setattr(api_mod, "AGE_ABLATION_FILE", tmp_path / "age_ablation_comparison.csv")
    monkeypatch.setattr(api_mod, "IV_TABLE_FILE", tmp_path / "iv_table.csv")
    monkeypatch.setattr(api_mod, "SCORECARD_COMPARISON_FILE", tmp_path / "scorecard_comparison.csv")
    monkeypatch.setattr(api_mod, "MONOTONIC_COMPARISON_FILE", tmp_path / "monotonic_comparison.csv")
    monkeypatch.setattr(api_mod, "SCORECARD_FILE", tmp_path / "scorecard.joblib")

    f_miss = client.get("/fairness/summary").json()
    assert f_miss["available"] is False
    assert len(f_miss["missing_files"]) == 5

    s_miss = client.get("/scorecard/summary").json()
    assert s_miss["available"] is False
    assert len(s_miss["score_bands"]) == 6
    assert len(s_miss["missing_files"]) == 3

    # Populate minimal real-shaped files
    (tmp_path / "fairness_summary.json").write_text(
        json.dumps({"age": {"demographic_parity_difference": 0.08}}), encoding="utf-8"
    )
    pd.DataFrame([{"feature": "age", "iv": 0.25, "n_bins": 10, "predictive_power": "Medium"}]).to_csv(
        tmp_path / "iv_table.csv", index=False
    )

    f_ok = client.get("/fairness/summary").json()
    assert f_ok["available"] is True
    assert f_ok["age_summary"]["demographic_parity_difference"] == 0.08

    s_ok = client.get("/scorecard/summary").json()
    assert s_ok["available"] is True
    assert s_ok["iv_table"][0]["feature"] == "age"


def test_examples_presets_and_error_shapes(monkeypatch):
    ex_resp = client.get("/examples")
    assert ex_resp.status_code == 200
    ex_data = ex_resp.json()
    assert ex_data["is_illustrative"] is True
    assert len(ex_data["presets"]) == 3

    # Each preset uses real API aliases and succeeds against POST /predict
    first_profile = ex_data["presets"][0]["profile"]
    assert "NumberOfTime30-59DaysPastDueNotWorse" in first_profile
    pred_resp = client.post("/predict", json=first_profile)
    assert pred_resp.status_code == 200

    # UI-friendly 422 field error shape
    bad_payload = {**first_profile, "age": 12}
    r422 = client.post("/predict", json=bad_payload)
    assert r422.status_code == 422
    err422 = r422.json()
    assert err422["error"] == "validation_error"
    assert any(fe["field"] == "age" for fe in err422["field_errors"])

    # UI-friendly 429 rate-limit shape with Retry-After header
    monkeypatch.setenv("CREDITWISE_RATE_LIMIT_PER_MIN", "1")
    api_mod._rate_limit_buckets.clear()
    assert client.get("/health").status_code == 200
    r429 = client.get("/health")
    assert r429.status_code == 429
    assert int(r429.headers["Retry-After"]) >= 1
    assert r429.json()["error"] == "rate_limit_exceeded"
    assert r429.json()["retry_after_seconds"] >= 1
    api_mod._rate_limit_buckets.clear()


def test_openapi_schema_includes_new_endpoints_and_error_models():
    schema = client.get("/openapi.json").json()
    paths = schema["paths"]
    for expected in (
        "/results/summary",
        "/decision/thresholds",
        "/monitoring/drift",
        "/fairness/summary",
        "/scorecard/summary",
        "/examples",
    ):
        assert expected in paths
    schemas = schema["components"]["schemas"]
    assert "ValidationErrorResponse" in schemas
    assert "RateLimitErrorResponse" in schemas
