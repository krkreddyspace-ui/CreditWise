"""
CreditWise — Advanced Features Test Suite
=========================================
Unit and integration tests for:
- Actionable Algorithmic Recourse & Counterfactuals
- Natural Language Underwriter Executive Narrative Generator
- Automated PDF Loan Audit & Decision Dossier Generation
- FastAPI Endpoints for Recourse, Narrative, Model Info/Performance, and PDF Dossier
"""

from fastapi.testclient import TestClient

from src.api import app
from src.counterfactual import generate_counterfactual_recourse
from src.narrative import generate_executive_narrative
from src.pdf_generator import generate_credit_dossier_pdf
from src.predict import load_artefacts

client = TestClient(app)


# ---------------------------------------------------------------------------
# Counterfactual Recourse Tests
# ---------------------------------------------------------------------------


def test_counterfactual_recourse_for_high_risk():
    artefacts = load_artefacts(use_calibrated=True)
    model = artefacts["model"]
    pipeline = artefacts["pipeline"]

    high_risk_input = {
        "RevolvingUtilizationOfUnsecuredLines": 0.88,
        "age": 34,
        "NumberOfTime30-59DaysPastDueNotWorse": 2,
        "DebtRatio": 0.65,
        "MonthlyIncome": 3200.0,
        "NumberOfOpenCreditLinesAndLoans": 6,
        "NumberOfTimes90DaysLate": 1,
        "NumberRealEstateLoansOrLines": 0,
        "NumberOfTime60-89DaysPastDueNotWorse": 1,
        "NumberOfDependents": 1,
    }

    res = generate_counterfactual_recourse(model, high_risk_input, pipeline, target_threshold=0.30)
    assert res["original_probability"] > 0.30
    assert res["counterfactual_probability"] < res["original_probability"]
    assert res["is_recourse_found"] is True
    assert len(res["actionable_steps"]) > 0
    # Demographic / immutable attributes must remain unchanged
    assert res["modified_profile"]["age"] == 34
    assert res["modified_profile"]["NumberOfDependents"] == 1


def test_counterfactual_already_eligible():
    artefacts = load_artefacts(use_calibrated=True)
    model = artefacts["model"]
    pipeline = artefacts["pipeline"]

    low_risk_input = {
        "RevolvingUtilizationOfUnsecuredLines": 0.05,
        "age": 55,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "DebtRatio": 0.15,
        "MonthlyIncome": 12000.0,
        "NumberOfOpenCreditLinesAndLoans": 10,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 2,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 0,
    }

    res = generate_counterfactual_recourse(model, low_risk_input, pipeline, target_threshold=0.30)
    assert res["already_eligible"] is True
    assert res["original_probability"] <= 0.30


# ---------------------------------------------------------------------------
# Executive Narrative Tests
# ---------------------------------------------------------------------------


def test_executive_narrative_generation():
    sample_data = {
        "RevolvingUtilizationOfUnsecuredLines": 0.25,
        "age": 45,
        "MonthlyIncome": 7500.0,
        "DebtRatio": 0.30,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "NumberOfTimes90DaysLate": 0,
    }
    pred_res = {"probability": 0.045, "risk_category": "Low Risk"}
    shap_sample = {"RevolvingUtilizationOfUnsecuredLines": -0.15, "total_past_due": -0.45, "DebtRatio": 0.05}

    narrative = generate_executive_narrative(sample_data, pred_res, shap_contributions=shap_sample)

    assert "Favorable" in narrative["executive_headline"] or "Low" in narrative["executive_headline"]
    assert len(narrative["key_strengths"]) > 0
    assert len(narrative["plain_english_summary"]) > 50


# ---------------------------------------------------------------------------
# PDF Dossier Generator Tests
# ---------------------------------------------------------------------------


def test_pdf_dossier_generation():
    sample_data = {
        "RevolvingUtilizationOfUnsecuredLines": 0.30,
        "age": 42,
        "MonthlyIncome": 6500.0,
        "DebtRatio": 0.35,
        "NumberOfOpenCreditLinesAndLoans": 7,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "NumberOfTimes90DaysLate": 0,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 1,
    }
    pred_res = {"probability": 0.052, "risk_category": "Low Risk"}
    shap_sample = {"RevolvingUtilizationOfUnsecuredLines": -0.10, "DebtRatio": 0.04}
    narrative = generate_executive_narrative(sample_data, pred_res)

    pdf_bytes = generate_credit_dossier_pdf(
        applicant_data=sample_data,
        prediction_result=pred_res,
        shap_contributions=shap_sample,
        narrative_result=narrative,
    )

    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 1000
    assert pdf_bytes.startswith(b"%PDF")


# ---------------------------------------------------------------------------
# New FastAPI REST Endpoints Tests
# ---------------------------------------------------------------------------


def test_api_recourse_endpoint():
    payload = {
        "RevolvingUtilizationOfUnsecuredLines": 0.85,
        "age": 30,
        "NumberOfTime30-59DaysPastDueNotWorse": 2,
        "DebtRatio": 0.60,
        "MonthlyIncome": 3500.0,
        "NumberOfOpenCreditLinesAndLoans": 6,
        "NumberOfTimes90DaysLate": 1,
        "NumberRealEstateLoansOrLines": 0,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 1,
    }
    resp = client.post("/recourse", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "counterfactual_probability_pct" in data
    assert "actionable_steps" in data


def test_api_narrative_endpoint():
    payload = {
        "RevolvingUtilizationOfUnsecuredLines": 0.20,
        "age": 48,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "DebtRatio": 0.25,
        "MonthlyIncome": 9000.0,
        "NumberOfOpenCreditLinesAndLoans": 10,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 2,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 2,
    }
    resp = client.post("/narrative", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "executive_headline" in data
    assert "plain_english_summary" in data


def test_api_pdf_dossier_endpoint():
    payload = {
        "RevolvingUtilizationOfUnsecuredLines": 0.25,
        "age": 40,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "DebtRatio": 0.30,
        "MonthlyIncome": 6000.0,
        "NumberOfOpenCreditLinesAndLoans": 8,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 1,
    }
    resp = client.post("/dossier/pdf", json=payload)
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.content.startswith(b"%PDF")


def test_api_conformal_endpoint(monkeypatch, tmp_path):
    payload = {
        "RevolvingUtilizationOfUnsecuredLines": 0.25,
        "age": 40,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "DebtRatio": 0.30,
        "MonthlyIncome": 6000.0,
        "NumberOfOpenCreditLinesAndLoans": 8,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 1,
    }
    resp = client.post("/conformal", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["lower_bound"] <= data["point_probability"] <= data["upper_bound"] <= 1.0
    assert data["confidence_percentage"] == 95.0
    assert client.post("/conformal?confidence_level=0.99", json=payload).status_code == 400
    monkeypatch.setattr("src.api.CONFORMAL_QUANTILES_FILE", tmp_path / "missing.json")
    assert client.post("/conformal", json=payload).status_code == 503


def test_simulations_do_not_enter_monitoring(monkeypatch):
    logged = []
    monkeypatch.setattr("src.api.log_prediction", lambda *args, **kwargs: logged.append(args))
    payload = client.get("/examples").json()["presets"][0]["profile"]
    simulated = client.post("/predict?simulation=true", json=payload)
    assert simulated.status_code == 200
    assert not logged
    actual = client.post("/predict", json=payload)
    assert simulated.json()["monitoring_saved"] is None
    assert actual.json() == {**simulated.json(), "monitoring_saved": True}
    assert len(logged) == 1

    monkeypatch.setattr("src.api.log_predictions_batch", lambda *args, **kwargs: logged.append(args))
    batch = {"applicants": [payload]}
    preview = client.post("/predict/batch?simulation=true", json=batch)
    assert preview.status_code == 200
    assert len(logged) == 1
    assert preview.json()["monitoring_saved"] is None
    assert client.post("/predict/batch", json=batch).json() == {**preview.json(), "monitoring_saved": True}
    assert len(logged) == 2

    def unavailable(*args, **kwargs):
        raise OSError("Database unavailable")

    monkeypatch.setattr("src.api.log_prediction", unavailable)
    monkeypatch.setattr("src.api.log_predictions_batch", unavailable)
    assert client.post("/predict", json=payload).json() == {**simulated.json(), "monitoring_saved": False}
    assert client.post("/predict/batch", json=batch).json() == {**preview.json(), "monitoring_saved": False}


def test_conformal_rank_and_clipped_width():
    import numpy as np

    from src.conformal import calculate_conformal_interval, calibrate_conformal_quantiles

    q = calibrate_conformal_quantiles(np.zeros(19), np.arange(19) / 20)
    assert q == {"90": 0.85, "95": 0.9}
    assert calculate_conformal_interval(0.1, custom_quantile=0.5)["interval_width"] == 0.6


def test_conformal_empirical_coverage_nominal():
    import numpy as np

    from src.conformal import calibrate_conformal_quantiles, evaluate_conformal_coverage

    rng = np.random.default_rng(42)
    y_cal = rng.integers(0, 2, size=800)
    p_cal = np.clip(y_cal * 0.6 + rng.uniform(0.0, 0.4, size=800), 0.0, 1.0)
    y_test = rng.integers(0, 2, size=800)
    p_test = np.clip(y_test * 0.6 + rng.uniform(0.0, 0.4, size=800), 0.0, 1.0)

    q = calibrate_conformal_quantiles(y_cal, p_cal, confidence_levels=(0.90, 0.95))
    cov = evaluate_conformal_coverage(y_test, p_test, q)
    assert abs(cov["90"]["empirical_coverage"] - 0.90) <= 0.05
    assert abs(cov["95"]["empirical_coverage"] - 0.95) <= 0.05


def test_fairness_summary_metrics():
    import pandas as pd

    from src.fairness import compute_fairness_summary

    df_g = pd.DataFrame(
        [
            {"Age Group": "Under 30", "selection_rate": 0.15, "recall (TPR)": 0.70, "FPR": 0.10, "FNR": 0.30},
            {"Age Group": "Over 60", "selection_rate": 0.05, "recall (TPR)": 0.60, "FPR": 0.04, "FNR": 0.40},
        ]
    )
    summary = compute_fairness_summary(df_g)
    assert summary["demographic_parity_difference"] == 0.10
    assert summary["equal_opportunity_difference"] == 0.10


def test_batch_prediction_with_missing_values():
    import pandas as pd

    from src.predict import predict_batch

    df = pd.DataFrame(
        [
            {
                "RevolvingUtilizationOfUnsecuredLines": 0.25,
                "age": 42,
                "NumberOfTime30-59DaysPastDueNotWorse": 0,
                "DebtRatio": 0.30,
                "MonthlyIncome": None,
                "NumberOfOpenCreditLinesAndLoans": 6,
                "NumberOfTimes90DaysLate": 0,
                "NumberRealEstateLoansOrLines": 1,
                "NumberOfTime60-89DaysPastDueNotWorse": 0,
                "NumberOfDependents": None,
            }
        ]
    )
    res = predict_batch(df, use_calibrated=True)
    assert "default_probability" in res.columns
    assert 0.0 <= float(res["default_probability"].iloc[0]) <= 1.0


def test_api_model_info_and_performance():
    resp_info = client.get("/model/info")
    assert resp_info.status_code == 200
    info = resp_info.json()
    assert "best_model_name" in info
    assert info["feature_count"] == 17

    resp_perf = client.get("/model/performance")
    assert resp_perf.status_code == 200
    perf = resp_perf.json()
    assert [row["model"] for row in perf["models"]] == ["XGBoost"]
    assert perf["is_demo_model"] is True
    assert "calibration" in perf
    assert "conformal" in perf


def test_api_version_endpoint():
    resp = client.get("/version")
    assert resp.status_code == 200
    data = resp.json()
    assert "model_name" in data
    assert "git_sha" in data
    assert "training_date" in data


def test_api_key_auth_and_rate_limit(monkeypatch):
    from src import api as api_mod

    api_mod._rate_limit_buckets.clear()
    monkeypatch.setenv("CREDITWISE_API_KEY", "secret-test-key")
    payload = {
        "RevolvingUtilizationOfUnsecuredLines": 0.25,
        "age": 40,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "DebtRatio": 0.30,
        "MonthlyIncome": 6000.0,
        "NumberOfOpenCreditLinesAndLoans": 8,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 1,
    }
    resp_unauth = client.post("/predict", json=payload)
    assert resp_unauth.status_code == 401

    resp_ok = client.post("/predict", json=payload, headers={"X-API-Key": "secret-test-key"})
    assert resp_ok.status_code == 200

    monkeypatch.delenv("CREDITWISE_API_KEY", raising=False)
    monkeypatch.setenv("CREDITWISE_RATE_LIMIT_PER_MIN", "2")
    api_mod._rate_limit_buckets.clear()
    assert client.get("/health").status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/health").status_code == 429
    api_mod._rate_limit_buckets.clear()


def test_api_internal_error_hides_raw_exception(monkeypatch):
    from src import api as api_mod

    def _boom(*args, **kwargs):
        raise RuntimeError("sensitive internal stack detail")

    monkeypatch.setattr(api_mod, "predict_single", _boom)
    payload = {
        "RevolvingUtilizationOfUnsecuredLines": 0.25,
        "age": 40,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "DebtRatio": 0.30,
        "MonthlyIncome": 6000.0,
        "NumberOfOpenCreditLinesAndLoans": 8,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 1,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 500
    assert resp.json()["detail"] == "Internal server error."


def test_api_batch_empty_rejected():
    resp = client.post("/predict/batch", json={"applicants": []})
    assert resp.status_code == 400


def test_shap_explain_output_space_and_waterfall():
    import matplotlib.pyplot as plt

    from src.explainability import (
        FEATURE_DESCRIPTIONS,
        create_waterfall_figure,
        explain_single,
    )
    from src.feature_engineering import get_all_feature_names

    arts = load_artefacts(use_calibrated=True)
    all_feats = get_all_feature_names()
    for f in all_feats:
        assert f in FEATURE_DESCRIPTIONS, f"Missing description for {f}"

    sample = {
        "RevolvingUtilizationOfUnsecuredLines": 0.45,
        "age": 42,
        "NumberOfTime30-59DaysPastDueNotWorse": 1,
        "DebtRatio": 0.35,
        "MonthlyIncome": 5200.0,
        "NumberOfOpenCreditLinesAndLoans": 7,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 1,
    }
    res = explain_single(arts["model"], sample, arts["pipeline"], arts["feature_names"])
    assert res["output_space"] == "log-odds (margin)"
    assert abs(res["raw_prediction"] - (res["base_value"] + sum(res["raw_sv"]))) < 1e-4

    fig = create_waterfall_figure(res, sample)
    assert fig is not None
    plt.close(fig)


def test_counterfactual_strict_threshold_and_disclaimer():
    arts = load_artefacts(use_calibrated=True)
    sample = {
        "RevolvingUtilizationOfUnsecuredLines": 0.88,
        "age": 34,
        "NumberOfTime30-59DaysPastDueNotWorse": 2,
        "DebtRatio": 0.65,
        "MonthlyIncome": 3200.0,
        "NumberOfOpenCreditLinesAndLoans": 9,
        "NumberOfTimes90DaysLate": 1,
        "NumberRealEstateLoansOrLines": 0,
        "NumberOfTime60-89DaysPastDueNotWorse": 1,
        "NumberOfDependents": 2,
    }
    rec = generate_counterfactual_recourse(arts["model"], sample, arts["pipeline"], target_threshold=0.28)
    assert rec["modified_profile"]["age"] == 34
    assert rec["modified_profile"]["NumberOfDependents"] == 2
    assert "disclaimer" in rec
    if rec["is_recourse_found"]:
        assert rec["counterfactual_probability"] <= 0.28
