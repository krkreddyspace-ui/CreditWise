"""
CreditWise — Advanced Features Test Suite
=========================================
Unit and integration tests for:
- Actionable Algorithmic Recourse & Counterfactuals
- Natural Language Underwriter Executive Narrative Generator
- Automated PDF Loan Audit & Decision Dossier Generation
- FastAPI Endpoints for Recourse, Narrative, Model Info/Performance, and PDF Dossier
"""

import io
import pytest
import numpy as np
from fastapi.testclient import TestClient

from src.counterfactual import generate_counterfactual_recourse
from src.narrative import generate_executive_narrative
from src.pdf_generator import generate_credit_dossier_pdf
from src.predict import load_artefacts
from src.api import app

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
        "NumberOfDependents": 1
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
        "NumberOfDependents": 0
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
        "NumberOfTimes90DaysLate": 0
    }
    pred_res = {"probability": 0.045, "risk_category": "Low Risk"}
    shap_sample = {"RevolvingUtilizationOfUnsecuredLines": -0.15, "total_past_due": -0.45, "DebtRatio": 0.05}

    narrative = generate_executive_narrative(
        sample_data, pred_res, shap_contributions=shap_sample
    )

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
        "NumberOfDependents": 1
    }
    pred_res = {"probability": 0.052, "risk_category": "Low Risk"}
    shap_sample = {"RevolvingUtilizationOfUnsecuredLines": -0.10, "DebtRatio": 0.04}
    narrative = generate_executive_narrative(sample_data, pred_res)

    pdf_bytes = generate_credit_dossier_pdf(
        applicant_data=sample_data,
        prediction_result=pred_res,
        shap_contributions=shap_sample,
        narrative_result=narrative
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
        "NumberOfDependents": 1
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
        "NumberOfDependents": 2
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
        "NumberOfDependents": 1
    }
    resp = client.post("/dossier/pdf", json=payload)
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.content.startswith(b"%PDF")


def test_no_conformal_module_or_artifact_required():
    from pathlib import Path
    import sys
    assert not (Path("src") / "conformal.py").exists()
    assert not (Path("models") / "conformal_quantiles.json").exists()
    assert "src.conformal" not in sys.modules
    resp_conf = client.post("/conformal", json={})
    assert resp_conf.status_code == 404


def test_fairness_summary_metrics():
    import pandas as pd
    from src.fairness import compute_fairness_summary

    df_g = pd.DataFrame([
        {"Age Group": "Under 30", "selection_rate": 0.15, "recall (TPR)": 0.70, "FPR": 0.10, "FNR": 0.30},
        {"Age Group": "Over 60", "selection_rate": 0.05, "recall (TPR)": 0.60, "FPR": 0.04, "FNR": 0.40},
    ])
    summary = compute_fairness_summary(df_g)
    assert summary["demographic_parity_difference"] == 0.10
    assert summary["equal_opportunity_difference"] == 0.10


def test_batch_prediction_with_missing_values():
    import pandas as pd
    from src.predict import predict_batch

    df = pd.DataFrame([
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
    ])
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
    assert len(perf["models"]) == 4
    assert "calibration" in perf
    assert "conformal" not in perf


def test_api_batch_empty_rejected():
    resp = client.post("/predict/batch", json={"applicants": []})
    assert resp.status_code == 400


def test_shap_explain_output_space_and_waterfall():
    import matplotlib.pyplot as plt
    from src.explainability import explain_single, create_waterfall_figure, FEATURE_DESCRIPTIONS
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
