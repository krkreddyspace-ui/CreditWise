"""
CreditWise — Hardened Production REST API Microservice
=====================================================
FastAPI microservice providing REST endpoints for single-applicant and
vectorized batch predictions, SHAP explanations, split-conformal intervals,
constrained counterfactual recourse, executive narratives, PDF dossiers,
and model/version metadata.
"""

import datetime
import json
import logging
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

# Ensure repo root is on Python path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (
    APP_DISCLAIMER,
    CALIBRATION_RESULTS_FILE,
    CONFORMAL_QUANTILES_FILE,
    CREDITWISE_ENV,
    DECISION_SUPPORT_LABELS,
    DEFAULT_CORS_ORIGINS,
    DEFAULT_RATE_LIMIT_PER_MIN,
    MAX_BATCH_SIZE,
    MODEL_METADATA_FILE,
    RISK_THRESHOLDS,
)
from src.conformal import calculate_conformal_interval
from src.counterfactual import generate_counterfactual_recourse
from src.explainability import explain_single
from src.monitoring import log_prediction, log_predictions_batch
from src.narrative import generate_executive_narrative
from src.pdf_generator import generate_credit_dossier_pdf
from src.predict import (
    load_artefacts,
    predict_batch,
    predict_single,
    validate_applicant_input,
)


def _get_cors_origins() -> list[str]:
    raw = os.environ.get("CREDITWISE_CORS_ORIGINS", "").strip()
    if raw:
        return [o.strip() for o in raw.split(",") if o.strip()]
    return list(DEFAULT_CORS_ORIGINS)


def _get_git_sha() -> str:
    env_sha = os.environ.get("CREDITWISE_GIT_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


# Initialize FastAPI App
app = FastAPI(
    title="CreditWise REST API",
    description="Explainable AI Framework for Credit Risk Assessment and Loan Decision Support.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Log full traceback server-side and return a sanitized 500 without raw exception text."""
    logger.exception("Unhandled server error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error."},
    )


app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)

# In-memory sliding-window rate limit buckets (per client IP)
_rate_limit_buckets: dict[str, list[float]] = defaultdict(list)


@app.middleware("http")
async def security_and_logging_middleware(request: Request, call_next):
    """Enforces optional X-API-Key auth, per-IP rate limiting, and JSON request logging."""
    t0 = time.perf_counter()
    client_ip = request.client.host if request.client else "unknown"
    path = request.url.path

    # 1. Optional API-Key header auth (disabled when CREDITWISE_API_KEY is unset)
    expected_key = os.environ.get("CREDITWISE_API_KEY", "").strip()
    public_paths = {"/", "/health", "/version", "/docs", "/redoc", "/openapi.json"}
    if expected_key and path not in public_paths:
        provided = request.headers.get("X-API-Key", "")
        if provided != expected_key:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Invalid or missing API key."},
            )

    # 2. Per-IP sliding-window rate limiting
    limit = int(os.environ.get("CREDITWISE_RATE_LIMIT_PER_MIN", str(DEFAULT_RATE_LIMIT_PER_MIN)))
    if limit > 0:
        now = time.time()
        window_start = now - 60.0
        timestamps = [ts for ts in _rate_limit_buckets[client_ip] if ts >= window_start]
        if len(timestamps) >= limit:
            _rate_limit_buckets[client_ip] = timestamps
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"detail": "Rate limit exceeded. Try again later."},
            )
        timestamps.append(now)
        _rate_limit_buckets[client_ip] = timestamps

    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001 — global boundary logs traceback and returns sanitized 500
        logger.exception("Unhandled server error on %s %s", request.method, path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error."},
        )
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        json.dumps(
            {
                "method": request.method,
                "path": path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
                "client_ip": client_ip,
            }
        )
    )
    return response


# Global Artefact Storage
_artefacts_cache: dict[str, Any] = {}


def get_system_artefacts() -> dict[str, Any]:
    """Lazy loader for system artifacts (reloads automatically if champion pointer changes)."""
    from src.registry import get_champion_dir

    champ_key = str(get_champion_dir() or "")
    if _artefacts_cache and _artefacts_cache.get("_champion_dir") != champ_key:
        _artefacts_cache.clear()
    if not _artefacts_cache:
        try:
            artefacts = load_artefacts(use_calibrated=True)
            _artefacts_cache.update(artefacts)
            _artefacts_cache["_champion_dir"] = champ_key
        except (FileNotFoundError, OSError, ValueError, RuntimeError) as e:
            logger.exception("Failed to load CreditWise model artefacts: %s", e)
            raise RuntimeError("Model artefacts unavailable.") from e
    return _artefacts_cache


class ApplicantProfile(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    RevolvingUtilizationOfUnsecuredLines: float = Field(..., ge=0.0, le=100.0)
    age: int = Field(..., ge=18, le=110)
    NumberOfTime30_59DaysPastDueNotWorse: int = Field(
        0, ge=0, le=50, alias="NumberOfTime30-59DaysPastDueNotWorse"
    )
    DebtRatio: float = Field(..., ge=0.0, le=100.0)
    MonthlyIncome: float | None = Field(5500.0, ge=0.0)
    NumberOfOpenCreditLinesAndLoans: int = Field(..., ge=0, le=100)
    NumberOfTimes90DaysLate: int = Field(0, ge=0, le=50)
    NumberRealEstateLoansOrLines: int = Field(..., ge=0, le=50)
    NumberOfTime60_89DaysPastDueNotWorse: int = Field(
        0, ge=0, le=50, alias="NumberOfTime60-89DaysPastDueNotWorse"
    )
    NumberOfDependents: int | None = Field(1, ge=0, le=20)

    def to_raw_dict(self) -> dict[str, Any]:
        return {
            "RevolvingUtilizationOfUnsecuredLines": self.RevolvingUtilizationOfUnsecuredLines,
            "age": self.age,
            "NumberOfTime30-59DaysPastDueNotWorse": self.NumberOfTime30_59DaysPastDueNotWorse,
            "DebtRatio": self.DebtRatio,
            "MonthlyIncome": self.MonthlyIncome,
            "NumberOfOpenCreditLinesAndLoans": self.NumberOfOpenCreditLinesAndLoans,
            "NumberOfTimes90DaysLate": self.NumberOfTimes90DaysLate,
            "NumberRealEstateLoansOrLines": self.NumberRealEstateLoansOrLines,
            "NumberOfTime60-89DaysPastDueNotWorse": self.NumberOfTime60_89DaysPastDueNotWorse,
            "NumberOfDependents": self.NumberOfDependents,
        }


class SinglePredictionResponse(BaseModel):
    probability: float
    probability_percentage: float
    risk_category: str
    decision_support: str
    disclaimer: str = Field(APP_DISCLAIMER)


class BatchPredictionRequest(BaseModel):
    applicants: list[ApplicantProfile]


class BatchPredictionResponse(BaseModel):
    total_processed: int
    predictions: list[SinglePredictionResponse]


class FeatureImpact(BaseModel):
    feature: str
    applicant_value: Any
    shap_value: float
    direction: str


class ExplanationResponse(BaseModel):
    probability: float
    risk_category: str
    top_contributing_factors: list[FeatureImpact]


class ConformalResponse(BaseModel):
    point_probability: float
    lower_bound: float
    upper_bound: float
    lower_bound_pct: float
    upper_bound_pct: float
    interval_width: float
    confidence_level: float
    confidence_percentage: float
    margin_of_error: float


class RecourseResponse(BaseModel):
    original_probability_pct: float
    target_probability: float
    counterfactual_probability_pct: float
    risk_reduction_pp: float
    total_cost: float
    is_recourse_found: bool
    already_eligible: bool
    actionable_steps: list[Any]
    delta_table: list[dict[str, Any]]


class NarrativeResponse(BaseModel):
    executive_headline: str
    tone_verdict: str
    underwriting_recommendation: str
    plain_english_summary: str
    key_strengths: list[str]
    key_risk_drivers: list[str]


def _handle_unexpected_error(context: str, err: Exception) -> HTTPException:
    logger.exception("%s failed: %s", context, err)
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Internal server error.",
    )


# Routes
@app.get("/", tags=["System Information"])
def root_info():
    """Returns API overview and documentation links."""
    return {
        "title": "CreditWise Explainable AI REST API",
        "status": "online",
        "documentation": "/docs",
        "disclaimer": APP_DISCLAIMER,
    }


@app.get("/health", tags=["System Information"])
def health_check():
    """System health check endpoint verifying model artifact readiness."""
    try:
        arts = get_system_artefacts()
        meta = arts.get("metadata", {})
        return {
            "status": "healthy",
            "environment": CREDITWISE_ENV,
            "model_name": meta.get("best_model_name", "Unknown"),
            "model_version": meta.get("model_version", "1.0.0"),
            "is_synthetic_demo": bool(meta.get("is_synthetic_demo", False)),
            "features_count": len(arts.get("feature_names", [])),
            "pipeline_ready": arts.get("pipeline") is not None,
        }
    except (RuntimeError, FileNotFoundError, OSError) as e:
        logger.exception("Health check failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service unavailable: model artefacts not ready.",
        ) from e


@app.get("/version", tags=["System Information"])
def get_version():
    """Returns model name, version, training date, git SHA, dataset hash, and metrics."""
    arts = get_system_artefacts()
    meta = arts.get("metadata", {})
    training_date = meta.get("training_date")
    if not training_date and MODEL_METADATA_FILE.exists():
        mtime = MODEL_METADATA_FILE.stat().st_mtime
        training_date = datetime.datetime.fromtimestamp(mtime, tz=datetime.UTC).isoformat()
    return {
        "api_version": app.version,
        "model_name": meta.get("best_model_name", "Unknown"),
        "model_version": meta.get("model_version", "1.0.0"),
        "git_sha": _get_git_sha(),
        "training_date": training_date or "unknown",
        "dataset_hash": meta.get("dataset_hash", "unknown"),
        "metrics": meta.get("all_metrics", []),
    }


@app.get("/model/info", tags=["System Information"])
def get_model_info():
    """Returns loaded model metadata, feature list, and risk thresholds."""
    arts = get_system_artefacts()
    meta = arts.get("metadata", {})
    return {
        "best_model_name": meta.get("best_model_name", "Unknown"),
        "feature_count": len(arts.get("feature_names", [])),
        "feature_names": arts.get("feature_names", []),
        "risk_thresholds": RISK_THRESHOLDS,
        "dataset_size": meta.get("dataset_size"),
        "train_set_size": meta.get("train_set_size"),
        "cal_set_size": meta.get("cal_set_size"),
        "test_set_size": meta.get("test_set_size"),
        "random_seed": meta.get("random_seed"),
    }


@app.get("/model/performance", tags=["System Information"])
def get_model_performance():
    """Returns model comparison metrics, calibration, and conformal evaluation results."""
    arts = get_system_artefacts()
    meta = arts.get("metadata", {})

    cal_results = {}
    if CALIBRATION_RESULTS_FILE.exists():
        with open(CALIBRATION_RESULTS_FILE, encoding="utf-8") as f:
            cal_results = json.load(f)

    conformal_results = {}
    if CONFORMAL_QUANTILES_FILE.exists():
        with open(CONFORMAL_QUANTILES_FILE, encoding="utf-8") as f:
            conformal_results = json.load(f)

    return {
        "best_model_name": meta.get("best_model_name"),
        "models": meta.get("all_metrics", []),
        "calibration": cal_results,
        "conformal": conformal_results,
    }


@app.post("/predict", response_model=SinglePredictionResponse, tags=["Inference"])
def predict_applicant_risk(profile: ApplicantProfile):
    """Computes default probability and risk classification for a single loan applicant."""
    try:
        arts = get_system_artefacts()
        validated = validate_applicant_input(profile.to_raw_dict())
        res = predict_single(validated, use_calibrated=True)
        prob = res["default_probability"]
        model_ver = str(arts.get("metadata", {}).get("model_version", "1.0.0"))
        try:
            log_prediction(validated, prob, res["risk_label"], model_version=model_ver)
        except Exception as log_err:  # noqa: BLE001 — best-effort monitoring write must not fail inference
            logger.warning("Monitoring log failed: %s", log_err)
        return SinglePredictionResponse(
            probability=prob,
            probability_percentage=round(prob * 100.0, 2),
            risk_category=res["risk_label"],
            decision_support=res["decision_support"],
            disclaimer=APP_DISCLAIMER,
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch_applicants(batch: BatchPredictionRequest):
    """Executes vectorized batch risk assessment in a single pipeline call."""
    if not batch.applicants:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Applicant batch list cannot be empty.",
        )
    if len(batch.applicants) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch size exceeds maximum allowed limit ({MAX_BATCH_SIZE}).",
        )

    try:
        arts = get_system_artefacts()
        validated_rows = [validate_applicant_input(a.to_raw_dict()) for a in batch.applicants]
        df_batch = pd.DataFrame(validated_rows)
        scored_df = predict_batch(df_batch, use_calibrated=True)
        model_ver = str(arts.get("metadata", {}).get("model_version", "1.0.0"))

        try:
            log_predictions_batch(
                validated_rows,
                scored_df["default_probability"].tolist(),
                scored_df["risk_label"].tolist(),
                model_version=model_ver,
            )
        except Exception as log_err:  # noqa: BLE001 — best-effort monitoring write must not fail inference
            logger.warning("Batch monitoring log failed: %s", log_err)

        responses = []
        for prob, cat, label in zip(
            scored_df["default_probability"],
            scored_df["risk_category"],
            scored_df["risk_label"],
            strict=True,
        ):
            p = float(prob)
            responses.append(
                SinglePredictionResponse(
                    probability=p,
                    probability_percentage=round(p * 100.0, 2),
                    risk_category=str(label),
                    decision_support=DECISION_SUPPORT_LABELS.get(str(cat), ""),
                    disclaimer=APP_DISCLAIMER,
                )
            )
        return BatchPredictionResponse(total_processed=len(responses), predictions=responses)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@app.post("/explain", response_model=ExplanationResponse, tags=["Explainability"])
def explain_applicant_risk(profile: ApplicantProfile):
    """Generates local SHAP feature contribution breakdown."""
    try:
        arts = get_system_artefacts()
        raw_dict = profile.to_raw_dict()
        validated = validate_applicant_input(raw_dict)
        pred_res = predict_single(validated, use_calibrated=True)

        shap_exp = explain_single(arts["model"], validated, arts["pipeline"], arts["feature_names"])
        shap_vals = shap_exp.get("shap_values", {})
        sorted_items = sorted(shap_vals.items(), key=lambda x: abs(x[1]), reverse=True)

        impacts = [
            FeatureImpact(
                feature=feat,
                applicant_value=raw_dict.get(feat, "N/A"),
                shap_value=round(float(val), 4),
                direction="Increases Risk" if val > 0 else "Decreases Risk",
            )
            for feat, val in sorted_items[:8]
        ]
        return ExplanationResponse(
            probability=pred_res["default_probability"],
            risk_category=pred_res["risk_label"],
            top_contributing_factors=impacts,
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@app.post("/conformal", response_model=ConformalResponse, tags=["Uncertainty Quantification"])
def evaluate_conformal_uncertainty(profile: ApplicantProfile, confidence_level: float = 0.95):
    """Computes split-conformal prediction interval calibrated on the validation split."""
    try:
        validated = validate_applicant_input(profile.to_raw_dict())
        pred_res = predict_single(validated, use_calibrated=True)
        res = calculate_conformal_interval(pred_res["default_probability"], confidence_level=confidence_level)
        return ConformalResponse(**res)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@app.post("/recourse", response_model=RecourseResponse, tags=["Explainability"])
def get_actionable_recourse(profile: ApplicantProfile, target_threshold: float = 0.28):
    """Generates minimal-cost constrained counterfactual steps."""
    try:
        arts = get_system_artefacts()
        validated = validate_applicant_input(profile.to_raw_dict())
        res = generate_counterfactual_recourse(
            arts["model"], validated, arts["pipeline"], target_threshold=target_threshold
        )
        return RecourseResponse(**res)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@app.post("/narrative", response_model=NarrativeResponse, tags=["Explainability"])
def get_executive_narrative(profile: ApplicantProfile):
    """Generates deterministic SHAP-grounded template narrative report."""
    try:
        arts = get_system_artefacts()
        validated = validate_applicant_input(profile.to_raw_dict())
        pred_res = predict_single(validated, use_calibrated=True)
        prob = pred_res["default_probability"]

        shap_exp = explain_single(arts["model"], validated, arts["pipeline"], arts["feature_names"])
        narrative = generate_executive_narrative(
            validated,
            {"probability": prob, "risk_category": pred_res["risk_label"]},
            shap_contributions=shap_exp.get("shap_values", {}),
        )
        return NarrativeResponse(**narrative)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@app.post("/dossier/pdf", tags=["Reporting"])
def download_pdf_dossier(profile: ApplicantProfile):
    """Generates and downloads an institutional PDF Credit Risk Dossier."""
    try:
        arts = get_system_artefacts()
        validated = validate_applicant_input(profile.to_raw_dict())
        pred_res = predict_single(validated, use_calibrated=True)
        prob = pred_res["default_probability"]

        shap_exp = explain_single(arts["model"], validated, arts["pipeline"], arts["feature_names"])
        shap_vals = shap_exp.get("shap_values", {})

        narrative = generate_executive_narrative(
            validated,
            {"probability": prob, "risk_category": pred_res["risk_label"]},
            shap_contributions=shap_vals,
        )
        recourse = generate_counterfactual_recourse(arts["model"], validated, arts["pipeline"])

        pdf_bytes = generate_credit_dossier_pdf(
            applicant_data=validated,
            prediction_result={"probability": prob, "risk_category": pred_res["risk_label"]},
            shap_contributions=shap_vals,
            narrative_result=narrative,
            counterfactual_result=recourse,
            model_name=arts.get("metadata", {}).get("best_model_name", "XGBoost (Unweighted)"),
            shap_output_space=shap_exp.get("output_space", "log-odds (margin)"),
            risk_thresholds=RISK_THRESHOLDS,
        )
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=CreditWise_Audit_Dossier.pdf"},
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)
