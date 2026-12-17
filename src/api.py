"""
CreditWise — Hardened Production REST API Microservice
=====================================================
FastAPI microservice providing REST endpoints for single-applicant and
vectorized batch predictions, SHAP explanations, split-conformal intervals,
constrained counterfactual recourse, executive narratives, PDF dossiers,
and model/version metadata.
"""

import asyncio
import datetime
import json
import logging
import math
import os
import sqlite3
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

# Ensure repo root is on Python path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

WEB_DIR = REPO_ROOT / "web"
WEB_SITE_DIR = WEB_DIR / "site"
WEB_SHARED_DIR = WEB_DIR / "shared"
WEB_APP_DIST_DIR = WEB_DIR / "app" / "dist"

from src.config import (
    AGE_ABLATION_FILE,
    APP_DISCLAIMER,
    CALIBRATION_RESULTS_FILE,
    CONFORMAL_QUANTILES_FILE,
    CREDITWISE_ENV,
    DECISION_ASSUMPTIONS,
    DECISION_COMPARISON_FILE,
    DECISION_SUPPORT_LABELS,
    DEFAULT_CORS_ORIGINS,
    DEFAULT_RATE_LIMIT_PER_MIN,
    FAIRNESS_MITIGATION_FILE,
    FAIRNESS_SUMMARY_FILE,
    IV_TABLE_FILE,
    MAX_BATCH_SIZE,
    MODEL_METADATA_FILE,
    MONITORING_DB_FILE,
    MONOTONIC_COMPARISON_FILE,
    PSI_ALERT_THRESHOLD,
    PSI_WARN_THRESHOLD,
    REFERENCE_STATS_FILE,
    RESULTS_DIR,
    RISK_LABELS,
    RISK_THRESHOLDS,
    SCORECARD_BASE_ODDS,
    SCORECARD_BASE_SCORE,
    SCORECARD_COMPARISON_FILE,
    SCORECARD_FILE,
    SCORECARD_PDO,
    WEB_RESULTS_FILE,
)
from src.conformal import QuantilesUnavailable, calculate_conformal_interval
from src.counterfactual import generate_counterfactual_recourse
from src.explainability import explain_single
from src.export_ui_data import _sanitize_json
from src.monitoring import (
    POSTGRES_URL,
    aggregate_drift,
    init_monitoring_db,
    load_logged_predictions,
    load_reference,
    log_prediction,
    log_predictions_batch,
    prediction_count,
)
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


class FieldErrorDetail(BaseModel):
    field: str
    loc: list[str | int]
    message: str
    type: str


class ValidationErrorResponse(BaseModel):
    error: str = "validation_error"
    detail: str
    field_errors: list[FieldErrorDetail]


class RateLimitErrorResponse(BaseModel):
    error: str = "rate_limit_exceeded"
    detail: str
    retry_after_seconds: int
    limit_per_minute: int


class ApiErrorResponse(BaseModel):
    error: str = "server_error"
    detail: str


class HealthResponse(BaseModel):
    status: str
    environment: str
    model_name: str
    model_version: str
    is_synthetic_demo: bool
    is_demo_model: bool
    features_count: int
    pipeline_ready: bool


class VersionResponse(BaseModel):
    api_version: str
    model_name: str
    model_version: str
    is_demo_model: bool
    git_sha: str
    training_date: str
    dataset_hash: str
    metrics: list[dict[str, Any]]


class ResultsSummaryResponse(BaseModel):
    schema_version: str
    generated_at: str
    git_sha: str
    is_demo_model: bool
    results_origin: str
    results_belong_to_real_model: bool
    serving_is_demo_model: bool
    results_note: str
    provenance_note: str
    blocks: dict[str, Any]
    missing: list[dict[str, Any]]


class DecisionThresholdBand(BaseModel):
    category: str
    label: str
    decision_support: str
    min_inclusive: float
    max_exclusive: float | None = None


class DecisionThresholdsResponse(BaseModel):
    active_risk_thresholds: dict[str, float]
    active_policy_note: str
    bands: list[DecisionThresholdBand]
    cost_assumptions: dict[str, float]
    cost_comparison_available: bool
    cost_comparison: list[dict[str, Any]]


class DriftSignalItem(BaseModel):
    signal: str
    psi: float
    status: str


class DriftReportResponse(BaseModel):
    psi_warn_threshold: float
    psi_alert_threshold: float
    logged_predictions_count: int
    reference_available: bool
    has_drift_data: bool
    alert_count: int
    warning_count: int
    items: list[DriftSignalItem]


class FairnessSummaryResponse(BaseModel):
    available: bool
    threshold: float
    age_summary: dict[str, Any] | None = None
    dependents_summary: dict[str, Any] | None = None
    age_groups: list[dict[str, Any]]
    dependents_groups: list[dict[str, Any]]
    mitigation_before_after: list[dict[str, Any]]
    age_ablation: list[dict[str, Any]]
    missing_files: list[str]


class ScoreBandInfo(BaseModel):
    band_label: str
    min_score_inclusive: int
    max_score_exclusive: int | None = None
    reference_good_bad_odds: float
    implied_default_prob: float


class ScorecardSummaryResponse(BaseModel):
    available: bool
    scorecard_model_loaded: bool
    base_score: int
    pdo: int
    base_odds: float
    score_bands: list[ScoreBandInfo]
    iv_table: list[dict[str, Any]]
    scorecard_comparison: list[dict[str, Any]]
    monotonic_comparison: list[dict[str, Any]]
    missing_files: list[str]


# Initialize FastAPI App
app = FastAPI(
    title="CreditWise REST API",
    description=(
        "Explainable AI Framework for Credit Risk Assessment and Loan Decision Support.\n\n"
        "### Standard UI Error Shapes\n"
        "- **422 Unprocessable Entity (`ValidationErrorResponse`)**: returns `error='validation_error'`, "
        "`detail`, and `field_errors` with `{field, loc, message, type}` mapped to request fields.\n"
        "- **429 Too Many Requests (`RateLimitErrorResponse`)**: returns `Retry-After` HTTP header plus "
        "`retry_after_seconds` and `limit_per_minute`.\n"
        "- **500 Internal Server Error (`ApiErrorResponse`)**: returns sanitized `{error, detail}` without "
        "stack traces or server paths."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    responses={
        422: {"model": ValidationErrorResponse, "description": "Field-level input validation errors"},
        429: {"model": RateLimitErrorResponse, "description": "Per-IP rate limit exceeded"},
        500: {"model": ApiErrorResponse, "description": "Sanitized internal server error"},
    },
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return UI-friendly 422 field errors mapped directly to ApplicantProfile field keys."""
    field_errors = []
    for err in exc.errors():
        loc = list(err.get("loc", []))
        trimmed_loc = loc[1:] if loc and loc[0] == "body" else loc
        field_key = ".".join(str(part) for part in trimmed_loc) if trimmed_loc else "request"
        field_errors.append(
            {
                "field": field_key,
                "loc": loc,
                "message": str(err.get("msg", "Invalid value")),
                "type": str(err.get("type", "value_error")),
            }
        )
    count = len(field_errors)
    noun = "validation error" if count == 1 else "validation errors"
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "validation_error",
            "detail": f"{count} {noun} in request payload.",
            "field_errors": field_errors,
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Log full traceback server-side and return a sanitized 500 without raw exception text."""
    logger.exception("Unhandled server error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "server_error", "detail": "Internal server error."},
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
    is_static_site_asset = False
    if request.method == "GET" and WEB_SITE_DIR.is_dir():
        rel_site = path.lstrip("/")
        if rel_site:
            candidate = (WEB_SITE_DIR / rel_site).resolve()
            try:
                is_static_site_asset = (
                    candidate.is_relative_to(WEB_SITE_DIR.resolve()) and candidate.is_file()
                )
            except ValueError:
                is_static_site_asset = False
    is_public = path in public_paths or path.startswith(("/app", "/shared")) or is_static_site_asset
    if expected_key and not is_public:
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
            retry_after = max(1, math.ceil(60.0 - (now - timestamps[0]))) if timestamps else 60
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                headers={"Retry-After": str(retry_after)},
                content={
                    "error": "rate_limit_exceeded",
                    "detail": "Rate limit exceeded. Try again later.",
                    "retry_after_seconds": retry_after,
                    "limit_per_minute": limit,
                },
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
    if request.method == "POST" or path == "/monitoring/drift":
        response.headers["Cache-Control"] = "no-store"
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=()")
    if not path.startswith(("/docs", "/redoc")):
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault(
            "Content-Security-Policy",
            (
                "default-src 'self'; "
                "script-src 'self'; "
                "style-src 'self' https://fonts.googleapis.com; "
                "style-src-attr 'unsafe-inline'; "
                "font-src 'self' https://fonts.gstatic.com; "
                "img-src 'self' data: blob:; "
                "connect-src 'self'; "
                "object-src 'none'; "
                "base-uri 'self'; "
                "form-action 'self'; "
                "frame-ancestors 'none'"
            ),
        )
    logger.info(
        json.dumps(
            {
                "method": request.method,
                "path": path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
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


class ExampleApplicantPreset(BaseModel):
    id: str
    title: str
    summary: str
    is_illustrative: bool = True
    profile: ApplicantProfile


class ExamplesResponse(BaseModel):
    is_illustrative: bool = True
    source_note: str
    presets: list[ExampleApplicantPreset]


class SinglePredictionResponse(BaseModel):
    probability: float
    probability_percentage: float
    risk_category: str
    decision_support: str
    monitoring_saved: bool | None = None
    disclaimer: str = Field(APP_DISCLAIMER)


class BatchPredictionRequest(BaseModel):
    applicants: list[ApplicantProfile]


class BatchPredictionResponse(BaseModel):
    total_processed: int
    monitoring_saved: bool | None = None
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
def root_info(request: Request):
    """Serves the static showcase to browsers or API overview JSON to API clients."""
    accept = request.headers.get("accept", "")
    site_index = WEB_SITE_DIR / "index.html"
    if "text/html" in accept and site_index.is_file():
        return FileResponse(site_index)
    return {
        "title": "CreditWise Explainable AI REST API",
        "status": "online",
        "documentation": "/docs",
        "showcase": "/",
        "app": "/app",
        "disclaimer": APP_DISCLAIMER,
    }


@app.get("/app", include_in_schema=False)
def serve_web_app_root():
    """Serves the built React console directly at /app without requiring a trailing slash."""
    app_index = WEB_APP_DIST_DIR / "index.html"
    if not app_index.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Web console build not found. Run `npm run build` first.",
        )
    return FileResponse(app_index)


@app.get("/health", response_model=HealthResponse, tags=["System Information"])
def health_check():
    """System health check endpoint verifying model artifact readiness."""
    try:
        arts = get_system_artefacts()
        meta = arts.get("metadata", {})
        is_demo = bool(meta.get("is_synthetic_demo", False))
        return {
            "status": "healthy",
            "environment": CREDITWISE_ENV,
            "model_name": meta.get("best_model_name", "Unknown"),
            "model_version": meta.get("model_version", "1.0.0"),
            "is_synthetic_demo": is_demo,
            "is_demo_model": is_demo,
            "features_count": len(arts.get("feature_names", [])),
            "pipeline_ready": arts.get("pipeline") is not None,
        }
    except (RuntimeError, FileNotFoundError, OSError) as e:
        logger.exception("Health check failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service unavailable: model artefacts not ready.",
        ) from e


@app.get("/version", response_model=VersionResponse, tags=["System Information"])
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
        "is_demo_model": bool(meta.get("is_synthetic_demo", False)),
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


def _model_report(arts: dict[str, Any], path: Path) -> Path:
    champion = arts.get("_champion_dir")
    return Path(champion) / path.name if champion else path


@app.get("/model/performance", tags=["System Information"])
def get_model_performance():
    """Returns model comparison metrics, calibration, and conformal evaluation results."""
    arts = get_system_artefacts()
    meta = arts.get("metadata", {})

    cal_results = {}
    calibration_file = _model_report(arts, CALIBRATION_RESULTS_FILE)
    if calibration_file.exists():
        with open(calibration_file, encoding="utf-8") as f:
            cal_results = json.load(f)

    conformal_results = {}
    conformal_file = _model_report(arts, CONFORMAL_QUANTILES_FILE)
    if conformal_file.exists():
        with open(conformal_file, encoding="utf-8") as f:
            conformal_results = json.load(f)

    return {
        "best_model_name": meta.get("best_model_name"),
        "models": meta.get("all_metrics", []),
        "is_demo_model": bool(meta.get("is_synthetic_demo")),
        "model_version": meta.get("model_version", "1.0.0"),
        "calibration": cal_results,
        "conformal": conformal_results,
    }


def _read_csv_records_if_exists(path: Path) -> list[dict[str, Any]]:
    if not Path(path).is_file():
        return []
    df = pd.read_csv(path)
    return list(_sanitize_json(df.to_dict(orient="records")))


def _read_json_if_exists(path: Path) -> Any | None:
    if not Path(path).is_file():
        return None
    return _sanitize_json(json.loads(Path(path).read_text(encoding="utf-8")))


@app.get(
    "/results/summary",
    response_model=ResultsSummaryResponse,
    tags=["Monitoring & Governance"],
    responses={404: {"model": ApiErrorResponse, "description": "results.json export not found"}},
)
def get_results_summary():
    """Returns provenance-backed benchmark summary from web/shared/results.json."""
    results_path = Path(WEB_RESULTS_FILE)
    if not results_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Results summary not found. Run `python -m src.export_ui_data` first.",
        )
    data = json.loads(results_path.read_text(encoding="utf-8"))

    try:
        runtime = get_system_artefacts().get("metadata", {})
    except RuntimeError:
        runtime = {}
    serving_demo = bool(runtime.get("is_synthetic_demo"))
    benchmark = data.get("blocks", {}).get("champion") or {}

    belongs_real = bool(data.get("results_belong_to_real_model", not data.get("is_demo_model", False)))
    if belongs_real and serving_demo:
        note = (
            "These benchmark numbers belong to the real Kaggle-trained model; the running API is "
            "currently serving the synthetic demo fallback model for live predictions."
        )
    elif belongs_real:
        note = "Historical results from the real Kaggle-trained model."
        if not runtime:
            note += " Live model identity unavailable."
        elif all(
            runtime.get(k) and runtime[k] == benchmark.get(k) for k in ("model_version", "dataset_hash")
        ):
            note += " Model version and dataset hash match the live model."
        else:
            note += " These results are not verified for the live model."
    else:
        note = "These benchmark numbers were exported from synthetic demonstration artefacts."

    note += f" Benchmark version: {benchmark.get('model_version', 'unknown')}. Live version: {runtime.get('model_version', '1.0.0' if runtime else 'unavailable')}."
    return ResultsSummaryResponse(
        schema_version=str(data.get("schema_version", "1.0.0")),
        generated_at=str(data.get("generated_at", "")),
        git_sha=str(data.get("git_sha", "unknown")),
        is_demo_model=bool(data.get("is_demo_model", False)),
        results_origin=str(data.get("results_origin", "trained_model_artefacts")),
        results_belong_to_real_model=belongs_real,
        serving_is_demo_model=serving_demo,
        results_note=note,
        provenance_note=str(data.get("provenance_note", "")),
        blocks=dict(data.get("blocks", {})),
        missing=list(data.get("missing", [])),
    )


@app.get(
    "/decision/thresholds",
    response_model=DecisionThresholdsResponse,
    tags=["Inference"],
)
def get_decision_thresholds():
    """Returns the active /predict classification thresholds and cost-optimized comparison."""
    low_max = float(RISK_THRESHOLDS["low_max"])
    med_max = float(RISK_THRESHOLDS["medium_max"])
    bands = [
        DecisionThresholdBand(
            category="low",
            label=RISK_LABELS["low"],
            decision_support=DECISION_SUPPORT_LABELS["low"],
            min_inclusive=0.0,
            max_exclusive=low_max,
        ),
        DecisionThresholdBand(
            category="medium",
            label=RISK_LABELS["medium"],
            decision_support=DECISION_SUPPORT_LABELS["medium"],
            min_inclusive=low_max,
            max_exclusive=med_max,
        ),
        DecisionThresholdBand(
            category="high",
            label=RISK_LABELS["high"],
            decision_support=DECISION_SUPPORT_LABELS["high"],
            min_inclusive=med_max,
            max_exclusive=None,
        ),
    ]
    cost_rows = _read_csv_records_if_exists(Path(DECISION_COMPARISON_FILE))
    return DecisionThresholdsResponse(
        active_risk_thresholds={k: float(v) for k, v in RISK_THRESHOLDS.items()},
        active_policy_note=(
            f"/predict classifies Low Risk (< {low_max:.2f}), Medium Risk "
            f"[{low_max:.2f}, {med_max:.2f}), and High Risk (>= {med_max:.2f})."
        ),
        bands=bands,
        cost_assumptions={k: float(v) for k, v in DECISION_ASSUMPTIONS.items()},
        cost_comparison_available=bool(cost_rows),
        cost_comparison=cost_rows,
    )


@app.get(
    "/monitoring/drift",
    response_model=DriftReportResponse,
    tags=["Monitoring & Governance"],
)
def get_monitoring_drift():
    """Returns PSI from daily aggregate counts for the active version."""
    arts = get_system_artefacts()
    ref_path = _model_report(arts, REFERENCE_STATS_FILE)
    db_path = Path(MONITORING_DB_FILE)
    logged_df = load_logged_predictions(
        db_path=db_path, model_version=arts["metadata"].get("model_version", "1.0.0")
    )
    n_logged = prediction_count(logged_df)
    ref_exists = ref_path.is_file()

    if not ref_exists or logged_df.empty:
        return DriftReportResponse(
            psi_warn_threshold=float(PSI_WARN_THRESHOLD),
            psi_alert_threshold=float(PSI_ALERT_THRESHOLD),
            logged_predictions_count=n_logged,
            reference_available=ref_exists,
            has_drift_data=False,
            alert_count=0,
            warning_count=0,
            items=[],
        )

    report_df = aggregate_drift(load_reference(ref_path), logged_df)
    items = [
        DriftSignalItem(
            signal=str(row["Feature / Signal"]),
            psi=float(row["PSI"]),
            status=str(row["Status"]),
        )
        for row in report_df.to_dict(orient="records")
    ]
    alert_count = sum(1 for item in items if item.status == "ALERT")
    warning_count = sum(1 for item in items if item.status == "WARNING")
    return DriftReportResponse(
        psi_warn_threshold=float(PSI_WARN_THRESHOLD),
        psi_alert_threshold=float(PSI_ALERT_THRESHOLD),
        logged_predictions_count=n_logged,
        reference_available=True,
        has_drift_data=bool(items),
        alert_count=alert_count,
        warning_count=warning_count,
        items=items,
    )


async def postgres_events():
    import psycopg

    async with await psycopg.AsyncConnection.connect(
        POSTGRES_URL, autocommit=True, connect_timeout=5
    ) as conn:
        await conn.execute("LISTEN creditwise_monitoring")
        while True:
            day = datetime.datetime.now(datetime.UTC).date()
            report = await run_in_threadpool(get_monitoring_drift)
            yield f"data: {report.model_dump_json()}\n\n"
            while day == datetime.datetime.now(datetime.UTC).date():
                async for _ in conn.notifies(timeout=15, stop_after=1):
                    break
                else:
                    yield ": keep-alive\n\n"
                    continue
                break


async def monitoring_events():
    """Send a fresh snapshot on connect, SQLite commits and UTC day changes."""
    path = await run_in_threadpool(init_monitoring_db, MONITORING_DB_FILE)
    # data_version compares commits from other connections, including other workers.
    with closing(sqlite3.connect(path, timeout=0, isolation_level=None)) as watcher:
        previous = None
        heartbeat = time.monotonic()
        while True:
            try:
                version = watcher.execute("PRAGMA data_version").fetchone()[0]
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                    raise
                await asyncio.sleep(0.5)
                continue
            current = (version, datetime.datetime.now(datetime.UTC).date())
            if current != previous:
                report = await run_in_threadpool(get_monitoring_drift)
                yield f"data: {report.model_dump_json()}\n\n"
                previous = current
                heartbeat = time.monotonic()
            elif time.monotonic() - heartbeat >= 15:
                yield ": keep-alive\n\n"
                heartbeat = time.monotonic()
            await asyncio.sleep(0.5)


@app.get("/monitoring/events", tags=["Monitoring & Governance"], response_class=StreamingResponse)
async def stream_monitoring():
    """Stream the active model's aggregate monitoring report as server-sent events."""
    return StreamingResponse(
        postgres_events() if POSTGRES_URL else monitoring_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
    )


@app.get(
    "/fairness/summary",
    response_model=FairnessSummaryResponse,
    tags=["Monitoring & Governance"],
)
def get_fairness_summary():
    """Returns group-level fairness metrics, age ablation, and Fairlearn mitigation results."""
    fair_sum_path = Path(FAIRNESS_SUMMARY_FILE)
    fair_age_path = Path(RESULTS_DIR) / "fairness_age.csv"
    fair_dep_path = Path(RESULTS_DIR) / "fairness_dependents.csv"
    fair_mit_path = Path(FAIRNESS_MITIGATION_FILE)
    ablation_path = Path(AGE_ABLATION_FILE)

    summary_data = _read_json_if_exists(fair_sum_path) or {}
    age_groups = _read_csv_records_if_exists(fair_age_path)
    dependents_groups = _read_csv_records_if_exists(fair_dep_path)
    mitigation = _read_csv_records_if_exists(fair_mit_path)
    ablation = _read_csv_records_if_exists(ablation_path)

    checked = [
        ("reports/results/fairness_summary.json", fair_sum_path),
        ("reports/results/fairness_age.csv", fair_age_path),
        ("reports/results/fairness_dependents.csv", fair_dep_path),
        ("reports/results/fairness_mitigation_comparison.csv", fair_mit_path),
        ("reports/results/age_ablation_comparison.csv", ablation_path),
    ]
    missing_files = [label for label, p in checked if not p.is_file()]

    return FairnessSummaryResponse(
        available=bool(summary_data or age_groups or dependents_groups or mitigation or ablation),
        threshold=float(RISK_THRESHOLDS["low_max"]),
        age_summary=summary_data.get("age"),
        dependents_summary=summary_data.get("dependents"),
        age_groups=age_groups,
        dependents_groups=dependents_groups,
        mitigation_before_after=mitigation,
        age_ablation=ablation,
        missing_files=missing_files,
    )


@app.get(
    "/scorecard/summary",
    response_model=ScorecardSummaryResponse,
    tags=["Monitoring & Governance"],
)
def get_scorecard_summary():
    """Returns Information Value table, scorecard benchmarks, and odds-derived score bands."""
    iv_path = Path(IV_TABLE_FILE)
    sc_comp_path = Path(SCORECARD_COMPARISON_FILE)
    mono_path = Path(MONOTONIC_COMPARISON_FILE)
    sc_model_path = Path(SCORECARD_FILE)

    iv_rows = _read_csv_records_if_exists(iv_path)
    sc_comp = _read_csv_records_if_exists(sc_comp_path)
    mono_comp = _read_csv_records_if_exists(mono_path)

    missing_files = []
    for label, p in (
        ("reports/results/iv_table.csv", iv_path),
        ("reports/results/scorecard_comparison.csv", sc_comp_path),
        ("reports/results/monotonic_comparison.csv", mono_path),
    ):
        if not p.is_file():
            missing_files.append(label)

    base = int(SCORECARD_BASE_SCORE)
    pdo = int(SCORECARD_PDO)
    odds = float(SCORECARD_BASE_ODDS)
    band_defs = [
        ("Below Base (< 560)", 0, 560, 540),
        ("Sub-Base (560-579)", 560, 580, 570),
        ("Near-Base (580-599)", 580, 600, 590),
        ("Base Band (600-619)", 600, 620, 610),
        ("Strong Band (620-639)", 620, 640, 630),
        ("Prime Band (>= 640)", 640, None, 650),
    ]
    score_bands = []
    for label, lo, hi, mid in band_defs:
        band_odds = odds * (2.0 ** ((mid - base) / pdo))
        implied_pd = 1.0 / (1.0 + band_odds)
        score_bands.append(
            ScoreBandInfo(
                band_label=label,
                min_score_inclusive=lo,
                max_score_exclusive=hi,
                reference_good_bad_odds=round(band_odds, 2),
                implied_default_prob=round(implied_pd, 4),
            )
        )

    return ScorecardSummaryResponse(
        available=bool(iv_rows or sc_comp or mono_comp),
        scorecard_model_loaded=sc_model_path.is_file(),
        base_score=base,
        pdo=pdo,
        base_odds=odds,
        score_bands=score_bands,
        iv_table=iv_rows,
        scorecard_comparison=sc_comp,
        monotonic_comparison=mono_comp,
        missing_files=missing_files,
    )


@app.get("/examples", response_model=ExamplesResponse, tags=["Inference"])
def get_example_applicants():
    """Returns 3 clearly labelled illustrative applicant profiles for UI exploration."""
    presets = [
        ExampleApplicantPreset(
            id="prime-low-utilization",
            title="Low utilization, clean repayment history",
            summary="Illustrative input with 12% unsecured utilization, zero past-due records, and moderate debt ratio.",
            is_illustrative=True,
            profile=ApplicantProfile.model_validate(
                {
                    "RevolvingUtilizationOfUnsecuredLines": 0.12,
                    "age": 46,
                    "NumberOfTime30-59DaysPastDueNotWorse": 0,
                    "DebtRatio": 0.22,
                    "MonthlyIncome": 7800.0,
                    "NumberOfOpenCreditLinesAndLoans": 8,
                    "NumberOfTimes90DaysLate": 0,
                    "NumberRealEstateLoansOrLines": 1,
                    "NumberOfTime60-89DaysPastDueNotWorse": 0,
                    "NumberOfDependents": 1,
                }
            ),
        ),
        ExampleApplicantPreset(
            id="moderate-elevated-utilization",
            title="Elevated utilization with mild delinquency",
            summary="Illustrative input with 58% utilization, one 30-59 day delinquency, and 0.44 debt ratio.",
            is_illustrative=True,
            profile=ApplicantProfile.model_validate(
                {
                    "RevolvingUtilizationOfUnsecuredLines": 0.58,
                    "age": 37,
                    "NumberOfTime30-59DaysPastDueNotWorse": 1,
                    "DebtRatio": 0.44,
                    "MonthlyIncome": 4900.0,
                    "NumberOfOpenCreditLinesAndLoans": 6,
                    "NumberOfTimes90DaysLate": 0,
                    "NumberRealEstateLoansOrLines": 1,
                    "NumberOfTime60-89DaysPastDueNotWorse": 0,
                    "NumberOfDependents": 2,
                }
            ),
        ),
        ExampleApplicantPreset(
            id="high-delinquency-stress",
            title="Severe utilization and multi-bucket delinquency",
            summary="Illustrative stress profile with 91% utilization and past-due events across 30-59, 60-89, and 90+ buckets.",
            is_illustrative=True,
            profile=ApplicantProfile.model_validate(
                {
                    "RevolvingUtilizationOfUnsecuredLines": 0.91,
                    "age": 33,
                    "NumberOfTime30-59DaysPastDueNotWorse": 2,
                    "DebtRatio": 0.72,
                    "MonthlyIncome": 3100.0,
                    "NumberOfOpenCreditLinesAndLoans": 5,
                    "NumberOfTimes90DaysLate": 1,
                    "NumberRealEstateLoansOrLines": 0,
                    "NumberOfTime60-89DaysPastDueNotWorse": 1,
                    "NumberOfDependents": 1,
                }
            ),
        ),
    ]
    return ExamplesResponse(
        is_illustrative=True,
        source_note=(
            "Illustrative synthetic input presets for interactive model exploration only — "
            "not real borrower profiles or historical dataset rows."
        ),
        presets=presets,
    )


@app.post("/predict", response_model=SinglePredictionResponse, tags=["Inference"])
def predict_applicant_risk(profile: ApplicantProfile, simulation: bool = False):
    """Computes default probability and risk classification for a single loan applicant."""
    try:
        arts = get_system_artefacts()
        validated = validate_applicant_input(profile.to_raw_dict())
        res = predict_single(validated, use_calibrated=True)
        prob = res["default_probability"]
        saved = None
        if not simulation:
            model_ver = str(arts.get("metadata", {}).get("model_version", "1.0.0"))
            try:
                log_prediction(validated, prob, res["risk_label"], model_version=model_ver)
                saved = True
            except Exception as log_err:  # noqa: BLE001 — monitoring is best effort
                saved = False
                logger.warning("Monitoring log failed: %s", log_err)
        return SinglePredictionResponse(
            monitoring_saved=saved,
            probability=prob,
            probability_percentage=round(prob * 100.0, 2),
            risk_category=res["risk_label"],
            decision_support=res["decision_support"],
            disclaimer=APP_DISCLAIMER,
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch_applicants(batch: BatchPredictionRequest, simulation: bool = False):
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

        saved = None
        if not simulation:
            try:
                log_predictions_batch(
                    validated_rows,
                    scored_df["default_probability"].tolist(),
                    scored_df["risk_label"].tolist(),
                    model_version=model_ver,
                )
                saved = True
            except Exception as log_err:  # noqa: BLE001 — best-effort monitoring write must not fail inference
                saved = False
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
        return BatchPredictionResponse(
            total_processed=len(responses), predictions=responses, monitoring_saved=saved
        )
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
        arts = get_system_artefacts()
        pred_res = predict_single(validated, arts["pipeline"], arts["model"], arts["feature_names"])
        res = calculate_conformal_interval(
            pred_res["default_probability"],
            confidence_level=confidence_level,
            path=_model_report(arts, CONFORMAL_QUANTILES_FILE),
        )
        return ConformalResponse(**res)
    except QuantilesUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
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


if WEB_SHARED_DIR.is_dir():
    app.mount("/shared", StaticFiles(directory=str(WEB_SHARED_DIR)), name="web_shared")
if WEB_APP_DIST_DIR.is_dir():
    app.mount("/app", StaticFiles(directory=str(WEB_APP_DIST_DIR), html=True), name="web_app")
if WEB_SITE_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_SITE_DIR), html=True), name="web_site")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)
