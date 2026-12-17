# CreditWise

## An Explainable AI Framework for Intelligent Credit Risk Assessment and Loan Decision Support

![CI Pipeline](https://github.com/krkreddyspace-ui/CreditWise/actions/workflows/ci.yml/badge.svg)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED)
![License](https://img.shields.io/badge/license-MIT-green)

> **Deployment** — The [Render blueprint](render.yaml) serves the React console and API together with PostgreSQL monitoring. See the [deployment guide](DEPLOYMENT_GUIDE.md).

> **Academic Prototype Disclaimer**
> CreditWise is a college Major Project prototype. All predictions are estimates
> based on historical data and should NOT be treated as financial advice or
> autonomous lending decisions. SHAP explanations describe model behaviour,
> not real-world causation.

---

## Project Overview

CreditWise is an enterprise-grade end-to-end machine-learning framework that:

1. Predicts the **probability of credit default** (serious delinquency within 2 years) for a loan applicant using historical data.
2. Converts that probability into a **risk category** (Low / Medium / High).
3. Explains *why* the model produced that prediction using **SHAP** (SHapley Additive exPlanations).
4. Compares four ML algorithms (XGBoost, LightGBM, Random Forest, Logistic Regression) and selects the best by experimental evaluation.
5. Calibrates and audits probabilities using **Platt Scaling & Isotonic Regression** (`XGBoost (Unweighted)` achieves **0.0494** raw Brier score; weighted XGBoost improves **0.1120 → 0.0497**).
6. Serves predictions via a custom **Console web showcase (`/`), React + TypeScript operational console (`/app`), a **FastAPI REST microservice**, and the preserved **Streamlit analyst dashboard (`8501`)**.

---

## Live UI

CreditWise pairs a dark-graphite static showcase (`/`) backed by `web/shared/results.json` with a live React + TypeScript underwriting console (`/app`) built against the FastAPI OpenAPI schema:

![CreditWise Web Console — Assess View](docs/assets/web_assess.png)

### How to Run the Web UI & Backend

**Production build (single-origin FastAPI serving `/`, `/app`, and all REST endpoints on port `8000`)**:

```bash
# 1. Regenerate UI benchmark data from reports/results/ and models/ (optional if using committed web/shared/results.json)
python -m src.export_ui_data

# 2. Build showcase (web/site/index.html) and React console (web/app/dist/)
npm ci
npm run build

# 3. Start FastAPI (serves http://localhost:8000/, http://localhost:8000/app, http://localhost:8000/docs)
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

**Frontend development mode (Vite HMR at `http://localhost:5173/app/`)**:

```bash
# Terminal 1 — allow Vite dev origin cross-origin against the FastAPI backend
CREDITWISE_CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173 uvicorn src.api:app --reload --port 8000

# Terminal 2 — start Vite dev server
npm run dev
```

**Internal Streamlit analyst dashboard (preserved)**:

```bash
streamlit run app/app.py
```

---

## Quick Start

### Option A: Running with Docker (Recommended)

```bash
# Clone the repository
git clone https://github.com/krkreddyspace-ui/CreditWise.git
cd CreditWise

# Launch unified Web + API service (8000) and Streamlit Analyst Console (8501)
# (If running from a clean clone without models/, python -m src.bootstrap starts a labelled synthetic demo fallback)
docker compose up --build
```

- **Showcase & Web Console**: `http://localhost:8000/` and `http://localhost:8000/app`
- **FastAPI OpenAPI Swagger Documentation**: `http://localhost:8000/docs`
- **Interactive Streamlit Analyst Dashboard**: `http://localhost:8501`

---

### Option B: Local Environment Setup

#### 1. Install dependencies

```bash
pip install -r requirements.txt
```

#### 2. Run the training & post-analysis pipeline

```bash
# Train all 4 models and select best by ROC-AUC
python -m src.train

# With hyperparameter tuning
python -m src.train --tune

# Run calibration, SHAP, and fairness post-training analysis
python -m src.post_train_analysis
```

#### 3. Launch the Web Dashboard

```bash
streamlit run app/app.py
```

#### 4. Launch the REST API Server

```bash
uvicorn src.api:app --reload --port 8000
```

Once the web UI is built (`npm run build`), FastAPI serves `web/site/` at `/` (browsers) and `web/app/dist/` at `/app` same-origin. For local frontend hot-reload on Vite's dev port (`http://localhost:5173`):

```bash
# Terminal 1 — enable Vite dev origin if calling the API directly cross-origin
CREDITWISE_CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173 uvicorn src.api:app --reload --port 8000

# Terminal 2 — start Vite dev server (http://localhost:5173/app/)
npm run dev
```

#### 5. Run automated test suites (Python `86 passed`, `85.83%` `src/` coverage; Frontend `9` Vitest + `3` Playwright E2E)

```bash
# Uses synthetic 2,000-row session models in conftest.py if data/raw/ and models/ are absent
pytest -q

# Frontend checks (TypeScript, ESLint, Vitest unit tests, Vite + showcase build, Playwright E2E)
npm run typecheck && npm run lint && npm run test && npm run build && npm run test:e2e
```

---

## System Architecture

```mermaid
flowchart LR
    A["Give Me Some Credit CSV<br/>(149,391 clean rows)"] --> B["Preprocessing & 7 Engineered Features<br/>(Train 64% / Cal 16% / Test 20%)"]
    B --> C["5-Fold Stratified CV + Optuna<br/>(LR, RF, XGBoost, LightGBM)"]
    C --> D["Champion Model<br/>(XGBoost Unweighted)"]
    B --> E["Calibration Split (X_cal)"]
    E --> F["Platt / Isotonic + Split-Conformal<br/>+ Fairlearn + Cost Thresholds"]
    D --> G["MLflow Tracking + Registry (models/)<br/>+ Export Script (web/shared/results.json)"]
    G --> H["FastAPI Server (src/api.py :8000)<br/>/, /app, /predict, /explain, /conformal, /recourse, /results/summary"]
    H --> W["Showcase (web/site/) & React Console (web/app/)"]
    G --> I["Streamlit Analyst Console (app/app.py :8501)<br/>7 Pages incl. Monitoring & Scorecard"]
    H --> J["SQLite Aggregate Counts<br/>+ PSI Drift Detection (src/monitoring.py)"]
```

## Interface Previews

Screenshots captured locally against the running production build (`uvicorn src.api:app` + Playwright headless Chromium, `1280×800` desktop & `360×800` mobile):

| View | Preview |
|---|---|
| **Assess** (Decision Ruler, Conformal Bounds, SHAP Waterfall, Recourse) | ![Assess View](docs/assets/web_assess.png) |
| **What-If Simulator** (Debounced Side-by-Side Scenario Comparison) | ![What-If View](docs/assets/web_whatif.png) |
| **Batch Studio** (CSV Validation, Filtering & Formula-Safe Export) | ![Batch View](docs/assets/web_batch.png) |
| **Model Intelligence** (CV/Test Metrics, Calibration, IV/Scorecard, Fairness) | ![Model Intelligence View](docs/assets/web_model.png) |
| **Monitoring & About** (PSI Drift Audit & Governance Limits) | ![Monitoring View](docs/assets/web_monitoring.png) |
| **Mobile Responsive (`360px`)** | ![Mobile 360px View](docs/assets/web_mobile_360.png) |

> Optional Streamlit legacy captures can also be saved using the steps in [docs/assets/README.md](docs/assets/README.md).

---

## REST API Documentation

CreditWise exposes high-performance REST API endpoints and same-origin web routes:

| Endpoint | Method | Description |
|---|---|---|
| `GET /` | GET | Static Showcase (`web/site/index.html`) |
| `GET /app` | GET | React + TypeScript CreditWise Console (`web/app/dist/`) |
| `GET /health` | GET | System readiness check, loaded model name, `is_demo_model` flag, feature count |
| `GET /version` | GET | Model name, version, training date, git SHA, dataset hash, `is_demo_model`, metrics |
| `GET /model/info` | GET | Model metadata, feature list, and risk thresholds |
| `GET /model/performance` | GET | Model comparison metrics, calibration, and conformal results |
| `GET /results/summary` | GET | Exported pipeline provenance & metrics (`web/shared/results.json`) |
| `GET /decision/thresholds` | GET | Configured approve / manual-review probability cutoffs used by `/predict` |
| `GET /monitoring/drift` | GET | Latest per-feature PSI values and `OK` / `WARNING` / `ALERT` status |
| `GET /monitoring/events` | GET | Server-sent events with an initial monitoring report and fresh reports after SQLite commits. |
| `GET /fairness/summary` | GET | Age-group fairness metrics and before/after Fairlearn `ThresholdOptimizer` |
| `GET /scorecard/summary` | GET | Feature Information Value (IV) rankings and WoE scorecard bands |
| `GET /examples` | GET | 3 illustrative applicant input presets (clearly labelled non-data examples) |
| `POST /predict` | POST | Single assessment. What-If uses `?simulation=true` to exclude scenarios from monitoring. |
| `POST /predict/batch` | POST | Up to 1,000 applicants. The illustrative portfolio uses `?simulation=true` to skip monitoring. |
| `POST /explain` | POST | Local SHAP directional feature contribution breakdown |
| `POST /conformal` | POST | Outcome prediction interval. Accepts `confidence_level=0.90` or `0.95` (default). Returns 503 if the active model lacks quantiles. |
| `POST /recourse` | POST | Minimal-cost constrained counterfactual recourse |
| `POST /narrative` | POST | Deterministic SHAP-grounded template narrative |
| `POST /dossier/pdf` | POST | Automated institutional PDF Loan Audit Dossier download |
| `GET /docs` | GET | Interactive OpenAPI Swagger UI |

> **API Security & Hardening Env Vars**: `CREDITWISE_CORS_ORIGINS` (comma-separated allowed origins), `CREDITWISE_API_KEY` (optional `X-API-Key` header auth; disabled when unset), `CREDITWISE_RATE_LIMIT_PER_MIN` (per-IP limit, default `120`).

### Example REST API Request (`POST /predict`)

```json
{
  "RevolvingUtilizationOfUnsecuredLines": 0.25,
  "age": 42,
  "NumberOfTime30-59DaysPastDueNotWorse": 0,
  "DebtRatio": 0.30,
  "MonthlyIncome": 6000.0,
  "NumberOfOpenCreditLinesAndLoans": 8,
  "NumberOfTimes90DaysLate": 0,
  "NumberRealEstateLoansOrLines": 1,
  "NumberOfTime60-89DaysPastDueNotWorse": 0,
  "NumberOfDependents": 1
}
```

### Example API Response

```json
{
  "probability": 0.0421,
  "probability_percentage": 4.21,
  "risk_category": "Low Risk",
  "decision_support": "Favorable Decision Support — Low estimated risk profile.",
  "disclaimer": "CreditWise is an academic decision-support prototype..."
}
```

---

## Project Structure

```
CreditWise/
├── .github/
│   └── workflows/
│       ├── ci.yml               ← Ruff lint + pytest coverage CI (Python 3.11 & 3.12)
│       └── docker.yml           ← Docker build, API smoke test & GHCR push on tags
│
├── app/                         ← Streamlit Web Application (Stitch Light/Dark Theme)
│   ├── app.py                   ← Main Streamlit router & 7-page coordinator
│   ├── components/              ← Modular UI components (sidebar, cards, gauge, charts)
│   └── styles/
│       └── theme.css            ← Custom Stitch CSS design system
│
├── data/
│   ├── raw/                     ← cs-training.csv location (gitignored)
│   ├── processed/               ← Preprocessed numpy arrays (gitignored)
│   └── README.md
│
├── docker/
│   ├── entrypoint.sh            ← Container startup bootstrap + exec
│   ├── start-api.sh             ← Uvicorn launch script (serves API + / + /app)
│   └── start-ui.sh              ← Streamlit analyst console launch script
│
├── docs/
│   ├── assets/                  ← Captured desktop/mobile UI screenshots
│   ├── ABLATIONS.md             ← Empirical ablation studies (Phases 2–4)
│   ├── DATASHEET.md             ← Give Me Some Credit dataset datasheet
│   └── MODEL_CARD.md            ← Champion model card & limitations
│
├── locust/
│   └── locustfile.py            ← Locust load test for /predict and /health
│
├── models/                      ← Trained model artefacts (.gitkeep tracked; binaries gitignored)
│
├── notebooks/                   ← Companion academic Jupyter notebooks (01 to 04)
│
├── reports/                     ← Generated figures & CSVs (.gitkeep tracked; outputs gitignored)
│
├── src/                         ← Production Python backend & REST API
│   ├── datasets/                ← Dataset configs & UCI German Credit loader
│   ├── api.py                   ← FastAPI REST microservice + static UI routes
│   ├── bootstrap.py             ← Production/dev startup model loader & verifier
│   ├── calibration.py           ← Platt & Isotonic probability calibration
│   ├── config.py                ← Central system configurations
│   ├── conformal.py             ← Split-conformal prediction intervals
│   ├── counterfactual.py        ← Constrained-search counterfactual recourse
│   ├── data_loader.py           ← Data loading & validation
│   ├── decision.py              ← Cost-based threshold optimization
│   ├── eda.py                   ← Exploratory data analysis & plots
│   ├── evaluate.py              ← Model metrics & plot generation
│   ├── explainability.py        ← SHAP global & local explainers
│   ├── export_ui_data.py        ← Exports reports/ & metadata to web/shared/results.json
│   ├── fairness.py              ← Subgroup demographic fairness
│   ├── feature_engineering.py   ← 7 domain derived features
│   ├── monitoring.py            ← SQLite prediction logging & PSI drift detection
│   ├── narrative.py             ← Plain-English underwriter narrative
│   ├── package_bundle.py        ← Packages compact production ZIP + SHA-256 checksum
│   ├── pdf_generator.py         ← Automated PDF Credit Audit Dossier
│   ├── post_train_analysis.py   ← Calibration, SHAP & fairness pipeline
│   ├── predict.py               ← Single & batch inference
│   ├── preprocessing.py         ← scikit-learn Pipeline
│   ├── promote.py               ← CLI to promote champion version in models/registry/
│   ├── registry.py              ← Semantic versioned model registry helpers
│   ├── scorecard.py             ← WoE/IV, points scorecard, PSI & monotonic XGBoost
│   └── train.py                 ← Model training pipeline
│
├── tests/                       ← Automated test suite (86 tests, 85.83% src/ coverage)
│   ├── test_api.py              ← REST API endpoint tests
│   ├── test_core_coverage.py    ← Calibration, data, fairness, evaluate, EDA & post-train tests
│   ├── test_datasets_and_registry.py ← German Credit & model registry/promotion tests
│   ├── test_deployment_readiness.py  ← Render production safety, bundle ZIP & Scenarios A–E
│   ├── test_fairness_and_decision.py ← Cost-threshold & fairness audit tests
│   ├── test_monitoring_and_mlops.py  ← SQLite logging, PSI drift & Optuna/MLflow tests
│   ├── test_new_features.py     ← Recourse, narrative & PDF tests
│   ├── test_phase9b_api.py      ← Export UI data, governance endpoints & demo flag tests
│   ├── test_pipeline.py         ← Pipeline & model unit tests
│   ├── test_scorecard.py        ← WoE/IV, PSI & monotonicity tests
│   └── test_web_serving.py      ← Showcase/app serving & security header tests
│
├── web/                         ← Custom Console Web Surfaces
│   ├── app/                     ← React + TypeScript Interactive Console (Vite + Vitest + E2E)
│   ├── shared/                  ← Console CSS tokens, OpenAPI TS types/constraints & results.json
│   └── site/                    ← Static Hallmark Showcase HTML/CSS/OG image
│
├── conftest.py                  ← Pytest session fixture (synthetic CI models)
├── DEPLOYMENT_GUIDE.md          ← Step-by-step Render production deployment guide
├── DESIGN.md                    ← Locked Console design system specification
├── Dockerfile                   ← Multi-stage Node + Python non-root build with HEALTHCHECK
├── docker-compose.yml           ← Multi-container orchestration (Web+API 8000 & Streamlit 8501)
├── eslint.config.js             ← ESLint configuration for web/app/src
├── .env.example                 ← Safe environment variable template
├── FINAL_REPORT.md              ← Phase-by-phase verification ledger (Phases 1–9F)
├── LICENSE                      ← MIT License
├── MODEL_DEPLOYMENT_GUIDE.md    ← Model bundle packaging & SHA-256 verification guide
├── package.json                 ← Frontend scripts (dev, build, lint, typecheck, test, test:e2e)
├── playwright.config.ts         ← Playwright end-to-end test configuration
├── PRODUCT.md                   ← Product framing & audience specification
├── pyproject.toml               ← Ruff, Pytest, Coverage & Mypy configuration
├── README.md                    ← Project overview & quick start
├── render.yaml                  ← Render web service and PostgreSQL database
├── requirements.txt             ← Runtime Python dependencies
├── requirements-dev.txt         ← Dev/CI dependencies (ruff, pytest-cov, locust, mypy)
├── RESULTS_SUMMARY.md           ← Resume-safe verified results summary
├── REVIEW.md                    ← Phase 9E critique, audit, harden, polish & security review
├── tsconfig.json                ← TypeScript compiler configuration
└── vite.config.ts               ← Vite configuration (/app/ base & dev API proxy)
```

---

## Evaluation Report (Isolated Test Set — 29,879 records)

> These historical benchmarks predate the new calibration procedure. The earlier pipeline used test Brier scores to decide whether to retain calibration. New runs split validation data between calibration and conformal scoring. The raw, sigmoid and isotonic options are compared on calibration folds before test evaluation. Coverage describes observed outcomes across applicants, not confidence in an individual probability.

### 1. Model Comparison & Credit-Risk Metrics

| Model | CV ROC-AUC (5-Fold) | Test ROC-AUC (95% Bootstrap CI) | Gini | KS | PR-AUC | Log Loss | Brier Score | Recall@70%Appr | Recall@80%Appr | Recall@90%Appr |
|---|---|---|---|---|---|---|---|---|---|---|
| **XGBoost (Unweighted)** ⭐ | **0.8618 ± 0.0039** | **0.8620** [0.8532, 0.8704] | **0.7239** | **0.5786** | **0.3943** | **0.1793** | **0.0494** | **0.8327** | 0.7283 | **0.5460** |
| **XGBoost (Weighted, spw=10)** | 0.8592 ± 0.0040 | 0.8602 [0.8514, 0.8685] | 0.7203 | 0.5751 | 0.3896 | 0.3615 | 0.1120 | 0.8282 | **0.7293** | 0.5380 |
| **Logistic Regression** | 0.8543 ± 0.0047 | 0.8531 [0.8445, 0.8616] | 0.7061 | 0.5588 | 0.3609 | 0.4869 | 0.1498 | 0.8172 | 0.7078 | 0.5345 |
| **LightGBM** | 0.8497 ± 0.0049 | 0.8531 [0.8444, 0.8617] | 0.7062 | 0.5652 | 0.3758 | 0.3689 | 0.1158 | 0.8157 | 0.7158 | 0.5320 |
| **Random Forest** | 0.8416 ± 0.0036 | 0.8451 [0.8359, 0.8537] | 0.6901 | 0.5495 | 0.3385 | 0.2074 | 0.0585 | 0.8037 | 0.6938 | 0.5090 |

### 2. Imbalance Strategy Comparison (5-Fold CV on Training Split)

| Strategy | CV ROC-AUC (Mean ± Std) |
|---|---|
| `none` (unweighted) | **0.8637 ± 0.0040** |
| `class_weight` (`scale_pos_weight=10`) | 0.8628 ± 0.0044 |
| `random_oversample` | 0.8617 ± 0.0046 |
| `smote` (inside `imblearn` CV pipeline) | 0.8525 ± 0.0031 |

### 3. Apples-to-Apples Probability Calibration (Fit on Calibration Split, Evaluated on Test Set)

| Model | Selected Method | Brier (Raw) | Brier (Platt) | Brier (Isotonic) | Log Loss (Raw) | Log Loss (Platt) | Log Loss (Isotonic) | Applied |
|---|---|---|---|---|---|---|---|---|
| **XGBoost (Unweighted)** | isotonic | **0.0494** | 0.0509 | 0.0497 | **0.1793** | 0.1891 | 0.1822 | No (raw retained) |
| **XGBoost (Weighted)** | isotonic | 0.1120 | 0.0499 | 0.0497 | 0.3615 | 0.1808 | 0.1837 | Yes |
| **LightGBM** | sigmoid | 0.1158 | 0.0502 | 0.0503 | 0.3689 | 0.1832 | 0.1903 | Yes |
| **Logistic Regression** | isotonic | 0.1498 | 0.0512 | 0.0504 | 0.4869 | 0.1893 | 0.1849 | Yes |
| **Random Forest** | isotonic | 0.0585 | 0.0527 | 0.0519 | 0.2074 | 0.1937 | 0.1924 | Yes |

### 4. WoE Scorecard & Monotonic-Constrained XGBoost

| Model | CV ROC-AUC (5-Fold) | Test ROC-AUC | KS | Brier Score | Log Loss |
|---|---|---|---|---|---|
| **XGBoost (Unconstrained)** | **0.8618 ± 0.0039** | **0.8620** | **0.5786** | **0.0494** | **0.1793** |
| **XGBoost (Monotonic)** | 0.8602 ± 0.0042 | 0.8619 | 0.5758 | 0.0496 | 0.1798 |
| **WoE Scorecard (LR, Base 600 / PDO 20)** | — | 0.8392 | 0.5378 | 0.0519 | 0.1894 |

*Enforcing monotonic constraints costs `-0.0016` CV ROC-AUC (`-0.0001` test ROC-AUC) in exchange for guaranteed non-decreasing risk with utilization, debt ratio, and delinquency counts, and non-increasing risk with income.*

### 5. Cost-Based Decision Thresholds (Illustrative Assumptions, Test Set)

> Unit-economic **ASSUMPTIONS** in `src/config.py`: `loan_amount=$10,000`, `interest_margin=12%`, `lgd=60%`, `review_cost=$150`, `review_capture_rate=40%`. Thresholds are optimized on `X_cal` only.

| Policy | Approve / Decline | Expected Profit / Applicant | Approve Rate | Review Rate | Decline Rate | Approved Default Rate |
|---|---|---|---|---|---|---|
| **Baseline (0.30 / 0.60)** | 0.30 / 0.60 | \$794.38 | 93.98% | 4.94% | 1.07% | 4.28% |
| **Cost-Optimized (Calibrated)** | 0.05 / 0.20 | **\$877.38** | 69.70% | 20.69% | 9.61% | **1.59%** |

### 6. Responsible-AI Audit: Age Ablation & Fairlearn Mitigation (Threshold = 0.30)

*Note: The primary model includes `age` and `credit_line_density` as input features; the ablation below measures the trade-off of removing them.*

| Variant / Stage | Test ROC-AUC | DP Diff | DP Ratio | EO Diff |
|---|---|---|---|---|
| **With Age (17 features)** | **0.8620** | 0.0998 | 0.1772 | 0.1258 |
| **Without Age (15 features)** | 0.8605 | 0.0772 | 0.2527 | **0.0748** |
| **After Fairlearn `ThresholdOptimizer`** | 0.8620 | **0.0048** | **0.7108** | 0.1808 |

### 7. Split-Conformal Empirical Coverage (Calibrated on 23,903 rows, Test Set 29,879 rows)

| Target Coverage | Quantile (q) | Observed Test Coverage | Avg Interval Width |
|---|---|---|---|
| **90%** | 0.2866 | **89.93%** | 0.3436 |
| **95%** | 0.6227 | **95.11%** | 0.6838 |

### 8. Cross-Dataset Generalization (`Give Me Some Credit` vs `UCI German Credit`)

| Dataset | Rows / Default Rate | CV Protocol | Champion (CV-Selected) | Test ROC-AUC (95% CI) | KS | Brier (Raw → Calibrated) |
|---|---|---|---|---|---|---|
| **Give Me Some Credit** | `149,391` (`6.7%`) | 5-fold CV | `XGBoost (Unweighted)` | **0.8620** `[0.8532, 0.8704]` | **0.5786** | **0.0494** (raw) |
| **UCI German Credit** (`--dataset german_credit`) | `1,000` (`30.0%`) | 5×5 Repeated CV | `Logistic Regression` | **0.7885** `[0.7139, 0.8532]` | **0.5000** | `0.1940` → **0.1745** (Isotonic) |

---

## Model Versioning & Registry
- Training promotes `<version>-raw`. Run `python -m src.post_train_analysis` to register `<version>` with the selected predictor and its calibration and conformal reports. This promotes the finished version if the matching raw version is still active. Use a unique version per training run.
- Switch active champion anytime with `python -m src.promote --version <version>`; `GET /version` reports `model_name`, `model_version`, `training_date`, `git_sha`, `dataset_hash`, and `metrics`, and monitoring groups counts by model version.

---

## MLOps, Monitoring, Load Testing & Deployment

### 1. Experiment Tracking (MLflow) & Hyperparameter Tuning (Optuna)
- `python -m src.train` logs parameters, 5-fold CV metrics, isolated test metrics, confusion/ROC/PR figures, and the champion model to MLflow (`MLFLOW_TRACKING_URI`, defaulting to `sqlite:///mlflow.db`).
- Pass `--tune` to run **Optuna** (`OPTUNA_TRIALS=30`, 3-fold stratified CV on `X_train` only) with nested MLflow trial runs.

### 2. Prediction Logging & Drift Monitoring (`src/monitoring.py`)

Open Monitoring in one tab and select **Log to monitoring** in another. PostgreSQL sends notifications after commits. Local SQLite checks for changes every half second. The dashboard retries interrupted connections. The response field `monitoring_saved` is true on success, false on write failure and null for simulations. For batches, read this field on the batch response.
- The React console keeps drafts in memory across views. Reloading the page resets the draft.
- Monitoring stores daily counts per model version, signal and value range in PostgreSQL (`CREDITWISE_DATABASE_URL`) or SQLite (`CREDITWISE_MONITORING_DB`). Simulations are excluded. Reads and writes prune counts older than 30 UTC calendar days.
- The API compares those counts with `models/reference_distribution.json` using the same bins and a separate missing-value bucket. PSI warning and alert thresholds are 0.10 and 0.25. Treat small samples cautiously. Streamlit reads the local database, so separate containers need shared storage to see the same counts.
- When upgrading, regenerate the reference by running training and post-training analysis, or bootstrap a fresh development demo. Legacy `predictions` tables and row-level Joblib references are ignored and left on disk. Handle existing records and backups under your retention policy.
- Run `python -m src.monitoring --simulate-drift` to compare a synthetic cohort with a shifted copy.

### 3. FastAPI Load Test (`locust/locustfile.py`)
Measured locally with **Locust 2.48.0** (20 concurrent users, 15s headless run against `uvicorn src.api:app`, `CREDITWISE_RATE_LIMIT_PER_MIN=10000`; full report in `reports/results/load_test.md`):

| Endpoint | Requests | Failures | Throughput | p50 Latency | p95 Latency |
|---|---|---|---|---|---|
| `POST /predict` | 334 | 0 (0.00%) | 28.21 req/s | 190 ms | 520 ms |
| `GET /health` | 76 | 0 (0.00%) | 6.42 req/s | 26 ms | 140 ms |
| **Aggregated** | **410** | **0 (0.00%)** | **34.63 req/s** | **160 ms** | **500 ms** |

### 4. Containerization & Free-Tier Deployment
- **Docker**: Multi-stage Node + Python non-root (`creditwise` user) `Dockerfile` with `docker/entrypoint.sh` (`python -m src.bootstrap`), `docker/start-api.sh` / `docker/start-ui.sh`, `HEALTHCHECK` on `/health`, and shared `./models` & `./reports` volumes in `docker-compose.yml` (`creditwise-web` on `8000` + `streamlit-analyst` on `8501`).
- **Clean-Clone Bootstrapping & Production Safety**:
  - `models/.gitkeep` and `reports/.gitkeep` keep empty directories in git so `docker build` succeeds from a clean clone.
  - At container startup, `python -m src.bootstrap` checks `CREDITWISE_ENV`:
    - In `production` (`CREDITWISE_ENV=production`), real trained artefacts (`best_model.joblib`, `preprocessing_pipeline.joblib`, `feature_list.json`, `model_metadata.json`) are required and verified via smoke inference; synthetic fallback is forbidden.
    - In `development`, a lightweight synthetic fallback model is generated if no trained artefacts exist and `is_demo_model` triggers a visible console notice.
- **Shipping Real Trained Artefacts (Recommended)**:
  1. Run `python -m src.package_bundle` locally to build a compact ZIP (excluding intermediate `all_models.joblib`) and print `CREDITWISE_MODEL_SHA256`.
  2. Attach `dist/creditwise_model_bundle.zip` to a GitHub Release and configure `CREDITWISE_MODEL_URL` + `CREDITWISE_MODEL_SHA256` on Render. See [MODEL_DEPLOYMENT_GUIDE.md](MODEL_DEPLOYMENT_GUIDE.md).
- **Render Blueprint Deployment** — The [deployment guide](DEPLOYMENT_GUIDE.md) covers the web service, the pinned model archive and PostgreSQL.
- **CI/CD**: `.github/workflows/docker.yml` builds the image from a clean checkout, starts the API on port `8000`, verifies `/health`, `/`, `/app`, and `/predict` (`HTTP 200`, `probability` in `[0, 1]`), and pushes to `ghcr.io` on `v*` tags.

---

## Risk Categories

| Default Probability | Category | Decision Support |
|---|---|---|
| 0.00 – 0.30 | 🟢 Low Risk | Favorable Decision Support |
| 0.30 – 0.60 | 🟡 Medium Risk | Manual Review Recommended |
| 0.60 – 1.00 | 🔴 High Risk | High Risk — Further Review Required |

---

## Documentation & Governance
- **Model Card**: [docs/MODEL_CARD.md](docs/MODEL_CARD.md)
- **Dataset Datasheet**: [docs/DATASHEET.md](docs/DATASHEET.md)
- **Ablation Studies**: [docs/ABLATIONS.md](docs/ABLATIONS.md)
- **Verified Results Summary**: [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md)

---

## Limitations & Disclaimer

1. **2011 Historical Kaggle Data**: CreditWise is trained on the 2011 *Give Me Some Credit* dataset (`149,391` cleaned rows). It does not represent current macroeconomic conditions, modern digital lending products, or non-US borrower populations (such as Indian lending / CIBIL).
2. **Not a Real Bank / Not for Real Lending Decisions**: CreditWise is an academic research prototype (`AI-assisted decision support`, **not** autonomous loan approval). Predictions estimate 2-year serious delinquency risk only and must not be used for real credit underwriting without external validation, regulatory review, and domain governance.
3. **Explainability & Recourse**: SHAP values explain feature contributions to the model's output, not real-world causation. Counterfactual recourse is a constrained mathematical search over mutable inputs and does not guarantee real-world credit approval.
4. **Fairness Trade-offs**: Demographic parity mitigation (`ThresholdOptimizer`) reduces group selection-rate gaps at the cost of higher Equal Opportunity difference; no single metric guarantees fairness.

**Project Title**: CreditWise: An Explainable AI Framework for Intelligent Credit Risk Assessment and Loan Decision Support
