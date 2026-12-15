# CreditWise

## An Explainable AI Framework for Intelligent Credit Risk Assessment and Loan Decision Support

![CI Pipeline](https://github.com/krkreddyspace-ui/CreditWise/actions/workflows/ci.yml/badge.svg)
![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-1.49.0-FF4B4B)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED)
![License](https://img.shields.io/badge/license-MIT-green)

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
5. Calibrates probability estimates using **Isotonic Regression** (Brier score improved **0.1134 → 0.0498**).
6. Serves predictions via an interactive **Superdesign Streamlit Dashboard** and a production **FastAPI REST Microservice**.

---

## Quick Start

### Option A: Running with Docker (Recommended)

```bash
# Clone the repository
git clone https://github.com/krkreddyspace-ui/CreditWise.git
cd CreditWise

# Launch both Web Dashboard (8501) and REST API (8000)
# (If running from a clean clone without models/, run `python -m src.train` first with cs-training.csv in data/raw/)
docker compose up --build
```

- **Interactive Streamlit Web Dashboard**: `http://localhost:8501`
- **FastAPI OpenAPI Swagger Documentation**: `http://localhost:8000/docs`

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

#### 5. Run automated test suite (61 tests — works from a clean clone)

```bash
# Uses synthetic 2,000-row session models in conftest.py if data/raw/ and models/ are absent
pytest -q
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
    D --> G["MLflow Tracking (sqlite:///mlflow.db)<br/>+ Saved Artefacts (models/)"]
    G --> H["FastAPI Microservice (src/api.py)<br/>/predict, /explain, /conformal, /recourse, /dossier/pdf"]
    G --> I["Streamlit Dashboard (app/app.py)<br/>7 Pages incl. Monitoring & Scorecard"]
    H --> J["SQLite Prediction Logs<br/>+ PSI Drift Detection (src/monitoring.py)"]
```

## Dashboard Previews (Placeholders)
- `docs/assets/overview_dashboard.png` — *Overview & Model Intelligence page screenshot placeholder*
- `docs/assets/risk_assessment_shap.png` — *Applicant Risk Assessment + SHAP Waterfall & Scorecard placeholder*
- `docs/assets/monitoring_demo.gif` — *Live API Drift Monitoring & What-If Recourse walkthrough GIF placeholder*

---

## REST API Documentation

CreditWise exposes high-performance REST API endpoints for enterprise integration:

| Endpoint | Method | Description |
|---|---|---|
| `GET /health` | GET | System readiness check, loaded model name, feature count |
| `GET /version` | GET | Model name, version, git SHA, and training timestamp |
| `GET /model/info` | GET | Model metadata, feature list, and risk thresholds |
| `GET /model/performance` | GET | Model comparison metrics, calibration, and conformal results |
| `POST /predict` | POST | Single applicant risk prediction & decision support |
| `POST /predict/batch` | POST | Vectorized batch applicant inference (max 1,000 per request) |
| `POST /explain` | POST | Local SHAP directional feature contribution breakdown |
| `POST /conformal` | POST | Split-conformal prediction interval (90%/95% target coverage) |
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
│       └── ci.yml               ← GitHub Actions CI pipeline
│
├── app/                         ← Streamlit Web Application (Superdesign Theme)
│   ├── app.py                   ← Main Streamlit router & page coordinator
│   ├── components/              ← Modular UI components (sidebar, cards, gauge, charts)
│   └── styles/
│       └── theme.css            ← Custom Superdesign dark fintech CSS system
│
├── data/
│   ├── raw/                     ← cs-training.csv location
│   ├── processed/               ← Preprocessed numpy arrays
│   └── README.md
│
├── models/                      ← Saved model artefacts
│   ├── best_model.joblib
│   ├── calibrated_model.joblib
│   ├── preprocessing_pipeline.joblib
│   ├── feature_list.json
│   └── model_metadata.json
│
├── notebooks/                   ← Academic Jupyter analysis suite (01 to 04)
│
├── reports/
│   ├── figures/                 ← Saved ROC, PR, SHAP, Calibration plots
│   └── results/                 ← Evaluation metric CSVs
│
├── src/                         ← Production Python backend & REST API
│   ├── api.py                   ← FastAPI REST microservice
│   ├── calibration.py           ← Platt & Isotonic probability calibration
│   ├── config.py                ← Central system configurations
│   ├── conformal.py             ← Split-conformal prediction intervals
│   ├── counterfactual.py        ← Constrained-search counterfactual recourse
│   ├── data_loader.py           ← Data loading & validation
│   ├── decision.py              ← Cost-based threshold optimization
│   ├── eda.py                   ← Exploratory data analysis & plots
│   ├── evaluate.py              ← Model metrics & plot generation
│   ├── explainability.py        ← SHAP global & local explainers
│   ├── fairness.py              ← Subgroup demographic fairness
│   ├── feature_engineering.py   ← 7 domain derived features
│   ├── monitoring.py            ← SQLite prediction logging & PSI drift detection
│   ├── narrative.py             ← Plain-English underwriter narrative
│   ├── pdf_generator.py         ← Automated PDF Credit Audit Dossier
│   ├── post_train_analysis.py   ← Calibration, SHAP & fairness pipeline
│   ├── predict.py               ← Single & batch inference
│   ├── preprocessing.py         ← scikit-learn Pipeline
│   ├── scorecard.py             ← WoE/IV, points scorecard, PSI & monotonic XGBoost
│   └── train.py                 ← Model training pipeline
│
├── tests/                       ← Automated test suite (61 tests)
│   ├── test_api.py              ← REST API endpoint tests
│   ├── test_fairness_and_decision.py ← Cost-threshold & fairness audit tests
│   ├── test_monitoring_and_mlops.py  ← SQLite logging, PSI drift & Optuna/MLflow tests
│   ├── test_new_features.py     ← Recourse, narrative & PDF tests
│   ├── test_pipeline.py         ← Pipeline & model unit tests
│   └── test_scorecard.py        ← WoE/IV, PSI & monotonicity tests
│
├── locust/
│   └── locustfile.py            ← Locust load test for /predict and /health
├── .github/workflows/
│   ├── ci.yml                   ← Ruff lint + pytest coverage CI
│   └── docker.yml               ← Docker build, API smoke test & GHCR push on tags
├── conftest.py                  ← Pytest session fixture (synthetic CI models)
├── Dockerfile                   ← Multi-stage non-root Docker build with HEALTHCHECK
├── docker-compose.yml           ← Multi-container orchestration with shared volumes
├── render.yaml                  ← Render free-tier Docker Blueprint
├── requirements.txt             ← Runtime Python dependencies
├── requirements-dev.txt         ← Dev/CI dependencies (ruff, pytest-cov, locust)
└── README.md
```

---

## Evaluation Report (Isolated Test Set — 29,879 records)

> Model selection was performed strictly by **mean 5-fold stratified CV ROC-AUC** on the training split (`95,609` rows). Calibration was fit on a separate `23,903`-row validation split. The `29,879`-row test set was touched once at the end for final reporting.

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

---

## MLOps, Monitoring, Load Testing & Deployment

### 1. Experiment Tracking (MLflow) & Hyperparameter Tuning (Optuna)
- `python -m src.train` logs parameters, 5-fold CV metrics, isolated test metrics, confusion/ROC/PR figures, and the champion model to MLflow (`MLFLOW_TRACKING_URI`, defaulting to `sqlite:///mlflow.db`).
- Pass `--tune` to run **Optuna** (`OPTUNA_TRIALS=30`, 3-fold stratified CV on `X_train` only) with nested MLflow trial runs.

### 2. Prediction Logging & Drift Monitoring (`src/monitoring.py`)
- `POST /predict` and `POST /predict/batch` log applicant features, predicted probabilities, risk categories, timestamps, and model versions to SQLite (`CREDITWISE_MONITORING_DB`).
- `compute_drift_report` computes Population Stability Index (PSI) against the 5,000-row training reference (`models/reference_distribution.joblib`) using `PSI_WARN_THRESHOLD = 0.10` and `PSI_ALERT_THRESHOLD = 0.25`.
- Run `python -m src.monitoring --simulate-drift` to simulate a `-20%` income + credit-pressure shift, or open the **📡 Monitoring** page in Streamlit.

### 3. FastAPI Load Test (`locust/locustfile.py`)
Measured locally with **Locust 2.48.0** (20 concurrent users, 15s headless run against `uvicorn src.api:app`, `CREDITWISE_RATE_LIMIT_PER_MIN=10000`; full report in `reports/results/load_test.md`):

| Endpoint | Requests | Failures | Throughput | p50 Latency | p95 Latency |
|---|---|---|---|---|---|
| `POST /predict` | 444 | 0 (0.00%) | 32.69 req/s | 140 ms | 400 ms |
| `GET /health` | 119 | 0 (0.00%) | 8.76 req/s | 9 ms | 73 ms |
| **Aggregated** | **563** | **0 (0.00%)** | **41.45 req/s** | **110 ms** | **380 ms** |

### 4. Containerization & Free-Tier Deployment
- **Docker**: Multi-stage, non-root (`creditwise` user) `Dockerfile` with `HEALTHCHECK` and shared `./models` & `./reports` volumes in `docker-compose.yml`.
- **CI/CD**: `.github/workflows/docker.yml` builds the image, runs `/health` and `/predict` smoke tests, and pushes to `ghcr.io` on `v*` tags.
- **Render / Hugging Face Spaces**: Deploy directly using `render.yaml` (Render Blueprint) or a Docker Space on Hugging Face Spaces (`--server.port=7860`). To run without `data/raw/cs-training.csv`, track the small trained `.joblib`/`.json` artifacts in `models/` via Git LFS or attach them as a GitHub Release asset downloaded at container start.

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
