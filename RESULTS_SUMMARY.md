# CreditWise — Verified Results Summary

Every number in this file was produced by running the actual codebase on `data/raw/cs-training.csv` (`150,000` raw rows → `149,391` cleaned rows; Train `95,609` / Calibration `23,903` / Isolated Test `29,879`; `RANDOM_SEED = 42`) and `data/raw/german.data` (`1,000` rows; Train `640` / Calibration `160` / Isolated Test `200`).

---

## 1. Model Training & Selection (`python -m src.train`)
- **Champion Model (selected by 5-fold stratified CV ROC-AUC)**: `XGBoost (Unweighted)`
  - **5-Fold CV ROC-AUC**: `0.8618 ± 0.0039`
  - **Test ROC-AUC**: `0.8620` (95% bootstrap CI `[0.8532, 0.8704]`)
  - **Test Gini**: `0.7239`
  - **Test KS Statistic**: `0.5786`
  - **Test PR-AUC**: `0.3943`
  - **Test Log Loss**: `0.1793`
  - **Test Brier Score**: `0.0494`
  - **Recall at Fixed Approval Rates (70% / 80% / 90%)**: `0.8327` / `0.7283` / `0.5460`
- **All 5 Models on Isolated Test Set**:
  - `XGBoost (Unweighted)`: CV `0.8618 ± 0.0039`, Test AUC `0.8620`, KS `0.5786`, Brier `0.0494`
  - `XGBoost (Weighted, spw=10)`: CV `0.8592 ± 0.0040`, Test AUC `0.8602`, KS `0.5751`, Brier `0.1120`
  - `Logistic Regression`: CV `0.8543 ± 0.0047`, Test AUC `0.8531`, KS `0.5588`, Brier `0.1498`
  - `LightGBM`: CV `0.8497 ± 0.0049`, Test AUC `0.8531`, KS `0.5652`, Brier `0.1158`
  - `Random Forest`: CV `0.8416 ± 0.0036`, Test AUC `0.8451`, KS `0.5495`, Brier `0.0585`

---

## 2. Post-Training Analytics (`python -m src.post_train_analysis` & `python -m src.scorecard`)
- **Probability Calibration (`X_cal` → `X_test`)**:
  - Weighted XGBoost Brier Score improved `0.1120 → 0.0497` (Isotonic); Log Loss improved `0.3615 → 0.1837`.
  - Unweighted XGBoost raw probabilities already achieved `Brier = 0.0494` / `Log Loss = 0.1793`, so raw probabilities were retained.
- **WoE/IV Scorecard & Monotonic XGBoost**:
  - Top IV features: `RevolvingUtilizationOfUnsecuredLines` (`1.1316`), `total_past_due` (`1.0456`), `NumberOfTime30-59DaysPastDueNotWorse` (`0.4567`), `age` (`0.2635`).
  - `XGBoost (Monotonic)`: CV ROC-AUC `0.8602 ± 0.0042`, Test ROC-AUC `0.8619`, KS `0.5758`, Brier `0.0496`.
  - `WoE Scorecard (Base 600 / PDO 20)`: Test ROC-AUC `0.8392`, KS `0.5378`, Brier `0.0519`.
- **Cost-Based Decision Thresholds (Assumed unit economics, fit on `X_cal`)**:
  - Baseline (`0.30 / 0.60`): `$794.38` expected profit/applicant, `93.98%` approve rate, `4.28%` approved default rate.
  - Cost-Optimized (`0.05 / 0.20`): **`$877.38`** expected profit/applicant, `69.70%` approve rate, **`1.59%`** approved default rate.
- **Split-Conformal Uncertainty Intervals (`X_cal` 23,903 rows → `X_test` 29,879 rows)**:
  - **90% target coverage** (`q = 0.2866`): **`89.93%`** observed test coverage (avg width `0.3436`).
  - **95% target coverage** (`q = 0.6227`): **`95.11%`** observed test coverage (avg width `0.6838`).
- **Fairness Audit & Mitigation (Age Groups, Threshold = 0.30)**:
  - Baseline (17 features, `age` retained): DP Diff `0.0998`, DP Ratio `0.1772`, EO Diff `0.1258`.
  - Age Ablation (15 features, no `age` / `credit_line_density`): Test AUC `0.8605`, DP Diff `0.0772`, EO Diff `0.0748`.
  - Fairlearn `ThresholdOptimizer`: DP Diff `0.0048`, DP Ratio `0.7108`, EO Diff `0.1808`.

---

## 3. Secondary Benchmark (`python -m src.train --dataset german_credit`)
- **Champion Model (5×5 Repeated Stratified CV)**: `Logistic Regression` (`CV ROC-AUC = 0.7942 ± 0.0250`)
- **Isolated Test Set (`200` rows)**: `ROC-AUC = 0.7885` (`95% CI [0.7139, 0.8532]`), `Gini = 0.5769`, `KS = 0.5000`, `PR-AUC = 0.6320`
- **Calibration (`X_cal` → `X_test`)**: `Brier (Raw) = 0.1940` → `Brier (Isotonic) = 0.1745` (`Platt = 0.1674`)
- **Fairness (`threshold = 0.30`)**: `age` (`DP Diff = 0.3308`, `EO Diff = 0.1667`), `personal_status_sex` (`DP Diff = 0.0738`, `DP Ratio = 0.8977`, `EO Diff = 0.1000`).

---

## 4. Drift Monitoring, Load Test & Quality Gates
- **Drift Simulation (`python -m src.monitoring --simulate-drift`)**:
  - `-20%` `MonthlyIncome` + credit-pressure shift triggered `DebtRatio` PSI = `0.123606` (`WARNING`) and `MonthlyIncome` PSI = `0.093208`.
- **Locust Load Test (`locust -f locust/locustfile.py --headless -u 20 -r 5 -t 15s --host http://127.0.0.1:8000`)**:
  - `POST /predict` (`CREDITWISE_RATE_LIMIT_PER_MIN=10000`): `334` requests, `0` failures (`0.00%`), **`28.21 req/s`**, **p50 `190 ms`**, **p95 `520 ms`**.
  - `GET /health`: `76` requests, `0` failures (`0.00%`), **`6.42 req/s`**, **p50 `26 ms`**, **p95 `140 ms`**.
  - `Aggregated`: `410` requests, `0` failures (`0.00%`), **`34.63 req/s`**, **p50 `160 ms`**, **p95 `500 ms`**.
- **Automated Quality Gates (`ruff`, `mypy`, `pytest --cov=src`)**:
  - `ruff check src app tests conftest.py`: `All checks passed!`
  - `ruff format --check src app tests conftest.py`: `47 files already formatted`
  - `mypy src/api.py src/predict.py src/decision.py`: `Success: no issues found in 3 source files`
  - `python -m pytest tests/ -q --cov=src --cov-fail-under=75`: **`69 passed`**, **`Total coverage: 85.15%`**.
