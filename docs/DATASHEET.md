# CreditWise — Dataset Datasheet

## Overview
- **Dataset Name**: Give Me Some Credit (`cs-training.csv`)
- **Source**: Kaggle Competition (*Give Me Some Credit*, 2011) — `https://www.kaggle.com/competitions/GiveMeSomeCredit/data`
- **Target Variable**: `SeriousDlqin2yrs` (`1` = experienced 90+ days past due delinquency or worse within 2 years; `0` = otherwise).
- **Raw Size**: `150,000` rows × `11` columns (plus unnamed CSV index column dropped on load).
- **Cleaned Size**: `149,391` rows (`609` exact duplicate rows removed).

## Feature Schema (10 Raw Input Features)
| Feature | Description | Known Data Quirks / Treatment |
|---|---|---|
| `RevolvingUtilizationOfUnsecuredLines` | Total balance on credit cards & personal lines divided by credit limits | Extreme outliers exist; log1p transform added as `log_revolving_utilization` |
| `age` | Age of borrower in years | Used in model & fairness grouping (`Under 30`, `30-60`, `Over 60`) |
| `NumberOfTime30-59DaysPastDueNotWorse` | Count of 30–59 days past-due events in last 2 years | `225` sentinel values (`96`/`98`) replaced with `NaN` |
| `DebtRatio` | Monthly debt payments + alimony + living costs divided by gross monthly income | Skewed when income is missing/zero; `log_debt_ratio` engineered |
| `MonthlyIncome` | Monthly income | Missing (~19.8% raw); imputed via training-split median |
| `NumberOfOpenCreditLinesAndLoans` | Number of open loans and credit lines | — |
| `NumberOfTimes90DaysLate` | Count of 90+ days late events | `225` sentinel values (`96`/`98`) replaced with `NaN` |
| `NumberRealEstateLoansOrLines` | Number of mortgage and real estate loans | — |
| `NumberOfTime60-89DaysPastDueNotWorse` | Count of 60–89 days past-due events in last 2 years | `225` sentinel values (`96`/`98`) replaced with `NaN` |
| `NumberOfDependents` | Number of dependents excluding self | Missing (~2.6% raw); imputed via training-split median |

## Engineered Features (7 Additional Features, Total = 17)
1. `total_past_due`: Sum of 30–59, 60–89, and 90+ days past-due counts.
2. `has_past_due`: Binary indicator (`total_past_due > 0`).
3. `log_monthly_income`: `log1p(clip(MonthlyIncome, 0, None))`.
4. `log_debt_ratio`: `log1p(clip(DebtRatio, 0, None))`.
5. `log_revolving_utilization`: `log1p(clip(RevolvingUtilizationOfUnsecuredLines, 0, None))`.
6. `income_per_dependent`: `MonthlyIncome / (NumberOfDependents + 1)`.
7. `credit_line_density`: `NumberOfOpenCreditLinesAndLoans / max(age - 18, 1)`.

## Data Splitting & Leakage Prevention
- Stratified 3-way split (`RANDOM_SEED = 42`):
  - **Train (`95,609` rows, 64%)**: Used for median imputation fitting, scaling, 5-fold CV model selection, and Optuna tuning.
  - **Calibration (`23,903` rows, 16%)**: Used exclusively for Platt/Isotonic calibration selection, cost-based threshold optimization, split-conformal quantiles, and Fairlearn `ThresholdOptimizer` fitting.
  - **Test (`29,879` rows, 20%)**: Isolated and evaluated once at the end.

## Limitations
- **2011 Kaggle Data**: Collected in 2011; does not reflect post-2011 digital lending, BNPL, or regional credit bureaus (e.g., India/CIBIL).
- **Not a Real Lender / Not for Real Credit Decisions**: Does not contain loan amount, interest rate, loan purpose, or actual approval/denial history; unsuitable for real lending without external validation.
- **Assumed Unit Economics**: Cost-based thresholds rely on illustrative assumptions in `src/config.py`, not real bank portfolio P&L.
- **Conflicting Fairness Criteria**: Demographic parity and equal opportunity cannot both be simultaneously equalized when group base default rates differ (`3.25%` Over 60 vs `11.90%` Under 30).
- **Secondary Dataset (UCI German Credit)**: Only `1,000` rows (`200` test rows), leading to wide ROC-AUC CIs (`[0.7139, 0.8532]`), and uses 1994 `personal_status_sex` codes (`A91–A95`) that conflate sex with marital status.
