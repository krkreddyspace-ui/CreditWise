# CreditWise — Model Card

## Model Details
- **Model Name**: CreditWise Champion (`XGBoost (Unweighted)`)
- **Task**: Binary classification — estimating probability of serious delinquency within 2 years (`SeriousDlqin2yrs = 1`).
- **Framework**: `xgboost` (`XGBClassifier`), wrapped with `scikit-learn` median-imputation + scaling preprocessing pipeline (`17` features: `10` raw + `7` domain-engineered).
- **Random Seed**: `42` (`RANDOM_SEED = 42` in `src/config.py`).
- **Model Selection Criterion**: Highest 5-fold stratified cross-validation ROC-AUC on the training split (`95,609` rows), never touching the isolated `29,879`-row test set.

## Intended Use & Out-of-Scope Uses
- **Intended Use**: Academic decision-support prototype and explainability benchmark (SHAP attribution, WoE/IV scorecard, split-conformal uncertainty intervals, algorithmic recourse, and fairness auditing).
- **Out-of-Scope Uses**:
  - **Not for real-world lending decisions** or automated loan approval/denial.
  - **Not calibrated or validated for modern / non-US borrower populations** (e.g., Indian lending or post-2011 macroeconomic regimes).
  - **Not a causal model**: SHAP values explain feature contributions to the model's prediction, not real-world causation.

## Training & Evaluation Data
- **Dataset**: Kaggle *Give Me Some Credit* (`data/raw/cs-training.csv`, 2011).
- **Cleaned Records**: `149,391` rows (dropped `609` duplicates; replaced `225` sentinel `96`/`98` delinquency codes with `NaN`).
- **Splits**:
  - Training split: `95,609` rows (64%)
  - Calibration / Validation split: `23,903` rows (16%)
  - Isolated Test split: `29,879` rows (20%)

## Quantitative Evaluation (Isolated Test Set — 29,879 records)
| Metric | Value | 95% Bootstrap CI / Notes |
|---|---|---|
| **CV ROC-AUC (5-Fold)** | **0.8618 ± 0.0039** | Training split only |
| **Test ROC-AUC** | **0.8620** | `[0.8532, 0.8704]` (1,000 resamples) |
| **Gini Coefficient** | **0.7239** | `2 × ROC-AUC − 1` |
| **KS Statistic** | **0.5786** | Max TPR − FPR separation |
| **PR-AUC** | **0.3943** | Imbalanced positive class (~6.7%) |
| **Log Loss** | **0.1793** | Raw unweighted probabilities |
| **Brier Score** | **0.0494** | Raw unweighted probabilities (beats Platt `0.0509` and Isotonic `0.0497`) |
| **Recall @ 70% / 80% / 90% Approval** | **0.8327 / 0.7283 / 0.5460** | Fixed approval-rate operating points |

### Split-Conformal Prediction Intervals (Calibration Split → Test Set)
- **90% Target Coverage** (`q = 0.2866`): **89.93%** observed test coverage (avg width `0.3436`).
- **95% Target Coverage** (`q = 0.6227`): **95.11%** observed test coverage (avg width `0.6838`).

## Fairness & Bias Evaluation (Threshold = 0.30, Age Groups)
| Stage | Test ROC-AUC | DP Diff | DP Ratio | EO Diff |
|---|---|---|---|---|
| **With Age (17 features, Before Mitigation)** | 0.8620 | 0.0998 | 0.1772 | 0.1258 |
| **Without Age (15 features, Age Ablation)** | 0.8605 | 0.0772 | 0.2527 | 0.0748 |
| **After Fairlearn `ThresholdOptimizer`** | 0.8620 | 0.0048 | 0.7108 | 0.1808 |

*Group-level test metrics (With Age, threshold = 0.30)*:
- `Over 60` (`n = 9,531`, default rate `3.25%`): Recall `0.3129`, Selection Rate `0.0215`, ROC-AUC `0.8530`
- `30-60` (`n = 18,567`, default rate `7.97%`): Recall `0.4115`, Selection Rate `0.0742`, ROC-AUC `0.8495`
- `Under 30` (`n = 1,781`, default rate `11.90%`): Recall `0.4387`, Selection Rate `0.1213`, ROC-AUC `0.8390`

### Age-Ablation Decision
The primary serving model **retains `age` and `credit_line_density` (17 features)** because:
1. It preserves peak ranking discrimination (`0.8620` vs `0.8605` Test ROC-AUC) and monotonic age-risk interpretability.
2. In this academic prototype, `age` is audited transparently post-hoc (`fairness_age_group.png` and `age_ablation_comparison.csv`) and the 15-feature no-age model is documented as an explicit fairness/accuracy trade-off (`EO Diff` drops `0.1258 → 0.0748` at `-0.0015` AUC). Any real-world regulated deployment would need jurisdiction-specific legal review (e.g., ECOA / fair-lending rules) before including age.

## Ethical Considerations & Limitations
1. **2011 Kaggle Data**: Give Me Some Credit was collected in 2011 and does not reflect post-2011 digital lending, current macroeconomic regimes, or non-US borrower populations (such as Indian lending / CIBIL).
2. **Not a Real Lender / Not for Real Credit Decisions**: CreditWise is an academic decision-support prototype and must NOT be used for real-world underwriting or automated credit approval/denial.
3. **Cost Thresholds Use Assumed Unit Economics**: The `0.05 / 0.20` cost-optimized thresholds depend entirely on illustrative assumptions (`$10,000` loan, `12%` margin, `60%` LGD, `$150` review cost) in `src/config.py`.
4. **Fairness Criteria Conflict (Impossibility Result)**: Fairlearn `ThresholdOptimizer` reduces Demographic Parity difference (`0.0998 → 0.0048`) while increasing Equal Opportunity difference (`0.1258 → 0.1808`); satisfying all group fairness definitions simultaneously is mathematically impossible when base rates differ.
5. **Small German Credit Sample**: The secondary UCI Statlog German Credit benchmark (`1,000` rows, `200` test rows) exhibits wide bootstrap confidence intervals (`[0.7139, 0.8532]`) and conflates sex and marital status in `personal_status_sex` (`A91–A95`).
6. **Recourse & Explainability Caveats**: SHAP explains model associations, not causation; counterfactual recourse searches mutable inputs (`age` and `NumberOfDependents` are immutable) and does not guarantee real-world credit approval.
