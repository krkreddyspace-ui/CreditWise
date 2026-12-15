# CreditWise — Ablations & Empirical Comparisons (Phases 2–4)

All results below were generated directly by `python -m src.train` and `python -m src.post_train_analysis` on `data/raw/cs-training.csv` (`149,391` cleaned rows, `RANDOM_SEED = 42`) with zero test-set leakage.

---

## 1. Class Imbalance Strategy Comparison (5-Fold CV on Training Split — 95,609 rows)
*Source*: `reports/results/imbalance_comparison.csv`

| Strategy | CV ROC-AUC (Mean ± Std) | Observation |
|---|---|---|
| `none` (unweighted) | **0.8637 ± 0.0040** | Highest CV discrimination and preserves natural base-rate probabilities |
| `class_weight` (`scale_pos_weight=10`) | 0.8628 ± 0.0044 | Slightly lower CV AUC and inflates raw probabilities |
| `random_oversample` (inside `imblearn` CV) | 0.8617 ± 0.0046 | Comparable discrimination |
| `smote` (inside `imblearn` CV) | 0.8525 ± 0.0031 | Synthetic oversampling degrades tree splits on skewed credit features |

---

## 2. Apples-to-Apples Probability Calibration (Fit on `X_cal` 23,903 rows, Evaluated on `X_test` 29,879 rows)
*Source*: `reports/results/calibration_comparison.csv`

| Model | Selected Method | Brier (Raw) | Brier (Platt) | Brier (Isotonic) | Log Loss (Raw) | Log Loss (Platt) | Log Loss (Isotonic) | Applied |
|---|---|---|---|---|---|---|---|---|
| **XGBoost (Unweighted)** | isotonic | **0.0494** | 0.0509 | 0.0497 | **0.1793** | 0.1891 | 0.1822 | No (raw already optimal) |
| **XGBoost (Weighted, spw=10)** | isotonic | 0.1120 | 0.0499 | 0.0497 | 0.3615 | 0.1808 | 0.1837 | Yes |
| **LightGBM** | sigmoid | 0.1158 | 0.0502 | 0.0503 | 0.3689 | 0.1832 | 0.1903 | Yes |
| **Logistic Regression** | isotonic | 0.1498 | 0.0512 | 0.0504 | 0.4869 | 0.1893 | 0.1849 | Yes |
| **Random Forest** | isotonic | 0.0585 | 0.0527 | 0.0519 | 0.2074 | 0.1937 | 0.1924 | Yes |

**Takeaway**: Much of the dramatic raw-to-calibrated Brier drop (`0.1120 → 0.0497`) on weighted XGBoost was correcting the probability inflation introduced by `scale_pos_weight=10`. The unweighted XGBoost baseline already achieves `Brier = 0.0494` and `Log Loss = 0.1793` without post-hoc calibration.

---

## 3. Monotonic Constraints & WoE Scorecard Comparison
*Source*: `reports/results/monotonic_comparison.csv`

| Model | CV ROC-AUC (5-Fold) | Test ROC-AUC | KS | Brier Score | Log Loss |
|---|---|---|---|---|---|
| **XGBoost (Unconstrained)** | **0.8618 ± 0.0039** | **0.8620** | **0.5786** | **0.0494** | **0.1793** |
| **XGBoost (Monotonic)** | 0.8602 ± 0.0042 | 0.8619 | 0.5758 | 0.0496 | 0.1798 |
| **WoE Scorecard (LR, Base 600 / PDO 20)** | — | 0.8392 | 0.5378 | 0.0519 | 0.1894 |

**Takeaway**: Enforcing monotonic constraints (non-decreasing risk with utilization, debt ratio, and delinquency counts; non-increasing with income) costs only **-0.0016 CV ROC-AUC** (`-0.0001` test ROC-AUC) while guaranteeing regulatory interpretability.

---

## 4. Age Ablation & Fairlearn Mitigation (Test Set, Threshold = 0.30)
*Source*: `reports/results/age_ablation_comparison.csv` & `reports/results/fairness_mitigation_comparison.csv`

| Variant / Stage | Test ROC-AUC | KS | DP Diff | DP Ratio | EO Diff |
|---|---|---|---|---|---|
| **With Age (17 features)** | **0.8620** | 0.5786 | 0.0998 | 0.1772 | 0.1258 |
| **Without Age (15 features, drops `age` & `credit_line_density`)** | 0.8605 | **0.5813** | 0.0772 | 0.2527 | **0.0748** |
| **After Fairlearn `ThresholdOptimizer` (fit on `X_cal`)** | 0.8620 | — | **0.0048** | **0.7108** | 0.1808 |

**Takeaway**: Removing `age` and `credit_line_density` reduces Equal Opportunity difference by **40.5%** (`0.1258 → 0.0748`) at a cost of `-0.0015` ROC-AUC. Post-processing with Fairlearn `ThresholdOptimizer` nearly eliminates Demographic Parity difference (`0.0998 → 0.0048`) but increases Equal Opportunity difference (`0.1808`), illustrating the impossibility theorem between competing fairness criteria.

---

## 5. Cross-Dataset Generalization: Give Me Some Credit vs UCI German Credit
*Sources*: `reports/results/model_comparison.csv` & `reports/results/german_credit_comparison.csv`, `german_credit_calibration.csv`, `german_credit_fairness.csv`

| Dataset | Cleaned Rows / Default Rate | CV Protocol | Champion (CV-Selected) | Test ROC-AUC (95% Bootstrap CI) | KS | Brier (Raw → Calibrated) | Age DP Diff / EO Diff |
|---|---|---|---|---|---|---|---|
| **Give Me Some Credit** | `149,391` (`6.7%`) | 5-fold Stratified CV | `XGBoost (Unweighted)` | **0.8620** `[0.8532, 0.8704]` | **0.5786** | **0.0494** (raw retained) | `0.0998` / `0.1258` |
| **UCI German Credit** | `1,000` (`30.0%`) | 5×5 Repeated Stratified CV | `Logistic Regression` | **0.7885** `[0.7139, 0.8532]` | **0.5000** | `0.1940` → **0.1745** (Isotonic; Platt `0.1674`) | `0.3308` / `0.1667` |

- **Note on Small-Sample Uncertainty**: Because German Credit has only `1,000` total rows (`200` test rows), we use `5×5` Repeated Stratified CV for model selection and observe a wide test ROC-AUC bootstrap CI (`[0.7139, 0.8532]`).
- **Protected Attribute Note (`personal_status_sex`)**: On UCI German Credit (`A91–A95` codes, which conflate sex and marital status), the Male vs Female subgroup audit at `threshold = 0.30` measured `DP Diff = 0.0738`, `DP Ratio = 0.8977`, `EO Diff = 0.1000`.
