# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Faculty and recruiters:** need to understand CreditWise's architecture, methodology, empirical results, and limitations within two minutes from a scannable showcase surface (`/`) grounded exclusively in script-generated repository evidence.
- **Technical reviewers:** want to inspect evaluation numbers, fairness/ablation evidence, and try the live decision-support system interactively via single-applicant assessment, counterfactual what-if scenarios, batch CSV inference, and model/fairness/drift inspection (`/app`).

## Product Purpose

CreditWise is a B.Tech major project and resume prototype: an explainable AI framework for intelligent credit-default risk estimation and decision support on the Kaggle *Give Me Some Credit* dataset (`SeriousDlqin2yrs` target). Success means a reviewer can understand both what the system measures and where its boundaries lie, test live FastAPI endpoints with transparent SHAP, split-conformal, and recourse outputs, and trace every reported number to reproducible repository scripts (`src/train.py`, `src/post_train_analysis.py`, `src/scorecard.py`, `src/monitoring.py`).

## Positioning

Unlike opaque black-box classifiers or uncalibrated credit-scoring demos, CreditWise pairs an unweighted gradient-boosted champion (`XGBoost (Unweighted)`, 5-fold CV ROC-AUC `0.8618 ± 0.0039`, isolated test ROC-AUC `0.8620`) with same-model SHAP attributions, split-conformal uncertainty intervals calibrated on a held-out calibration split (`23,903` rows), cost-optimized decision thresholds under explicit unit-economics assumptions, minimal-cost constrained counterfactual recourse (holding immutable attributes fixed), and age-group fairness plus PSI drift audits.

## Operating Context

- **Showcase surface (`/`, Persuade mode):** static technical presentation served same-origin by FastAPI from `web/site/`, surfacing verified metrics generated from project scripts, system architecture, and direct entry into the interactive console.
- **Interactive web console (`/app`, Operate mode):** single-page React + TypeScript application built with Vite and served same-origin by FastAPI, consuming the existing REST endpoints (`/health`, `/version`, `/model/info`, `/model/performance`, `/predict`, `/predict/batch`, `/explain`, `/conformal`, `/recourse`, `/narrative`, `/dossier/pdf`).
- **Existing internal analyst console (`app/`):** existing Streamlit dashboard preserved untouched as the internal research/analyst interface.
- **Production vs. local fallback runtime:** production environments require trained artefacts via `CREDITWISE_MODELS_DIR` or `CREDITWISE_MODEL_URL` (verified by SHA-256), while development environments may fall back to a synthetic 2,000-row demo model and must visibly display a demo-model banner whenever `is_synthetic_demo` is true.

## Capabilities and Constraints

- **Data & target boundary:** estimates probability of serious delinquency within 2 years (`SeriousDlqin2yrs`) from 10 applicant features (`RevolvingUtilizationOfUnsecuredLines`, `age`, `NumberOfTime30-59DaysPastDueNotWorse`, `DebtRatio`, `MonthlyIncome`, `NumberOfOpenCreditLinesAndLoans`, `NumberOfTimes90DaysLate`, `NumberRealEstateLoansOrLines`, `NumberOfTime60-89DaysPastDueNotWorse`, `NumberOfDependents`) plus 7 engineered features (`17` total). Alias field names (such as `NumberOfTime30-59DaysPastDueNotWorse`) and validation bounds come directly from FastAPI `/openapi.json`.
- **Mandatory disclaimer (`APP_DISCLAIMER`):** CreditWise is an academic decision-support prototype, not a real lender, not financial advice, and not for automated lending decisions. SHAP explains model behavior, not real-world causation.
- **Immutability & honesty constraints:** `age` and `NumberOfDependents` are immutable in counterfactual recourse (`src/counterfactual.py`); cost-based `0.05 / 0.20` thresholds depend on explicit illustrative unit-economics assumptions (`$10,000` loan, `12%` margin, `60%` LGD, `$150` review cost); 2011 Kaggle data is not calibrated for modern or non-US borrower populations.
- **Browser security constraint:** optional `X-API-Key` credentials (`CREDITWISE_API_KEY`) must never be embedded or shipped in browser client bundles.
- **Accessibility & viewport target:** keyboard and screen-reader accessible, honors `prefers-reduced-motion`, and operates across `360px` to `1920px` viewports.

## Brand Commitments

- **Name & framing:** CreditWise — precise, calm, audit-grade, restrained tone (`lab notebook kept by a careful person`: value, unit, time, and attribution).
- **Evidence discipline:** zero fabricated metrics, testimonials, customer counts, or external partner logos; any ungenerated metric renders an explicit empty state.

## Evidence on Hand

- `RESULTS_SUMMARY.md`, `docs/MODEL_CARD.md`, `docs/ABLATIONS.md`, `docs/DATASHEET.md`
- `reports/results/`: CSV, JSON, and Markdown outputs from `python -m src.train`, `python -m src.post_train_analysis`, `python -m src.scorecard`, `python -m src.monitoring --simulate-drift`, and Locust load testing (`reports/results/load_test.md`)
- **Explicit absences:** no real-world production borrowers, no customer testimonials, no institutional lender logos, and no live credit-bureau integrations.

## Product Principles

1. **Evidence over assertion:** every figure shown on either surface traces directly to a repository output file or live API response.
2. **Uncertainty and caveats alongside scores:** delinquency probabilities appear with calibrated split-conformal bounds, threshold definitions, and the mandatory prototype disclaimer.
3. **Immutable people, mutable levers:** explanations and counterfactual recourse distinguish non-causal correlations and protect immutable attributes (`age`, `NumberOfDependents`).
4. **Honest runtime state:** distinguish the real Kaggle-trained champion from the synthetic fallback demo model at all times.
5. **Restraint and precision:** scannable tabular hierarchy, tabular-numerals alignment, and clear semantic separation between operator actions and measured instrument outputs.

## Accessibility & Inclusion

- Keyboard-navigable controls with visible focus rings (`:focus-visible`), semantic landmarks (`<main>`, `<nav>`, `<header>`), labelled inputs, and `aria-live` status updates for asynchronous API inference.
- Respects `prefers-reduced-motion: reduce` and maintains WCAG AA contrast (`>= 4.5:1` body text, `>= 3:1` UI controls and large display text).
