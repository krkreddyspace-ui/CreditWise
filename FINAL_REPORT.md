# CreditWise — Final Project Report (Phases 1–8F)

## Phase Completion Summary

| Phase | Scope | Status | Evidence (Command & Verified Output) |
|---|---|---|---|
| **Phase 1** | Repo trustworthiness, CI green, synthetic test fixture | **Done** | `conftest.py` + `CREDITWISE_MODELS_DIR` allows `pytest -q` from clean clone without `data/raw/` or `models/`. |
| **Phase 2** | Leak-free 5-fold CV selection, imbalance & calibration honesty, Gini/KS/PR-AUC/bootstrap CI | **Done** | `python -m src.train`: `XGBoost (Unweighted)` selected by CV (`0.8618 ± 0.0039`), Test ROC-AUC `0.8620 [0.8532, 0.8704]`, KS `0.5786`, Brier `0.0494`. |
| **Phase 3** | WoE/IV scorecard, PSI, monotonic XGBoost, Streamlit Scorecard UI | **Done** | `python -m src.scorecard`: WoE Scorecard Test AUC `0.8392`, Monotonic XGBoost `0.8619` (`-0.0001` vs unconstrained). |
| **Phase 4** | Cost-based decision thresholds, consistent fairness threshold, age ablation, Fairlearn | **Done** | `python -m src.post_train_analysis`: Cost-optimized `0.05/0.20` vs `0.30/0.60`; Age ablation & Fairlearn `ThresholdOptimizer` (`DP Diff 0.0998 → 0.0048`). |
| **Phase 5** | Constrained counterfactual search, deterministic narrative, split-conformal `/conformal`, API hardening | **Done** | `python -m src.post_train_analysis`: Conformal coverage `89.93%` (90%) and `95.11%` (95%); CORS, `X-API-Key`, rate limiter, vectorized `/predict/batch`, `/version`. |
| **Phase 6** | MLflow SQLite tracking, Optuna tuning, SQLite/PSI monitoring, multi-stage Docker, Locust | **Done** | `python -m src.monitoring --simulate-drift`: `DebtRatio` PSI `0.123606` (`WARNING`); Locust (`410` reqs, `0` fails, `34.63 req/s`, `/predict` p50 `190 ms`, p95 `520 ms`). |
| **Phase 7** | `docs/MODEL_CARD.md`, `docs/DATASHEET.md`, `docs/ABLATIONS.md`, `RESULTS_SUMMARY.md` | **Done** | All 4 governance/benchmark docs created and traced directly to script outputs. |
| **Phase 8A** | Python `3.11`/`3.12` alignment, compatible dependency ranges, CI cache & `fail-fast: false` | **Done** | Fresh Python `3.12.12` venv: `pip install -r requirements.txt -r requirements-dev.txt` + `pytest -q` passed (`61 passed`). (`3.11` verified via GitHub Actions). |
| **Phase 8B** | Clean-clone Docker bootstrap (`src/bootstrap.py`, `docker/entrypoint.sh`), `.gitkeep`, adaptive `HEALTHCHECK` | **Partially Done** | `python -m src.bootstrap` verified in empty temp dir (`DEMO FALLBACK` warning + synthetic artefacts); `docker compose config -q` valid. Local `docker build` stalled pulling `buildx-stable-1`. |
| **Phase 8C** | Remove `.agents/`, `scratch/`, caches; add MIT `LICENSE`; update `.gitignore`; label companion notebooks | **Done** | `git status` clean of scratch/agent files; zero secrets or local paths found via `git grep`. |
| **Phase 8D** | Raise coverage `>=75%`, enforce `ruff (E,F,I,B,UP,SIM,BLE)`, `ruff format --check`, `mypy` | **Done** | `ruff check`: `All checks passed!`; `ruff format --check`: `47 files already formatted`; `mypy`: `Success`; `pytest`: `69 passed`, **`85.15%`** coverage (`--cov-fail-under=75`). |
| **Phase 8E** | Second dataset (`UCI German Credit`), dataset-agnostic `DatasetConfig`, model registry & `/version` + `src.promote` | **Done** | `python -m src.train --dataset german_credit`: `Logistic Regression` CV `0.7942 ± 0.0250`, Test AUC `0.7885 [0.7139, 0.8532]`; registry & promotion tested in `tests/test_datasets_and_registry.py`. |
| **Phase 8F** | Full re-run from scratch, docs/assets instructions, limitations, final link & checklist audit | **Partially Done** | Full pipeline, Locust, `ruff`, `mypy`, `pytest` (`69 passed`, `85.15%`), and README link checks passed; live screenshots & Render/HF deployment require manual browser/account steps. |

---

## Manual Steps for You
1. **Capture Dashboard Screenshots**: Follow [docs/assets/README.md](docs/assets/README.md) locally (`uvicorn src.api:app --port 8000` + `streamlit run app/app.py --port 8501`) and replace the `TODO` placeholders in `README.md`.
2. **Verify Local Docker Build & Compose**: Once Docker Hub pulls succeed on your network, run:
   ```powershell
   docker build -t creditwise:smoke .
   docker compose up --build
   ```
3. **Deploy Live (Optional)**: Connect this repository on Render (`render.yaml` Blueprint) or Hugging Face Spaces (Docker SDK), optionally setting `CREDITWISE_MODEL_URL` + `CREDITWISE_MODEL_SHA256` to your GitHub Release asset.
