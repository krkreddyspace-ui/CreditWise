# CreditWise — Final Project Report (Phases 1–9F)

## Phase Completion Summary (Phases 1–8F)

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

## Phase 9 Completion Summary (Console Showcase, Web App, Review & Packaging)

| Phase | Scope | Status | Evidence (Command & Verified Output) |
|---|---|---|---|
| **Phase 9A** | `PRODUCT.md`, `DESIGN.md` (Console theme), `web/shared/tokens.css`, OpenAPI TS types/constraints, Vite+React scaffold, `/` & `/app` serving | **Done** | `npm run typecheck && npm run lint && npm run build` succeeded; FastAPI serves `/` and `/app` same-origin with `.github/workflows/ci.yml` frontend job added. |
| **Phase 9B** | `python -m src.export_ui_data`, 6 read-only governance endpoints (`/results/summary`, `/decision/thresholds`, `/monitoring/drift`, `/fairness/summary`, `/scorecard/summary`, `/examples`), `is_demo_model` flag | **Done** | `python -m src.export_ui_data` wrote `web/shared/results.json` (`blocks=15`, `missing=1`, `is_demo_model=False`); `tests/test_phase9b_api.py` verified schemas, provenance, `422`/`429` error handling, and demo flag. |
| **Phase 9C** | Hallmark static showcase in `web/site/` (`Hero`, `1.0–5.0 Workflow`, SVG `Architecture`, `Honest Evidence`, `Footer`), OG image (`og-image.png`), sloplint | **Done** | `npm run build` (`32,762` bytes built from `web/shared/results.json`), zero-JS & `prefers-reduced-motion` verified, mobile/desktop widths `360px`/`1280px`/`1920px` verified. |
| **Phase 9D** | `impeccable shape` + React console (`Assess`, `What-if`, `Batch`, `Model`, `Monitoring`, `About`), Playwright E2E, desktop/mobile screenshots | **Done** | `npm run test` (`8` Vitest tests passed), `npm run test:e2e` (`3` Playwright specs passed against live `uvicorn` synthetic fallback), 7 screenshots captured in `docs/assets/`. |
| **Phase 9E** | `impeccable critique/audit/harden/polish` + `unslop` + `security-audit`, strict CSP & security headers, CSV CWE-1236 hardening, `REVIEW.md` | **Partially Done** | `0` literal colours/fonts in CSS; externalized scripts (`0` inline scripts); `npm audit --omit=dev` `0` vulnerabilities; `pip_audit` unavailable in environment (`No module named pip_audit`). |
| **Phase 9F** | Multi-stage Node+Python `Dockerfile`, `docker-compose.yml`, `render.yaml`, clean-clone + real-artifact checks, Showcase `#workbench`, `README.md`, final suite | **Partially Done** | Real pipeline re-run (`XGBoost Unweighted` CV `0.8618`, Test `0.8620`); `docker compose config -q` exit `0`; clean-clone `src.bootstrap` + `/app` verified (`is_demo_model: True`); real-artifact check (`demoCount: 0`, Workbench `4` imgs); `pytest` `86 passed` (`85.83%`); `ruff` `All checks passed!` / `53 files already formatted`; `mypy` `Success`; `npm run typecheck/lint/test/build` exit `0`; `npm run test:e2e` `3 passed`; Lighthouse `/` `98/100/100/100` & `/app` `95/100/100/100`; **`docker build` timed out at `360s` (`docker info` empty)** and Render deployment awaits manual Blueprint trigger. |

---

## Manual Steps for You
1. **Verify Local Docker Build & Compose**: On a machine with an active Docker daemon and Docker Hub network pull access, run:
   ```powershell
   docker build -t creditwise:smoke .
   docker compose up --build
   ```
   Then verify `http://localhost:8000/`, `http://localhost:8000/app`, `http://localhost:8000/health`, and `http://localhost:8501`.
2. **Deploy Live & Record Public URL**: Connect the repository on Render via `render.yaml` (`creditwise-api` serving `/`, `/app`, and REST endpoints + `creditwise-analyst` Streamlit service), setting `CREDITWISE_MODEL_URL` + `CREDITWISE_MODEL_SHA256` per [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md), then update the top **Deployment Status** line in `README.md` with the live URL.
3. **Social Image & Security Checks**: After deploying to your public URL, inspect `https://<your-app>/og-image.png` using your GitHub/social unfurl previewer (e.g., OpenGraph debugger) to confirm `1200×630` card metadata renders cleanly, and optionally run `pip install pip-audit && python -m pip_audit -r requirements.txt`.
