# CreditWise AI — Render Production Deployment Guide

This guide describes how to deploy **CreditWise AI** publicly on **Render** using your GitHub repository, `Dockerfile`, and `render.yaml` Blueprint.

---

## Architecture on Render

`render.yaml` provisions two Docker Web Services from the same repository image:

| Service | Type | Health Check | Port | Purpose |
|---|---|---|---|---|
| `creditwise-ui` | Web Service (Docker) | `/_stcore/health` | Dynamic `${PORT:-8501}` | Interactive Streamlit Dashboard (public URL) |
| `creditwise-api` | Web Service (Docker) | `/health` | Dynamic `${PORT:-10000}` | FastAPI REST Microservice |

> **Important Standalone Guarantee**: `creditwise-ui` imports `src.*` directly for local in-process ML inference, SHAP, counterfactuals, scorecard points, and PDF generation. It **does not depend on `localhost`** and remains 100% functional even if `creditwise-api` is sleeping or unavailable.

---

## Step 1: Package & Host Your Real Trained Models
Render pulls your code from GitHub, which ignores `models/*.joblib` and `reports/`. See [MODEL_DEPLOYMENT_GUIDE.md](MODEL_DEPLOYMENT_GUIDE.md) to:
1. Run `python -m src.package_bundle` locally to create `dist/creditwise_model_bundle.zip` and print `CREDITWISE_MODEL_SHA256`.
2. Upload `creditwise_model_bundle.zip` as a **GitHub Release Asset** on your repository.
3. Copy the direct asset download URL (`https://github.com/<user>/<repo>/releases/download/<tag>/creditwise_model_bundle.zip`).

---

## Step 2: Deploy via Render Blueprint (`render.yaml`)
1. Log in to [https://dashboard.render.com](https://dashboard.render.com).
2. Click **New +** → **Blueprint**.
3. Connect your GitHub account and select `krkreddyspace-ui/CreditWise`.
4. Render will detect `render.yaml` and create both `creditwise-api` and `creditwise-ui` (`plan: free`).
5. When prompted for synced (`sync: false`) environment variables on **both services**, set:
   - `CREDITWISE_MODEL_URL` = your GitHub Release asset ZIP URL
   - `CREDITWISE_MODEL_SHA256` = exact SHA-256 hex digest printed by `python -m src.package_bundle`
   - *(Optional on `creditwise-api`)* `CREDITWISE_CORS_ORIGINS` = `https://<your-creditwise-ui>.onrender.com`
6. Click **Apply** and wait for the Docker build and startup health checks to finish.

---

## Step 3: Environment Variables Reference

| Variable | Required in Prod | Default | Description |
|---|---|---|---|
| `CREDITWISE_ENV` | **Yes** (`production`) | `development` | Enables production strictness; aborts startup if real artefacts are missing (never uses synthetic fallback). |
| `CREDITWISE_MODELS_DIR` | Yes | `/app/models` | Directory where trained models are stored/extracted. |
| `CREDITWISE_REPORTS_DIR` | Yes | `/app/reports` | Directory where evaluation CSVs and plots are extracted. |
| `CREDITWISE_MODEL_URL` | **Yes** | *(unset)* | Direct HTTPS URL to `.zip` or `.tar.gz` bundle containing real trained models. |
| `CREDITWISE_MODEL_SHA256` | Required for downloads | *(unset)* | Expected SHA-256 hex checksum for the downloaded bundle. |
| `CREDITWISE_API_URL` | Optional | Auto via `fromService` | Base URL/hostport of `creditwise-api` for optional status display in UI. |
| `CREDITWISE_MONITORING_DB` | Optional | `/tmp/monitoring.db` | SQLite monitoring path (ephemeral on Render free tier). |
| `CREDITWISE_API_KEY` | Optional | *(unset)* | Optional `X-API-Key` header enforcement for non-public API endpoints. |
| `CREDITWISE_CORS_ORIGINS` | Optional | Localhost defaults | Comma-separated allowed origins for FastAPI CORS. |
| `CREDITWISE_RATE_LIMIT_PER_MIN` | Optional | `120` | Per-IP sliding-window request limit on API. |
| `PORT` | Render-managed | `8501` / `10000` | Dynamically assigned by Render at container boot. |

---

## Ephemeral Storage Note (Render Free Tier)
Render's free-tier filesystem is **ephemeral**: any runtime writes to `/tmp/monitoring.db` reset when the container restarts or spins down after inactivity. The application handles empty or reset monitoring logs cleanly without errors.

---

## Troubleshooting
- **`PRODUCTION STARTUP ABORTED` in logs**: `CREDITWISE_ENV=production` is set, `models/` is empty, and `CREDITWISE_MODEL_URL` is missing or invalid. Set `CREDITWISE_MODEL_URL` and `CREDITWISE_MODEL_SHA256`.
- **`Model bundle SHA-256 mismatch`**: Re-run `python -m src.package_bundle`, verify the GitHub Release asset finished uploading, and update `CREDITWISE_MODEL_SHA256`.
- **Render free tier cold starts**: Free Web Services sleep after 15 minutes of inactivity; the first request may take 30–60 seconds while the container boots and extracts the ~3–5 MB model bundle.
