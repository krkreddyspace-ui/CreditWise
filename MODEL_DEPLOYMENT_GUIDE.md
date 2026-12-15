# CreditWise AI — Model Bundle Packaging & Deployment Guide

GitHub ignores raw datasets (`data/raw/`) and binary model artefacts (`models/*.joblib`) to keep git clean. For production deployment on Render, CreditWise downloads your **actual Kaggle-trained model bundle** at container startup using `CREDITWISE_MODEL_URL` and verifies its integrity with `CREDITWISE_MODEL_SHA256`.

---

## 1. Required & Optional Model Artefacts

### Required in `models/` (Verified at Startup)
| File | Size (Typical) | Purpose |
|---|---|---|
| `best_model.joblib` | ~460 KB | Selected champion (`XGBoost (Unweighted)`) |
| `preprocessing_pipeline.joblib` | ~2 KB | Fitted `scikit-learn` median imputer + `StandardScaler` |
| `feature_list.json` | < 1 KB | Ordered 17 feature names expected by pipeline |
| `model_metadata.json` | ~4 KB | Model name, version, CV/test metrics, dataset splits |

### Optional Runtime & Dashboard Artefacts (Included in Bundle)
- `calibrated_model.joblib` (if post-hoc calibration was selected)
- `shap_background.joblib` (~14 KB — SHAP background sample)
- `reference_distribution.joblib` (~685 KB — 5,000-row PSI drift reference)
- `scorecard.joblib` (~9 KB — WoE/IV `CreditScorecard`)
- `monotonic_xgboost.joblib` (~425 KB — monotonic-constrained XGBoost)
- `calibration_results.json`, `conformal_quantiles.json`
- `reports/results/*.csv` and `reports/figures/*.png` (precomputed plots & metrics for Overview, Model Intelligence, Explainability, Fairness)

> **Excluded automatically**: `all_models.joblib` (~149 MB) and `monitoring.db` are intentionally omitted so the production bundle stays **under ~5 MB** and boots cleanly within Render's free-tier 512 MB RAM budget.

---

## 2. Package the Model Bundle Locally

Run from the project root after `python -m src.train`, `python -m src.post_train_analysis`, and `python -m src.scorecard`:

```powershell
python -m src.package_bundle
```

This creates `dist/creditwise_model_bundle.zip` and prints the exact checksum to set in Render:
```text
Packaged 47 files -> D:\study\Major Project\Project Implementation\dist\creditwise_model_bundle.zip (X.XX MB)
CREDITWISE_MODEL_SHA256=<64-char-hex-digest>
```

---

## 3. Host on GitHub Releases

1. Go to your GitHub repository → **Releases** → **Draft a new release** (e.g., tag `v1.0.0-models`).
2. Attach `dist/creditwise_model_bundle.zip` to the release assets.
3. Publish the release.
4. Copy the asset download URL:
   `https://github.com/krkreddyspace-ui/CreditWise/releases/download/v1.0.0-models/creditwise_model_bundle.zip`
5. Paste the URL into Render's `CREDITWISE_MODEL_URL` environment variable and the checksum into `CREDITWISE_MODEL_SHA256`.

---

## 4. Production Safety Verification

- When `CREDITWISE_ENV=production`, `docker/entrypoint.sh` executes `python -m src.bootstrap`:
  - Checks that all required artefacts exist (or downloads & verifies `CREDITWISE_MODEL_URL` + `CREDITWISE_MODEL_SHA256`).
  - Refuses to boot if `model_metadata.json` marks `is_synthetic_demo: true`.
  - Performs a compatibility check (`n_features_in_` == `len(feature_list)`) and 1-row `predict_proba` smoke check.
  - Exits with status `1` if real trained artefacts are missing, preventing synthetic demo models from ever serving production traffic.
