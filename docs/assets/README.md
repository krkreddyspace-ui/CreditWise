# Dashboard Screenshots & Demo Capture Instructions

This directory holds screenshots/GIFs embedded in `README.md`.

## Required Captures
1. `overview_dashboard.png` — **📊 Overview** page showing the 4 metric cards and Champion Model Performance chart.
2. `risk_assessment_shap.png` — **🎯 Risk Assessment** page after submitting an applicant, showing the Risk Gauge, Individual SHAP Waterfall Plot, Scorecard Points, and Algorithmic Recourse.
3. `what_if_simulator.png` — **🧪 What-If Simulator** page showing original vs modified risk probability and delta table.
4. `fairness_audit.png` — **📘 Methodology & Ethics → Responsible AI & Fairness** tab showing before/after Fairlearn `ThresholdOptimizer` and age-ablation tables.
5. `model_intelligence.png` — **⚡ Model Intelligence** page showing the 5-model comparison table, ROC/PR curves, Confusion Matrix, and Scorecard/Monotonicity tab.
6. `monitoring_drift.png` — **📡 Monitoring** page showing SQLite prediction logs and the Simulated `-20%` Income Drift PSI table.

## How to Capture Locally
```powershell
# Terminal 1: Start FastAPI
uvicorn src.api:app --port 8000

# Terminal 2: Start Streamlit
streamlit run app/app.py --server.port 8501
```
Open `http://localhost:8501` in your browser, navigate to each page above, and save screenshots to `docs/assets/<filename>.png` (1280×800 viewport recommended).
