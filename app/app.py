"""
CreditWise — Superdesign Streamlit Web Dashboard
=================================================
Interactive 6-page Explainable AI Credit Risk Assessment Application.
Integrates Superdesign visual design language while preserving 100% of ML backend logic.
"""

import json
import logging
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Ensure repository root and app directory are on Python path
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

# Backend imports
from src.config import (
    AGE_ABLATION_FILE,
    CALIBRATED_MODEL_FILE,
    CALIBRATION_RESULTS_FILE,
    DECISION_COMPARISON_FILE,
    EXPECTED_FEATURE_COLUMNS,
    FAIRNESS_MITIGATION_FILE,
    FAIRNESS_SUMMARY_FILE,
    FIGURES_DIR,
    IV_TABLE_FILE,
    MONITORING_DB_FILE,
    MONOTONIC_COMPARISON_FILE,
    PSI_ALERT_THRESHOLD,
    PSI_WARN_THRESHOLD,
    REFERENCE_STATS_FILE,
    RESULTS_DIR,
    SCORECARD_FILE,
    SHAP_BACKGROUND_FILE,
    get_api_url,
    is_production_env,
)
from src.counterfactual import generate_counterfactual_recourse
from src.explainability import (
    FEATURE_DESCRIPTIONS,
    create_waterfall_figure,
    explain_single,
)
from src.monitoring import (
    compute_drift_report,
    load_logged_predictions,
    simulate_income_drift,
)
from src.narrative import generate_executive_narrative
from src.pdf_generator import generate_credit_dossier_pdf
from src.predict import load_artefacts, predict_single, validate_applicant_input

# Superdesign Modular Component Imports (Robust to execution directory)
try:
    from components.cards import (
        render_decision_card,
        render_metric_card,
        render_pipeline_flow,
    )
    from components.charts import (
        create_confusion_matrix_heatmap,
        create_model_comparison_bar_chart,
        create_shap_summary_bar_chart,
        get_plotly_layout,
    )
    from components.explanations import render_local_shap_explanation
    from components.header import render_page_header
    from components.risk_gauge import render_risk_gauge
    from components.sidebar import render_sidebar
except ModuleNotFoundError:
    from app.components.cards import (
        render_decision_card,
        render_metric_card,
        render_pipeline_flow,
    )
    from app.components.charts import (
        create_confusion_matrix_heatmap,
        create_model_comparison_bar_chart,
        create_shap_summary_bar_chart,
        get_plotly_layout,
    )
    from app.components.explanations import render_local_shap_explanation
    from app.components.header import render_page_header
    from app.components.risk_gauge import render_risk_gauge
    from app.components.sidebar import render_sidebar

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Streamlit Page Config
st.set_page_config(
    page_title="CreditWise — AI Credit Risk Intelligence",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Load Custom Superdesign CSS
def load_superdesign_css():
    css_path = REPO_ROOT / "app" / "styles" / "theme.css"
    if css_path.exists():
        with open(css_path, encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_superdesign_css()


# Cached Backend Resource Loaders
@st.cache_resource
def get_cached_artefacts():
    """Loads preprocessing pipeline, model, feature list, and metadata once."""
    artefacts = load_artefacts(use_calibrated=True)
    return artefacts


@st.cache_resource
def get_cached_shap_background():
    """Loads background sample for SHAP explainers."""
    bg_path = REPO_ROOT / SHAP_BACKGROUND_FILE
    if bg_path.exists():
        try:
            import joblib

            return joblib.load(bg_path)
        except (OSError, ValueError, RuntimeError, AttributeError) as e:
            logger.warning("Failed to load SHAP background: %s", e)
    return None


@st.cache_data
def get_cached_comparison_results():
    """Loads model evaluation comparison table."""
    csv_path = REPO_ROOT / RESULTS_DIR / "model_comparison.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return None


@st.cache_data
def get_cached_json(path_str: str):
    """Loads a JSON artefact safely."""
    p = Path(path_str)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_data
def get_cached_csv(path_str: str):
    """Loads a CSV artefact safely."""
    p = Path(path_str)
    if p.exists():
        return pd.read_csv(p)
    return None


@st.cache_resource
def _load_scorecard_by_mtime(path_str: str, mtime: float):
    """Loads the fitted WoE CreditScorecard keyed by file mtime."""
    return joblib.load(path_str)


def get_cached_scorecard():
    """Loads the fitted WoE CreditScorecard if available (never caches None)."""
    p = Path(SCORECARD_FILE)
    if p.exists():
        try:
            return _load_scorecard_by_mtime(str(p), p.stat().st_mtime)
        except (OSError, ValueError, RuntimeError, AttributeError) as e:
            logger.warning("Failed to load scorecard: %s", e)
    return None


from src.config import RISK_THRESHOLDS

# Load Artifacts
try:
    artefacts = get_cached_artefacts()
    model = artefacts["model"]
    pipeline = artefacts["pipeline"]
    feature_list = artefacts["feature_names"]
    metadata = artefacts.get("metadata", {})
    risk_thresholds = RISK_THRESHOLDS
    background_df = get_cached_shap_background()
except (OSError, ValueError, RuntimeError) as e:
    logger.exception("Error loading system artifacts: %s", e)
    if is_production_env():
        st.error(
            "Unable to initialize CreditWise model artefacts. Please check server logs and deployment configuration."
        )
    else:
        st.error(f"Error loading system artifacts: {e}")
    st.stop()


# Render Navigation Shell
selected_page = render_sidebar(metadata)


# PAGE 1: OVERVIEW DASHBOARD
if selected_page == "📊 Overview":
    render_page_header(
        title="Credit Intelligence Dashboard",
        subtitle="Explainable AI-powered credit risk assessment and real-time decision support framework.",
        tag="EXPLAINABLE AI FRAMEWORK",
    )

    render_pipeline_flow()

    # Metric Row (driven by real metadata)
    dataset_sz = metadata.get("dataset_size", 149391)
    n_feats = metadata.get("n_features", len(feature_list) if feature_list else 17)
    n_models = len(metadata.get("all_metrics", [])) or 4
    best_name = metadata.get("best_model_name", "XGBoost")
    best_auc = metadata.get("roc_auc", 0.0)
    if not best_auc and metadata.get("all_metrics"):
        best_auc = max(m.get("roc_auc", 0.0) for m in metadata["all_metrics"])
    test_sz = metadata.get("test_set_size", 29879)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("Dataset Size", f"{dataset_sz:,}", "Cleaned GiveMeSomeCredit records", "#1f2937")
    with col2:
        render_metric_card(
            "Model Features", f"{n_feats} Features", "10 raw inputs + 7 engineered ratios", "#1f2937"
        )
    with col3:
        render_metric_card(
            "Evaluated Models", f"{n_models} Algorithms", "LR, Random Forest, XGBoost, LightGBM", "#1f2937"
        )
    with col4:
        render_metric_card(
            "Selected Test ROC-AUC", f"{best_auc:.4f}", f"{best_name} (Isotonic Calibrated)", "#2563eb"
        )

    st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

    # Dynamic Best Model Summary & Preview Table
    df_results = get_cached_comparison_results()
    if df_results is not None:
        col_left, col_right = st.columns([1.2, 1])

        with col_left:
            st.markdown(
                """
                <div class="cw-card">
                    <div class="cw-card-header">⭐ Champion Model Performance Summary</div>
                    <div class="cw-card-subtitle">
                        XGBoost achieved peak discrimination performance and was post-calibrated using Isotonic Regression.
                    </div>
                """,
                unsafe_allow_html=True,
            )
            fig_bar = create_model_comparison_bar_chart(df_results, "ROC-AUC")
            st.plotly_chart(fig_bar, use_container_width=True, theme=None)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_right:
            st.markdown(
                f"""
                <div class="cw-card">
                    <div class="cw-card-header">📊 Model Evaluation Matrix (Test Set)</div>
                    <div class="cw-card-subtitle">Real metrics measured on held-out {test_sz:,} records.</div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(
                df_results[["Model", "ROC-AUC", "PR-AUC", "F1", "Brier Score"]],
                use_container_width=True,
                hide_index=True,
            )
            st.markdown(
                """
                <div style='font-size: 0.78rem; color: #94a3b8; margin-top: 0.5rem;'>
                    💡 Brier score measures probability calibration quality (lower is better).
                </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# PAGE 2: RISK ASSESSMENT FORM & RISK GAUGE
elif selected_page == "🎯 Risk Assessment":
    render_page_header(
        title="Credit Risk Assessment",
        subtitle="Evaluate an applicant's estimated probability of serious credit default using the calibrated machine learning pipeline.",
        tag="APPLICANT EVALUATION",
    )

    # 1. Full-width balanced Applicant Financial Profile container
    st.markdown(
        """
        <div class="cw-card" style="margin-bottom: 1.5rem;">
            <div class="cw-card-header">📋 Applicant Financial Profile</div>
            <div class="cw-card-subtitle">Configure applicant credit history, debt exposure, and financial parameters across all risk dimensions.</div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("risk_assessment_form"):
        col_input_1, col_input_2, col_input_3 = st.columns(3)
        with col_input_1:
            st.markdown("##### 💳 Utilization & Income")
            revolving_util = st.number_input(
                "Revolving Utilization Ratio",
                min_value=0.0,
                max_value=50.0,
                value=0.32,
                step=0.01,
                help="Total balance on credit cards divided by credit limit",
            )
            monthly_income = st.number_input(
                "Monthly Income ($)", min_value=0.0, max_value=500000.0, value=5500.0, step=100.0
            )
            debt_ratio = st.number_input(
                "Debt Ratio",
                min_value=0.0,
                max_value=50.0,
                value=0.35,
                step=0.01,
                help="Monthly debt payments divided by gross monthly income",
            )
            age = st.number_input("Applicant Age (Years)", min_value=18, max_value=110, value=45, step=1)

        with col_input_2:
            st.markdown("##### ⚠️ Delinquency History")
            past_due_30_59 = st.number_input("30–59 Days Late", min_value=0, max_value=20, value=0)
            past_due_60_89 = st.number_input("60–89 Days Late", min_value=0, max_value=20, value=0)
            past_due_90 = st.number_input("90+ Days Late", min_value=0, max_value=20, value=0)
            st.markdown(
                """
                <div style="font-size: 0.78rem; color: var(--cw-muted); margin-top: 1.2rem; line-height: 1.4; padding: 0.75rem; background: var(--cw-subtle); border-radius: 8px; border: 1px solid var(--cw-border);">
                    💡 <strong>Past Delinquencies</strong> are strong non-linear risk escalators in the XGBoost credit model.
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_input_3:
            st.markdown("##### 🏢 Facilities & Dependents")
            open_credit_lines = st.number_input("Open Credit Lines", min_value=0, max_value=60, value=8)
            real_estate_loans = st.number_input("Real Estate Loans", min_value=0, max_value=30, value=1)
            dependents = st.number_input("Dependents", min_value=0, max_value=20, value=1)
            st.markdown(
                """
                <div style="font-size: 0.78rem; color: var(--cw-muted); margin-top: 1.2rem; line-height: 1.4; padding: 0.75rem; background: var(--cw-subtle); border-radius: 8px; border: 1px solid var(--cw-border);">
                    📊 <strong>Interaction Features</strong> (Debt-to-Income, Income-Per-Dependent) are automatically calculated.
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='margin-top: 0.6rem;'></div>", unsafe_allow_html=True)
        submit_button = st.form_submit_button(
            "🔍 Assess Credit Risk & Run Explainable AI Pipeline", type="primary", use_container_width=True
        )

    st.markdown("</div>", unsafe_allow_html=True)

    # Process Prediction Result & Spread Outputs Uniformly
    raw_input = {
        "RevolvingUtilizationOfUnsecuredLines": revolving_util,
        "age": age,
        "NumberOfTime30-59DaysPastDueNotWorse": past_due_30_59,
        "DebtRatio": debt_ratio,
        "MonthlyIncome": monthly_income,
        "NumberOfOpenCreditLinesAndLoans": open_credit_lines,
        "NumberOfTimes90DaysLate": past_due_90,
        "NumberRealEstateLoansOrLines": real_estate_loans,
        "NumberOfTime60-89DaysPastDueNotWorse": past_due_60_89,
        "NumberOfDependents": dependents,
    }

    try:
        validated_input = validate_applicant_input(raw_input)
        pred_res = predict_single(validated_input, pipeline, model, feature_list, risk_thresholds)
        prob = pred_res["probability"]
        risk_cat = pred_res["risk_category"]
        prob_pct = prob * 100.0

        if "low" in risk_cat.lower():
            rec, support = (
                "Low Estimated Delinquency Risk",
                "Estimated probability is below the 30.0% Low Risk threshold. "
                "Decision-support estimate only — not a loan approval decision.",
            )
        elif "medium" in risk_cat.lower() or "moderate" in risk_cat.lower():
            rec, support = (
                "Moderate Estimated Delinquency Risk",
                "Estimated probability falls between 30.0% and 60.0% (Moderate Risk). "
                "Manual underwriter review recommended — not a lending decision.",
            )
        else:
            rec, support = (
                "High Estimated Delinquency Risk",
                "Estimated probability is at or above the 60.0% High Risk threshold. "
                "Enhanced human review recommended — not an automated loan rejection.",
            )

        cal_meta = get_cached_json(str(CALIBRATION_RESULTS_FILE)) or {}
        selected_model_name = metadata.get("best_model_name", "XGBoost")
        is_calibrated_flag = bool(
            cal_meta.get("calibration_applied", False) and CALIBRATED_MODEL_FILE.exists()
        )
        cal_method_label = (
            cal_meta.get("best_method", "isotonic").capitalize() if is_calibrated_flag else "Uncalibrated"
        )
        import datetime as _dt

        assessment_ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Compute Local SHAP Explanation
        local_shap = {}
        shap_res = {}
        try:
            bg_sample = background_df.values if hasattr(background_df, "values") else background_df
            shap_res = explain_single(model, validated_input, pipeline, feature_list, bg_sample)
            local_shap = shap_res.get("shap_values", {})
        except (ValueError, RuntimeError, TypeError) as ex_shap:
            logger.warning("Local SHAP error: %s", ex_shap)

        # AI Underwriter Narrative
        narrative = generate_executive_narrative(
            validated_input, {"probability": prob, "risk_category": risk_cat}, shap_contributions=local_shap
        )

        strengths_html = "".join(
            [f"<li style='margin-bottom: 0.3rem;'>{s}</li>" for s in narrative["key_strengths"]]
        )
        drivers_html = "".join(
            [f"<li style='margin-bottom: 0.3rem;'>{d}</li>" for d in narrative["key_risk_drivers"]]
        )

        # Actionable Counterfactual Recourse
        recourse = generate_counterfactual_recourse(model, validated_input, pipeline)

        st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
        st.markdown("### 📊 Assessment Findings & Risk Intelligence")

        low_max_pct = risk_thresholds.get("low_max", 0.30) * 100
        med_max_pct = risk_thresholds.get("medium_max", 0.60) * 100
        disp_cat = "Moderate Risk" if risk_cat.lower() == "medium" else pred_res.get("risk_label", risk_cat)
        st.info(
            f"**Prediction Summary ({assessment_ts}):** Based on the provided inputs, **{selected_model_name}** "
            f"({cal_method_label}) estimates a **{prob_pct:.1f}%** probability of serious delinquency within the 2-year "
            f"observation window (**{disp_cat}** under configured thresholds: Low < {low_max_pct:.0f}%, "
            f"Moderate {low_max_pct:.0f}%–{med_max_pct:.0f}%, High ≥ {med_max_pct:.0f}%). "
            f"This is a statistical risk estimate for decision support — not a loan approval or rejection."
        )

        # -------------------------------------------------------------
        # ROW 1: DECISION CARD & RISK SPECTRUM GAUGE (BALANCED 2 COLUMNS)
        # -------------------------------------------------------------
        col_res_left, col_res_right = st.columns(2)
        with col_res_left:
            render_decision_card(prob_pct, risk_cat, rec, support)
        with col_res_right:
            render_risk_gauge(prob, prob_pct)

        st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)

        # -------------------------------------------------------------
        # ROW 2: AI UNDERWRITER EXECUTIVE ASSESSMENT (FULL WIDTH)
        # -------------------------------------------------------------
        st.markdown(
            f"""
            <div style="background-color: var(--cw-card); border: 1px solid var(--cw-border); border-radius: 12px; padding: 1.35rem 1.5rem; box-sizing: border-box; box-shadow: var(--cw-shadow);">
                <div>
                    <div style="font-size: 0.72rem; font-weight: 700; color: var(--cw-primary); text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.4rem;">
                        🤖 AI Underwriter Executive Assessment
                    </div>
                    <div style="font-size: 0.95rem; font-weight: 700; color: var(--cw-text); margin-bottom: 0.5rem;">
                        {narrative["executive_headline"]}
                    </div>
                    <div style="font-size: 0.84rem; color: var(--cw-text); line-height: 1.5; margin-bottom: 0.8rem;">
                        {narrative["plain_english_summary"]}
                    </div>
                </div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.8rem; font-size: 0.78rem; background: var(--cw-subtle); padding: 0.85rem; border-radius: 8px; border: 1px solid var(--cw-border); margin-top: 0.5rem;">
                    <div>
                        <div style="color: #16A34A; font-weight: 700; margin-bottom: 0.3rem;">🟢 Key Stabilizing Strengths:</div>
                        <ul style="padding-left: 1rem; margin: 0; color: var(--cw-muted);">
                            {strengths_html if strengths_html else "<li>Baseline financial stability maintained.</li>"}
                        </ul>
                    </div>
                    <div>
                        <div style="color: #DC2626; font-weight: 700; margin-bottom: 0.3rem;">🔴 Primary Risk Escalators:</div>
                        <ul style="padding-left: 1rem; margin: 0; color: var(--cw-muted);">
                            {drivers_html if drivers_html else "<li>No elevated risk drivers detected.</li>"}
                        </ul>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # -------------------------------------------------------------
        # ROW 3: ACTIONABLE COUNTERFACTUAL RECOURSE (FULL WIDTH IF ELIGIBLE)
        # -------------------------------------------------------------
        if not recourse.get("already_eligible") and recourse.get("actionable_steps"):
            steps_html = ""
            for s in recourse["actionable_steps"]:
                steps_html += (
                    '<div style="display: flex; align-items: flex-start; gap: 0.5rem; margin-bottom: 0.5rem; font-size: 0.82rem; color: var(--cw-text);">'
                    '<span style="color: var(--cw-primary); font-weight: 800;">➔</span>'
                    f'<div><strong style="color: var(--cw-text);">{s.get("feature", "")}:</strong> {s.get("action", "")} '
                    f'<span style="display: inline-block; font-size: 0.7rem; background: var(--cw-badge-tag-bg); color: var(--cw-badge-tag-text); padding: 1px 6px; border-radius: 9999px; margin-left: 4px;">{s.get("impact", "")}</span>'
                    "</div></div>"
                )

            recourse_status_lbl = (
                "Reaches Low Risk" if recourse.get("is_recourse_found") else "Partial Reduction"
            )
            recourse_html = (
                '<div style="background-color: var(--cw-card); border: 1.5px solid var(--cw-primary); border-radius: 12px; padding: 1.35rem 1.5rem; margin-top: 1rem; box-shadow: var(--cw-shadow);">'
                '<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.6rem;">'
                '<span style="font-size: 0.78rem; font-weight: 800; color: var(--cw-primary); text-transform: uppercase; letter-spacing: 0.05em;">'
                "🚀 Hypothetical Risk-Reduction Scenario (Algorithmic Recourse)"
                "</span>"
                '<span class="cw-mono" style="font-size: 0.72rem; background: var(--cw-primary); color: #fff; padding: 2px 10px; border-radius: 9999px; font-weight: 700;">'
                "Target Ceiling: &lt; 28.0%"
                "</span></div>"
                '<div style="font-size: 0.84rem; color: var(--cw-muted); margin-bottom: 0.8rem;">'
                "Hypothetical changes to mutable financial attributes that could lower the model's predicted risk (immutable attributes like age are never altered):"
                "</div>"
                f'<div style="background: var(--cw-subtle); padding: 0.85rem; border-radius: 8px; border: 1px solid var(--cw-border); margin-bottom: 0.8rem;">{steps_html}</div>'
                '<div style="display: flex; justify-content: space-between; align-items: center; background: var(--cw-success-bg); border: 1px solid rgba(22,163,74,0.35); padding: 0.6rem 1rem; border-radius: 8px;">'
                '<span style="font-size: 0.8rem; color: var(--cw-success-text); font-weight: 600;">Hypothetical Post-Recourse Risk:</span>'
                f'<span class="cw-mono" style="font-size: 1.05rem; color: var(--cw-success-text); font-weight: 800;">{recourse["counterfactual_probability_pct"]:.1f}% ({recourse_status_lbl})</span>'
                "</div>"
                '<div style="font-size: 0.72rem; color: var(--cw-muted); margin-top: 0.5rem;">'
                "⚠️ This is a hypothetical model-based scenario, not a financial recommendation or a guarantee of an improved real-world credit outcome."
                "</div></div>"
            )
            st.markdown(recourse_html, unsafe_allow_html=True)

        # -------------------------------------------------------------
        # ROW 4: INDIVIDUAL APPLICANT SHAP WATERFALL & CONTRIBUTION TABLE
        # -------------------------------------------------------------
        if local_shap:
            with st.expander("📊 Individual SHAP Waterfall Plot (Base Value → Model Output)", expanded=True):
                wf_fig = create_waterfall_figure(
                    shap_res, validated_input, title=f"SHAP Waterfall — {selected_model_name} Base Model"
                )
                st.pyplot(wf_fig, use_container_width=True)
                plt.close(wf_fig)
            render_local_shap_explanation(
                local_shap, validated_input, output_space=shap_res.get("output_space", "log-odds (margin)")
            )

        # -------------------------------------------------------------
        # ROW 4B: CREDITWISE SCORECARD & INFORMATION VALUE (IV)
        # -------------------------------------------------------------
        scorecard_obj = get_cached_scorecard()
        iv_df_ra = get_cached_csv(str(IV_TABLE_FILE))
        with st.expander("🧮 Scorecard (WoE Points & Information Value)", expanded=False):
            if scorecard_obj is not None:
                sc_out = scorecard_obj.score_single(validated_input)
                c_sc1, c_sc2, c_sc3 = st.columns(3)
                with c_sc1:
                    render_metric_card(
                        "Applicant Scorecard Score",
                        f"{sc_out['score']:.0f}",
                        "Base 600 | PDO 20 | Odds 50:1",
                        "#2563EB",
                    )
                with c_sc2:
                    render_metric_card(
                        "Base Points", f"{sc_out['base_points']:.1f}", "Intercept offset", "var(--cw-border)"
                    )
                with c_sc3:
                    render_metric_card(
                        "Scorecard Default Prob",
                        f"{sc_out['prob_default'] * 100:.2f}%",
                        "Logistic regression on WoE",
                        "var(--cw-border)",
                    )
                pts_df = pd.DataFrame(
                    [{"Feature": k, "Points Contribution": v} for k, v in sc_out["feature_points"].items()]
                ).sort_values("Points Contribution", ascending=True)
                st.dataframe(pts_df, use_container_width=True, hide_index=True)
            else:
                st.info("Run `python -m src.scorecard` to fit the WoE CreditScorecard.")
            if iv_df_ra is not None:
                st.markdown("#### Feature Information Value (IV)")
                st.dataframe(iv_df_ra, use_container_width=True, hide_index=True)

        # -------------------------------------------------------------
        # ROW 5: ONE-CLICK INSTITUTIONAL PDF DOSSIER EXPORT
        # -------------------------------------------------------------
        st.markdown("<div style='margin-top: 1.2rem;'></div>", unsafe_allow_html=True)
        pdf_bytes = generate_credit_dossier_pdf(
            applicant_data=validated_input,
            prediction_result={"probability": prob, "risk_category": risk_cat},
            shap_contributions=local_shap,
            narrative_result=narrative,
            counterfactual_result=recourse,
            model_name=f"{selected_model_name} ({cal_method_label})",
            calibration_info=cal_meta,
            shap_output_space=shap_res.get("output_space", "log-odds (margin)"),
            risk_thresholds=risk_thresholds,
        )

        st.download_button(
            label="📄 Download Institutional Loan Audit Dossier (PDF)",
            data=pdf_bytes,
            file_name=f"CreditWise_Loan_Dossier_APP_{int(prob * 10000)}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    except Exception as err:
        st.error(f"Error evaluating applicant profile: {err}")
        logger.error("Evaluation error: %s", err, exc_info=True)


# PAGE 3: PORTFOLIO BATCH STUDIO
elif selected_page == "📁 Portfolio Batch Studio":
    render_page_header(
        title="Portfolio Batch Assessment Studio",
        subtitle="High-throughput portfolio risk scoring, portfolio expected loss analytics, and enriched data exports.",
        tag="PORTFOLIO INTELLIGENCE",
    )

    tab_upload, tab_sample = st.tabs(
        ["📤 Upload Portfolio CSV", "📂 Load Preloaded Test Portfolio (250 Records)"]
    )

    df_batch_input = None

    with tab_upload:
        st.markdown(
            """
            <div class="cw-card" style="margin-bottom: 1rem;">
                <div class="cw-card-header">📤 Bulk Applicant CSV Ingestion</div>
                <div class="cw-card-subtitle">Upload a CSV file containing applicant financial features matching the dataset schema.</div>
            """,
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"], key="portfolio_csv_uploader")
        if uploaded_file is not None:
            try:
                df_tmp = pd.read_csv(uploaded_file)
                if df_tmp.empty:
                    st.warning("Uploaded CSV file contains 0 rows. Please upload a non-empty dataset.")
                else:
                    missing_cols = [c for c in EXPECTED_FEATURE_COLUMNS if c not in df_tmp.columns]
                    if missing_cols:
                        st.error(f"Missing required feature columns: {', '.join(missing_cols)}")
                    else:
                        df_batch_input = df_tmp
                        st.success(f"Successfully loaded {len(df_batch_input):,} applicant records.")
            except (OSError, ValueError, KeyError) as e:
                st.error(f"Error reading CSV: {e}")
        st.markdown("</div>", unsafe_allow_html=True)

        # Template Download
        sample_template = pd.DataFrame(
            [
                {
                    "RevolvingUtilizationOfUnsecuredLines": 0.25,
                    "age": 42,
                    "NumberOfTime30-59DaysPastDueNotWorse": 0,
                    "DebtRatio": 0.30,
                    "MonthlyIncome": 6000.0,
                    "NumberOfOpenCreditLinesAndLoans": 8,
                    "NumberOfTimes90DaysLate": 0,
                    "NumberRealEstateLoansOrLines": 1,
                    "NumberOfTime60-89DaysPastDueNotWorse": 0,
                    "NumberOfDependents": 1,
                }
            ]
        )
        csv_template = sample_template.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Sample Batch Template (CSV)",
            data=csv_template,
            file_name="creditwise_batch_template.csv",
            mime="text/csv",
        )

    with tab_sample:
        if st.button("🚀 Load Preloaded Portfolio Sample (250 Applicants)", type="primary"):
            # Generate deterministic realistic batch sample
            rng = np.random.default_rng(42)
            n_samples = 250
            sample_data = {
                "RevolvingUtilizationOfUnsecuredLines": np.clip(rng.exponential(0.35, n_samples), 0.01, 2.5),
                "age": rng.integers(21, 78, n_samples),
                "NumberOfTime30-59DaysPastDueNotWorse": rng.choice(
                    [0, 1, 2, 3], size=n_samples, p=[0.75, 0.15, 0.07, 0.03]
                ),
                "DebtRatio": np.clip(rng.exponential(0.38, n_samples), 0.05, 3.0),
                "MonthlyIncome": rng.integers(2200, 18500, n_samples),
                "NumberOfOpenCreditLinesAndLoans": rng.integers(2, 22, n_samples),
                "NumberOfTimes90DaysLate": rng.choice([0, 1, 2], size=n_samples, p=[0.88, 0.09, 0.03]),
                "NumberRealEstateLoansOrLines": rng.choice(
                    [0, 1, 2, 3], size=n_samples, p=[0.40, 0.42, 0.14, 0.04]
                ),
                "NumberOfTime60-89DaysPastDueNotWorse": rng.choice([0, 1], size=n_samples, p=[0.92, 0.08]),
                "NumberOfDependents": rng.choice([0, 1, 2, 3], size=n_samples, p=[0.50, 0.25, 0.18, 0.07]),
            }
            df_batch_input = pd.DataFrame(sample_data)
            st.session_state["batch_data"] = df_batch_input
            st.success(f"Loaded {n_samples} applicant records into portfolio assessment memory.")

    if "batch_data" in st.session_state and df_batch_input is None:
        df_batch_input = st.session_state["batch_data"]

    if df_batch_input is not None:
        with st.spinner("Executing calibrated machine learning inference..."):
            records = df_batch_input.to_dict(orient="records")
            scored_rows = []
            for idx, r in enumerate(records):
                try:
                    v_input = validate_applicant_input(r)
                    p_res = predict_single(v_input, pipeline, model, feature_list, risk_thresholds)
                    p_val = p_res["probability"]
                    r_cat = p_res["risk_category"]

                    scored_rows.append(
                        {
                            "Applicant_ID": f"APP-{idx + 1:04d}",
                            "Default_Probability": round(p_val, 4),
                            "Default_Risk_Pct": round(p_val * 100, 2),
                            "Risk_Category": r_cat.capitalize(),
                            "Age": r.get("age"),
                            "Monthly_Income": r.get("MonthlyIncome"),
                            "Utilization_Pct": round(
                                float(r.get("RevolvingUtilizationOfUnsecuredLines", 0)) * 100, 1
                            ),
                            "Debt_Ratio": round(float(r.get("DebtRatio", 0)), 2),
                            "Late_90d": r.get("NumberOfTimes90DaysLate", 0),
                        }
                    )
                except (ValueError, TypeError, KeyError):
                    pass

            df_scored = pd.DataFrame(scored_rows)

        if not df_scored.empty:
            # Portfolio KPI Metrics
            n_total = len(df_scored)
            avg_risk = df_scored["Default_Probability"].mean() * 100.0
            expected_loss_rate = (
                df_scored["Default_Probability"].mean() * 0.45 * 100.0
            )  # Standard 45% Loss Given Default
            high_risk_cnt = (df_scored["Risk_Category"] == "High").sum()
            high_risk_share = (high_risk_cnt / n_total) * 100.0

            st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_metric_card("Portfolio Volume", f"{n_total:,}", "Total loans processed", "#3b82f6")
            with k2:
                render_metric_card(
                    "Average Default Risk", f"{avg_risk:.2f}%", "Mean portfolio probability", "#10b981"
                )
            with k3:
                render_metric_card(
                    "Expected Loss Rate", f"{expected_loss_rate:.2f}%", "Assuming 45% LGD", "#f59e0b"
                )
            with k4:
                render_metric_card(
                    "High Risk Concentration",
                    f"{high_risk_share:.1f}%",
                    f"{high_risk_cnt} high-risk files",
                    "#ef4444",
                )

            # Risk Distribution Charts
            col_pie, col_hist = st.columns([1, 1.2])
            with col_pie:
                cat_counts = df_scored["Risk_Category"].value_counts().reset_index()
                cat_counts.columns = ["Risk Tier", "Count"]
                fig_pie = px.pie(
                    cat_counts,
                    names="Risk Tier",
                    values="Count",
                    color="Risk Tier",
                    color_discrete_map={"Low": "#10b981", "Medium": "#f59e0b", "High": "#ef4444"},
                    hole=0.45,
                    title="Portfolio Risk Tier Distribution",
                )
                fig_pie.update_layout(**get_plotly_layout(), height=320)
                st.plotly_chart(fig_pie, use_container_width=True, theme=None)

            with col_hist:
                fig_hist = px.histogram(
                    df_scored,
                    x="Default_Risk_Pct",
                    nbins=20,
                    color_discrete_sequence=["#2563EB"],
                    title="Estimated Default Probability Distribution (%)",
                )
                fig_hist.update_layout(
                    **get_plotly_layout(),
                    height=320,
                    xaxis_title="Default Risk (%)",
                    yaxis_title="Number of Loans",
                )
                st.plotly_chart(fig_hist, use_container_width=True, theme=None)

            # Interactive Filtered Grid
            st.markdown(
                """
                <div class="cw-card" style="margin-top: 1rem;">
                    <div class="cw-card-header">📋 Detailed Portfolio Audit Grid</div>
                    <div class="cw-card-subtitle">Filter applicants by risk category and inspect predicted probabilities.</div>
                """,
                unsafe_allow_html=True,
            )

            filter_cat = st.selectbox("Filter by Risk Category", ["All Categories", "Low", "Medium", "High"])
            if filter_cat != "All Categories":
                df_filtered = df_scored[df_scored["Risk_Category"] == filter_cat]
            else:
                df_filtered = df_scored

            st.dataframe(df_filtered, use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # Enriched CSV Download
            csv_enriched = df_scored.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Export Enriched Portfolio Predictions (CSV)",
                data=csv_enriched,
                file_name=f"creditwise_portfolio_scored_{len(df_scored)}_applicants.csv",
                mime="text/csv",
                type="primary",
            )


# PAGE 4: MODEL INTELLIGENCE & EVALUATION
elif selected_page == "⚡ Model Intelligence":
    render_page_header(
        title="Model Intelligence",
        subtitle="Experimental model comparison, ROC/PR discrimination curves, confusion matrices, probability calibration, and fairness analysis.",
        tag="ALGORITHM EVALUATION",
    )

    df_results = get_cached_comparison_results()
    cal_data = get_cached_json(str(CALIBRATION_RESULTS_FILE))
    fairness_sum = get_cached_json(str(FAIRNESS_SUMMARY_FILE))
    test_sz = metadata.get("test_set_size", 29879)

    tab_comp, tab_curves, tab_cal, tab_fair, tab_sc = st.tabs(
        [
            "📊 Model Comparison & Confusion Matrix",
            "📈 ROC & Precision-Recall Curves",
            "🎯 Probability Calibration",
            "⚖️ Fairness Analysis",
            "🧮 Scorecard & Monotonicity",
        ]
    )

    with tab_comp:
        if df_results is not None:
            st.markdown(
                f"""
                <div class="cw-card">
                    <div class="cw-card-header">🏆 Algorithm Comparison Table (Held-Out Test Set)</div>
                    <div class="cw-card-subtitle">Evaluated on {test_sz:,} unseen test applicant records.</div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(df_results, use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)

            col_bar, col_cm = st.columns(2)
            with col_bar:
                available_metrics = [
                    c
                    for c in ["ROC-AUC", "PR-AUC", "Recall", "F1", "Log Loss", "Brier Score"]
                    if c in df_results.columns
                ]
                metric_choice = st.selectbox("Select Metric to Compare", available_metrics)
                fig_bar = create_model_comparison_bar_chart(df_results, metric_choice)
                st.plotly_chart(fig_bar, use_container_width=True, theme=None)

            with col_cm:
                all_m = metadata.get("all_metrics", [])
                if all_m:
                    model_names = [m["model"] for m in all_m]
                    default_idx = (
                        model_names.index(metadata.get("best_model_name", model_names[0]))
                        if metadata.get("best_model_name") in model_names
                        else 0
                    )
                    cm_model_choice = st.selectbox(
                        "Select Model Confusion Matrix", model_names, index=default_idx
                    )
                    chosen_m = next(m for m in all_m if m["model"] == cm_model_choice)
                    cm_data = np.array([[chosen_m["tn"], chosen_m["fp"]], [chosen_m["fn"], chosen_m["tp"]]])
                    fig_cm = create_confusion_matrix_heatmap(cm_data, cm_model_choice)
                    st.plotly_chart(fig_cm, use_container_width=True, theme=None)
            with st.expander("📖 Understanding Model Evaluation Metrics (Why Accuracy Alone Is Not Enough)"):
                st.markdown(
                    "- **ROC-AUC**: Ability to rank higher-risk applicants above lower-risk applicants across all thresholds.\n"
                    "- **PR-AUC**: Precision-Recall area — especially informative for imbalanced datasets (~6.7% default rate).\n"
                    "- **Brier Score**: Mean squared error of predicted probabilities (lower = better probability accuracy).\n"
                    "- **Log Loss**: Penalizes inaccurate probability estimates, especially confident mistakes (lower = better).\n"
                    "- **Precision / Recall / F1**: Precision measures how many flagged cases actually defaulted; Recall measures how many actual defaults were caught; F1 is their harmonic mean.\n"
                    "- **Why not Accuracy alone?** Because ~93.3% of records are non-defaults, a trivial model predicting 'no default' for everyone would achieve >93% accuracy while catching 0 defaults."
                )

            best_name_mi = metadata.get("best_model_name", "XGBoost")
            best_row = (
                df_results[df_results["Model"] == best_name_mi].iloc[0]
                if not df_results[df_results["Model"] == best_name_mi].empty
                else df_results.iloc[0]
            )
            st.info(
                f"**Model Selection Rationale:** **{best_name_mi}** was selected because it achieved the strongest "
                f"ranking discrimination (ROC-AUC = **{best_row['ROC-AUC']:.4f}**, PR-AUC = **{best_row['PR-AUC']:.4f}**) "
                f"while handling class imbalance via `scale_pos_weight`. Because raw tree probabilities can be overconfident "
                f"(Brier = {best_row['Brier Score']:.4f}), post-hoc **Isotonic Calibration** was applied on a separate "
                f"calibration split, reducing Brier Score to **{cal_data.get('brier_calibrated', 0.0):.4f}** if applied."
                if cal_data
                else f"**Model Selection Rationale:** **{best_name_mi}** achieved ROC-AUC = **{best_row['ROC-AUC']:.4f}** and PR-AUC = **{best_row['PR-AUC']:.4f}**."
            )
        else:
            st.info("Run `python -m src.train` to generate model comparison results.")

    with tab_curves:
        c_roc, c_pr = st.columns(2)
        with c_roc:
            roc_path = REPO_ROOT / FIGURES_DIR / "roc_curves_comparison.png"
            if roc_path.exists():
                st.image(str(roc_path), caption="ROC Curves — All 4 Models", use_container_width=True)
        with c_pr:
            pr_path = REPO_ROOT / FIGURES_DIR / "pr_curves_comparison.png"
            if pr_path.exists():
                st.image(
                    str(pr_path), caption="Precision-Recall Curves — All 4 Models", use_container_width=True
                )

    with tab_cal:
        st.markdown(
            """
            <div class="cw-card">
                <div class="cw-card-header">Discrimination vs. Probability Calibration</div>
                <div style="font-size: 0.85rem; color: var(--cw-text); line-height: 1.55;">
                    <b>Discrimination (ROC-AUC)</b> measures how well a model ranks higher-risk applicants above lower-risk applicants.
                    <b>Calibration (Brier Score &amp; Log Loss)</b> measures how closely predicted probabilities match observed default frequencies at a population level:
                    <i>if a model is well calibrated, among a sufficiently large group of comparable cases assigned ~20% risk, roughly 20% should experience the event.</i>
                    Calibration does not automatically change ROC-AUC, because ranking order and probability scale are distinct properties.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if cal_data:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                render_metric_card(
                    "Raw Brier Score",
                    f"{cal_data.get('brier_raw', 0):.4f}",
                    "Uncalibrated base model",
                    "#ef4444",
                )
            with c2:
                render_metric_card(
                    "Calibrated Brier",
                    f"{cal_data.get('brier_calibrated', 0):.4f}",
                    f"Selected: {cal_data.get('best_method', 'isotonic').capitalize()}",
                    "#10b981",
                )
            with c3:
                render_metric_card(
                    "Raw Log Loss",
                    f"{cal_data.get('log_loss_raw', 0):.4f}",
                    "Uncalibrated base model",
                    "#f59e0b",
                )
            with c4:
                render_metric_card(
                    "Calibrated Log Loss",
                    f"{cal_data.get('log_loss_calibrated', 0):.4f}",
                    f"Cal: {cal_data.get('cal_sample_size', 11951):,} | Test: {cal_data.get('test_sample_size', 29879):,}",
                    "#3b82f6",
                )
            st.info(
                f"{cal_data.get('conclusion', '')} "
                f"(Calibrated on {cal_data.get('cal_sample_size', 11951):,} dedicated calibration rows; "
                f"evaluated on {cal_data.get('test_sample_size', 29879):,} isolated test rows.)"
            )
        cal_fig = REPO_ROOT / FIGURES_DIR / "calibration_comparison.png"
        if cal_fig.exists():
            st.image(
                str(cal_fig),
                caption="Reliability Diagrams: Raw vs Platt Scaling vs Isotonic Regression",
                use_container_width=True,
            )

    with tab_fair:
        st.markdown(
            """
            <div class="cw-card">
                <div class="cw-card-header">Understanding Fairness Metrics</div>
                <div style="font-size: 0.85rem; color: var(--cw-text); line-height: 1.55;">
                    <ul>
                        <li><b>Demographic Parity Difference</b>: Difference between the highest and lowest group positive prediction (selection) rates.</li>
                        <li><b>Equal Opportunity Difference</b>: Difference between the highest and lowest group True Positive Rates (recall on actual defaults).</li>
                    </ul>
                    <i>Note: Group-level metrics can reveal disparities, but different fairness definitions can conflict and group averages do not determine whether any single individual decision is fair.</i>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        df_fair_age = get_cached_csv(str(REPO_ROOT / RESULTS_DIR / "fairness_age.csv"))
        df_fair_dep = get_cached_csv(str(REPO_ROOT / RESULTS_DIR / "fairness_dependents.csv"))
        if df_fair_age is not None:
            st.markdown("#### Age Group Fairness Metrics (Consistent Threshold = 0.30)")
            st.dataframe(df_fair_age, use_container_width=True, hide_index=True)
            if fairness_sum and "age" in fairness_sum:
                dp_age = fairness_sum["age"].get("demographic_parity_difference")
                dpr_age = fairness_sum["age"].get("demographic_parity_ratio")
                eo_age = fairness_sum["age"].get("equal_opportunity_difference")
                st.info(
                    f"**Age Cohort Observation:** Demographic Parity Difference = **{dp_age}**, "
                    f"Demographic Parity Ratio = **{dpr_age}**, Equal Opportunity Difference = **{eo_age}**."
                )

        df_ablation = get_cached_csv(str(AGE_ABLATION_FILE))
        if df_ablation is not None:
            st.markdown("#### Age Ablation: With Age vs. Without Age (`age`, `credit_line_density`)")
            st.dataframe(df_ablation, use_container_width=True, hide_index=True)

        df_mit = get_cached_csv(str(FAIRNESS_MITIGATION_FILE))
        if df_mit is not None:
            st.markdown(
                "#### Fairlearn Mitigation: Before vs. After (`ThresholdOptimizer` fit on Calibration Split)"
            )
            st.dataframe(df_mit, use_container_width=True, hide_index=True)
        if df_fair_dep is not None:
            st.markdown("#### Dependents Group Fairness Metrics")
            st.dataframe(df_fair_dep, use_container_width=True, hide_index=True)
            if fairness_sum and "dependents" in fairness_sum:
                dp_dep = fairness_sum["dependents"].get("demographic_parity_difference")
                eo_dep = fairness_sum["dependents"].get("equal_opportunity_difference")
                st.info(
                    f"**Dependents Cohort Observation:** Demographic Parity Difference = **{dp_dep}** "
                    f"and Equal Opportunity Difference = **{eo_dep}**."
                )
        cf1, cf2 = st.columns(2)
        with cf1:
            fa_img = REPO_ROOT / FIGURES_DIR / "fairness_age_group.png"
            if fa_img.exists():
                st.image(str(fa_img), caption="Fairness Metrics by Age Group", use_container_width=True)
        with cf2:
            fd_img = REPO_ROOT / FIGURES_DIR / "fairness_dependents_group.png"
            if fd_img.exists():
                st.image(
                    str(fd_img), caption="Fairness Metrics by Dependents Group", use_container_width=True
                )

    with tab_sc:
        st.markdown("#### Feature Information Value (IV) Table")
        iv_df_mi = get_cached_csv(str(IV_TABLE_FILE))
        if iv_df_mi is not None:
            st.dataframe(iv_df_mi, use_container_width=True, hide_index=True)
        iv_fig = REPO_ROOT / FIGURES_DIR / "iv_importance.png"
        if iv_fig.exists():
            st.image(
                str(iv_fig),
                caption="Feature Information Value (IV) — Training Split",
                use_container_width=True,
            )

        mono_df = get_cached_csv(str(MONOTONIC_COMPARISON_FILE))
        if mono_df is not None:
            st.markdown("#### Monotonic-Constrained vs. Unconstrained XGBoost")
            st.dataframe(mono_df, use_container_width=True, hide_index=True)
            st.caption(
                "Monotonic constraints enforce non-decreasing risk with utilization, debt ratio, and delinquency counts, and non-increasing risk with income."
            )

        dec_df = get_cached_csv(str(DECISION_COMPARISON_FILE))
        if dec_df is not None:
            st.markdown("#### Cost-Based Decision Thresholds (Assumed Unit Economics)")
            st.dataframe(dec_df, use_container_width=True, hide_index=True)
            pc_fig = REPO_ROOT / FIGURES_DIR / "profit_curve_calibration.png"
            if pc_fig.exists():
                st.image(
                    str(pc_fig), caption="Calibration-Set Expected Profit Curve", use_container_width=True
                )


# PAGE 5: EXPLAINABILITY & RECOURSE
elif selected_page in ["🔍 Explainability & SHAP", "🔍 Explainability & Recourse"]:
    render_page_header(
        title="Explainability & Algorithmic Recourse",
        subtitle="Global and local model interpretability using SHapley Additive exPlanations and actionable counterfactual recourse.",
        tag="MODEL INTERPRETABILITY & RECOURSE",
    )

    tab_global, tab_local, tab_recourse = st.tabs(
        ["🌐 Global Feature Importance", "👤 Applicant Waterfall Analysis", "🛠️ Actionable Recourse Theory"]
    )

    best_slug = metadata.get("best_model_name", "XGBoost").lower().replace(" ", "_")

    with tab_global:
        st.markdown(
            """
            <div class="cw-card">
                <div class="cw-card-header">Global SHAP Importance (|SHAP| Value)</div>
                <div class="cw-card-subtitle">
                    Measures the overall average impact of each feature on predicted default risk across the dataset.
                </div>
            """,
            unsafe_allow_html=True,
        )
        shap_global_data = get_cached_csv(str(REPO_ROOT / RESULTS_DIR / "shap_importance.csv"))
        if shap_global_data is not None and not shap_global_data.empty:
            fig_shap = create_shap_summary_bar_chart(shap_global_data.head(12))
            st.plotly_chart(fig_shap, use_container_width=True, theme=None)
            st.caption(
                "Global SHAP importance (mean |SHAP|) shows which features generally drive model predictions across "
                "the evaluated population. It does NOT explain any single individual applicant's prediction — "
                "use the 'Applicant Waterfall Analysis' tab or 'Risk Assessment' page for individual explanations."
            )
            with st.expander("📖 Feature Descriptions (All 17 Model Features)"):
                desc_rows = [
                    {"Feature": f, "Description": FEATURE_DESCRIPTIONS.get(f, "Unknown — inspect pipeline.")}
                    for f in shap_global_data["feature"].tolist()
                ]
                st.dataframe(pd.DataFrame(desc_rows), use_container_width=True, hide_index=True)
        else:
            st.info("Run `python -m src.post_train_analysis` to generate global SHAP importance.")
        st.markdown("</div>", unsafe_allow_html=True)

        shap_fig_path = REPO_ROOT / FIGURES_DIR / f"shap_summary_{best_slug}.png"
        if shap_fig_path.exists():
            st.image(str(shap_fig_path), caption="SHAP Summary Beeswarm Plot", use_container_width=True)

    with tab_local:
        st.markdown(
            """
            <div class="cw-card">
                <div class="cw-card-header">Local SHAP Applicant Explanation</div>
                <div class="cw-card-subtitle">
                    Computes real-time SHAP feature contributions showing how each attribute shifts default risk for a sample applicant.
                </div>
            """,
            unsafe_allow_html=True,
        )
        sample_choice = st.selectbox(
            "Select Sample Applicant Profile",
            ["Moderate Risk Borrower", "High Risk Delinquent Borrower", "Low Risk Prime Borrower"],
        )
        presets = {
            "Moderate Risk Borrower": {
                "RevolvingUtilizationOfUnsecuredLines": 0.48,
                "age": 39,
                "NumberOfTime30-59DaysPastDueNotWorse": 1,
                "DebtRatio": 0.42,
                "MonthlyIncome": 4800.0,
                "NumberOfOpenCreditLinesAndLoans": 7,
                "NumberOfTimes90DaysLate": 0,
                "NumberRealEstateLoansOrLines": 1,
                "NumberOfTime60-89DaysPastDueNotWorse": 0,
                "NumberOfDependents": 1,
            },
            "High Risk Delinquent Borrower": {
                "RevolvingUtilizationOfUnsecuredLines": 0.92,
                "age": 29,
                "NumberOfTime30-59DaysPastDueNotWorse": 2,
                "DebtRatio": 0.85,
                "MonthlyIncome": 2600.0,
                "NumberOfOpenCreditLinesAndLoans": 11,
                "NumberOfTimes90DaysLate": 2,
                "NumberRealEstateLoansOrLines": 0,
                "NumberOfTime60-89DaysPastDueNotWorse": 1,
                "NumberOfDependents": 2,
            },
            "Low Risk Prime Borrower": {
                "RevolvingUtilizationOfUnsecuredLines": 0.08,
                "age": 52,
                "NumberOfTime30-59DaysPastDueNotWorse": 0,
                "DebtRatio": 0.18,
                "MonthlyIncome": 9500.0,
                "NumberOfOpenCreditLinesAndLoans": 6,
                "NumberOfTimes90DaysLate": 0,
                "NumberRealEstateLoansOrLines": 2,
                "NumberOfTime60-89DaysPastDueNotWorse": 0,
                "NumberOfDependents": 1,
            },
        }
        chosen_profile = presets[sample_choice]
        pred_local = predict_single(chosen_profile, pipeline, model, feature_list, risk_thresholds)
        shap_local = explain_single(model, chosen_profile, pipeline, feature_list)
        st.markdown(
            f"**Predicted Serious Delinquency Risk:** `{pred_local['probability'] * 100:.1f}%` "
            f"({pred_local['risk_label']}) — Model: `{metadata.get('best_model_name', 'XGBoost')}`"
        )
        wf_fig_local = create_waterfall_figure(
            shap_local, chosen_profile, title=f"SHAP Waterfall — {sample_choice}"
        )
        st.pyplot(wf_fig_local, use_container_width=True)
        plt.close(wf_fig_local)
        render_local_shap_explanation(
            shap_local.get("shap_values", {}),
            chosen_profile,
            output_space=shap_local.get("output_space", "log-odds (margin)"),
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_recourse:
        st.markdown(
            """
            <div class="cw-card">
                <div class="cw-card-header">Algorithmic Recourse & Actionability Mathematical Formulation</div>
                <div class="cw-card-subtitle">How CreditWise solves for minimal-effort applicant credit recovery.</div>
                <div style="line-height: 1.6; color: var(--cw-text); font-size: 0.9rem; margin-top: 0.8rem;">
                    <p>
                        While SHAP explains feature attributions in hindsight, <b>Algorithmic Recourse</b> solves an inverse optimization problem:
                        finding the minimum actionable perturbation vector <b>δ*</b> such that the modified profile <b>x' = x + δ*</b> achieves a predicted default probability below target threshold <b>θ</b>:
                    </p>
                    <div class="cw-mono" style="background: var(--cw-subtle); padding: 0.8rem; border-radius: 8px; border: 1px solid var(--cw-border); color: var(--cw-primary); margin: 0.8rem 0;">
                        arg min_{δ} ||δ||_W  subject to  f(x + δ) &le; θ  and  δ_immutable = 0
                    </div>
                    <ul>
                        <li><b>Actionable / Mutable Features</b>: Credit Utilization, Debt Ratio, Resolving Active Late Accounts, Supplemental Income.</li>
                        <li><b>Immutable Attributes</b>: Age, Number of Dependents (preserved strictly to comply with Fair Housing & ECOA lending laws).</li>
                    </ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# PAGE 6: WHAT-IF SIMULATOR
elif selected_page == "🧪 What-If Simulator":
    render_page_header(
        title="What-If Risk Simulator",
        subtitle="Explore how altering applicant financial variables impacts predicted credit risk in real time.",
        tag="SENSITIVITY ANALYTICS",
    )

    col_sim_left, col_sim_right = st.columns([1.1, 1])

    with col_sim_left:
        st.markdown(
            """
            <div class="cw-card">
                <div class="cw-card-header">🎛️ Adjust Applicant Parameters</div>
            """,
            unsafe_allow_html=True,
        )
        sim_util = st.slider("Revolving Utilization Ratio", 0.0, 5.0, 0.65, 0.05)
        sim_income = st.slider("Monthly Income ($)", 500.0, 50000.0, 4200.0, 500.0)
        sim_debt = st.slider("Debt Ratio", 0.0, 5.0, 0.55, 0.05)
        sim_past_30 = st.slider("30–59 Days Past Due Count", 0, 10, 1, 1)
        sim_past_90 = st.slider("90+ Days Late Count", 0, 10, 0, 1)
        sim_age = st.slider("Age", 18, 90, 38, 1)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_sim_right:
        sim_input = {
            "RevolvingUtilizationOfUnsecuredLines": sim_util,
            "age": sim_age,
            "NumberOfTime30-59DaysPastDueNotWorse": sim_past_30,
            "DebtRatio": sim_debt,
            "MonthlyIncome": sim_income,
            "NumberOfOpenCreditLinesAndLoans": 6,
            "NumberOfTimes90DaysLate": sim_past_90,
            "NumberRealEstateLoansOrLines": 1,
            "NumberOfTime60-89DaysPastDueNotWorse": 0,
            "NumberOfDependents": 1,
        }
        base_input = dict(sim_input)
        base_input.update(
            {"RevolvingUtilizationOfUnsecuredLines": 0.15, "NumberOfTime30-59DaysPastDueNotWorse": 0}
        )

        base_res = predict_single(base_input, pipeline, model, feature_list, risk_thresholds)
        sim_res = predict_single(sim_input, pipeline, model, feature_list, risk_thresholds)

        base_prob, base_cat = base_res["probability"], base_res["risk_category"]
        sim_prob, sim_cat = sim_res["probability"], sim_res["risk_category"]

        delta_pp = (sim_prob - base_prob) * 100.0
        rel_pct = ((sim_prob - base_prob) / base_prob * 100.0) if base_prob > 0 else 0.0

        st.markdown(
            f"""
            <div class="cw-card">
                <div class="cw-card-header">📊 Real-Time Sensitivity Analysis</div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin: 1rem 0;">
                    <div style="background: var(--cw-subtle); border: 1px solid var(--cw-border); padding: 1rem; border-radius: 8px;">
                        <div style="font-size: 0.72rem; font-weight: 600; color: var(--cw-muted);">BASELINE PROFILE</div>
                        <div class="cw-mono" style="font-size: 1.6rem; font-weight: 800; color: #16A34A;">{base_prob * 100:.1f}%</div>
                        <div style="font-size: 0.75rem; color: var(--cw-text);">Risk: {base_cat}</div>
                    </div>
                    <div style="background: var(--cw-subtle); border: 1px solid var(--cw-border); padding: 1rem; border-radius: 8px;">
                        <div style="font-size: 0.72rem; font-weight: 600; color: var(--cw-muted);">MODIFIED PROFILE</div>
                        <div class="cw-mono" style="font-size: 1.6rem; font-weight: 800; color: {"#DC2626" if sim_prob > base_prob else "#16A34A"};">{sim_prob * 100:.1f}%</div>
                        <div style="font-size: 0.75rem; color: var(--cw-text);">Risk: {sim_cat}</div>
                    </div>
                </div>
                <div class="cw-mono" style="background: var(--cw-badge-tag-bg); border: 1px solid var(--cw-primary); padding: 0.85rem; border-radius: 8px; font-weight: 700; color: var(--cw-badge-tag-text);">
                    Probability Shift: {delta_pp:+.1f} percentage points ({rel_pct:+.1f}% relative) | {base_cat} ➔ {sim_cat}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Before-and-after comparison table + hypothetical counterfactual recourse
        comp_rows = []
        for feat_k in [
            "RevolvingUtilizationOfUnsecuredLines",
            "MonthlyIncome",
            "DebtRatio",
            "NumberOfTime30-59DaysPastDueNotWorse",
            "NumberOfTimes90DaysLate",
        ]:
            if base_input[feat_k] != sim_input[feat_k]:
                comp_rows.append(
                    {
                        "Feature": feat_k,
                        "Baseline": base_input[feat_k],
                        "Modified": sim_input[feat_k],
                        "Direction": "Increased" if sim_input[feat_k] > base_input[feat_k] else "Decreased",
                    }
                )
        if comp_rows:
            st.markdown("#### Before-and-After Feature Comparison")
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

        sim_recourse = generate_counterfactual_recourse(model, sim_input, pipeline)
        if not sim_recourse.get("already_eligible"):
            with st.expander("🛠️ Hypothetical Counterfactual Recourse for Modified Profile"):
                if sim_recourse.get("is_recourse_found"):
                    st.success(
                        f"Counterfactual scenario reaches Low Risk ({sim_recourse['counterfactual_probability_pct']:.1f}%, "
                        f"{sim_recourse['absolute_change_pp']:+.1f} pp)."
                    )
                else:
                    st.warning(
                        f"No single counterfactual reached < 28.0% within constraints (lowest achieved: "
                        f"{sim_recourse['counterfactual_probability_pct']:.1f}%)."
                    )
                if sim_recourse.get("delta_table"):
                    st.dataframe(
                        pd.DataFrame(sim_recourse["delta_table"]), use_container_width=True, hide_index=True
                    )

        st.caption(
            "⚠️ This is a hypothetical model-based scenario, not a financial recommendation or a guarantee "
            "of an improved real-world credit outcome. Immutable attributes such as age are never recommended for change."
        )


# PAGE 6: MONITORING & DRIFT DETECTION
elif selected_page == "📡 Monitoring":
    render_page_header(
        title="Production Monitoring & Drift Detection",
        subtitle="Track live API prediction logs and Population Stability Index (PSI) against the training reference distribution.",
        tag="MLOPS MONITORING",
    )

    ref_data = None
    if Path(REFERENCE_STATS_FILE).exists():
        ref_data = joblib.load(REFERENCE_STATS_FILE)
    else:
        st.warning(
            f"Reference distribution file not found at `{REFERENCE_STATS_FILE}`. "
            "Run `python -m src.train` to generate training reference statistics."
        )

    logged_df = load_logged_predictions(MONITORING_DB_FILE)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Logged API Predictions", f"{len(logged_df):,}")
    with c2:
        st.metric("PSI Warning Threshold", f"{PSI_WARN_THRESHOLD:.2f}")
    with c3:
        st.metric("PSI Alert Threshold", f"{PSI_ALERT_THRESHOLD:.2f}")

    st.markdown("---")

    col_ctrl1, col_ctrl2 = st.columns([2, 1])
    with col_ctrl1:
        data_source = st.radio(
            "Comparison Source",
            ["Live API SQLite Logs", "Simulated -20% Income Drift"],
            horizontal=True,
        )
    with col_ctrl2:
        if is_production_env():
            st.caption(f"Storage: `{MONITORING_DB_FILE.name}` (ephemeral container storage)")
        else:
            st.caption(f"SQLite DB: `{MONITORING_DB_FILE}`")

    api_url = get_api_url()
    if api_url:
        try:
            import httpx

            resp = httpx.get(f"{api_url}/health", timeout=1.5)
            if resp.status_code == 200:
                st.caption("Backend API status: Connected")
            else:
                st.caption("Backend API status: Degraded (dashboard local inference remains operational)")
        except Exception:  # noqa: BLE001 — optional API status probe must never break dashboard
            st.caption("Backend API status: Unavailable (dashboard running standalone local inference)")

    if ref_data is not None:
        ref_features = ref_data["features"]
        ref_probs = ref_data["probabilities"]

        drift_df = None
        if data_source == "Simulated -20% Income Drift":
            drift_df = simulate_income_drift(
                income_multiplier=0.80,
                n_samples=500,
                ref_path=REFERENCE_STATS_FILE,
            )
            st.info(
                "Showing a simulated cohort with **MonthlyIncome reduced by 20%** "
                "against the training reference distribution."
            )
        elif logged_df.empty:
            st.info(
                "No live API predictions logged yet. Send requests to `POST /predict` or `POST /predict/batch`, "
                "or select **Simulated -20% Income Drift** above to inspect PSI alerts."
            )
        else:
            drift_df = compute_drift_report(ref_features, ref_probs, logged_df)

        if drift_df is not None and not drift_df.empty:
            n_alerts = int((drift_df["Status"] == "ALERT").sum())
            n_warns = int((drift_df["Status"] == "WARNING").sum())

            if n_alerts > 0:
                st.error(
                    f"Drift Alert: {n_alerts} feature/score distribution(s) exceeded PSI >= {PSI_ALERT_THRESHOLD:.2f}."
                )
            elif n_warns > 0:
                st.warning(
                    f"Drift Warning: {n_warns} feature/score distribution(s) exceeded PSI >= {PSI_WARN_THRESHOLD:.2f}."
                )
            else:
                st.success("All monitored features and prediction scores are stable (PSI < 0.10).")

            st.subheader("Population Stability Index (PSI) Report")
            st.dataframe(
                drift_df.style.format({"PSI": "{:.4f}"}),
                use_container_width=True,
                hide_index=True,
            )

            if data_source == "Live API SQLite Logs" and not logged_df.empty:
                with st.expander("Recent Logged Predictions (Latest 25)"):
                    st.dataframe(logged_df.head(25), use_container_width=True, hide_index=True)


# PAGE 7: METHODOLOGY & ETHICS
elif selected_page == "📘 Methodology & Ethics":
    render_page_header(
        title="Methodology & Responsible AI",
        subtitle="Comprehensive technical overview, probability calibration results, and demographic fairness analysis.",
        tag="ACADEMIC METHODOLOGY",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "⚙️ System Architecture",
            "📈 Probability Calibration",
            "⚖️ Responsible AI & Fairness",
            "⚠️ Dataset & Model Limitations",
        ]
    )

    with tab1:
        st.markdown(
            """
            <div class="cw-card">
                <div class="cw-card-header">Dataset & Pipeline Architecture</div>
                <div style="line-height: 1.6; color: var(--cw-text); font-size: 0.9rem;">
                    <ul>
                        <li><b>Dataset</b>: Kaggle <i>Give Me Some Credit</i> (150,000 anonymized borrower records).</li>
                        <li><b>Target Variable</b>: <code>SeriousDlqin2yrs</code> (Binary: 0 = No Default, 1 = Default within 2 years).</li>
                        <li><b>Preprocessing</b>: Median Imputation + Standard Scaling pipeline built with scikit-learn (fit strictly on training data).</li>
                        <li><b>Imbalance Handling</b>: <code>scale_pos_weight</code> (XGBoost) and <code>class_weight='balanced'</code> (Logistic Regression, RF, LightGBM).</li>
                    </ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab2:
        cal_data = get_cached_json(str(CALIBRATION_RESULTS_FILE))
        b_raw = cal_data.get("brier_raw", 0.0) if cal_data else 0.0
        b_cal = cal_data.get("brier_calibrated", 0.0) if cal_data else 0.0
        pct_imp = ((b_raw - b_cal) / b_raw * 100.0) if b_raw > 0 else 0.0
        method_lbl = cal_data.get("best_method", "isotonic").capitalize() if cal_data else "Isotonic"
        st.markdown(
            f"""
            <div class="cw-card">
                <div class="cw-card-header">{method_lbl} Probability Calibration</div>
                <div class="cw-card-subtitle">
                    Raw tree model probabilities can be overconfident. Calibration is fit on a dedicated validation split and evaluated on the isolated test set.
                </div>
                <div style="display: flex; gap: 2rem; margin-top: 1rem;">
                    <div>
                        <div style="font-size: 0.8rem; color: #94a3b8;">Uncalibrated Brier Score</div>
                        <div style="font-size: 1.5rem; font-weight: 700; color: #f87171;">{b_raw:.4f}</div>
                    </div>
                    <div>
                        <div style="font-size: 0.8rem; color: #94a3b8;">Calibrated Brier Score</div>
                        <div style="font-size: 1.5rem; font-weight: 700; color: #34d399;">{b_cal:.4f}</div>
                    </div>
                    <div>
                        <div style="font-size: 0.8rem; color: #94a3b8;">Brier Reduction</div>
                        <div style="font-size: 1.5rem; font-weight: 700; color: #60a5fa;">-{pct_imp:.1f}%</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        calib_fig_path = REPO_ROOT / FIGURES_DIR / "calibration_comparison.png"
        if calib_fig_path.exists():
            st.image(
                str(calib_fig_path),
                caption="Reliability Diagram (Calibration Curve)",
                use_container_width=True,
            )

    with tab3:
        st.markdown(
            """
            <div class="cw-card">
                <div class="cw-card-header">Group-Level Fairness Analysis (Age & Dependents)</div>
                <div class="cw-card-subtitle">
                    Measured subgroup metrics on the isolated test set across Age and Dependents cohorts.
                </div>
            """,
            unsafe_allow_html=True,
        )
        fairness_df = get_cached_csv(str(REPO_ROOT / RESULTS_DIR / "fairness_age.csv"))
        if fairness_df is not None:
            st.dataframe(fairness_df, use_container_width=True, hide_index=True)
        fairness_dep_df = get_cached_csv(str(REPO_ROOT / RESULTS_DIR / "fairness_dependents.csv"))
        if fairness_dep_df is not None:
            st.dataframe(fairness_dep_df, use_container_width=True, hide_index=True)
        st.markdown(
            """
            <div style="font-size: 0.78rem; color: #94a3b8; margin-top: 0.5rem;">
                ⚠️ <b>Responsible AI Notice</b>: Demographic group disparities reflect underlying credit history distributions in historical data. Model outputs must be paired with human review.
            </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab4:
        st.markdown(
            """
            <div class="cw-card">
                <div class="cw-card-header">Dataset, Statistical, and Deployment Limitations</div>
                <div style="line-height: 1.65; color: var(--cw-text); font-size: 0.9rem;">
                    <ol>
                        <li><b>Dataset Scope:</b> CreditWise is trained on the Kaggle <i>Give Me Some Credit</i> dataset.</li>
                        <li><b>Target Definition:</b> <code>SeriousDlqin2yrs</code> represents serious delinquency within the dataset's 2-year observation period — not guaranteed loan approval or repayment amounts.</li>
                        <li><b>Population Representativeness:</b> The dataset may not represent all borrower populations or credit products.</li>
                        <li><b>Geographic &amp; Regulatory Context:</b> It must <b>not</b> be assumed to represent Indian borrowers or the Indian lending environment without local validation.</li>
                        <li><b>Historical Biases:</b> Historical credit patterns in the training data may reflect sampling or systemic biases.</li>
                        <li><b>SHAP Interpretation:</b> SHAP values explain model associations and internal feature attributions, <b>not</b> real-world causation.</li>
                        <li><b>Probabilistic Estimates:</b> Predicted probabilities are statistical estimates, not guarantees for any individual applicant.</li>
                        <li><b>Hypothetical Counterfactuals:</b> Counterfactual scenarios are model-based simulations and do not guarantee real-world credit score improvements or loan approval.</li>
                        <li><b>Fairness Sensitivity:</b> Fairness metrics depend on the chosen subgroup definitions, labels, and thresholds, and cannot certify universal fairness.</li>
                        <li><b>Distribution Shift:</b> Model performance and calibration can degrade when applied to different populations or future economic regimes; external validation is required before any production deployment.</li>
                    </ol>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
