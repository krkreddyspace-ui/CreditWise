"""
CreditWise — Stitch Cards & Metric Containers Component
=======================================================
Renders Stitch-styled KPI cards, pipeline flowcharts, and decision banners
with adaptive Light/Dark CSS variables and Source Code Pro tabular numerals.
"""

import textwrap

import streamlit as st


def render_metric_card(
    label: str, value: str, subtext: str = "", border_color: str = "var(--cw-border)"
) -> None:
    """Renders a single Stitch KPI metric card container."""
    subtext_html = (
        f'<div style="font-size: 0.78rem; color: var(--cw-muted); margin-top: 0.35rem;">{subtext}</div>'
        if subtext
        else ""
    )
    accent_bar = (
        f"border-top: 3px solid {border_color};"
        if border_color not in ("var(--cw-border)", "#1f2937", "#1F2937")
        else ""
    )
    html = textwrap.dedent(f"""
        <div style="background-color: var(--cw-card); border: 1px solid var(--cw-border); {accent_bar} border-radius: 12px; padding: 1.15rem 1.25rem; height: 100%; box-shadow: var(--cw-shadow);">
            <div style="font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: var(--cw-muted); margin-bottom: 0.4rem;">
                {label}
            </div>
            <div class="cw-mono" style="font-size: 1.7rem; font-weight: 700; color: var(--cw-text); letter-spacing: -0.02em; line-height: 1.2;">
                {value}
            </div>
            {subtext_html}
        </div>
    """).strip()
    st.markdown(html, unsafe_allow_html=True)


def render_pipeline_flow() -> None:
    """Renders the 6-stage ML pipeline visual flowchart in Stitch style."""
    stages = [
        ("1", "Data Ingestion"),
        ("2", "Preprocessing"),
        ("3", "Feature Eng."),
        ("4", "Imbalance ML"),
        ("5", "Calibration"),
        ("6", "SHAP Explain"),
    ]
    items_html = []
    for idx, (num, title) in enumerate(stages):
        items_html.append(
            f'<div style="display: flex; align-items: center; gap: 0.45rem; font-size: 0.82rem; color: var(--cw-text); font-weight: 600;">'
            f'<span class="cw-mono" style="background: var(--cw-primary); color: #FFFFFF; width: 22px; height: 22px; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center; font-size: 0.72rem;">{num}</span> {title}'
            f"</div>"
        )
        if idx < len(stages) - 1:
            items_html.append('<span style="color: var(--cw-muted); font-size: 0.85rem;">→</span>')

    flow_inner = "".join(items_html)
    html = (
        '<div style="background-color: var(--cw-card); border: 1px solid var(--cw-border); border-radius: 12px; padding: 1.15rem 1.35rem; margin-bottom: 1.5rem; box-shadow: var(--cw-shadow);">'
        '<div style="font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--cw-primary); margin-bottom: 0.75rem;">'
        "End-to-End Decision Support Pipeline"
        "</div>"
        f'<div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem;">{flow_inner}</div>'
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def render_decision_card(
    prob_pct: float, risk_category: str, recommendation: str, decision_support: str
) -> None:
    """Renders the Stitch risk assessment prediction result card."""
    category_colors = {
        "LOW": {"border": "#16A34A", "text": "#16A34A", "badge": "cw-badge-low"},
        "MEDIUM": {"border": "#F59E0B", "text": "#D97706", "badge": "cw-badge-medium"},
        "MODERATE": {"border": "#F59E0B", "text": "#D97706", "badge": "cw-badge-medium"},
        "HIGH": {"border": "#DC2626", "text": "#DC2626", "badge": "cw-badge-high"},
    }
    style = category_colors.get(risk_category.upper(), category_colors["MEDIUM"])

    html = textwrap.dedent(f"""
        <div style="background-color: var(--cw-card); border: 1px solid var(--cw-border); border-left: 4px solid {style["border"]}; border-radius: 12px; padding: 1.35rem 1.5rem; height: 100%; display: flex; flex-direction: column; justify-content: space-between; box-sizing: border-box; box-shadow: var(--cw-shadow);">
            <div>
                <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.6rem;">
                    <span style="font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--cw-muted);">
                        ESTIMATED DELINQUENCY PROBABILITY
                    </span>
                    <span class="cw-badge {style["badge"]}">
                        {risk_category} RISK
                    </span>
                </div>
                <div class="cw-mono" style="font-size: 2.65rem; font-weight: 800; color: {style["text"]}; letter-spacing: -0.03em; line-height: 1.05;">
                    {prob_pct:.1f}%
                </div>
            </div>
            <div style="margin-top: 1rem; padding-top: 0.85rem; border-top: 1px solid var(--cw-border);">
                <div style="font-size: 0.9rem; font-weight: 700; color: var(--cw-text); margin-bottom: 0.25rem;">
                    {recommendation}
                </div>
                <div style="font-size: 0.82rem; color: var(--cw-muted); line-height: 1.45;">
                    {decision_support}
                </div>
            </div>
        </div>
    """).strip()

    st.markdown(html, unsafe_allow_html=True)
