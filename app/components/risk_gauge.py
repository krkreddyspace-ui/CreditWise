"""
CreditWise — Stitch Risk Gauge Component
=========================================
Renders an interactive horizontal risk probability gauge (0% - 100%)
with semantic color bands (Low: 0-30%, Moderate: 30-60%, High: 60-100%).
"""

import textwrap

import streamlit as st


def render_risk_gauge(prob: float, prob_pct: float) -> None:
    """Renders the Stitch-styled horizontal risk probability gauge bar."""
    clamped_prob = max(0.0, min(1.0, float(prob)))
    position_pct = clamped_prob * 100.0

    html = textwrap.dedent(f"""
        <div style="background-color: var(--cw-card); border: 1px solid var(--cw-border); border-radius: 12px; padding: 1.35rem 1.5rem; height: 100%; display: flex; flex-direction: column; justify-content: space-between; box-sizing: border-box; box-shadow: var(--cw-shadow);">
            <div>
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                    <span style="font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--cw-muted);">
                        Continuous Risk Spectrum Gauge
                    </span>
                    <span class="cw-mono" style="font-size: 0.88rem; font-weight: 700; color: var(--cw-text);">
                        {prob_pct:.1f}% Estimated Risk
                    </span>
                </div>
                <div style="font-size: 0.82rem; color: var(--cw-muted); line-height: 1.4; margin-bottom: 0.5rem;">
                    Position relative to configured CreditWise delinquency thresholds:
                </div>
                <div style="position: relative; width: 100%; height: 14px; border-radius: 9999px; background: linear-gradient(to right, #16A34A 0%, #16A34A 30%, #F59E0B 30%, #F59E0B 60%, #DC2626 60%, #DC2626 100%); margin: 1.25rem 0 0.75rem 0; box-shadow: inset 0 1px 3px rgba(0,0,0,0.25);">
                    <div style="position: absolute; top: -6px; left: {position_pct:.2f}%; width: 26px; height: 26px; background-color: #FFFFFF; border: 3.5px solid #111827; border-radius: 50%; transform: translateX(-50%); box-shadow: 0 2px 8px rgba(17,24,39,0.35); z-index: 10;">
                    </div>
                </div>
                <div style="display: flex; justify-content: space-between; font-size: 0.74rem; font-weight: 600;">
                    <span style="color: #16A34A;">LOW (&lt; 30%)</span>
                    <span style="color: #D97706;">MODERATE (30% – 60%)</span>
                    <span style="color: #DC2626;">HIGH (≥ 60%)</span>
                </div>
            </div>
            <div style="margin-top: 1rem; padding-top: 0.8rem; border-top: 1px solid var(--cw-border); font-size: 0.78rem; color: var(--cw-muted); display: flex; justify-content: space-between;">
                <span>Low Risk Ceiling: <strong class="cw-mono" style="color: var(--cw-text);">30.0%</strong></span>
                <span>High Risk Floor: <strong class="cw-mono" style="color: var(--cw-text);">60.0%</strong></span>
            </div>
        </div>
    """).strip()

    st.markdown(html, unsafe_allow_html=True)
