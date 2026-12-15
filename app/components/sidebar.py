"""
CreditWise — Stitch Enterprise Fintech Sidebar Component
=========================================================
Renders brand header with shield SVG mark, navigation menu, theme toggle,
system status badges, and academic decision-support footer.
"""

import textwrap
from typing import Any

import streamlit as st


def render_sidebar(model_metadata: dict[str, Any]) -> str:
    """Renders the persistent charcoal left sidebar navigation shell."""
    with st.sidebar:
        # Stitch Brand Header with Shield + Trendline SVG
        brand_html = textwrap.dedent("""
            <div style="padding: 0.4rem 0 1.1rem 0; border-bottom: 1px solid #1F2937; margin-bottom: 1rem;">
                <div style="display: flex; align-items: center; gap: 0.65rem;">
                    <div style="background: #2563EB; width: 36px; height: 36px; border-radius: 8px; display: flex; align-items: center; justify-content: center; flex-shrink: 0;">
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                            <path d="M12 2L4 5.5V11.5C4 16.8 7.4 21.6 12 23C16.6 21.6 20 16.8 20 11.5V5.5L12 2Z" stroke="#FFFFFF" stroke-width="2" stroke-linejoin="round"></path>
                            <path d="M8.5 13L11 10.5L13 12.5L16 9" stroke="#06B6D4" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"></path>
                        </svg>
                    </div>
                    <div>
                        <div style="font-size: 1.05rem; font-weight: 700; color: #F9FAFB; letter-spacing: -0.01em; line-height: 1.15;">
                            CreditWise
                        </div>
                        <div style="font-size: 0.72rem; font-weight: 500; color: #9CA3AF; letter-spacing: 0.02em;">
                            XAI Risk Platform
                        </div>
                    </div>
                </div>
            </div>
        """).strip()
        st.markdown(brand_html, unsafe_allow_html=True)

        # Navigation Options
        page = st.radio(
            "NAVIGATION",
            options=[
                "📊 Overview",
                "🎯 Risk Assessment",
                "📁 Portfolio Batch Studio",
                "⚡ Model Intelligence",
                "🔍 Explainability & Recourse",
                "🧪 What-If Simulator",
                "📡 Monitoring",
                "📘 Methodology & Ethics",
            ],
            index=0,
            label_visibility="visible",
        )

        st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)

        # Stitch Light / Dark Theme Toggle
        dark_mode = st.toggle(
            "Dark Canvas Mode", value=st.session_state.get("cw_dark_mode", False), key="cw_dark_mode"
        )
        if dark_mode:
            st.markdown(
                "<script>window.parent.document.body.classList.add('cw-dark-theme');</script>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<script>window.parent.document.body.classList.remove('cw-dark-theme');</script>",
                unsafe_allow_html=True,
            )

        # System Status Card
        best_model_name = model_metadata.get("best_model_name", "XGBoost")
        n_test = model_metadata.get("test_set_size", 29879)
        is_demo = bool(model_metadata.get("is_synthetic_demo", False))
        mode_label = "Demo Fallback" if is_demo else "Trained Model"
        mode_bg = "rgba(245, 158, 11, 0.2)" if is_demo else "rgba(16, 185, 129, 0.2)"
        mode_fg = "#FBBF24" if is_demo else "#34D399"

        status_html = textwrap.dedent(f"""
            <div style="background-color: #1F2937; border: 1px solid #374151; border-radius: 10px; padding: 0.85rem; margin: 0.75rem 0 1rem 0;">
                <div style="font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #9CA3AF; margin-bottom: 0.5rem;">
                    SYSTEM STATUS
                </div>
                <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.35rem;">
                    <span style="font-size: 0.78rem; color: #F9FAFB;">Active Model</span>
                    <span class="cw-mono" style="font-size: 0.72rem; background: rgba(37, 99, 235, 0.25); color: #93C5FD; padding: 2px 7px; border-radius: 9999px; font-weight: 600;">{best_model_name}</span>
                </div>
                <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.35rem;">
                    <span style="font-size: 0.78rem; color: #F9FAFB;">Model Mode</span>
                    <span class="cw-mono" style="font-size: 0.70rem; background: {mode_bg}; color: {mode_fg}; padding: 2px 7px; border-radius: 9999px; font-weight: 600;">{mode_label}</span>
                </div>
                <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.35rem;">
                    <span style="font-size: 0.78rem; color: #F9FAFB;">Dataset</span>
                    <span style="font-size: 0.72rem; color: #34D399; font-weight: 600;">GiveMeSomeCredit</span>
                </div>
                <div style="display: flex; align-items: center; justify-content: space-between;">
                    <span style="font-size: 0.78rem; color: #F9FAFB;">Test Evaluation</span>
                    <span class="cw-mono" style="font-size: 0.72rem; color: #D1D5DB; font-weight: 600;">{n_test:,} samples</span>
                </div>
            </div>
        """).strip()
        st.markdown(status_html, unsafe_allow_html=True)

        # Stitch Sidebar Footer
        footer_html = textwrap.dedent("""
            <div style="padding-top: 0.75rem; border-top: 1px solid #1F2937; font-size: 0.72rem; color: #9CA3AF; line-height: 1.45;">
                <div style="color: #06B6D4; font-weight: 600; margin-bottom: 0.2rem;">Academic Decision-Support</div>
                Dataset: Give Me Some Credit<br/>
                Estimates are not financial advice or automated lending decisions.
            </div>
        """).strip()
        st.markdown(footer_html, unsafe_allow_html=True)

        return page
