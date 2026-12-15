"""
CreditWise — Stitch Header & Breadcrumb Component
=================================================
Renders sticky-style page headers, breadcrumbs, and semantic tags.
"""

import textwrap

import streamlit as st


def render_page_header(title: str, subtitle: str, tag: str = "EXPLAINABLE AI FRAMEWORK") -> None:
    """Renders a Stitch-styled page header with breadcrumb and subtitle."""
    html = textwrap.dedent(f"""
        <div style="margin-bottom: 1.5rem; padding-bottom: 1rem; border-bottom: 1px solid var(--cw-border);">
            <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 0.35rem;">
                <div style="font-size: 0.75rem; font-weight: 500; color: var(--cw-muted);">
                    CreditWise <span style="margin: 0 0.25rem;">/</span>
                    <span style="color: var(--cw-primary); font-weight: 600;">{title}</span>
                </div>
                <span style="font-size: 0.68rem; font-weight: 700; letter-spacing: 0.06em; background: var(--cw-badge-tag-bg); color: var(--cw-badge-tag-text); padding: 3px 10px; border-radius: 9999px; text-transform: uppercase;">
                    {tag}
                </span>
            </div>
            <h1 style="font-size: 1.65rem; font-weight: 700; color: var(--cw-text); margin: 0 0 0.35rem 0; letter-spacing: -0.02em; line-height: 1.25;">
                {title}
            </h1>
            <div style="font-size: 0.9rem; color: var(--cw-muted); font-weight: 400; max-width: 820px; line-height: 1.5;">
                {subtitle}
            </div>
        </div>
    """).strip()
    st.markdown(html, unsafe_allow_html=True)
