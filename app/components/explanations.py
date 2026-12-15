"""
CreditWise — Local SHAP Explanation Component (Stitch Theme)
============================================================
Renders applicant-level SHAP breakdown, directional impact indicators,
and plain-English feature descriptions.
"""

import textwrap
from typing import Dict, Any
import streamlit as st


def render_local_shap_explanation(
    shap_dict: Dict[str, float],
    raw_features: Dict[str, Any],
    output_space: str = "log-odds (margin)",
) -> None:
    """Renders local feature contribution table with Stitch styling."""
    if not shap_dict:
        st.info("Local SHAP values unavailable for this prediction.")
        return

    from src.explainability import FEATURE_DESCRIPTIONS

    sorted_items = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)

    rows = []
    for feat, val in sorted_items[:10]:
        if val > 0.005:
            direction = "⬆️ Increases predicted risk"
            badge_style = "color: #DC2626; font-weight: 600;"
            val_color = "#DC2626"
        elif val < -0.005:
            direction = "⬇️ Decreases predicted risk"
            badge_style = "color: #16A34A; font-weight: 600;"
            val_color = "#16A34A"
        else:
            direction = "• Minimal influence"
            badge_style = "color: var(--cw-muted); font-weight: 500;"
            val_color = "var(--cw-muted)"

        user_val = raw_features.get(feat, "Engineered")
        if isinstance(user_val, float):
            user_val_str = f"{user_val:,.2f}"
        else:
            user_val_str = str(user_val)

        desc = FEATURE_DESCRIPTIONS.get(feat, "Model input feature.")

        row = (
            f'<tr style="border-bottom: 1px solid var(--cw-border);">'
            f'<td style="padding: 0.65rem 0.5rem; color: var(--cw-text); font-weight: 600;">{feat}'
            f'<div style="font-size: 0.72rem; font-weight: 400; color: var(--cw-muted); margin-top: 2px;">{desc}</div></td>'
            f'<td class="cw-mono" style="padding: 0.65rem 0.5rem; color: var(--cw-text);">{user_val_str}</td>'
            f'<td class="cw-mono" style="padding: 0.65rem 0.5rem; color: {val_color}; font-weight: 700;">{val:+.4f}</td>'
            f'<td style="padding: 0.65rem 0.5rem; {badge_style}">{direction}</td>'
            f'</tr>'
        )
        rows.append(row)

    tbody_content = "".join(rows)

    table_html = textwrap.dedent(f"""
        <div style="background-color: var(--cw-card); border: 1px solid var(--cw-border); border-radius: 12px; padding: 1.25rem 1.5rem; margin-top: 1rem; box-shadow: var(--cw-shadow);">
            <div style="font-size: 0.78rem; font-weight: 700; color: var(--cw-primary); text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.8rem;">
                Individual Applicant SHAP Contribution Breakdown ({output_space})
            </div>
            <table style="width: 100%; border-collapse: collapse; font-size: 0.85rem;">
                <thead>
                    <tr style="border-bottom: 2px solid var(--cw-border-strong); color: var(--cw-muted); text-align: left;">
                        <th style="padding: 0.5rem;">Feature & Description</th>
                        <th style="padding: 0.5rem;">Applicant Value</th>
                        <th style="padding: 0.5rem;">SHAP Contribution</th>
                        <th style="padding: 0.5rem;">Impact</th>
                    </tr>
                </thead>
                <tbody>
                    {tbody_content}
                </tbody>
            </table>
            <div style="margin-top: 0.8rem; font-size: 0.75rem; color: var(--cw-muted);">
                💡 SHAP values are reported in <b>{output_space}</b> space for the base model. Positive values push the prediction toward higher estimated risk; negative values push toward lower estimated risk. SHAP reflects statistical model associations, not real-world causation.
            </div>
        </div>
    """).strip()

    st.markdown(table_html, unsafe_allow_html=True)
