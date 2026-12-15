"""
CreditWise — Plotly Stitch Theme Charts Component
==================================================
Renders Stitch-styled Plotly charts for Model Metrics comparisons,
Confusion Matrices, and SHAP feature importance with adaptive Light/Dark support.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DARK_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#111827",
    font=dict(family="Inter, sans-serif", color="#E2E8F0"),
    title_font=dict(family="Inter, sans-serif", color="#F8FAFC"),
    legend=dict(font=dict(family="Inter, sans-serif", color="#E2E8F0")),
    margin=dict(l=40, r=40, t=40, b=40),
    xaxis=dict(
        gridcolor="#1F2937",
        zerolinecolor="#374151",
        tickfont=dict(color="#E2E8F0"),
        title_font=dict(color="#E2E8F0"),
    ),
    yaxis=dict(
        gridcolor="#1F2937",
        zerolinecolor="#374151",
        tickfont=dict(color="#E2E8F0"),
        title_font=dict(color="#E2E8F0"),
    ),
)

LIGHT_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#FFFFFF",
    font=dict(family="Inter, sans-serif", color="#111827"),
    title_font=dict(family="Inter, sans-serif", color="#111827"),
    legend=dict(font=dict(family="Inter, sans-serif", color="#111827")),
    margin=dict(l=40, r=40, t=40, b=40),
    xaxis=dict(
        gridcolor="#E5E7EB",
        zerolinecolor="#CBD5E1",
        tickfont=dict(color="#111827"),
        title_font=dict(color="#111827"),
    ),
    yaxis=dict(
        gridcolor="#E5E7EB",
        zerolinecolor="#CBD5E1",
        tickfont=dict(color="#111827"),
        title_font=dict(color="#111827"),
    ),
)


def get_plotly_layout() -> dict:
    """Return Plotly layout matching the active Stitch Light/Dark canvas."""
    is_dark = st.session_state.get("cw_dark_mode", False)
    return dict(DARK_LAYOUT if is_dark else LIGHT_LAYOUT)


def _title_color() -> str:
    return "#F8FAFC" if st.session_state.get("cw_dark_mode", False) else "#111827"


def create_model_comparison_bar_chart(df_results: pd.DataFrame, metric: str = "ROC-AUC") -> go.Figure:
    """Creates a Stitch Plotly bar chart comparing model performance."""
    df_sorted = df_results.sort_values(by=metric, ascending=True)
    colors = ["#2563EB" if m != df_sorted[metric].max() else "#06B6D4" for m in df_sorted[metric]]

    fig = go.Figure(
        go.Bar(
            x=df_sorted[metric],
            y=df_sorted["Model"],
            orientation="h",
            marker=dict(color=colors, cornerradius=6),
            text=df_sorted[metric].apply(lambda x: f"{x:.4f}"),
            textposition="outside",
        )
    )

    fig.update_layout(
        **get_plotly_layout(),
        title=dict(text=f"Model Comparison — {metric}", font=dict(size=14, color=_title_color())),
        xaxis_title=metric,
        yaxis_title="",
        height=320,
    )
    return fig


def create_confusion_matrix_heatmap(cm: np.ndarray, model_name: str = "XGBoost") -> go.Figure:
    """Creates a high-contrast Plotly confusion matrix heatmap."""
    tn, fp, fn, tp = cm.ravel()
    total = float(np.sum(cm)) if np.sum(cm) > 0 else 1.0
    is_dark = st.session_state.get("cw_dark_mode", False)

    annotations = [
        [
            f"<b>True Neg (TN)</b><br><span style='font-size:1.15rem; color:#ffffff;'>{tn:,}</span><br><span style='font-size:0.75rem; color:#e2e8f0;'>({tn / total * 100:.1f}%)</span>",
            f"<b>False Pos (FP)</b><br><span style='font-size:1.15rem; color:#ffffff;'>{fp:,}</span><br><span style='font-size:0.75rem; color:#e2e8f0;'>({fp / total * 100:.1f}%)</span>",
        ],
        [
            f"<b>False Neg (FN)</b><br><span style='font-size:1.15rem; color:#ffffff;'>{fn:,}</span><br><span style='font-size:0.75rem; color:#e2e8f0;'>({fn / total * 100:.1f}%)</span>",
            f"<b>True Pos (TP)</b><br><span style='font-size:1.15rem; color:#ffffff;'>{tp:,}</span><br><span style='font-size:0.75rem; color:#e2e8f0;'>({tp / total * 100:.1f}%)</span>",
        ],
    ]

    z_log = np.log1p(cm)
    fintech_colorscale = [
        [0.0, "#1E293B" if is_dark else "#64748B"],
        [0.35, "#1E3A8A"],
        [0.70, "#1D4ED8"],
        [1.0, "#2563EB"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_log,
            x=["Predicted Non-Default", "Predicted Default"],
            y=["Actual Non-Default", "Actual Default"],
            colorscale=fintech_colorscale,
            showscale=False,
            text=annotations,
            texttemplate="%{text}",
            textfont=dict(family="Inter, sans-serif", size=12, color="#ffffff"),
            xgap=6,
            ygap=6,
            hoverinfo="none",
        )
    )

    axis_color = "#CBD5E1" if is_dark else "#475569"
    layout_opts = get_plotly_layout()
    layout_opts.update(
        title=dict(text=f"Confusion Matrix — {model_name}", font=dict(size=14, color=_title_color())),
        height=350,
        xaxis=dict(
            title=dict(text="Predicted Label", font=dict(size=12, color=axis_color)),
            tickfont=dict(size=11, color=axis_color),
            gridcolor="rgba(0,0,0,0)",
            side="bottom",
        ),
        yaxis=dict(
            title=dict(text="Actual Label", font=dict(size=12, color=axis_color)),
            tickfont=dict(size=11, color=axis_color),
            gridcolor="rgba(0,0,0,0)",
            autorange="reversed",
        ),
    )
    fig.update_layout(**layout_opts)
    return fig


def create_shap_summary_bar_chart(shap_df: pd.DataFrame) -> go.Figure:
    """Creates a horizontal bar chart of top SHAP global feature importances."""
    df_sorted = shap_df.head(10).sort_values(by="mean_abs_shap", ascending=True)

    fig = go.Figure(
        go.Bar(
            x=df_sorted["mean_abs_shap"],
            y=df_sorted["feature"],
            orientation="h",
            marker=dict(
                color=df_sorted["mean_abs_shap"],
                colorscale=[[0.0, "#3B82F6"], [1.0, "#06B6D4"]],
                showscale=False,
                cornerradius=6,
            ),
            text=df_sorted["mean_abs_shap"].apply(lambda x: f"{x:.3f}"),
            textposition="outside",
        )
    )

    fig.update_layout(
        **get_plotly_layout(),
        title=dict(
            text="Top 10 Global SHAP Feature Importance (|SHAP|)", font=dict(size=14, color=_title_color())
        ),
        xaxis_title="Mean |SHAP Value| (Impact on Model Output)",
        yaxis_title="",
        height=380,
    )
    return fig
