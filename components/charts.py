"""Dark-theme Plotly chart helpers for models, clustering, calibration, and SHAP XAI."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.eda import LAVENDER, MUTED_TEXT, PINK, TEAL, TEXT_COLOR, VIOLET, apply_dark_plotly_theme


def make_model_comparison_bar(comparison_df: pd.DataFrame, title: str = "Algorithm Performance Comparison") -> go.Figure:
    """Grouped bar chart comparing Accuracy, F1-Score, Recall, and ROC-AUC across 6 algorithms."""
    fig = go.Figure()
    metrics = [
        ("F1-Score", VIOLET),
        ("ROC-AUC", LAVENDER),
        ("Recall", PINK),
        ("Accuracy", "#64748B"),
    ]
    for metric, color in metrics:
        if metric in comparison_df.columns:
            fig.add_trace(
                go.Bar(
                    name=metric,
                    x=comparison_df["Model"],
                    y=comparison_df[metric],
                    marker_color=color,
                    hovertemplate=f"%{{x}}<br>{metric}: %{{y:.4f}}<extra></extra>",
                )
            )
    fig.update_layout(
        barmode="group",
        title=title,
        yaxis=dict(range=[0, 1.08], title="Score"),
        xaxis=dict(title=""),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return apply_dark_plotly_theme(fig, height=370)


def make_roc_curves_chart(models_dict: Dict[str, Any], title: str = "ROC Curves Across Algorithms") -> go.Figure:
    """Overlay ROC curves for all evaluated supervised algorithms."""
    palette = [VIOLET, PINK, LAVENDER, TEAL, "#F59E0B", "#94A3B8"]
    fig = go.Figure()
    for idx, (m_name, m_data) in enumerate(models_dict.items()):
        roc = m_data.get("roc_curve", {})
        auc_val = m_data.get("metrics", {}).get("roc_auc", 0.0)
        fig.add_trace(
            go.Scatter(
                x=roc.get("fpr", []),
                y=roc.get("tpr", []),
                mode="lines",
                name=f"{m_name} (AUC = {auc_val:.3f})",
                line=dict(color=palette[idx % len(palette)], width=2.4),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(color="#475569", dash="dash", width=1.4),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate (Recall)",
    )
    return apply_dark_plotly_theme(fig, height=400)


def make_confusion_matrix_chart(cm: List[List[int]], model_name: str) -> go.Figure:
    """Render confusion matrix heatmap for a single classifier."""
    z = np.array(cm)
    labels = ["Predicted Negative (0)", "Predicted Positive (1)"]
    y_labels = ["Actual Negative (0)", "Actual Positive (1)"]
    fig = px.imshow(
        z,
        x=labels,
        y=y_labels,
        text_auto=True,
        color_continuous_scale=[[0.0, "#171923"], [1.0, VIOLET]],
        title=f"Confusion Matrix — {model_name}",
    )
    apply_dark_plotly_theme(fig, height=310)
    fig.update_layout(coloraxis_showscale=False, margin=dict(l=20, r=20, t=44, b=24))
    return fig


def make_calibration_chart(models_dict: Dict[str, Any]) -> go.Figure:
    """Plot probability reliability curves vs ideal calibrated diagonal."""
    palette = [VIOLET, PINK, LAVENDER, TEAL, "#F59E0B", "#94A3B8"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect Calibration",
            line=dict(color="#64748B", dash="dash", width=1.4),
        )
    )
    for idx, (m_name, m_data) in enumerate(models_dict.items()):
        cal = m_data.get("calibration_curve", {})
        brier = m_data.get("metrics", {}).get("brier_score", 0.0)
        fig.add_trace(
            go.Scatter(
                x=cal.get("mean_predicted_prob", []),
                y=cal.get("fraction_of_positives", []),
                mode="lines+markers",
                name=f"{m_name} (Brier={brier:.3f})",
                line=dict(color=palette[idx % len(palette)], width=2),
            )
        )
    fig.update_layout(
        title="Probability Calibration Curves (Held-Out Test Set)",
        xaxis_title="Mean Predicted Probability",
        yaxis_title="Observed Positive Fraction",
    )
    return apply_dark_plotly_theme(fig, height=370)


def make_shap_contribution_chart(contrib_df: pd.DataFrame, top_n: int = 12, title: str = "Individual SHAP Feature Contributions") -> go.Figure:
    """Horizontal bar chart of positive and negative SHAP contributions."""
    top = contrib_df.head(top_n).iloc[::-1]
    colors = [PINK if v > 0 else VIOLET for v in top["Contribution"]]
    labels = top["Label"] if "Label" in top.columns else top["Feature"]
    fig = go.Figure(
        go.Bar(
            x=top["Contribution"],
            y=labels,
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}<br>SHAP Contribution: %{x:+.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="SHAP Value (Impact on PCOS Screening Score)",
        yaxis_title="",
    )
    return apply_dark_plotly_theme(fig, height=390)
