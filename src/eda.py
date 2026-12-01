"""Exploratory Data Analysis (EDA) statistics and interactive dark-theme Plotly builders."""

from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import config

DARK_BG = "rgba(0,0,0,0)"
GRID_COLOR = "rgba(184, 168, 255, 0.10)"
TEXT_COLOR = "#F4F3F8"
MUTED_TEXT = "#A5A6B5"
VIOLET = "#8B7CFF"
LAVENDER = "#B8A8FF"
PINK = "#D99ACB"
TEAL = "#5EEAD4"


def apply_dark_plotly_theme(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent PCOS INSIGHT dark healthcare analytics styling to a Plotly figure."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_BG,
        height=height,
        font=dict(family="Inter, Plus Jakarta Sans, sans-serif", color=TEXT_COLOR, size=12),
        title_font=dict(size=15, color=TEXT_COLOR),
        legend=dict(
            bgcolor="rgba(23, 25, 35, 0.72)",
            bordercolor="rgba(184, 168, 255, 0.15)",
            borderwidth=1,
            font=dict(size=11, color=TEXT_COLOR),
        ),
        margin=dict(l=24, r=20, t=46, b=28),
    )
    fig.update_xaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        tickfont=dict(color=MUTED_TEXT, size=11),
        title_font=dict(color=TEXT_COLOR, size=12),
    )
    fig.update_yaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        tickfont=dict(color=MUTED_TEXT, size=11),
        title_font=dict(color=TEXT_COLOR, size=12),
    )
    return fig


def compute_eda_overview(df: pd.DataFrame) -> Dict[str, object]:
    """Compute real cohort summary numbers for EDA pages without hardcoding."""
    total = int(len(df))
    pos = int((df[config.TARGET_COL] == 1).sum())
    neg = int((df[config.TARGET_COL] == 0).sum())
    feature_cols = [c for c in df.columns if c not in config.IDENTIFIER_COLS + [config.TARGET_COL]]
    return {
        "total_records": total,
        "feature_count": len(feature_cols),
        "pcos_positive": pos,
        "pcos_negative": neg,
        "positive_pct": round(pos / total * 100, 1) if total else 0.0,
        "negative_pct": round(neg / total * 100, 1) if total else 0.0,
        "missing_cells": int(df.isna().sum().sum()),
        "age_median": round(float(df["Age (yrs)"].median()), 1) if "Age (yrs)" in df.columns else None,
        "bmi_median": round(float(df["BMI"].median()), 1) if "BMI" in df.columns else None,
    }


def make_target_donut_chart(df: pd.DataFrame, height: int = 310) -> go.Figure:
    """Create interactive donut chart of PCOS positive vs negative distribution."""
    pos = int((df[config.TARGET_COL] == 1).sum())
    neg = int((df[config.TARGET_COL] == 0).sum())
    total = pos + neg
    pos_pct = round(pos / total * 100, 1) if total else 0.0

    fig = go.Figure(
        data=[
            go.Pie(
                labels=[f"PCOS Positive ({pos})", f"PCOS Negative ({neg})"],
                values=[pos, neg],
                hole=0.64,
                sort=False,
                marker=dict(
                    colors=[VIOLET, "#2E3348"],
                    line=dict(color="#171923", width=3),
                ),
                textinfo="none",
                hovertemplate="%{label}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{pos_pct}%</b><br><span style='font-size:11px;color:#A5A6B5'>PCOS+</span>",
        x=0.5,
        y=0.5,
        font=dict(size=22, color=TEXT_COLOR),
        showarrow=False,
    )
    apply_dark_plotly_theme(fig, height=height)
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.04, xanchor="center", x=0.5),
        margin=dict(l=10, r=10, t=12, b=36),
    )
    return fig


def make_feature_histogram(df: pd.DataFrame, column: str, title: str | None = None) -> go.Figure:
    """Create overlaid histogram comparing a numerical variable across PCOS status."""
    plot_df = df[[column, config.TARGET_COL]].dropna().copy()
    plot_df["PCOS Status"] = plot_df[config.TARGET_COL].map({0: "PCOS Negative (0)", 1: "PCOS Positive (1)"})
    fig = px.histogram(
        plot_df,
        x=column,
        color="PCOS Status",
        barmode="overlay",
        nbins=24,
        opacity=0.72,
        color_discrete_map={"PCOS Negative (0)": "#64748B", "PCOS Positive (1)": VIOLET},
        title=title or f"Distribution of {column} by PCOS Status",
    )
    return apply_dark_plotly_theme(fig, height=350)


def make_feature_box_violin(
    df: pd.DataFrame,
    column: str,
    kind: str = "box",
    title: str | None = None,
) -> go.Figure:
    """Create box or violin plot comparing feature distribution by PCOS status."""
    plot_df = df[[column, config.TARGET_COL]].dropna().copy()
    plot_df["PCOS Status"] = plot_df[config.TARGET_COL].map({0: "PCOS Negative", 1: "PCOS Positive"})
    color_map = {"PCOS Negative": "#64748B", "PCOS Positive": PINK}
    if kind == "violin":
        fig = px.violin(
            plot_df,
            x="PCOS Status",
            y=column,
            color="PCOS Status",
            box=True,
            points="outliers",
            color_discrete_map=color_map,
            title=title or f"{column} Distribution (Violin Plot)",
        )
    else:
        fig = px.box(
            plot_df,
            x="PCOS Status",
            y=column,
            color="PCOS Status",
            points="outliers",
            color_discrete_map=color_map,
            title=title or f"{column} Comparison by PCOS Status",
        )
    return apply_dark_plotly_theme(fig, height=350)


def make_symptom_prevalence_chart(df: pd.DataFrame, cols: List[str] | None = None) -> go.Figure:
    """Compare prevalence (%) of binary clinical symptoms and lifestyle factors by PCOS status."""
    target_cols = cols or [c for c in config.BINARY_COLS if c in df.columns]
    rows = []
    for col in target_cols:
        sub = df[[col, config.TARGET_COL]].dropna()
        pos_rate = float(sub.loc[sub[config.TARGET_COL] == 1, col].mean() * 100)
        neg_rate = float(sub.loc[sub[config.TARGET_COL] == 0, col].mean() * 100)
        label = config.PLAIN_ENGLISH_LABELS.get(col, col)
        rows.append({"Symptom": label, "PCOS Positive (%)": round(pos_rate, 1), "PCOS Negative (%)": round(neg_rate, 1)})

    sym_df = pd.DataFrame(rows).sort_values("PCOS Positive (%)", ascending=True)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=sym_df["Symptom"],
            x=sym_df["PCOS Positive (%)"],
            name="PCOS Positive",
            orientation="h",
            marker_color=VIOLET,
        )
    )
    fig.add_trace(
        go.Bar(
            y=sym_df["Symptom"],
            x=sym_df["PCOS Negative (%)"],
            name="PCOS Negative",
            orientation="h",
            marker_color="#475569",
        )
    )
    fig.update_layout(
        barmode="group",
        title="Symptom & Lifestyle Prevalence by PCOS Status (%)",
        xaxis_title="Prevalence within Group (%)",
        yaxis_title="",
    )
    return apply_dark_plotly_theme(fig, height=400)


def make_cycle_bar_chart(df: pd.DataFrame) -> go.Figure:
    """Create grouped bar chart for menstrual cycle regularity vs PCOS status."""
    sub = df[["Cycle(R/I)", config.TARGET_COL]].dropna().copy()
    sub["Cycle Type"] = sub["Cycle(R/I)"].map(lambda x: config.CYCLE_MAP.get(int(x), f"Code {x}"))
    sub["PCOS Status"] = sub[config.TARGET_COL].map({0: "PCOS Negative", 1: "PCOS Positive"})
    grouped = sub.groupby(["Cycle Type", "PCOS Status"]).size().reset_index(name="Count")
    fig = px.bar(
        grouped,
        x="Cycle Type",
        y="Count",
        color="PCOS Status",
        barmode="group",
        color_discrete_map={"PCOS Negative": "#475569", "PCOS Positive": PINK},
        title="Menstrual Cycle Regularity vs PCOS Status",
    )
    return apply_dark_plotly_theme(fig, height=340)


def make_correlation_heatmap(df: pd.DataFrame, top_n: int = 16) -> go.Figure:
    """Plot correlation heatmap of the top features most correlated with PCOS (Y/N)."""
    exclude = set(config.IDENTIFIER_COLS)
    num_df = df[[c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]].copy()
    corr_full = num_df.corr(numeric_only=True)
    target_corr = corr_full[config.TARGET_COL].abs().sort_values(ascending=False)
    selected = target_corr.head(top_n).index.tolist()
    sub_corr = corr_full.loc[selected, selected].round(2)

    fig = px.imshow(
        sub_corr,
        text_auto=".2f",
        color_continuous_scale=[[0.0, "#1E2235"], [0.5, "#3D3B6E"], [1.0, VIOLET]],
        aspect="auto",
        title=f"Correlation Heatmap (Top {len(selected)} Variables Correlated with PCOS)",
    )
    apply_dark_plotly_theme(fig, height=560)
    fig.update_xaxes(tickangle=35)
    return fig


def make_target_correlation_bar(df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Show signed Pearson correlation of features with PCOS (Y/N)."""
    exclude = set(config.IDENTIFIER_COLS + [config.TARGET_COL])
    num_cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    corrs = df[num_cols].corrwith(df[config.TARGET_COL]).dropna()
    top_cols = corrs.abs().sort_values(ascending=False).head(top_n).index
    plot_df = pd.DataFrame({"Feature": top_cols, "Correlation": corrs[top_cols].values}).sort_values("Correlation")
    colors = [PINK if v < 0 else VIOLET for v in plot_df["Correlation"]]
    fig = go.Figure(
        go.Bar(
            x=plot_df["Correlation"],
            y=plot_df["Feature"],
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}: r = %{x:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Top {len(plot_df)} Features Associated with PCOS (Pearson r)",
        xaxis_title="Pearson Correlation with PCOS (Y/N)",
        yaxis_title="",
    )
    return apply_dark_plotly_theme(fig, height=430)


def make_scatter_comparison(df: pd.DataFrame, x_col: str, y_col: str) -> go.Figure:
    """Create interactive scatter plot of two numerical clinical features colored by PCOS status."""
    sub = df[[x_col, y_col, config.TARGET_COL]].dropna().copy()
    sub["PCOS Status"] = sub[config.TARGET_COL].map({0: "PCOS Negative", 1: "PCOS Positive"})
    fig = px.scatter(
        sub,
        x=x_col,
        y=y_col,
        color="PCOS Status",
        opacity=0.82,
        color_discrete_map={"PCOS Negative": "#64748B", "PCOS Positive": LAVENDER},
        title=f"{x_col} vs {y_col} by PCOS Status",
    )
    return apply_dark_plotly_theme(fig, height=380)
