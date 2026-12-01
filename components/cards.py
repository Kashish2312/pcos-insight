"""Reusable KPI cards, insight blocks, and disclaimer panels for PCOS INSIGHT."""

import streamlit as st

import config


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str,
    accent: str = "#8B7CFF",
    small_value: bool = False,
) -> None:
    """Render a sleek dark KPI metric card."""
    val_cls = "kpi-value-sm" if small_value else "kpi-value"
    st.html(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">{label}</span>
                <span class="kpi-dot" style="background:{accent};"></span>
            </div>
            <div class="{val_cls}">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
    )


def render_insight_box(title: str, body: str, border_color: str = "#8B7CFF") -> None:
    """Render a structured research insight card."""
    st.html(
        f"""
        <div class="insight-box" style="border-left-color:{border_color};">
            <strong>{title}</strong>
            <span>{body}</span>
        </div>
        """,
    )


def render_disclaimer(text: str = config.ACADEMIC_DISCLAIMER) -> None:
    """Render the mandatory academic non-diagnostic disclaimer banner."""
    clean = text.replace("Academic & Research Disclaimer:", "").replace(
        "Academic &amp; Research Disclaimer:", ""
    ).strip()
    st.html(
        f"""
        <div class="disclaimer-banner">
            <strong>Academic &amp; Clinical Disclaimer:</strong> {clean}
        </div>
        """,
    )
