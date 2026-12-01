"""Page 3: DATA ANALYSIS — Interactive Exploratory Data Analysis on the real PCOS cohort."""

import streamlit as st

import config
from components.cards import render_disclaimer, render_kpi_card
from components.layout import inject_custom_css, render_page_header
from components.sidebar import render_sidebar
from src.data_loader import load_cleaned_dataset
from src.eda import (
    compute_eda_overview,
    make_correlation_heatmap,
    make_cycle_bar_chart,
    make_feature_box_violin,
    make_feature_histogram,
    make_scatter_comparison,
    make_symptom_prevalence_chart,
    make_target_correlation_bar,
    make_target_donut_chart,
)

st.set_page_config(page_title="Data Analysis | PCOS INSIGHT", page_icon=":material/monitoring:", layout="wide")
inject_custom_css()
render_sidebar(active_key="analysis")

render_page_header(
    "Exploratory Data Analysis",
    "Interactive cohort distributions, menstrual & clinical symptom patterns, hormonal comparisons, and correlation structure.",
)
render_disclaimer()

df, msg = load_cleaned_dataset()
if df is None:
    st.error(msg)
    st.stop()

overview = compute_eda_overview(df)
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Cohort Size", f"{overview['total_records']}", f"{overview['feature_count']} predictors analyzed", accent="#8B7CFF")
with k2:
    render_kpi_card("PCOS Prevalence", f"{overview['positive_pct']}%", f"{overview['pcos_positive']} positive vs {overview['pcos_negative']} negative", accent="#D99ACB")
with k3:
    render_kpi_card("Median Patient Age", f"{overview['age_median']} yrs", "Across full cohort", accent="#B8A8FF")
with k4:
    render_kpi_card("Median BMI", f"{overview['bmi_median']} kg/m²", "Anthropometric baseline", accent="#5EEAD4")

st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

tab_dist, tab_sym, tab_horm, tab_corr = st.tabs(
    ["Target, Age & BMI", "Menstrual, Symptoms & Lifestyle", "Hormonal & Ultrasound Features", "Correlations & Feature Explorer"]
)

with tab_dist:
    c1, c2 = st.columns([1.0, 1.5])
    with c1:
        with st.container(border=True):
            st.markdown('<div class="section-title">PCOS Class Balance</div>', unsafe_allow_html=True)
            st.plotly_chart(make_target_donut_chart(df, height=340), use_container_width=True)
            st.caption("364 PCOS-negative (67.3%) and 177 PCOS-positive (32.7%) records.")
    with c2:
        with st.container(border=True):
            st.plotly_chart(make_feature_histogram(df, "Age (yrs)", "Age Distribution by PCOS Status"), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        with st.container(border=True):
            st.plotly_chart(make_feature_box_violin(df, "BMI", kind="violin", title="BMI Distribution (Violin Plot)"), use_container_width=True)
    with c4:
        with st.container(border=True):
            st.plotly_chart(make_feature_box_violin(df, "Waist:Hip Ratio", kind="box", title="Waist-to-Hip Ratio by PCOS Status"), use_container_width=True)

with tab_sym:
    c1, c2 = st.columns([1.35, 1.0])
    with c1:
        with st.container(border=True):
            st.plotly_chart(make_symptom_prevalence_chart(df), use_container_width=True)
            st.caption("Notice higher prevalence of weight gain, hirsutism (hair growth), skin darkening, and acne in PCOS-positive records.")
    with c2:
        with st.container(border=True):
            st.plotly_chart(make_cycle_bar_chart(df), use_container_width=True)
            st.plotly_chart(make_feature_box_violin(df, "Cycle length(days)", kind="box", title="Cycle Length (Days) by PCOS Status"), use_container_width=True)

with tab_horm:
    hormone_choices = [c for c in config.DIAGNOSTIC_EXCLUDED_COLS if c in df.columns]
    selected_var = st.selectbox(
        "Select Hormonal / Ultrasound Variable to Inspect",
        hormone_choices,
        index=hormone_choices.index("AMH(ng/mL)") if "AMH(ng/mL)" in hormone_choices else 0,
    )
    h1, h2 = st.columns(2)
    with h1:
        with st.container(border=True):
            st.plotly_chart(make_feature_histogram(df, selected_var), use_container_width=True)
    with h2:
        with st.container(border=True):
            st.plotly_chart(make_feature_box_violin(df, selected_var, kind="box"), use_container_width=True)

    with st.container(border=True):
        st.plotly_chart(make_scatter_comparison(df, "Follicle No. (L)", "Follicle No. (R)"), use_container_width=True)
        st.caption("Antral follicle counts in the left and right ovaries show strong joint separation between PCOS-positive and PCOS-negative cases.")

with tab_corr:
    c_bar, c_heat = st.columns([1.0, 1.35])
    with c_bar:
        with st.container(border=True):
            st.plotly_chart(make_target_correlation_bar(df, top_n=15), use_container_width=True)
    with c_heat:
        with st.container(border=True):
            st.plotly_chart(make_correlation_heatmap(df, top_n=14), use_container_width=True)

    with st.container(border=True):
        st.markdown('<div class="section-title">Custom Bivariate Scatter Comparison</div>', unsafe_allow_html=True)
        num_cols = [c for c in df.columns if c not in config.IDENTIFIER_COLS + [config.TARGET_COL] + config.BINARY_COLS + config.CATEGORICAL_COLS]
        sc1, sc2 = st.columns(2)
        with sc1:
            x_feat = st.selectbox("X-Axis Feature", num_cols, index=num_cols.index("Age (yrs)") if "Age (yrs)" in num_cols else 0)
        with sc2:
            y_feat = st.selectbox("Y-Axis Feature", num_cols, index=num_cols.index("AMH(ng/mL)") if "AMH(ng/mL)" in num_cols else 1)
        st.plotly_chart(make_scatter_comparison(df, x_feat, y_feat), use_container_width=True)
