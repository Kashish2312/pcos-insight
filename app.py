"""Page 1: HOME — PCOS INSIGHT Executive Healthcare Analytics Dashboard."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from components.cards import render_disclaimer, render_insight_box, render_kpi_card
from components.charts import make_model_comparison_bar
from components.layout import (
    HERO_VISUAL_SVG,
    inject_custom_css,
    load_csv_report,
    load_json_report,
)
from components.sidebar import render_sidebar
from src.data_loader import dataset_exists, get_missing_dataset_message, load_cleaned_dataset
from src.eda import make_target_donut_chart

st.set_page_config(
    page_title="PCOS INSIGHT | Analyze. Predict. Understand.",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()
render_sidebar(active_key="home")

hero_svg_clean = " ".join(HERO_VISUAL_SVG.split())

# B. HERO SECTION
st.html(
    f"""<div class="hero-panel">
<div style="display:flex; align-items:center; justify-content:space-between; gap:2rem; flex-wrap:wrap;">
<div style="flex:1.65; min-width:300px;">
<div class="hero-eyebrow">PCOS INSIGHT &bull; Analyze. Predict. Understand.</div>
<h1 class="hero-headline">Explainable Machine Learning for PCOS Risk Screening &amp; Symptom Pattern Analysis</h1>
<p class="hero-desc">An experimental healthcare analytics workspace combining leak-free supervised machine learning, non-invasive symptom-only screening, unsupervised cluster discovery, and SHAP explainability on a real 541-patient clinical cohort.</p>
</div>
<div style="flex:0.95; min-width:240px; max-width:340px;">{hero_svg_clean}</div>
</div>
</div>"""
)

cta_col1, cta_col2, _ = st.columns([1.2, 1.3, 2.5])
with cta_col1:
    if st.button("Start Risk Assessment", type="primary", use_container_width=True, icon=":material/clinical_notes:"):
        st.switch_page("pages/4_Risk_Screening.py")
with cta_col2:
    if st.button("Explore Model Benchmarks", type="secondary", use_container_width=True, icon=":material/compare_arrows:"):
        st.switch_page("pages/3_Model_Comparison.py")

render_disclaimer()

df, msg = load_cleaned_dataset()
if df is None:
    st.warning("Cleaned Dataset Not Found")
    st.info(get_missing_dataset_message() if not dataset_exists() else msg)
    st.stop()

summary = load_json_report(config.DATASET_SUMMARY_PATH) or {}
eval_details = load_json_report(config.MODEL_EVAL_DETAILS_PATH)
full_comp = load_csv_report(config.MODEL_COMPARISON_PATH)
symptom_vs_full = load_json_report(config.SYMPTOM_VS_FULL_PATH)
xai_summary = load_json_report(config.XAI_GLOBAL_PATH)

total_records = int(summary.get("cleaned_rows", len(df)))
pos_count = int(summary.get("pcos_positive_count", int((df[config.TARGET_COL] == 1).sum())))
neg_count = int(summary.get("pcos_negative_count", int((df[config.TARGET_COL] == 0).sum())))
pos_pct = round(pos_count / total_records * 100, 1) if total_records else 0.0
neg_pct = round(100.0 - pos_pct, 1) if total_records else 0.0
feat_count = int(summary.get("model_feature_count", 41))

best_model_name = eval_details["best_model"] if eval_details else "Pending Training"
best_metrics = eval_details.get("best_model_metrics", {}) if eval_details else {}
best_sub = (
    f"F1: {best_metrics['f1_score']:.3f} | AUC: {best_metrics['roc_auc']:.3f} | Recall: {best_metrics['recall']:.3f}"
    if best_metrics
    else "Run python -m src.train_all"
)

# C. STATISTICS SECTION
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Total Patient Records", f"{total_records}", f"{feat_count} clinical & symptom predictors", accent="#8B7CFF")
with k2:
    render_kpi_card("PCOS-Positive Cases", f"{pos_count}", f"{pos_pct}% of clinical cohort", accent="#D99ACB")
with k3:
    render_kpi_card("PCOS-Negative Cases", f"{neg_count}", f"{neg_pct}% of clinical cohort", accent="#5EEAD4")
with k4:
    render_kpi_card("Best-Performing Model", best_model_name, best_sub, accent="#B8A8FF", small_value=True)

st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

# D. ANALYTICS SECTION
col_donut, col_perf = st.columns([1.0, 1.75])
with col_donut:
    with st.container(border=True):
        st.markdown('<div class="section-title">Cohort Target Distribution</div>', unsafe_allow_html=True)
        fig_donut = make_target_donut_chart(df, height=320)
        st.plotly_chart(fig_donut, use_container_width=True)
        st.caption(
            f"Historical cohort of {total_records} patients ({pos_count} positive, {neg_count} negative). "
            "SMOTE is applied strictly inside CV training folds."
        )

with col_perf:
    with st.container(border=True):
        st.markdown('<div class="section-title">Supervised Model Comparison (Held-Out Test Set)</div>', unsafe_allow_html=True)
        if full_comp is not None and not full_comp.empty:
            fig_perf = make_model_comparison_bar(full_comp, title="")
            fig_perf.update_layout(height=320, margin=dict(l=20, r=16, t=24, b=24))
            st.plotly_chart(fig_perf, use_container_width=True)
            st.caption(config.MODEL_SELECTION_CRITERION)
        else:
            st.info("Run `python -m src.train_all` to populate model evaluation metrics.")

st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

# Important Research Insights & Dataset Summary + Call to Action
col_ins, col_cta = st.columns([1.45, 1.0])
with col_ins:
    with st.container(border=True):
        st.markdown('<div class="section-title">Important Research Insights &amp; Dataset Summary</div>', unsafe_allow_html=True)
        top_xai = (
            ", ".join([item["friendly_name"] for item in xai_summary.get("global_shap_importance", [])[:3]])
            if xai_summary
            else "follicle counts and clinical symptoms"
        )
        sym_best = symptom_vs_full.get("best_symptom_model", {}) if symptom_vs_full else {}
        sym_txt = (
            f"Without blood labs or ultrasound, {sym_best['Model']} achieves {sym_best['ROC-AUC']:.3f} ROC-AUC "
            f"and {sym_best['F1-Score']:.3f} F1-Score using 24 accessible symptom & demographic inputs."
            if sym_best
            else "Symptom-only track evaluates screening performance without laboratory or ultrasound variables."
        )
        full_txt = (
            f"{best_model_name} leads full-feature screening with {best_metrics['roc_auc']:.3f} ROC-AUC, "
            f"{best_metrics['f1_score']:.3f} F1-Score, and {best_metrics['recall']:.3f} Recall."
            if best_metrics
            else "Full-feature models combine clinical measurements, hormones, and ultrasound parameters."
        )

        r1c1, r1c2 = st.columns(2)
        with r1c1:
            render_insight_box("Full-Feature Screening Leader", full_txt, border_color="#8B7CFF")
        with r1c2:
            render_insight_box("Leading SHAP Risk Drivers", f"Global SHAP ranks {top_xai} as the strongest predictors.", border_color="#D99ACB")
        st.markdown("<div style='height:0.55rem'></div>", unsafe_allow_html=True)
        r2c1, r2c2 = st.columns(2)
        with r2c1:
            render_insight_box("Symptom-Only Research Track", sym_txt, border_color="#B8A8FF")
        with r2c2:
            render_insight_box("Data Integrity & Audit", config.DATASET_PROVENANCE_NOTE, border_color="#5EEAD4")

with col_cta:
    with st.container(border=True):
        st.markdown('<div class="section-title">Interactive Patient Risk Screening</div>', unsafe_allow_html=True)
        st.html(
            """<p style="color:#A5A6B5; font-size:0.88rem; line-height:1.55; margin-bottom:0.9rem;">Evaluate an experimental screening profile using either the <strong style="color:#F4F3F8;">Full Clinical Model</strong> (41 predictors including ultrasound &amp; hormones) or the <strong style="color:#F4F3F8;">Symptom-Only Screening Model</strong> (24 non-invasive features), complete with real-time SHAP feature contribution breakdowns.</p>"""
        )
        if st.button("Launch Risk Screening Tool", type="primary", use_container_width=True, key="cta_screen"):
            st.switch_page("pages/4_Risk_Screening.py")
        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
        c_a, c_b = st.columns(2)
        with c_a:
            if st.button("Symptom Clusters", type="secondary", use_container_width=True):
                st.switch_page("pages/5_Symptom_Analysis.py")
        with c_b:
            if st.button("SHAP Explainability", type="secondary", use_container_width=True):
                st.switch_page("pages/6_Explainable_AI.py")