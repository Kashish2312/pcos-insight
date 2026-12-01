"""Page 4: MODEL COMPARISON — 6 Supervised Algorithms, Selection Criteria, Calibration, & Symptom-Only Track."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from components.cards import render_disclaimer, render_insight_box, render_kpi_card
from components.charts import (
    make_calibration_chart,
    make_confusion_matrix_chart,
    make_model_comparison_bar,
    make_roc_curves_chart,
)
from components.layout import inject_custom_css, load_csv_report, load_json_report, render_page_header
from components.sidebar import render_sidebar
from src.eda import LAVENDER, PINK, VIOLET, apply_dark_plotly_theme

st.set_page_config(page_title="Model Comparison | PCOS INSIGHT", page_icon=":material/compare_arrows:", layout="wide")
inject_custom_css()
render_sidebar(active_key="models")

render_page_header(
    "Supervised Model Comparison",
    "Stratified 80/20 evaluation, 5-fold cross-validation with SMOTE strictly inside training folds, ROC/calibration analysis, and symptom-only benchmarking.",
)
render_disclaimer()

full_comp = load_csv_report(config.MODEL_COMPARISON_PATH)
eval_details = load_json_report(config.MODEL_EVAL_DETAILS_PATH)
symptom_comp = load_csv_report(config.SYMPTOM_COMPARISON_PATH)
symptom_vs_full = load_json_report(config.SYMPTOM_VS_FULL_PATH)

if full_comp is None or eval_details is None:
    st.error("Model evaluation artifacts not found. Run `python -m src.train_all` first.")
    st.stop()

best_full = eval_details["best_model"]
best_m = eval_details["best_model_metrics"]
sym_best = symptom_vs_full.get("best_symptom_model", {}) if symptom_vs_full else {}

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Best Full-Feature Model", best_full, f"Selection Score: {best_m['selection_score']:.4f}", accent="#8B7CFF", small_value=True)
with k2:
    render_kpi_card("Full-Feature F1 / Recall", f"{best_m['f1_score']:.3f} / {best_m['recall']:.3f}", f"ROC-AUC: {best_m['roc_auc']:.3f}", accent="#B8A8FF")
with k3:
    render_kpi_card(
        "Best Symptom-Only Model",
        sym_best.get("Model", "N/A"),
        f"F1: {sym_best.get('F1-Score', 0):.3f} | AUC: {sym_best.get('ROC-AUC', 0):.3f}",
        accent="#D99ACB",
        small_value=True,
    )
with k4:
    render_kpi_card("Train / Test Split", f"{eval_details['train_samples']} / {eval_details['test_samples']}", "Stratified 80/20 split, seed=42", accent="#5EEAD4")

st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

tab_full, tab_cm_roc, tab_cal, tab_sym = st.tabs(
    ["Full-Feature Benchmarks (6 Algorithms)", "Confusion Matrices & ROC Curves", "Probability Calibration", "Full-Feature vs Symptom-Only"]
)

with tab_full:
    with st.container(border=True):
        st.markdown('<div class="section-title">Algorithm Ranking &amp; Test Metrics</div>', unsafe_allow_html=True)
        st.dataframe(full_comp, use_container_width=True, hide_index=True)
        st.info(f"**Best-Model Selection Criterion:** {config.MODEL_SELECTION_CRITERION}")

    with st.container(border=True):
        st.plotly_chart(make_model_comparison_bar(full_comp, title="Full-Feature Model Performance Across Metrics"), use_container_width=True)

with tab_cm_roc:
    c_roc, c_cm = st.columns([1.25, 1.0])
    with c_roc:
        with st.container(border=True):
            st.plotly_chart(make_roc_curves_chart(eval_details["models"], title="ROC Curves — Full-Feature Models"), use_container_width=True)
    with c_cm:
        with st.container(border=True):
            selected_model = st.selectbox("Inspect Model Confusion Matrix & Hyperparameters", list(eval_details["models"].keys()))
            m_info = eval_details["models"][selected_model]
            st.plotly_chart(make_confusion_matrix_chart(m_info["confusion_matrix"], selected_model), use_container_width=True)
            st.caption(f"Best CV Parameters: `{m_info['best_params']}`")

    with st.container(border=True):
        st.markdown(f'<div class="section-title">Detailed Classification Report — {selected_model}</div>', unsafe_allow_html=True)
        rep_df = pd.DataFrame(m_info["classification_report"]).T.round(4)
        st.dataframe(rep_df, use_container_width=True)

with tab_cal:
    with st.container(border=True):
        st.plotly_chart(make_calibration_chart(eval_details["models"]), use_container_width=True)
        st.html(
            f"""
            <div class="insight-box" style="border-left-color:#D99ACB; margin-top:0.5rem;">
                <strong>Probability Calibration Assessment &amp; Interpretation</strong>
                <span>{eval_details.get("calibration_note", "")}</span>
            </div>
            """
        )

with tab_sym:
    if symptom_comp is None or symptom_vs_full is None:
        st.warning("Symptom-only model artifacts not found.")
    else:
        render_insight_box(
            "Experimental Research Track Notice",
            symptom_vs_full["rationale"],
            border_color="#D99ACB",
        )
        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

        # Direct comparison chart: Best Full vs Best Symptom-Only
        comp_df = pd.DataFrame(
            [
                {
                    "Track": f"Full-Feature ({best_full})",
                    "Accuracy": best_m["accuracy"],
                    "Precision": best_m["precision"],
                    "Recall": best_m["recall"],
                    "F1-Score": best_m["f1_score"],
                    "ROC-AUC": best_m["roc_auc"],
                },
                {
                    "Track": f"Symptom-Only ({sym_best['Model']})",
                    "Accuracy": sym_best["Accuracy"],
                    "Precision": sym_best["Precision"],
                    "Recall": sym_best["Recall"],
                    "F1-Score": sym_best["F1-Score"],
                    "ROC-AUC": sym_best["ROC-AUC"],
                },
            ]
        )
        fig_vs = go.Figure()
        for metric, color in [("F1-Score", VIOLET), ("ROC-AUC", LAVENDER), ("Recall", PINK), ("Precision", "#5EEAD4")]:
            fig_vs.add_trace(go.Bar(name=metric, x=comp_df["Track"], y=comp_df[metric], marker_color=color))
        fig_vs.update_layout(barmode="group", title="Full-Feature Clinical Model vs Symptom-Only Screening Model", yaxis=dict(range=[0, 1.08]))
        apply_dark_plotly_theme(fig_vs, height=340)

        c1, c2 = st.columns([1.15, 1.0])
        with c1:
            with st.container(border=True):
                st.plotly_chart(fig_vs, use_container_width=True)
        with c2:
            with st.container(border=True):
                st.markdown('<div class="section-title">Symptom-Only Algorithm Benchmarks (24 Features)</div>', unsafe_allow_html=True)
                st.dataframe(symptom_comp, use_container_width=True, hide_index=True)

        f_inc, f_exc = st.columns(2)
        with f_inc:
            with st.container(border=True):
                st.markdown(f'<div class="section-title">Included Symptom &amp; Demographic Features ({symptom_vs_full["included_count"]})</div>', unsafe_allow_html=True)
                st.write(", ".join(symptom_vs_full["included_features"]))
        with f_exc:
            with st.container(border=True):
                st.markdown(f'<div class="section-title">Excluded Lab &amp; Ultrasound Features ({symptom_vs_full["excluded_count"]})</div>', unsafe_allow_html=True)
                st.write(", ".join(symptom_vs_full["excluded_diagnostic_features"]))
