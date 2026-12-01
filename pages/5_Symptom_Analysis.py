"""Page 6: SYMPTOM ANALYSIS — PCA dimensionality reduction & K-Means pattern clustering."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from components.cards import render_disclaimer, render_insight_box, render_kpi_card
from components.layout import inject_custom_css, load_json_report, render_page_header
from components.sidebar import render_sidebar
from src.data_loader import load_cleaned_dataset
from src.eda import LAVENDER, PINK, TEAL, VIOLET, apply_dark_plotly_theme

st.set_page_config(page_title="Symptom Analysis | PCOS INSIGHT", page_icon=":material/hub:", layout="wide")
inject_custom_css()
render_sidebar(active_key="symptoms")

render_page_header(
    "Unsupervised Symptom Pattern Analysis (PCA & K-Means)",
    "Explore latent variance with Principal Component Analysis and discover statistical symptom groupings without using target labels.",
)
render_disclaimer()

pca_res = load_json_report(config.PCA_RESULTS_PATH)
clust_res = load_json_report(config.CLUSTERING_RESULTS_PATH)
df, msg = load_cleaned_dataset()

if pca_res is None or clust_res is None or df is None:
    st.error("Clustering or PCA results not found. Run `python -m src.train_all` first.")
    st.stop()

render_insight_box("Methodological Safeguard", clust_res["disclaimer"], border_color="#D99ACB")
st.markdown("<div style='height:0.7rem'></div>", unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Optimal Clusters (K)", f"{clust_res['optimal_k']}", "Selected via Silhouette + Elbow", accent="#8B7CFF")
with k2:
    best_sil = max(item["silhouette_score"] for item in clust_res["k_evaluation"])
    render_kpi_card("Peak Silhouette Score", f"{best_sil:.4f}", "Evaluated across k = 2..8", accent="#B8A8FF")
with k3:
    render_kpi_card("PC1 + PC2 Variance", f"{pca_res['pc1_pc2_total_variance_pct']}%", f"Across {pca_res['n_features']} standardized inputs", accent="#D99ACB")
with k4:
    top_combo = clust_res["top_symptom_combinations"][0] if clust_res.get("top_symptom_combinations") else {}
    render_kpi_card("Most Common Profile", f"{top_combo.get('count', 0)} pts", str(top_combo.get("combination", ""))[:32], accent="#5EEAD4", small_value=True)

st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

tab_pca, tab_kmeans, tab_combos = st.tabs(
    ["Principal Component Analysis (PCA)", "K-Means Clustering & Profiles", "Symptom Combinations & Findings"]
)

with tab_pca:
    p1, p2 = st.columns([1.35, 1.0])
    with p1:
        with st.container(border=True):
            pca_df = pd.DataFrame(
                {
                    "PC1": pca_res["pc1"],
                    "PC2": pca_res["pc2"],
                    "Cluster": [f"Pattern {c + 1}" for c in clust_res["cluster_labels"]],
                    "PCOS Status (Overlay Only)": df[config.TARGET_COL].map({0: "PCOS Negative", 1: "PCOS Positive"}),
                }
            )
            color_mode = st.radio("Color 2D PCA Projection By:", ["Unsupervised K-Means Cluster", "Actual PCOS Status (Post-Hoc Overlay)"], horizontal=True)
            col_key = "Cluster" if color_mode.startswith("Unsupervised") else "PCOS Status (Overlay Only)"
            fig_pca = px.scatter(
                pca_df,
                x="PC1",
                y="PC2",
                color=col_key,
                opacity=0.82,
                color_discrete_sequence=[VIOLET, PINK, LAVENDER, TEAL],
                title=f"2D PCA Patient Projection (PC1+PC2 = {pca_res['pc1_pc2_total_variance_pct']}% Variance)",
            )
            apply_dark_plotly_theme(fig_pca, height=400)
            st.plotly_chart(fig_pca, use_container_width=True)

    with p2:
        with st.container(border=True):
            n_comp = min(10, len(pca_res["explained_variance_ratio"]))
            var_df = pd.DataFrame(
                {
                    "Component": [f"PC{i+1}" for i in range(n_comp)],
                    "Explained Variance (%)": [v * 100 for v in pca_res["explained_variance_ratio"][:n_comp]],
                    "Cumulative Variance (%)": [v * 100 for v in pca_res["cumulative_variance_ratio"][:n_comp]],
                }
            )
            fig_var = go.Figure()
            fig_var.add_trace(go.Bar(x=var_df["Component"], y=var_df["Explained Variance (%)"], name="Individual %", marker_color=VIOLET))
            fig_var.add_trace(go.Scatter(x=var_df["Component"], y=var_df["Cumulative Variance (%)"], name="Cumulative %", mode="lines+markers", line=dict(color=PINK, width=2.4)))
            fig_var.update_layout(title="PCA Explained Variance (Top 10 Components)", yaxis_title="Variance (%)")
            apply_dark_plotly_theme(fig_var, height=400)
            st.plotly_chart(fig_var, use_container_width=True)

    l1, l2 = st.columns(2)
    with l1:
        with st.container(border=True):
            st.markdown('<div class="section-title">Principal Component 1 — Top Contributing Features</div>', unsafe_allow_html=True)
            ld1 = pd.DataFrame(pca_res["top_pc1_loadings"])
            fig_l1 = px.bar(ld1.iloc[::-1], x="loading", y="feature", orientation="h", color_discrete_sequence=[VIOLET], title="PC1 Loadings (Body Mass & Metabolic Axis)")
            apply_dark_plotly_theme(fig_l1, height=300)
            st.plotly_chart(fig_l1, use_container_width=True)
    with l2:
        with st.container(border=True):
            st.markdown('<div class="section-title">Principal Component 2 — Top Contributing Features</div>', unsafe_allow_html=True)
            ld2 = pd.DataFrame(pca_res["top_pc2_loadings"])
            fig_l2 = px.bar(ld2.iloc[::-1], x="loading", y="feature", orientation="h", color_discrete_sequence=[PINK], title="PC2 Loadings (Ovarian & Endocrine Axis)")
            apply_dark_plotly_theme(fig_l2, height=300)
            st.plotly_chart(fig_l2, use_container_width=True)

with tab_kmeans:
    k_df = pd.DataFrame(clust_res["k_evaluation"])
    e1, e2 = st.columns(2)
    with e1:
        with st.container(border=True):
            fig_elbow = px.line(k_df, x="k", y="inertia", markers=True, title="Elbow Method (Within-Cluster Inertia)", color_discrete_sequence=[VIOLET])
            apply_dark_plotly_theme(fig_elbow, height=320)
            st.plotly_chart(fig_elbow, use_container_width=True)
    with e2:
        with st.container(border=True):
            fig_sil = px.line(k_df, x="k", y="silhouette_score", markers=True, title="Silhouette Score Across k = 2..8", color_discrete_sequence=[PINK])
            apply_dark_plotly_theme(fig_sil, height=320)
            st.plotly_chart(fig_sil, use_container_width=True)

    st.markdown("#### Cluster-Wise Feature Summaries & Symptom Prevalence")
    summaries = clust_res["cluster_summaries"]
    sum_cols = st.columns(len(summaries))
    for col_ui, cs in zip(sum_cols, summaries):
        with col_ui:
            with st.container(border=True):
                st.markdown(f'<div class="section-title">{cs["cluster_label"]} ({cs["patient_count"]} pts, {cs["pct_of_dataset"]}%)</div>', unsafe_allow_html=True)
                if "exploratory_pcos_positive_rate_pct" in cs:
                    st.caption(f"Post-hoc PCOS-positive share (not used to fit clusters): **{cs['exploratory_pcos_positive_rate_pct']}%**")
                mean_df = pd.DataFrame(
                    [{"Feature": k, "Cluster Mean": v} for k, v in cs["mean_features"].items()]
                )
                st.dataframe(mean_df, use_container_width=True, hide_index=True, height=260)

                sym_df = pd.DataFrame(
                    [{"Symptom": config.PLAIN_ENGLISH_LABELS.get(k, k), "Prevalence (%)": v} for k, v in cs["symptom_prevalence_pct"].items()]
                ).sort_values("Prevalence (%)", ascending=False)
                fig_cs = px.bar(sym_df, x="Prevalence (%)", y="Symptom", orientation="h", color_discrete_sequence=[LAVENDER], title=f"{cs['cluster_label']} Symptom Profile")
                apply_dark_plotly_theme(fig_cs, height=280)
                st.plotly_chart(fig_cs, use_container_width=True)

with tab_combos:
    with st.container(border=True):
        st.markdown('<div class="section-title">Most Frequent Symptom Combinations Across the Cohort</div>', unsafe_allow_html=True)
        combo_df = pd.DataFrame(clust_res.get("top_symptom_combinations", []))
        if not combo_df.empty:
            fig_c = px.bar(
                combo_df.iloc[::-1],
                x="count",
                y="combination",
                orientation="h",
                color_discrete_sequence=[VIOLET],
                title="Top Co-Occurring Symptom Combinations",
            )
            apply_dark_plotly_theme(fig_c, height=380)
            st.plotly_chart(fig_c, use_container_width=True)
            st.dataframe(combo_df, use_container_width=True, hide_index=True)
