"""Page 7: EXPLAINABLE AI — Global SHAP summary, cross-model comparison, and patient-level explanations."""

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split

import config
from components.cards import render_disclaimer, render_insight_box, render_kpi_card
from components.charts import make_shap_contribution_chart
from components.layout import inject_custom_css, load_json_report, render_page_header
from components.sidebar import render_sidebar
from src.data_loader import load_cleaned_dataset
from src.eda import LAVENDER, PINK, VIOLET, apply_dark_plotly_theme
from src.explainability import explain_single_prediction

st.set_page_config(page_title="Explainable AI | PCOS INSIGHT", page_icon=":material/psychology:", layout="wide")
inject_custom_css()
render_sidebar(active_key="xai")

render_page_header(
    "Explainable Artificial Intelligence (SHAP & Permutation Importance)",
    "Understand which clinical and symptom factors drive model decisions globally and for individual held-out patient screenings.",
)
render_disclaimer()

xai = load_json_report(config.XAI_GLOBAL_PATH)
eval_details = load_json_report(config.MODEL_EVAL_DETAILS_PATH)
df, msg = load_cleaned_dataset()

if xai is None or eval_details is None or df is None:
    st.error("XAI summary artifacts not found. Run `python -m src.train_all` first.")
    st.stop()

imp_list = xai["global_shap_importance"]
top1 = imp_list[0] if imp_list else {"friendly_name": "N/A", "mean_abs_shap": 0.0}
top2 = imp_list[1] if len(imp_list) > 1 else {"friendly_name": "N/A", "mean_abs_shap": 0.0}

k1, k2, k3 = st.columns(3)
with k1:
    render_kpi_card("Explained Best Model", xai["best_model"], xai["explainer_method"], accent="#8B7CFF", small_value=True)
with k2:
    render_kpi_card("#1 Global SHAP Driver", top1["friendly_name"], f"Mean |SHAP|: {top1['mean_abs_shap']:.4f}", accent="#D99ACB", small_value=True)
with k3:
    render_kpi_card("#2 Global SHAP Driver", top2["friendly_name"], f"Mean |SHAP|: {top2['mean_abs_shap']:.4f}", accent="#B8A8FF", small_value=True)

st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

tab_global, tab_beeswarm, tab_cross, tab_individual = st.tabs(
    ["Global Feature Importance", "SHAP Summary Plot", "Cross-Model Feature Comparison", "Individual Patient Explanation"]
)

with tab_global:
    with st.container(border=True):
        imp_df = pd.DataFrame(imp_list[:15]).iloc[::-1]
        fig_imp = go.Figure(
            go.Bar(
                x=imp_df["mean_abs_shap"],
                y=imp_df["friendly_name"],
                orientation="h",
                marker_color=VIOLET,
                hovertemplate="%{y}<br>Mean |SHAP|: %{x:.4f}<extra></extra>",
            )
        )
        fig_imp.update_layout(
            title=f"Top 15 Global Predictors — {xai['best_model']} (Mean |SHAP|)",
            xaxis_title="Mean Absolute SHAP Value (Average Impact on Screening Output)",
            yaxis_title="",
        )
        apply_dark_plotly_theme(fig_imp, height=460)
        st.plotly_chart(fig_imp, use_container_width=True)
        st.caption(
            "Features at the top have the largest overall influence on how the model separates PCOS-positive and PCOS-negative cases."
        )

with tab_beeswarm:
    with st.container(border=True):
        st.markdown('<div class="section-title">Interactive SHAP Summary Plot (Held-Out Test Cohort)</div>', unsafe_allow_html=True)
        samples = xai.get("test_shap_samples", [])
        top_feats = xai.get("top_features", [])[:12]
        if samples and top_feats:
            rng = np.random.default_rng(config.RANDOM_STATE)
            bee_rows = []
            for feat_rank, feat in enumerate(reversed(top_feats)):
                vals = [s.get(f"val__{feat}") for s in samples]
                num_vals = np.array([np.nan if v is None else float(v) for v in vals], dtype=float)
                vmin, vmax = np.nanmin(num_vals), np.nanmax(num_vals)
                denom = (vmax - vmin) if (vmax - vmin) > 1e-9 else 1.0
                for s_idx, s in enumerate(samples):
                    raw_v = s.get(f"val__{feat}")
                    norm_v = 0.5 if raw_v is None else (float(raw_v) - vmin) / denom
                    bee_rows.append(
                        {
                            "Feature": config.PLAIN_ENGLISH_LABELS.get(feat, feat),
                            "y_jitter": feat_rank + rng.uniform(-0.22, 0.22),
                            "SHAP Value": s.get(f"shap__{feat}", 0.0),
                            "Normalized Feature Value": norm_v,
                            "Raw Value": raw_v,
                        }
                    )
            bee_df = pd.DataFrame(bee_rows)
            fig_bee = px.scatter(
                bee_df,
                x="SHAP Value",
                y="y_jitter",
                color="Normalized Feature Value",
                color_continuous_scale=[[0.0, "#38BDF8"], [0.5, VIOLET], [1.0, PINK]],
                hover_data={"Feature": True, "Raw Value": True, "y_jitter": False},
                title="SHAP Beeswarm Summary (Positive SHAP = Increases PCOS Score, Pink = Higher Feature Value)",
            )
            fig_bee.update_yaxes(
                tickmode="array",
                tickvals=list(range(len(top_feats))),
                ticktext=[config.PLAIN_ENGLISH_LABELS.get(f, f) for f in reversed(top_feats)],
                title="",
            )
            apply_dark_plotly_theme(fig_bee, height=520)
            st.plotly_chart(fig_bee, use_container_width=True)

with tab_cross:
    with st.container(border=True):
        st.markdown('<div class="section-title">Permutation Importance Comparison Across All 6 Models (F1-Score)</div>', unsafe_allow_html=True)
        perm_by_model = xai.get("permutation_importance_by_model", {})
        if perm_by_model:
            top10_global = [item["feature"] for item in imp_list[:10]]
            heat_rows = []
            for m_name, items in perm_by_model.items():
                score_map = {it["feature"]: it["importance_mean"] for it in items}
                row = {"Model": m_name}
                for f in top10_global:
                    row[config.PLAIN_ENGLISH_LABELS.get(f, f)] = score_map.get(f, 0.0)
                heat_rows.append(row)
            heat_df = pd.DataFrame(heat_rows).set_index("Model")
            fig_cm_imp = px.imshow(
                heat_df.round(4),
                text_auto=".3f",
                color_continuous_scale=[[0.0, "#171923"], [0.5, "#3D3B6E"], [1.0, VIOLET]],
                aspect="auto",
                title="Held-Out Test Permutation Importance (Drop in F1-Score when Shuffled)",
            )
            apply_dark_plotly_theme(fig_cm_imp, height=390)
            fig_cm_imp.update_xaxes(tickangle=30)
            st.plotly_chart(fig_cm_imp, use_container_width=True)

with tab_individual:
    with st.container(border=True):
        st.markdown('<div class="section-title">Explain an Individual Held-Out Test Case</div>', unsafe_allow_html=True)
        feature_cols = eval_details["feature_groups"]["all_features"]
        X = df[feature_cols].copy()
        y = df[config.TARGET_COL].astype(int).copy()
        X_train, X_test, _, y_test = train_test_split(
            X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
        )
        best_pipe = joblib.load(config.MODELS_DIR / "best_full_model.joblib")

        idx_choice = st.selectbox(
            "Select Held-Out Test Patient Record (Row Index)",
            options=list(range(len(X_test))),
            format_func=lambda i: (
                f"Test Case #{i+1} (Dataset Row {X_test.index[i]} | Actual: "
                f"{'PCOS+' if int(y_test.iloc[i]) == 1 else 'PCOS-'})"
            ),
        )
        sample_df = X_test.iloc[[idx_choice]]
        prob = float(best_pipe.predict_proba(sample_df)[0, 1])
        pred = int(best_pipe.predict(sample_df)[0])
        actual = int(y_test.iloc[idx_choice])

        c1, c2, c3 = st.columns(3)
        c1.metric("Model Prediction", "Screen Positive (1)" if pred == 1 else "Screen Negative (0)")
        c2.metric("Screening Score", f"{prob*100:.1f}%")
        c3.metric("Actual Ground Truth", "PCOS Positive (1)" if actual == 1 else "PCOS Negative (0)")

        exp = explain_single_prediction(best_pipe, sample_df, X_train)
        st.plotly_chart(make_shap_contribution_chart(exp["contributions_df"], top_n=12), use_container_width=True)

        ex1, ex2 = st.columns(2)
        with ex1:
            render_insight_box("Key Upward Risk Drivers (+)", "<br>".join(f"• {t}" for t in exp["top_positive_reasons"]) or "None", border_color="#D99ACB")
        with ex2:
            render_insight_box("Key Downward Protective Factors (-)", "<br>".join(f"• {t}" for t in exp["top_negative_reasons"]) or "None", border_color="#8B7CFF")
