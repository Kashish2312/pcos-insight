"""Page 5: RISK SCREENING — Patient assessment interface with Full & Symptom-Only ML + SHAP explanations."""

import plotly.graph_objects as go
import streamlit as st

import config
from components.cards import render_disclaimer, render_insight_box
from components.charts import make_shap_contribution_chart
from components.layout import inject_custom_css, render_page_header
from components.sidebar import render_sidebar
from src.eda import LAVENDER, PINK, VIOLET, apply_dark_plotly_theme
from src.prediction import get_screening_feature_schema, predict_pcos_risk

st.set_page_config(page_title="Risk Screening | PCOS INSIGHT", page_icon=":material/clinical_notes:", layout="wide")
inject_custom_css()
render_sidebar(active_key="screening")

render_page_header(
    "PCOS Risk Screening Interface",
    "Evaluate experimental PCOS screening risk using the trained machine learning pipeline with real-time SHAP feature explanations.",
)
render_disclaimer()

with st.container(border=True):
    st.markdown('<div class="section-title">Select Screening Mode</div>', unsafe_allow_html=True)
    mode_choice = st.radio(
        "Choose input track",
        options=["Full Clinical Screening (41 Features)", "Symptom-Only Screening (24 Non-Invasive Features)"],
        horizontal=True,
        label_visibility="collapsed",
    )
    mode = "symptom" if mode_choice.startswith("Symptom-Only") else "full"
    if mode == "symptom":
        st.caption(
            "Symptom-Only Track excludes all blood/hormone labs and ultrasound variables. "
            "It is an experimental research model and NOT a validated early diagnosis method."
        )
    else:
        st.caption(
            "Full Clinical Track uses demographic, menstrual, physical/symptom, hormonal assay, and ultrasound measurements."
        )

try:
    schema_info = get_screening_feature_schema(mode=mode)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

schema_by_name = {item["name"]: item for item in schema_info["schema"]}


def _render_control(item: dict, key_prefix: str):
    """Render an appropriate Streamlit input control with validation bounds and tooltip."""
    name = item["name"]
    label = f"{item['label']} ({name})" if item["label"] != name else name
    help_txt = item["description"]
    wkey = f"{key_prefix}__{name}"

    if item["kind"] == "binary":
        choice = st.selectbox(
            label,
            options=[0, 1],
            index=1 if item["default"] == 1 else 0,
            format_func=lambda v: "Yes (1)" if v == 1 else "No (0)",
            help=help_txt,
            key=wkey,
        )
        return int(choice)

    if item["kind"] == "categorical":
        options = item["options"]
        default_idx = options.index(item["default"]) if item["default"] in options else 0
        choice = st.selectbox(
            label,
            options=options,
            index=default_idx,
            format_func=lambda v: item["option_labels"].get(v, str(v)),
            help=help_txt,
            key=wkey,
        )
        return int(choice)

    if item["kind"] == "int":
        return int(
            st.number_input(
                label,
                min_value=int(item["min"]),
                max_value=int(item["max"]),
                value=int(item["default"]),
                step=1,
                help=f"{help_txt} Observed cohort range: [{item['observed_min']}, {item['observed_max']}].",
                key=wkey,
            )
        )

    return float(
        st.number_input(
            label,
            min_value=float(item["min"]),
            max_value=float(item["max"]),
            value=float(item["default"]),
            step=0.1,
            format="%.2f",
            help=f"{help_txt} Observed cohort range: [{item['observed_min']}, {item['observed_max']}].",
            key=wkey,
        )
    )


user_inputs = {}
with st.form(key=f"screening_form_{mode}"):
    for group_title, group_cols in config.FEATURE_GROUPS_UI.items():
        active_cols = [c for c in group_cols if c in schema_by_name]
        if not active_cols:
            continue

        expanded = group_title in {"Demographic & Vital Signs", "Menstrual & Reproductive History", "Physical, Symptoms & Lifestyle"}
        with st.expander(f"{group_title} ({len(active_cols)} fields)", expanded=expanded):
            cols_ui = st.columns(3)
            for idx, col_name in enumerate(active_cols):
                with cols_ui[idx % 3]:
                    user_inputs[col_name] = _render_control(schema_by_name[col_name], key_prefix=mode)

    # Catch any feature not covered in FEATURE_GROUPS_UI
    remaining = [c for c in schema_info["features"] if c not in user_inputs]
    if remaining:
        with st.expander(f"Additional Clinical Variables ({len(remaining)} fields)", expanded=False):
            cols_ui = st.columns(3)
            for idx, col_name in enumerate(remaining):
                with cols_ui[idx % 3]:
                    user_inputs[col_name] = _render_control(schema_by_name[col_name], key_prefix=mode)

    submitted = st.form_submit_button("Run Screening Prediction & SHAP Explanation", type="primary", use_container_width=True)

if submitted:
    try:
        result = predict_pcos_risk(user_inputs, mode=mode)
    except Exception as exc:
        st.error(f"Validation or prediction error: {exc}")
        st.stop()

    is_pos = result["predicted_class"] == 1
    card_cls = "result-card-pos" if is_pos else "result-card-neg"
    badge_color = "#D99ACB" if is_pos else "#8B7CFF"

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    r_left, r_right = st.columns([1.05, 1.35])

    with r_left:
        st.html(
            f"""
            <div class="{card_cls}">
                <div style="font-size:0.75rem; font-weight:700; letter-spacing:0.08em; text-transform:uppercase; color:{badge_color}; margin-bottom:0.35rem;">
                    Experimental Screening Output &bull; {result['model_name']}
                </div>
                <h2 style="margin:0 0 0.45rem 0; font-size:1.45rem; color:#F4F3F8;">{result['predicted_label']}</h2>
                <div style="font-size:0.9rem; color:#CFCAD6; margin-bottom:0.85rem;">
                    Screening Propensity Score: <strong style="color:#F4F3F8; font-size:1.15rem;">{result['positive_probability_pct']}%</strong>
                    &nbsp;&bull;&nbsp; {result['risk_band']}
                </div>
                <div style="font-size:0.79rem; color:#A5A6B5; line-height:1.5;">
                    {result['probability_note']}
                </div>
            </div>
            """
        )

        # Gauge indicator
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=result["positive_probability_pct"],
                number={"suffix": "%", "font": {"color": "#F4F3F8", "size": 30}},
                title={"text": "Model Screening Propensity", "font": {"color": "#A5A6B5", "size": 13}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#A5A6B5"},
                    "bar": {"color": PINK if is_pos else VIOLET},
                    "bgcolor": "#171923",
                    "borderwidth": 1,
                    "bordercolor": "rgba(184,168,255,0.2)",
                    "steps": [
                        {"range": [0, 35], "color": "rgba(94, 234, 212, 0.12)"},
                        {"range": [35, 65], "color": "rgba(139, 124, 255, 0.15)"},
                        {"range": [65, 100], "color": "rgba(217, 154, 203, 0.18)"},
                    ],
                },
            )
        )
        apply_dark_plotly_theme(fig_gauge, height=235)
        fig_gauge.update_layout(margin=dict(l=20, r=20, t=42, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with r_right:
        exp = result["explanation"]
        with st.container(border=True):
            st.markdown(f'<div class="section-title">SHAP Feature Contributions ({exp["method"]})</div>', unsafe_allow_html=True)
            fig_shap = make_shap_contribution_chart(exp["contributions_df"], top_n=12, title="Top Factors Driving This Prediction")
            st.plotly_chart(fig_shap, use_container_width=True)

    # Plain-English narrative & full table
    p1, p2 = st.columns(2)
    with p1:
        pos_txt = "<br>".join(f"• {line}" for line in exp["top_positive_reasons"]) or "No strong upward risk drivers observed."
        render_insight_box("Factors Pushing Screening Score Higher (+)", pos_txt, border_color="#D99ACB")
    with p2:
        neg_txt = "<br>".join(f"• {line}" for line in exp["top_negative_reasons"]) or "No strong downward protective factors observed."
        render_insight_box("Factors Pushing Screening Score Lower (-)", neg_txt, border_color="#8B7CFF")

    with st.expander("View Complete Feature Contribution Breakdown"):
        st.dataframe(exp["contributions_df"], use_container_width=True, hide_index=True)

    render_disclaimer(result["disclaimer"])
