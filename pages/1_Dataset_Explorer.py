"""Page 2: DATASET EXPLORER — Preview, filtering, data types, missing values, and cleaned export."""

import io
import pandas as pd
import plotly.express as px
import streamlit as st

import config
from components.cards import render_disclaimer, render_kpi_card
from components.layout import inject_custom_css, load_csv_report, load_json_report, render_page_header
from components.sidebar import render_sidebar
from src.data_loader import load_cleaned_dataset
from src.eda import VIOLET, PINK, apply_dark_plotly_theme

st.set_page_config(page_title="Dataset Explorer | PCOS INSIGHT", page_icon=":material/table_view:", layout="wide")
inject_custom_css()
render_sidebar(active_key="explorer")

render_page_header(
    "Dataset Explorer",
    "Inspect the cleaned clinical dataset, audit data types, review missing-value and duplicate reports, and export processed files.",
)
render_disclaimer()

df, msg = load_cleaned_dataset()
if df is None:
    st.error(msg)
    st.stop()

summary = load_json_report(config.DATASET_SUMMARY_PATH) or {}
missing_df = load_csv_report(config.MISSING_REPORT_PATH)
dtype_df = load_csv_report(config.DATA_TYPE_REPORT_PATH)
dup_report = load_json_report(config.DUPLICATE_REPORT_PATH) or {}
outlier_df = load_csv_report(config.OUTLIER_REPORT_PATH)
cleaning_log = load_json_report(config.CLEANING_LOG_PATH) or []

# Summary metrics
m1, m2, m3, m4 = st.columns(4)
with m1:
    render_kpi_card("Cleaned Rows", f"{len(df)}", "No records arbitrarily deleted", accent="#8B7CFF")
with m2:
    render_kpi_card("Model Features", f"{summary.get('model_feature_count', 41)}", "IDs & target excluded from ML", accent="#B8A8FF")
with m3:
    render_kpi_card("Exact Duplicates", f"{dup_report.get('exact_duplicate_rows', 0)}", "Verified on full cohort", accent="#5EEAD4")
with m4:
    render_kpi_card("Remaining Missing Cells", f"{int(df.isna().sum().sum())}", "Deferred to CV fold imputation", accent="#D99ACB")

st.markdown("<div style='height:0.7rem'></div>", unsafe_allow_html=True)

tab_preview, tab_schema, tab_quality, tab_logs = st.tabs(
    ["Dataset Preview & Export", "Feature Info & Data Types", "Missing Values & Outliers", "Cleaning Audit Log"]
)

with tab_preview:
    with st.container(border=True):
        st.markdown('<div class="section-title">Search &amp; Filter Cohort (Identifiers Hidden by Default)</div>', unsafe_allow_html=True)
        f1, f2, f3 = st.columns([1.2, 1.2, 1.6])
        with f1:
            target_filter = st.selectbox("PCOS Status Filter", ["All Records", "PCOS Positive (1)", "PCOS Negative (0)"])
        with f2:
            cycle_filter = st.selectbox("Cycle Regularity", ["All", "Regular (Code 2)", "Irregular (Code 4/5)"])
        with f3:
            age_range = st.slider(
                "Age Range (yrs)",
                int(df["Age (yrs)"].min()),
                int(df["Age (yrs)"].max()),
                (int(df["Age (yrs)"].min()), int(df["Age (yrs)"].max())),
            )

        hide_ids = st.checkbox("Hide Patient Identifiers (Sl. No & Patient File No.)", value=True)
        col_search = st.text_input("Filter columns by name (comma-separated, optional)", placeholder="e.g. Age, BMI, AMH, Follicle")

        filtered = df.copy()
        if target_filter == "PCOS Positive (1)":
            filtered = filtered[filtered[config.TARGET_COL] == 1]
        elif target_filter == "PCOS Negative (0)":
            filtered = filtered[filtered[config.TARGET_COL] == 0]

        if cycle_filter == "Regular (Code 2)":
            filtered = filtered[filtered["Cycle(R/I)"] == 2]
        elif cycle_filter == "Irregular (Code 4/5)":
            filtered = filtered[filtered["Cycle(R/I)"].isin([4, 5])]

        filtered = filtered[(filtered["Age (yrs)"] >= age_range[0]) & (filtered["Age (yrs)"] <= age_range[1])]

        display_cols = [c for c in filtered.columns if not (hide_ids and c in config.IDENTIFIER_COLS)]
        if col_search.strip():
            tokens = [t.strip().lower() for t in col_search.split(",") if t.strip()]
            matched = [c for c in display_cols if any(tok in c.lower() for tok in tokens)]
            if matched:
                display_cols = matched

        st.caption(f"Showing {len(filtered)} of {len(df)} records across {len(display_cols)} columns.")
        st.dataframe(filtered[display_cols], use_container_width=True, height=380)

        st.markdown("##### Descriptive Statistics")
        st.dataframe(filtered[display_cols].describe().T.round(3), use_container_width=True, height=260)

        dl1, dl2 = st.columns(2)
        with dl1:
            export_df = df.drop(columns=[c for c in config.IDENTIFIER_COLS if hide_ids and c in df.columns])
            st.download_button(
                "Download Cleaned Dataset (CSV)",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name="pcos_cleaned.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with dl2:
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                export_df.to_excel(writer, sheet_name="Cleaned_Data", index=False)
            st.download_button(
                "Download Cleaned Dataset (Excel .xlsx)",
                data=buf.getvalue(),
                file_name="pcos_cleaned.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

with tab_schema:
    with st.container(border=True):
        st.markdown('<div class="section-title">Feature Definitions &amp; Data Type Audit</div>', unsafe_allow_html=True)
        if dtype_df is not None:
            merged_info = dtype_df.copy()
            merged_info["Description"] = merged_info["column"].map(lambda c: config.FEATURE_DESCRIPTIONS.get(c, ""))
            merged_info["Symptom-Only Track"] = merged_info["column"].map(
                lambda c: "Included" if c in config.SYMPTOM_ONLY_CANDIDATE_COLS else ("Target/ID" if c in config.IDENTIFIER_COLS + [config.TARGET_COL] else "Excluded (Lab/USG)")
            )
            st.dataframe(merged_info, use_container_width=True, height=480)

with tab_quality:
    c_miss, c_out = st.columns(2)
    with c_miss:
        with st.container(border=True):
            st.markdown('<div class="section-title">Missing-Value Analysis</div>', unsafe_allow_html=True)
            if missing_df is not None:
                miss_nonzero = missing_df[missing_df["missing_count"] > 0]
                if not miss_nonzero.empty:
                    fig_m = px.bar(
                        miss_nonzero,
                        x="column",
                        y="missing_count",
                        color_discrete_sequence=[PINK],
                        title="Columns with Missing Values in Cleaned Dataset",
                    )
                    apply_dark_plotly_theme(fig_m, height=280)
                    st.plotly_chart(fig_m, use_container_width=True)
                st.dataframe(missing_df, use_container_width=True, height=320)
    with c_out:
        with st.container(border=True):
            st.markdown('<div class="section-title">Outlier Audit (IQR &amp; Clinical Bounds)</div>', unsafe_allow_html=True)
            if outlier_df is not None:
                st.dataframe(outlier_df, use_container_width=True, height=440)
                st.caption("Outliers are retained and documented rather than auto-deleted to preserve clinical edge cases.")

with tab_logs:
    with st.container(border=True):
        st.markdown('<div class="section-title">Step-by-Step Cleaning &amp; Validation Log</div>', unsafe_allow_html=True)
        st.json(cleaning_log)
