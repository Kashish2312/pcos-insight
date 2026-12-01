"""Page 8: ABOUT — Project methodology, dataset provenance, algorithms, XAI, limitations, and references."""

import streamlit as st

import config
from components.cards import render_disclaimer, render_insight_box
from components.layout import inject_custom_css, render_page_header
from components.sidebar import render_sidebar

st.set_page_config(page_title="About | PCOS INSIGHT", page_icon=":material/info:", layout="wide")
inject_custom_css()
render_sidebar(active_key="about")

render_page_header(
    "About PCOS INSIGHT",
    "Methodology, historical dataset provenance, leak-free ML architecture, Explainable AI design, limitations, and academic references.",
)
render_disclaimer()

c1, c2 = st.columns(2)
with c1:
    with st.container(border=True):
        st.markdown('<div class="section-title">Project Overview &amp; Objectives</div>', unsafe_allow_html=True)
        st.markdown(
            """
            **PCOS INSIGHT** (*Analyze. Predict. Understand.*) is an academic machine learning research
            platform for Polycystic Ovary Syndrome (PCOS) risk screening and symptom pattern discovery.

            1. **Data Auditing & Cleaning**: Standardizes the 541-record clinical Excel cohort while preserving raw records and documenting every correction.
            2. **Exploratory Data Analysis**: Visualizes class imbalance, anthropometric, menstrual, symptom, hormonal, and ultrasound relationships.
            3. **Supervised Benchmarking**: Evaluates 6 classifiers with stratified 80/20 splitting, 5-fold stratified CV, and SMOTE inside training folds only.
            4. **Symptom-Only Research Track**: Isolates 24 non-invasive features to quantify screening accuracy without lab or ultrasound tests.
            5. **Unsupervised Pattern Discovery**: Applies PCA and K-Means strictly without target labels.
            6. **Explainable AI**: Uses SHAP values and permutation importance for transparent, non-technical explanations.
            """
        )

with c2:
    with st.container(border=True):
        st.markdown('<div class="section-title">Dataset Provenance &amp; Coding Rules</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            - **Source Workbook**: `PCOS_data_without_infertility.xlsx` (`Full_new` and `Instructions` worksheets).
            - **Cohort Scope**: {config.DATASET_PROVENANCE_NOTE}
            - **Target Variable**: `PCOS (Y/N)` (`1` = PCOS-positive, `0` = PCOS-negative; 177 positive / 364 negative).
            - **Instructions Sheet Conventions Followed**:
              - Yes/No symptoms encoded as `1 = Yes`, `0 = No`.
              - Blood Group codes mapped `11–18` (`A+` through `AB-`).
              - Cycle regularity coded (`2 = Regular`, `4 = Irregular`, `5 = Irregular/Other`).
              - Blood pressure separated into systolic and diastolic (`mmHg`).
              - Ambiguous tokens (e.g., `'a'` in `AMH(ng/mL)`) coerced to `NaN` for leak-free fold imputation; unambiguous trailing dot (`'1.99.'`) corrected to `1.99`.
            """
        )

st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

m1, m2 = st.columns(2)
with m1:
    render_insight_box(
        "Algorithms & Model Selection Policy",
        "Compares Logistic Regression, K-Nearest Neighbors, Support Vector Machine, Decision Tree, Random Forest, and Naive Bayes. "
        + config.MODEL_SELECTION_CRITERION,
        border_color="#8B7CFF",
    )
with m2:
    render_insight_box(
        "Explainable AI & Calibration Transparency",
        "Global and local attributions use SHAP (TreeExplainer, LinearExplainer, or KernelExplainer) alongside cross-model permutation importance. "
        "Because SMOTE balances training folds to 50/50, predicted probabilities are evaluated with Brier score and reliability curves and interpreted as relative screening propensities.",
        border_color="#D99ACB",
    )

st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

with st.container(border=True):
    st.markdown('<div class="section-title">Known Limitations &amp; Academic References</div>', unsafe_allow_html=True)
    st.markdown(
        """
        **Key Limitations**
        - **Not Clinically Validated**: Trained on a single historical regional cohort of 541 records; external multi-center validation is required before any clinical use.
        - **Experimental Symptom-Only Track**: Screening without ultrasound or hormonal assays is strictly exploratory and has lower recall/precision than full clinical workups.
        - **Statistical Clusters ≠ Medical Subtypes**: K-Means groupings reflect feature similarity only and are not confirmed clinical PCOS phenotypes.
        - **Probability Calibration**: SMOTE oversampling shifts raw `predict_proba` upward relative to baseline prevalence.

        **Academic References**
        1. Rotterdam ESHRE/ASRM-Sponsored PCOS Consensus Workshop Group (2004). *Revised 2003 consensus on diagnostic criteria and long-term health risks related to polycystic ovary syndrome (PCOS).* Fertility and Sterility, 81(1), 19–25.
        2. Kottarathil, P. (2020). *Polycystic Ovary Syndrome (PCOS) Clinical Dataset (`PCOS_data_without_infertility.xlsx`).* Kaggle Research Repository.
        3. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* Journal of Artificial Intelligence Research, 16, 321–357.
        4. Lundberg, S. M., & Lee, S. I. (2017). *A Unified Approach to Interpreting Model Predictions (SHAP).* Advances in Neural Information Processing Systems (NeurIPS 30).
        5. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12, 2825–2830.
        """
    )
