# PCOS INSIGHT
**Analyze. Predict. Understand.**

An end-to-end, explainable machine learning research platform for **Polycystic Ovary Syndrome (PCOS) risk screening and symptom pattern analysis**, built with Python, Scikit-learn, Imbalanced-learn, SHAP, Plotly, and Streamlit.

> **Academic & Research Disclaimer:** PCOS INSIGHT is an experimental machine learning project developed strictly for academic research and educational demonstration. It is **NOT** a medically validated diagnostic system and must **NOT** replace consultation, laboratory testing, or diagnosis by a qualified healthcare professional.

---

## Project Architecture

```text
pcos-insight/
├── app.py                        # Page 1: Home Dashboard
├── config.py                     # Paths, schema definitions, clinical bounds & selection criteria
├── requirements.txt              # Python dependencies
├── run_project.bat               # Windows one-click launcher
├── .streamlit/config.toml        # Dark healthcare SaaS theme configuration
├── data/
│   ├── raw/                      # Original untouched Excel workbook (PCOS_data_without_infertility.xlsx)
│   └── processed/                # Cleaned dataset (pcos_cleaned.xlsx & pcos_cleaned.csv)
├── models/                       # Trained pipelines (6 full-feature, 6 symptom-only, PCA, K-Means)
├── src/
│   ├── data_loader.py            # Excel & processed dataset loaders
│   ├── data_cleaning.py          # Cleaning, type audit, duplicate/missing/outlier reports
│   ├── preprocessing.py          # Leak-free ColumnTransformer & preprocessing summary
│   ├── eda.py                    # Interactive Plotly EDA visualizations
│   ├── supervised_models.py      # 6 classifiers, stratified CV, SMOTE-in-fold, calibration
│   ├── symptom_model.py          # Non-invasive 24-feature symptom-only model track
│   ├── clustering.py             # PCA + K-Means clustering (target & IDs excluded)
│   ├── explainability.py         # SHAP attributions & permutation importance
│   ├── prediction.py             # Schema validation & real-time screening inference
│   └── train_all.py              # End-to-end pipeline orchestrator
├── components/                   # Reusable dark SaaS UI components (layout, sidebar, cards, charts)
├── pages/                        # Pages 2–8 of the Streamlit application
├── reports/                      # Generated CSV & JSON evaluation and audit reports
└── tests/                        # Automated pytest unit, integration, and AppTest smoke tests
```

---

## Windows Setup & Execution Guide (VS Code / Command Prompt)

### 1. Python Requirements
- **Python 3.10+** (tested on Python 3.14)
- Windows 10/11 Command Prompt (`cmd.exe`) or PowerShell in VS Code

### 2. Create and Activate Virtual Environment
Open Command Prompt in `pcos-insight\`:
```bat
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install Dependencies
```bat
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Dataset Placement
Ensure `PCOS_data_without_infertility.xlsx` (containing `Instructions` and `Full_new` sheets) is placed inside:
```text
data\raw\PCOS_data_without_infertility.xlsx
```

### 5. Run Data Cleaning & Model Training
To run only data cleaning:
```bat
python -m src.data_cleaning
```
To run the full end-to-end pipeline (cleaning, preprocessing summary, all 6 full-feature models, all 6 symptom-only models, PCA, K-Means, and SHAP global explainability):
```bat
python -m src.train_all
```

### 6. Launch the Web Application
```bat
streamlit run app.py
```
Or simply double-click `run_project.bat` on Windows.

### 7. Run Automated Tests
```bat
pytest -v
```

---

## Troubleshooting

- **Missing Dataset Error**: Confirm `PCOS_data_without_infertility.xlsx` is located at `data\raw\PCOS_data_without_infertility.xlsx` and is not open/locked in Excel during cleaning.
- **Missing Trained Models**: Run `python -m src.train_all` once before starting `streamlit run app.py`.
- **Port Already in Use**: Start Streamlit on another port with `streamlit run app.py --server.port 8502`.
- **SHAP KernelExplainer Speed**: `compute_global_xai_summary()` caches all test-cohort SHAP values into `reports\xai_global_summary.json` so dashboard pages load instantaneously.
