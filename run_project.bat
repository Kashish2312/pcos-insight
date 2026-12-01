@echo off
title PCOS INSIGHT - Launching Healthcare Analytics Platform
cd /d "%~dp0"

echo ============================================================
echo   PCOS INSIGHT: Analyze. Predict. Understand.
echo ============================================================

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
)

if not exist "models\best_full_model.joblib" (
    echo [1/2] Running data cleaning, ML training, PCA/K-Means, and SHAP pipeline...
    python -m src.train_all
    if errorlevel 1 (
        echo [ERROR] Pipeline execution failed. Check Python dependencies.
        pause
        exit /b 1
    )
) else (
    echo [1/2] Trained models and reports detected. Skipping re-training.
)

echo [2/2] Starting PCOS INSIGHT Streamlit dashboard...
streamlit run app.py
pause
