"""Tests for supervised ML models, symptom-only model, validation, and prediction."""

import json

import joblib
import pandas as pd
import pytest

import config
from src.prediction import get_screening_feature_schema, predict_pcos_risk, validate_screening_inputs
from src.supervised_models import compute_selection_score, slugify_model_name


def test_all_six_full_and_symptom_models_saved():
    expected_models = [
        "Logistic Regression",
        "K-Nearest Neighbors",
        "Support Vector Machine",
        "Decision Tree",
        "Random Forest",
        "Naive Bayes",
    ]
    for name in expected_models:
        slug = slugify_model_name(name)
        assert (config.MODELS_DIR / f"full_{slug}.joblib").is_file()
        assert (config.MODELS_DIR / f"symptom_{slug}.joblib").is_file()

    assert (config.MODELS_DIR / "best_full_model.joblib").is_file()
    assert (config.MODELS_DIR / "best_symptom_model.joblib").is_file()


def test_reports_and_selection_criterion():
    comp = pd.read_csv(config.MODEL_COMPARISON_PATH)
    assert len(comp) == 6
    assert comp.iloc[0]["Selection Score"] >= comp.iloc[-1]["Selection Score"]

    with open(config.SYMPTOM_VS_FULL_PATH, "r", encoding="utf-8") as f:
        sym_meta = json.load(f)
    for diag_col in config.DIAGNOSTIC_EXCLUDED_COLS:
        assert diag_col not in sym_meta["included_features"]

    score = compute_selection_score({"f1_score": 0.85, "roc_auc": 0.95, "recall": 0.88})
    assert round(score, 4) == round(0.45 * 0.85 + 0.30 * 0.95 + 0.25 * 0.88, 4)


def test_prediction_full_and_symptom_modes():
    for mode in ("full", "symptom"):
        schema_info = get_screening_feature_schema(mode=mode)
        defaults = {item["name"]: item["default"] for item in schema_info["schema"]}
        ok, errs = validate_screening_inputs(defaults, schema_info["schema"])
        assert ok and not errs

        pred = predict_pcos_risk(defaults, mode=mode)
        assert pred["predicted_class"] in (0, 1)
        assert 0.0 <= pred["positive_probability"] <= 1.0
        assert not pred["explanation"]["contributions_df"].empty


def test_prediction_rejects_invalid_inputs():
    schema_info = get_screening_feature_schema(mode="symptom")
    bad = {item["name"]: item["default"] for item in schema_info["schema"]}
    bad["Height(Cm)"] = -5
    with pytest.raises(ValueError):
        predict_pcos_risk(bad, mode="symptom")


def test_identifiers_not_in_trained_pipeline_features():
    pipe = joblib.load(config.MODELS_DIR / "best_full_model.joblib")
    prep = pipe.named_steps["preprocessor"]
    cols_in_prep = []
    for _, _, cols in prep.transformers_:
        cols_in_prep.extend(cols)
    for id_col in config.IDENTIFIER_COLS + [config.TARGET_COL]:
        assert id_col not in cols_in_prep
