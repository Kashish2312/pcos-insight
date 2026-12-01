"""Risk screening schema, input validation, and real-time inference with SHAP explanations."""

import json
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

import config
from src.data_loader import load_cleaned_dataset
from src.explainability import explain_single_prediction


def get_screening_feature_schema(mode: str = "full") -> Dict[str, Any]:
    """Return UI input schema derived strictly from cleaned cohort statistics."""
    df, msg = load_cleaned_dataset()
    if df is None:
        raise FileNotFoundError(msg)

    if mode == "symptom":
        with open(config.SYMPTOM_VS_FULL_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        features = meta["included_features"]
        model_name = meta["best_symptom_model"]["Model"]
    else:
        with open(config.MODEL_EVAL_DETAILS_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        features = meta["feature_groups"]["all_features"]
        model_name = meta["best_model"]

    schema: List[Dict[str, Any]] = []
    for col in features:
        series = df[col].dropna()
        if col in config.BINARY_COLS:
            default = int(round(float(series.mode().iloc[0]))) if not series.empty else 0
            schema.append(
                {
                    "name": col,
                    "label": config.PLAIN_ENGLISH_LABELS.get(col, col),
                    "kind": "binary",
                    "default": default,
                    "description": config.FEATURE_DESCRIPTIONS.get(col, ""),
                }
            )
        elif col in config.CATEGORICAL_COLS:
            options = sorted([int(v) for v in series.unique()])
            default = int(series.mode().iloc[0]) if not series.empty else options[0]
            labels = config.BLOOD_GROUP_MAP if col == "Blood Group" else config.CYCLE_MAP
            schema.append(
                {
                    "name": col,
                    "label": config.PLAIN_ENGLISH_LABELS.get(col, col),
                    "kind": "categorical",
                    "options": options,
                    "option_labels": {opt: labels.get(opt, f"Code {opt}") for opt in options},
                    "default": default,
                    "description": config.FEATURE_DESCRIPTIONS.get(col, ""),
                }
            )
        else:
            is_int = pd.api.types.is_integer_dtype(df[col])
            min_v = float(series.min())
            max_v = float(series.max())
            med_v = float(series.median())
            ui_min = 0.0 if min_v >= 0 else min_v
            ui_max = max(max_v * 1.25, max_v + 10.0)
            schema.append(
                {
                    "name": col,
                    "label": config.PLAIN_ENGLISH_LABELS.get(col, col),
                    "kind": "int" if is_int else "float",
                    "min": int(np.floor(ui_min)) if is_int else round(ui_min, 2),
                    "max": int(np.ceil(ui_max)) if is_int else round(ui_max, 2),
                    "observed_min": round(min_v, 3),
                    "observed_max": round(max_v, 3),
                    "default": int(round(med_v)) if is_int else round(med_v, 2),
                    "description": config.FEATURE_DESCRIPTIONS.get(col, ""),
                }
            )

    return {"mode": mode, "model_name": model_name, "features": features, "schema": schema}


def validate_screening_inputs(
    inputs: Dict[str, Any],
    schema: List[Dict[str, Any]],
) -> Tuple[bool, List[str]]:
    """Validate user-provided inputs against schema bounds and data types."""
    errors: List[str] = []
    for item in schema:
        name = item["name"]
        if name not in inputs or inputs[name] is None:
            errors.append(f"Missing required value for '{name}'.")
            continue
        val = inputs[name]
        if item["kind"] == "binary":
            if val not in (0, 1, False, True):
                errors.append(f"'{name}' must be 0 (No) or 1 (Yes).")
        elif item["kind"] == "categorical":
            if int(val) not in item["options"]:
                errors.append(f"'{name}' value {val} is outside valid codes {item['options']}.")
        else:
            try:
                num = float(val)
                if np.isnan(num) or np.isinf(num):
                    errors.append(f"'{name}' must be a finite number.")
                elif num < float(item["min"]) or num > float(item["max"]):
                    errors.append(f"'{name}' ({num}) must be within [{item['min']}, {item['max']}].")
            except (TypeError, ValueError):
                errors.append(f"'{name}' must be numeric.")

    if "Height(Cm)" in inputs and float(inputs["Height(Cm)"]) <= 0:
        errors.append("Height(Cm) must be strictly positive.")
    if "Weight (Kg)" in inputs and float(inputs["Weight (Kg)"]) <= 0:
        errors.append("Weight (Kg) must be strictly positive.")

    return len(errors) == 0, errors


def predict_pcos_risk(inputs: Dict[str, Any], mode: str = "full") -> Dict[str, Any]:
    """Validate inputs, run the saved trained model pipeline, and return score + SHAP explanation."""
    schema_info = get_screening_feature_schema(mode=mode)
    is_valid, errors = validate_screening_inputs(inputs, schema_info["schema"])
    if not is_valid:
        raise ValueError("Invalid screening inputs: " + "; ".join(errors))

    model_filename = "best_symptom_model.joblib" if mode == "symptom" else "best_full_model.joblib"
    model_path = config.MODELS_DIR / model_filename
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model file not found at {model_path}.")

    pipeline = joblib.load(model_path)
    features = schema_info["features"]
    input_df = pd.DataFrame({col: [inputs[col]] for col in features})

    pred_class = int(pipeline.predict(input_df)[0])
    if hasattr(pipeline, "predict_proba"):
        prob_pos = float(pipeline.predict_proba(input_df)[0, 1])
    else:
        prob_pos = float(pred_class)

    df, _ = load_cleaned_dataset()
    X_bg = df[features].copy()
    explanation = explain_single_prediction(pipeline, input_df, X_bg)

    if prob_pos >= 0.65:
        risk_band = "Higher Experimental Screening Score"
    elif prob_pos >= 0.35:
        risk_band = "Moderate / Borderline Screening Score"
    else:
        risk_band = "Lower Experimental Screening Score"

    return {
        "mode": mode,
        "model_name": schema_info["model_name"],
        "predicted_class": pred_class,
        "predicted_label": (
            "Elevated PCOS Risk (Screen Positive)"
            if pred_class == 1
            else "Lower PCOS Risk (Screen Negative)"
        ),
        "positive_probability": round(prob_pos, 4),
        "positive_probability_pct": round(prob_pos * 100, 1),
        "risk_band": risk_band,
        "probability_note": (
            "Displayed score is the trained classifier's predict_proba output fitted with SMOTE inside CV folds. "
            "Treat it as a relative screening propensity rather than a calibrated clinical diagnostic probability."
        ),
        "explanation": explanation,
        "disclaimer": config.ACADEMIC_DISCLAIMER,
    }
