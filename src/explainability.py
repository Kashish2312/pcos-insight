"""Explainable AI (XAI) module using SHAP and permutation importance."""

import json
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

import config
from src.data_loader import load_cleaned_dataset
from src.preprocessing import get_feature_names_from_preprocessor


def _map_transformed_to_original(transformed_names: List[str], original_features: List[str]) -> Dict[int, str]:
    """Map transformed ColumnTransformer output columns back to original input feature names."""
    mapping: Dict[int, str] = {}
    sorted_orig = sorted(original_features, key=len, reverse=True)
    for idx, tname in enumerate(transformed_names):
        matched = tname
        for orig in sorted_orig:
            if tname == orig or tname.startswith(f"{orig}_"):
                matched = orig
                break
        mapping[idx] = matched
    return mapping


def _extract_positive_class_shap(raw_values: Any) -> np.ndarray:
    """Normalize SHAP output across versions/explainers into 2D array (n_samples, n_features)."""
    if isinstance(raw_values, list):
        arr = np.asarray(raw_values[1] if len(raw_values) > 1 else raw_values[0])
    else:
        arr = np.asarray(raw_values)
    if arr.ndim == 3:
        arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    return arr


def _extract_base_value(expected_val: Any) -> float:
    """Normalize SHAP expected_value into a scalar float for the positive class."""
    arr = np.asarray(expected_val).ravel()
    if arr.size >= 2:
        return float(arr[1])
    if arr.size == 1:
        return float(arr[0])
    return 0.5


def compute_shap_values_for_pipeline(
    pipeline: Any,
    X_background: pd.DataFrame,
    X_explain: pd.DataFrame,
) -> Dict[str, Any]:
    """Compute SHAP values on transformed data and aggregate back to original input features."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_bg_trans = np.asarray(preprocessor.transform(X_background), dtype=float)
    X_exp_trans = np.asarray(preprocessor.transform(X_explain), dtype=float)
    trans_names = get_feature_names_from_preprocessor(preprocessor)
    orig_features = list(X_explain.columns)
    col_map = _map_transformed_to_original(trans_names, orig_features)

    cls_name = type(classifier).__name__
    method_used = "SHAP"
    base_value = 0.5

    try:
        if cls_name in {"RandomForestClassifier", "DecisionTreeClassifier"}:
            explainer = shap.TreeExplainer(classifier)
            shap_raw = explainer.shap_values(X_exp_trans)
            shap_mat = _extract_positive_class_shap(shap_raw)
            base_value = _extract_base_value(explainer.expected_value)
            method_used = f"SHAP TreeExplainer ({cls_name})"
        elif cls_name == "LogisticRegression":
            explainer = shap.LinearExplainer(classifier, X_bg_trans)
            shap_raw = explainer.shap_values(X_exp_trans)
            shap_mat = _extract_positive_class_shap(shap_raw)
            base_value = _extract_base_value(explainer.expected_value)
            method_used = "SHAP LinearExplainer (LogisticRegression)"
        else:
            bg_sample = shap.kmeans(X_bg_trans, min(25, len(X_bg_trans)))
            explainer = shap.KernelExplainer(lambda data: classifier.predict_proba(data)[:, 1], bg_sample)
            shap_raw = explainer.shap_values(X_exp_trans, nsamples=100, silent=True)
            shap_mat = _extract_positive_class_shap(shap_raw)
            base_value = _extract_base_value(explainer.expected_value)
            method_used = f"SHAP KernelExplainer ({cls_name})"
    except Exception as exc:
        if hasattr(classifier, "coef_"):
            coef = np.asarray(classifier.coef_).ravel()
            bg_mean = X_bg_trans.mean(axis=0)
            shap_mat = (X_exp_trans - bg_mean) * coef
            method_used = f"Linear Contribution Fallback ({cls_name}: {exc})"
        elif hasattr(classifier, "feature_importances_"):
            imp = np.asarray(classifier.feature_importances_)
            bg_mean = X_bg_trans.mean(axis=0)
            shap_mat = (X_exp_trans - bg_mean) * imp
            method_used = f"Importance-Weighted Deviation Fallback ({cls_name}: {exc})"
        else:
            raise

    agg_df = pd.DataFrame(0.0, index=np.arange(len(X_explain)), columns=orig_features)
    for j in range(shap_mat.shape[1]):
        orig_col = col_map.get(j, trans_names[j] if j < len(trans_names) else f"f_{j}")
        if orig_col in agg_df.columns:
            agg_df[orig_col] += shap_mat[:, j]

    return {
        "shap_df": agg_df,
        "shap_transformed": shap_mat,
        "transformed_feature_names": trans_names,
        "X_explained_transformed": X_exp_trans,
        "base_value": base_value,
        "method_used": method_used,
    }


def _plain_english_factor(feat: str, raw_val: Any, shap_val: float) -> str:
    """Translate a single SHAP contribution into clear non-technical language."""
    friendly = config.PLAIN_ENGLISH_LABELS.get(feat, feat)
    direction = "pushed the screening score higher" if shap_val > 0 else "pushed the screening score lower"
    if raw_val is None or pd.isna(raw_val):
        val_txt = "missing"
    elif feat in config.BINARY_COLS:
        val_txt = "Yes" if int(round(float(raw_val))) == 1 else "No"
    elif feat == "Cycle(R/I)":
        val_txt = config.CYCLE_MAP.get(int(round(float(raw_val))), str(raw_val))
    elif feat == "Blood Group":
        val_txt = config.BLOOD_GROUP_MAP.get(int(round(float(raw_val))), str(raw_val))
    else:
        val_txt = f"{float(raw_val):.2f}"
    return f"{friendly} ({val_txt}) {direction} ({shap_val:+.3f})"


def compute_global_xai_summary(save_artifacts: bool = True) -> Dict[str, Any]:
    """Compute global SHAP summary + cross-model permutation importance for saved full models."""
    df, msg = load_cleaned_dataset()
    if df is None:
        raise FileNotFoundError(msg)

    best_model_path = config.MODELS_DIR / "best_full_model.joblib"
    if not best_model_path.is_file():
        raise FileNotFoundError("Best full model not found. Train models first.")

    with open(config.MODEL_EVAL_DETAILS_PATH, "r", encoding="utf-8") as f:
        eval_details = json.load(f)

    best_model_name = eval_details["best_model"]
    feature_cols = eval_details["feature_groups"]["all_features"]

    X = df[feature_cols].copy()
    y = df[config.TARGET_COL].astype(int).copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )

    best_pipe = joblib.load(best_model_path)
    shap_res = compute_shap_values_for_pipeline(best_pipe, X_train, X_test)
    shap_df = shap_res["shap_df"]

    mean_abs_shap = shap_df.abs().mean(axis=0).sort_values(ascending=False)
    global_importance = [
        {
            "feature": feat,
            "friendly_name": config.PLAIN_ENGLISH_LABELS.get(feat, feat),
            "mean_abs_shap": round(float(val), 5),
        }
        for feat, val in mean_abs_shap.items()
    ]

    top_feats = mean_abs_shap.head(15).index.tolist()
    sample_records = []
    for i in range(len(X_test)):
        row_entry: Dict[str, Any] = {
            "sample_idx": int(X_test.index[i]),
            "actual": int(y_test.iloc[i]),
            "predicted_prob": round(float(best_pipe.predict_proba(X_test.iloc[[i]])[0, 1]), 4),
        }
        for feat in top_feats:
            val = X_test.iloc[i][feat]
            row_entry[f"val__{feat}"] = None if pd.isna(val) else float(val)
            row_entry[f"shap__{feat}"] = round(float(shap_df.iloc[i][feat]), 5)
        sample_records.append(row_entry)

    perm_comparison: Dict[str, List[Dict[str, Any]]] = {}
    for model_name in eval_details["models"].keys():
        slug = "".join(c if c.isalnum() else "_" for c in model_name.lower()).strip("_")
        while "__" in slug:
            slug = slug.replace("__", "_")
        m_path = config.MODELS_DIR / f"full_{slug}.joblib"
        if not m_path.is_file():
            continue
        pipe = joblib.load(m_path)
        perm = permutation_importance(
            pipe, X_test, y_test, scoring="f1", n_repeats=8, random_state=config.RANDOM_STATE, n_jobs=1
        )
        perm_df = pd.DataFrame(
            {"feature": feature_cols, "importance_mean": perm.importances_mean, "importance_std": perm.importances_std}
        ).sort_values("importance_mean", ascending=False)
        perm_comparison[model_name] = [
            {
                "feature": r["feature"],
                "importance_mean": round(float(r["importance_mean"]), 5),
                "importance_std": round(float(r["importance_std"]), 5),
            }
            for _, r in perm_df.head(15).iterrows()
        ]

    summary = {
        "best_model": best_model_name,
        "explainer_method": shap_res["method_used"],
        "base_value": shap_res["base_value"],
        "global_shap_importance": global_importance,
        "top_features": top_feats,
        "test_shap_samples": sample_records,
        "permutation_importance_by_model": perm_comparison,
    }

    if save_artifacts:
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(config.XAI_GLOBAL_PATH, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary


def explain_single_prediction(
    pipeline: Any,
    input_df: pd.DataFrame,
    X_background: pd.DataFrame,
) -> Dict[str, Any]:
    """Explain an individual prediction with SHAP values and plain-English driver sentences."""
    try:
        shap_res = compute_shap_values_for_pipeline(pipeline, X_background, input_df)
        contrib_series = shap_res["shap_df"].iloc[0]
        method = shap_res["method_used"]
        base_val = shap_res["base_value"]
    except Exception as exc:
        base_prob = float(pipeline.predict_proba(input_df)[0, 1])
        contributions: Dict[str, float] = {}
        for col in input_df.columns:
            perturbed = input_df.copy()
            if pd.api.types.is_numeric_dtype(X_background[col]):
                perturbed[col] = X_background[col].median()
            else:
                perturbed[col] = X_background[col].mode().iloc[0]
            ref_prob = float(pipeline.predict_proba(perturbed)[0, 1])
            contributions[col] = base_prob - ref_prob
        contrib_series = pd.Series(contributions)
        method = f"Baseline-Perturbation Fallback ({exc})"
        base_val = float(pipeline.predict_proba(X_background)[:, 1].mean())

    rows = []
    for feat, val in contrib_series.items():
        raw_val = input_df.iloc[0][feat]
        rows.append(
            {
                "Feature": feat,
                "Label": config.PLAIN_ENGLISH_LABELS.get(feat, feat),
                "Input Value": None if pd.isna(raw_val) else round(float(raw_val), 3),
                "Contribution": float(val),
                "Abs Contribution": abs(float(val)),
                "Direction": (
                    "Increases Risk (+)"
                    if val > 1e-6
                    else ("Decreases Risk (-)" if val < -1e-6 else "Neutral (0)")
                ),
                "Plain Explanation": _plain_english_factor(feat, raw_val, float(val)),
            }
        )

    contrib_df = pd.DataFrame(rows).sort_values("Abs Contribution", ascending=False).reset_index(drop=True)
    top_pos = contrib_df[contrib_df["Contribution"] > 1e-6].head(3)["Plain Explanation"].tolist()
    top_neg = contrib_df[contrib_df["Contribution"] < -1e-6].head(3)["Plain Explanation"].tolist()

    return {
        "method": method,
        "base_value": base_val,
        "contributions_df": contrib_df,
        "top_positive_reasons": top_pos,
        "top_negative_reasons": top_neg,
    }


if __name__ == "__main__":
    summary = compute_global_xai_summary(save_artifacts=True)
    print(f"XAI computed with: {summary['explainer_method']}")
    for item in summary["global_shap_importance"][:10]:
        print(f"  {item['feature']}: {item['mean_abs_shap']}")
