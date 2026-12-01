"""Symptom-only screening model excluding blood/hormone labs and ultrasound variables."""

import json
from typing import Any, Dict, List

import pandas as pd

import config
from src.data_loader import load_cleaned_dataset
from src.supervised_models import train_and_evaluate_suite


def get_symptom_feature_documentation(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Return exact included symptom/demographic features and excluded diagnostic variables."""
    excluded_id_target = set(config.IDENTIFIER_COLS + [config.TARGET_COL])
    all_model_cols = [c for c in df.columns if c not in excluded_id_target]

    included = [c for c in config.SYMPTOM_ONLY_CANDIDATE_COLS if c in all_model_cols]
    excluded_diagnostic = [c for c in all_model_cols if c not in set(included)]
    return {
        "included_features": included,
        "excluded_diagnostic_features": excluded_diagnostic,
    }


def run_symptom_model_training(
    full_comparison_df: pd.DataFrame | None = None,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Train the symptom-only screening suite and document comparison against full-feature models."""
    df, msg = load_cleaned_dataset()
    if df is None:
        raise FileNotFoundError(msg)

    doc = get_symptom_feature_documentation(df)
    symptom_result = train_and_evaluate_suite(
        df=df,
        feature_subset=doc["included_features"],
        prefix="symptom",
        save_artifacts=save_artifacts,
    )

    if full_comparison_df is None and config.MODEL_COMPARISON_PATH.is_file():
        full_comparison_df = pd.read_csv(config.MODEL_COMPARISON_PATH)

    full_best = full_comparison_df.iloc[0].to_dict() if full_comparison_df is not None and not full_comparison_df.empty else None
    symptom_best = symptom_result["comparison_df"].iloc[0].to_dict()

    comparison_summary = {
        "included_features": doc["included_features"],
        "included_count": len(doc["included_features"]),
        "excluded_diagnostic_features": doc["excluded_diagnostic_features"],
        "excluded_count": len(doc["excluded_diagnostic_features"]),
        "rationale": (
            "The symptom-only screening track uses solely non-invasive demographic, anthropometric, "
            "vital-sign, menstrual, lifestyle, and self-reported symptom features. It explicitly excludes "
            "all blood/hormonal laboratory assays (Hb, RBS, I/II beta-HCG, FSH, LH, FSH/LH, TSH, AMH, PRL, "
            "Vit D3, PRG) and transvaginal ultrasound variables (left/right follicle counts, follicle sizes, "
            "endometrial thickness) because those tests are diagnostic or require clinical referral. "
            "Symptom-only screening is an experimental research approach and is NOT a validated early diagnosis method."
        ),
        "best_symptom_model": symptom_best,
        "best_full_model": full_best,
        "all_symptom_models": symptom_result["comparison_df"].to_dict(orient="records"),
        "details": symptom_result["details"],
    }

    if save_artifacts:
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(config.SYMPTOM_VS_FULL_PATH, "w", encoding="utf-8") as f:
            json.dump(comparison_summary, f, indent=2)

    return {**symptom_result, "comparison_summary": comparison_summary}


if __name__ == "__main__":
    out = run_symptom_model_training(save_artifacts=True)
    print(f"Best symptom-only model: {out['best_model_name']}")
    print(out["comparison_df"].to_string(index=False))
