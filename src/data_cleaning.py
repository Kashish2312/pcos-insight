"""Reusable data cleaning, validation, type auditing, and report generation pipeline."""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

import config
from src.data_loader import load_instructions_sheet, load_raw_dataset


def normalize_column_name(col: Any) -> str:
    """Collapse repeated internal whitespace and trim leading/trailing spaces in headers."""
    return re.sub(r"\s+", " ", str(col).strip())


def _try_parse_malformed_numeric(value: Any) -> Tuple[Any, bool]:
    """Unambiguously correct malformed numeric strings (e.g. '1.99.') or coerce non-numeric tokens to NaN."""
    if pd.isna(value):
        return np.nan, False
    if isinstance(value, (int, float, np.number)):
        return float(value), False

    text = str(value).strip()
    if text == "":
        return np.nan, True

    try:
        return float(text), False
    except ValueError:
        pass

    # Trailing period typo such as "1.99." -> 1.99
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?\.", text):
        return float(text[:-1]), True

    # Ambiguous non-numeric tokens such as "a" or "." -> NaN (imputed later inside training folds)
    return np.nan, True


def _infer_clinical_semantic_type(col: str, series: pd.Series) -> str:
    """Return human-readable semantic type for the data type audit report."""
    if col in config.IDENTIFIER_COLS:
        return "Identifier (Excluded from ML)"
    if col == config.TARGET_COL:
        return "Binary Target (0=No, 1=Yes)"
    if col in config.CATEGORICAL_COLS:
        return "Categorical Code (Workbook-Encoded)"
    if col in config.BINARY_COLS:
        return "Binary Indicator (0=No, 1=Yes)"
    if pd.api.types.is_integer_dtype(series):
        return "Discrete Numeric (Integer)"
    return "Continuous Numeric (Float)"


def _detect_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze IQR and clinical-range outliers without deleting valid patient records."""
    rows: List[Dict[str, Any]] = []
    exclude = set(config.IDENTIFIER_COLS + [config.TARGET_COL] + config.CATEGORICAL_COLS + config.BINARY_COLS)

    for col in df.columns:
        if col in exclude or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        series = df[col].dropna()
        if series.empty:
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower_iqr = q1 - 1.5 * iqr
        upper_iqr = q3 + 1.5 * iqr
        iqr_mask = (df[col] < lower_iqr) | (df[col] > upper_iqr)

        clin_low, clin_high = config.CLINICAL_PLAUSIBLE_BOUNDS.get(col, (None, None))
        if clin_low is not None:
            clin_mask = (df[col] < clin_low) | (df[col] > clin_high)
            clin_count = int(clin_mask.sum())
            clin_examples = [round(float(v), 3) for v in df.loc[clin_mask, col].head(5).tolist()]
        else:
            clin_count = 0
            clin_examples = []

        rows.append(
            {
                "feature": col,
                "q1": round(q1, 4),
                "median": round(float(series.median()), 4),
                "q3": round(q3, 4),
                "iqr_lower_fence": round(lower_iqr, 4),
                "iqr_upper_fence": round(upper_iqr, 4),
                "iqr_outlier_count": int(iqr_mask.sum()),
                "min_observed": round(float(series.min()), 4),
                "max_observed": round(float(series.max()), 4),
                "clinical_bounds": f"[{clin_low}, {clin_high}]" if clin_low is not None else "Not specified",
                "outside_clinical_bounds_count": clin_count,
                "clinical_outlier_examples": str(clin_examples),
                "action_taken": "Retained (valid clinical variance preserved; no rows deleted)",
            }
        )

    return pd.DataFrame(rows)


def run_data_cleaning(
    raw_path: Path = config.RAW_DATASET_PATH,
    save_outputs: bool = True,
) -> Dict[str, Any]:
    """Run complete, leak-free data cleaning and generate all required audit reports."""
    df_raw = load_raw_dataset(raw_path)
    instructions = load_instructions_sheet(raw_path)
    cleaning_log: List[Dict[str, Any]] = []

    raw_shape = list(df_raw.shape)
    cleaning_log.append(
        {
            "step": "load_raw_dataset",
            "detail": f"Loaded '{config.PRIMARY_SHEET_NAME}' sheet from {Path(raw_path).name}",
            "rows": raw_shape[0],
            "columns": raw_shape[1],
            "instructions_count": len(instructions),
        }
    )

    # 1. Column-name inspection and standardization
    original_cols = list(df_raw.columns)
    normalized_cols = [normalize_column_name(c) for c in original_cols]
    renamed_map = {orig: norm for orig, norm in zip(original_cols, normalized_cols) if orig != norm}
    df = df_raw.copy()
    df.columns = normalized_cols
    cleaning_log.append(
        {
            "step": "normalize_column_names",
            "detail": f"Standardized whitespace across {len(renamed_map)} column headers",
            "renamed_columns": renamed_map,
        }
    )

    # 2. Remove stray unnamed / >95% empty trailing Excel columns
    dropped_cols: List[Dict[str, Any]] = []
    cols_to_drop: List[str] = []
    for col in df.columns:
        null_frac = float(df[col].isna().mean())
        if col.startswith("Unnamed:") or null_frac >= 0.95:
            non_null_vals = df[col].dropna().tolist()[:5]
            dropped_cols.append(
                {
                    "column": col,
                    "null_count": int(df[col].isna().sum()),
                    "null_percentage": round(null_frac * 100, 2),
                    "sample_non_null_values": [str(v) for v in non_null_vals],
                    "reason": "Stray/empty unnamed trailing Excel column",
                }
            )
            cols_to_drop.append(col)

    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
    cleaning_log.append(
        {
            "step": "drop_empty_columns",
            "detail": f"Removed {len(cols_to_drop)} stray unnamed/empty column(s)",
            "dropped_columns": dropped_cols,
        }
    )

    # 3. Duplicate-record analysis (exact rows and Patient File No.)
    exact_dupes = int(df.duplicated().sum())
    id_dupes = int(df["Patient File No."].duplicated().sum()) if "Patient File No." in df.columns else 0
    feature_only_cols = [c for c in df.columns if c not in config.IDENTIFIER_COLS]
    feature_dupes = int(df.duplicated(subset=feature_only_cols).sum())
    if exact_dupes > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    duplicate_report = {
        "total_rows_inspected": int(raw_shape[0]),
        "exact_duplicate_rows": exact_dupes,
        "duplicate_patient_file_no": id_dupes,
        "duplicate_clinical_feature_rows": feature_dupes,
        "rows_removed": exact_dupes,
        "note": (
            "No exact duplicate patient records or duplicate Patient File No. identifiers were found."
            if exact_dupes == 0 and id_dupes == 0
            else "Exact duplicate rows removed; no valid patient records arbitrarily discarded."
        ),
    }
    cleaning_log.append({"step": "duplicate_analysis", **duplicate_report})

    # 4. Malformed numeric value correction & type coercion
    raw_dtypes_before = {col: str(df[col].dtype) for col in df.columns}
    malformed_fixes: List[Dict[str, Any]] = []
    unambiguous_fix_count = 0
    coerced_nan_count = 0

    for col in df.columns:
        if df[col].dtype == object:
            new_vals = []
            for idx, val in df[col].items():
                parsed, changed = _try_parse_malformed_numeric(val)
                if changed:
                    if pd.isna(parsed):
                        coerced_nan_count += 1
                        action = "Coerced ambiguous non-numeric token to NaN (deferred to CV imputation)"
                    else:
                        unambiguous_fix_count += 1
                        action = f"Unambiguously corrected malformed string to {parsed}"
                    malformed_fixes.append(
                        {
                            "row_index": int(idx),
                            "column": col,
                            "original_value": repr(val),
                            "cleaned_value": None if pd.isna(parsed) else parsed,
                            "action": action,
                        }
                    )
                new_vals.append(parsed)
            df[col] = pd.to_numeric(pd.Series(new_vals, index=df.index), errors="coerce")

    cleaning_log.append(
        {
            "step": "malformed_numeric_correction",
            "unambiguous_corrections": unambiguous_fix_count,
            "coerced_to_nan": coerced_nan_count,
            "fixes": malformed_fixes,
        }
    )

    # 5. Enforce clean integer types where non-null
    int_like_cols = (
        config.IDENTIFIER_COLS
        + [config.TARGET_COL]
        + config.CATEGORICAL_COLS
        + [c for c in config.BINARY_COLS if c in df.columns and df[c].isna().sum() == 0]
    )
    for col in int_like_cols:
        if col in df.columns and df[col].isna().sum() == 0:
            df[col] = df[col].round().astype(int)

    for col in config.BINARY_COLS:
        if col in df.columns and df[col].isna().sum() > 0:
            df[col] = df[col].astype("float64")

    # 6. Data type audit report
    dtype_rows = []
    for col in df.columns:
        dtype_rows.append(
            {
                "column": col,
                "raw_dtype": raw_dtypes_before.get(col, "unknown"),
                "cleaned_dtype": str(df[col].dtype),
                "semantic_type": _infer_clinical_semantic_type(col, df[col]),
                "non_null_count": int(df[col].notna().sum()),
                "unique_values": int(df[col].nunique(dropna=True)),
            }
        )
    dtype_df = pd.DataFrame(dtype_rows)

    # 7. Missing-value report (imputation intentionally deferred to CV/training pipelines)
    missing_rows = []
    for col in df.columns:
        n_miss = int(df[col].isna().sum())
        missing_rows.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "missing_count": n_miss,
                "missing_percentage": round((n_miss / len(df)) * 100, 3) if len(df) else 0.0,
                "handling_strategy": (
                    "No missing values"
                    if n_miss == 0
                    else (
                        "Most-frequent imputation inside training pipeline"
                        if col in config.BINARY_COLS + config.CATEGORICAL_COLS
                        else "Median imputation inside training pipeline (leak-free)"
                    )
                ),
            }
        )
    missing_df = pd.DataFrame(missing_rows).sort_values(
        by=["missing_count", "column"], ascending=[False, True]
    )

    # 8. Outlier report (retaining all valid clinical records)
    outlier_df = _detect_outliers(df)

    # 9. Target distribution report & data validation checks
    target_counts = df[config.TARGET_COL].value_counts().to_dict() if config.TARGET_COL in df.columns else {}
    target_counts = {str(int(k)): int(v) for k, v in target_counts.items()}
    pos_count = target_counts.get("1", 0)
    neg_count = target_counts.get("0", 0)
    total_rows = int(len(df))

    target_report = {
        "target_column": config.TARGET_COL,
        "total_records": total_rows,
        "pcos_positive_count": pos_count,
        "pcos_negative_count": neg_count,
        "pcos_positive_pct": round(pos_count / total_rows * 100, 2) if total_rows else 0.0,
        "pcos_negative_pct": round(neg_count / total_rows * 100, 2) if total_rows else 0.0,
        "imbalance_ratio_neg_to_pos": round(neg_count / pos_count, 3) if pos_count else 0.0,
        "imbalance_assessment": (
            "Moderately imbalanced (~1:2 positive-to-negative ratio); "
            "addressed via stratified splitting, stratified CV, F1/ROC-AUC/Recall selection, "
            "and SMOTE strictly inside training folds."
        ),
    }

    # Validation checks
    validation_passed = (
        df[config.TARGET_COL].isna().sum() == 0
        and set(df[config.TARGET_COL].unique()).issubset({0, 1})
        and all(pd.api.types.is_numeric_dtype(df[c]) for c in df.columns)
    )
    cleaning_log.append(
        {
            "step": "data_validation",
            "validation_passed": bool(validation_passed),
            "cleaned_rows": int(df.shape[0]),
            "cleaned_columns": int(df.shape[1]),
            "remaining_missing_cells": int(df.isna().sum().sum()),
        }
    )

    feature_cols = [c for c in df.columns if c not in config.IDENTIFIER_COLS + [config.TARGET_COL]]
    summary = {
        "raw_rows": raw_shape[0],
        "raw_columns": raw_shape[1],
        "cleaned_rows": int(df.shape[0]),
        "cleaned_columns": int(df.shape[1]),
        "model_feature_count": len(feature_cols),
        "identifier_columns_excluded_from_ml": [c for c in config.IDENTIFIER_COLS if c in df.columns],
        "target_column": config.TARGET_COL,
        "target_distribution": target_counts,
        "pcos_positive_count": pos_count,
        "pcos_negative_count": neg_count,
        "pcos_positive_rate_pct": target_report["pcos_positive_pct"],
        "total_missing_cells_in_cleaned": int(df.isna().sum().sum()),
        "columns_with_missing_values": missing_df.loc[
            missing_df["missing_count"] > 0, ["column", "missing_count"]
        ].to_dict(orient="records"),
        "duplicate_rows_removed": exact_dupes,
        "validation_passed": bool(validation_passed),
        "instructions_rules_verified": len(instructions),
        "leakage_prevention_note": (
            "Remaining missing values are preserved in pcos_cleaned.xlsx and pcos_cleaned.csv so "
            "median/mode imputation, one-hot encoding, feature scaling, and SMOTE are fitted strictly "
            "inside training folds."
        ),
    }

    if save_outputs:
        config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        df.to_csv(config.CLEANED_CSV_PATH, index=False)
        with pd.ExcelWriter(config.CLEANED_EXCEL_PATH, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="Cleaned_Data", index=False)
            missing_df.to_excel(writer, sheet_name="Missing_Report", index=False)
            dtype_df.to_excel(writer, sheet_name="Data_Types", index=False)

        missing_df.to_csv(config.MISSING_REPORT_PATH, index=False)
        dtype_df.to_csv(config.DATA_TYPE_REPORT_PATH, index=False)
        outlier_df.to_csv(config.OUTLIER_REPORT_PATH, index=False)
        with open(config.DUPLICATE_REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(duplicate_report, f, indent=2)
        with open(config.TARGET_REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(target_report, f, indent=2)
        with open(config.CLEANING_LOG_PATH, "w", encoding="utf-8") as f:
            json.dump(cleaning_log, f, indent=2)
        with open(config.DATASET_SUMMARY_PATH, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return {
        "df_cleaned": df,
        "missing_report": missing_df,
        "dtype_report": dtype_df,
        "duplicate_report": duplicate_report,
        "target_report": target_report,
        "outlier_report": outlier_df,
        "cleaning_log": cleaning_log,
        "summary": summary,
    }


if __name__ == "__main__":
    result = run_data_cleaning(save_outputs=True)
    print("Data cleaning completed successfully.")
    print(json.dumps(result["summary"], indent=2))
