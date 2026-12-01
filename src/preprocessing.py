"""Leak-free scikit-learn preprocessing pipelines and feature preprocessing summaries."""

import json
from typing import Any, Dict, List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config


def get_feature_groups(
    df: pd.DataFrame,
    feature_subset: List[str] | None = None,
) -> Dict[str, List[str]]:
    """Determine numeric, binary, and categorical feature lists excluding identifiers and target."""
    excluded = set(config.IDENTIFIER_COLS + [config.TARGET_COL])
    candidate_cols = [c for c in df.columns if c not in excluded]
    if feature_subset is not None:
        subset_set = set(feature_subset)
        candidate_cols = [c for c in candidate_cols if c in subset_set]

    categorical_cols = [c for c in config.CATEGORICAL_COLS if c in candidate_cols]
    binary_cols = [c for c in config.BINARY_COLS if c in candidate_cols]
    numeric_cols = [
        c
        for c in candidate_cols
        if c not in set(categorical_cols + binary_cols)
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    return {
        "all_features": numeric_cols + binary_cols + categorical_cols,
        "numeric_features": numeric_cols,
        "binary_features": binary_cols,
        "categorical_features": categorical_cols,
    }


def build_preprocessor(
    numeric_features: List[str],
    binary_features: List[str],
    categorical_features: List[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Create a ColumnTransformer fitted exclusively inside training folds."""
    numeric_steps: List[Tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_transformer = Pipeline(steps=numeric_steps)

    binary_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    transformers = []
    if numeric_features:
        transformers.append(("num", numeric_transformer, numeric_features))
    if binary_features:
        transformers.append(("bin", binary_transformer, binary_features))
    if categorical_features:
        transformers.append(("cat", categorical_transformer, categorical_features))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_feature_names_from_preprocessor(preprocessor: ColumnTransformer) -> List[str]:
    """Extract output column names from a fitted ColumnTransformer."""
    try:
        return [str(n) for n in preprocessor.get_feature_names_out()]
    except Exception:
        names: List[str] = []
        for _, _, cols in preprocessor.transformers_:
            names.extend([str(c) for c in cols])
        return names


def generate_preprocessing_summary(
    df: pd.DataFrame,
    save_outputs: bool = True,
) -> Dict[str, Any]:
    """Document full-feature and symptom-only preprocessing rules and leakage safeguards."""
    full_groups = get_feature_groups(df)
    symptom_groups = get_feature_groups(df, feature_subset=config.SYMPTOM_ONLY_CANDIDATE_COLS)

    summary = {
        "excluded_identifiers": [c for c in config.IDENTIFIER_COLS if c in df.columns],
        "target_variable": config.TARGET_COL,
        "full_feature_track": {
            "total_input_features": len(full_groups["all_features"]),
            "numeric_count": len(full_groups["numeric_features"]),
            "binary_count": len(full_groups["binary_features"]),
            "categorical_count": len(full_groups["categorical_features"]),
            **full_groups,
        },
        "symptom_only_track": {
            "total_input_features": len(symptom_groups["all_features"]),
            "numeric_count": len(symptom_groups["numeric_features"]),
            "binary_count": len(symptom_groups["binary_features"]),
            "categorical_count": len(symptom_groups["categorical_features"]),
            **symptom_groups,
        },
        "transformations": {
            "numeric": "SimpleImputer(strategy='median') -> StandardScaler() for linear/distance/SVM/NB models; unscaled median-imputed for tree models",
            "binary": "SimpleImputer(strategy='most_frequent'), preserved as 0/1",
            "categorical": "SimpleImputer(strategy='most_frequent') -> OneHotEncoder(handle_unknown='ignore')",
            "resampling": "SMOTE(random_state=42) placed strictly inside imblearn.pipeline.Pipeline training folds; never applied to test data",
        },
        "leakage_safeguards": [
            "Stratified train/test split (80/20, random_state=42) before any imputation, scaling, encoding, or SMOTE.",
            "All transformers are fitted only on X_train / CV training folds.",
            "Serial numbers and Patient File No. are strictly dropped from feature matrices.",
        ],
    }

    if save_outputs:
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(config.PREPROCESSING_SUMMARY_PATH, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary
