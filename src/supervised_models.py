"""Supervised ML training, stratified CV, SMOTE-in-fold, calibration & evaluation."""

import json
import re
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import config
from src.data_loader import load_cleaned_dataset
from src.preprocessing import build_preprocessor, get_feature_groups


def slugify_model_name(name: str) -> str:
    """Convert display model name into a safe lowercase filename slug."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def compute_selection_score(metrics: Dict[str, float]) -> float:
    """Compute documented screening selection score balancing F1, ROC-AUC, and Recall."""
    return (
        0.45 * float(metrics["f1_score"])
        + 0.30 * float(metrics["roc_auc"])
        + 0.25 * float(metrics["recall"])
    )


def get_model_specs() -> Dict[str, Dict[str, Any]]:
    """Return the six required algorithms and practical GridSearchCV hyperparameter grids."""
    seed = config.RANDOM_STATE
    return {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=2000, random_state=seed),
            "scale_numeric": True,
            "param_grid": {"classifier__C": [0.1, 1.0, 10.0]},
        },
        "K-Nearest Neighbors": {
            "estimator": KNeighborsClassifier(),
            "scale_numeric": True,
            "param_grid": {
                "classifier__n_neighbors": [5, 7, 11, 15],
                "classifier__weights": ["uniform", "distance"],
            },
        },
        "Support Vector Machine": {
            "estimator": SVC(probability=True, random_state=seed),
            "scale_numeric": True,
            "param_grid": {
                "classifier__C": [0.5, 1.0, 5.0],
                "classifier__kernel": ["rbf", "linear"],
                "classifier__gamma": ["scale"],
            },
        },
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(random_state=seed),
            "scale_numeric": False,
            "param_grid": {
                "classifier__max_depth": [3, 5, 7, None],
                "classifier__min_samples_split": [2, 5, 10],
            },
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(random_state=seed, n_jobs=1),
            "scale_numeric": False,
            "param_grid": {
                "classifier__n_estimators": [150, 300],
                "classifier__max_depth": [6, 10, None],
                "classifier__min_samples_leaf": [1, 3],
            },
        },
        "Naive Bayes": {
            "estimator": GaussianNB(),
            "scale_numeric": True,
            "param_grid": {"classifier__var_smoothing": [1e-9, 1e-7, 1e-5]},
        },
    }


def train_and_evaluate_suite(
    df: pd.DataFrame,
    feature_subset: Optional[List[str]] = None,
    prefix: str = "full",
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Train all six models with SMOTE strictly inside training folds and evaluate on held-out test set."""
    if config.TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{config.TARGET_COL}' not found in dataset.")

    groups = get_feature_groups(df, feature_subset=feature_subset)
    feature_cols = groups["all_features"]
    if not feature_cols:
        raise ValueError("No valid feature columns available for training.")

    X = df[feature_cols].copy()
    y = df[config.TARGET_COL].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )

    cv = StratifiedKFold(
        n_splits=config.CV_FOLDS,
        shuffle=True,
        random_state=config.RANDOM_STATE,
    )

    model_specs = get_model_specs()
    comparison_rows: List[Dict[str, Any]] = []
    details: Dict[str, Any] = {
        "suite": prefix,
        "random_state": config.RANDOM_STATE,
        "test_size": config.TEST_SIZE,
        "cv_folds": config.CV_FOLDS,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_positive": int(y_train.sum()),
        "train_negative": int((y_train == 0).sum()),
        "test_positive": int(y_test.sum()),
        "test_negative": int((y_test == 0).sum()),
        "smote_policy": "SMOTE(random_state=42) fitted strictly inside training folds via imbalanced-learn Pipeline; never applied to test data.",
        "feature_groups": groups,
        "selection_criterion": config.MODEL_SELECTION_CRITERION,
        "models": {},
    }

    trained_pipelines: Dict[str, Any] = {}
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    for model_name, spec in model_specs.items():
        preprocessor = build_preprocessor(
            numeric_features=groups["numeric_features"],
            binary_features=groups["binary_features"],
            categorical_features=groups["categorical_features"],
            scale_numeric=spec["scale_numeric"],
        )

        pipeline = ImbPipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=config.RANDOM_STATE)),
                ("classifier", spec["estimator"]),
            ]
        )

        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=spec["param_grid"],
            scoring="f1",
            cv=cv,
            n_jobs=1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        best_pipe = grid.best_estimator_
        trained_pipelines[model_name] = best_pipe

        y_pred = best_pipe.predict(X_test)
        if hasattr(best_pipe, "predict_proba"):
            y_prob = best_pipe.predict_proba(X_test)[:, 1]
        elif hasattr(best_pipe, "decision_function"):
            raw_scores = best_pipe.decision_function(X_test)
            y_prob = 1.0 / (1.0 + np.exp(-raw_scores))
        else:
            y_prob = y_pred.astype(float)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        auc = float(roc_auc_score(y_test, y_prob))
        brier = float(brier_score_loss(y_test, y_prob))
        cm = confusion_matrix(y_test, y_pred).tolist()
        clf_report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=5, strategy="quantile")

        sel_score = compute_selection_score({"f1_score": f1, "roc_auc": auc, "recall": rec})

        row = {
            "Model": model_name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(auc, 4),
            "Brier Score": round(brier, 4),
            "CV Mean F1": round(float(grid.best_score_), 4),
            "Selection Score": round(sel_score, 4),
        }
        comparison_rows.append(row)

        details["models"][model_name] = {
            "metrics": {
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1,
                "roc_auc": auc,
                "brier_score": brier,
                "cv_mean_f1": float(grid.best_score_),
                "selection_score": float(sel_score),
            },
            "best_params": {k: str(v) for k, v in grid.best_params_.items()},
            "confusion_matrix": cm,
            "classification_report": clf_report,
            "roc_curve": {
                "fpr": [round(float(x), 5) for x in fpr],
                "tpr": [round(float(x), 5) for x in tpr],
            },
            "calibration_curve": {
                "mean_predicted_prob": [round(float(x), 5) for x in prob_pred],
                "fraction_of_positives": [round(float(x), 5) for x in prob_true],
            },
        }

        if save_artifacts:
            slug = slugify_model_name(model_name)
            joblib.dump(best_pipe, config.MODELS_DIR / f"{prefix}_{slug}.joblib")

    comparison_df = (
        pd.DataFrame(comparison_rows)
        .sort_values(by=["Selection Score", "F1-Score", "ROC-AUC"], ascending=[False, False, False])
        .reset_index(drop=True)
    )
    comparison_df.insert(0, "Rank", range(1, len(comparison_df) + 1))

    best_model_name = str(comparison_df.iloc[0]["Model"])
    best_pipeline = trained_pipelines[best_model_name]
    details["best_model"] = best_model_name
    details["best_model_metrics"] = details["models"][best_model_name]["metrics"]
    details["calibration_note"] = (
        "Because SMOTE balances the training folds to 50/50 while the natural cohort prevalence is ~32.7%, "
        "raw predict_proba values may shift upward relative to population prevalence. Brier scores and reliability "
        "curves are computed on the unresampled held-out test set so users can interpret scores as relative "
        "screening propensity rather than calibrated clinical diagnostic risk."
    )

    if save_artifacts:
        joblib.dump(best_pipeline, config.MODELS_DIR / f"best_{prefix}_model.joblib")
        if prefix == "full":
            comparison_df.to_csv(config.MODEL_COMPARISON_PATH, index=False)
            with open(config.MODEL_EVAL_DETAILS_PATH, "w", encoding="utf-8") as f:
                json.dump(details, f, indent=2)
        elif prefix == "symptom":
            comparison_df.to_csv(config.SYMPTOM_COMPARISON_PATH, index=False)

    return {
        "comparison_df": comparison_df,
        "details": details,
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "trained_pipelines": trained_pipelines,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


def run_full_model_training(save_artifacts: bool = True) -> Dict[str, Any]:
    """Load cleaned dataset and train the full-feature supervised ML suite."""
    df, msg = load_cleaned_dataset()
    if df is None:
        raise FileNotFoundError(msg)
    return train_and_evaluate_suite(
        df=df,
        feature_subset=None,
        prefix="full",
        save_artifacts=save_artifacts,
    )


if __name__ == "__main__":
    out = run_full_model_training(save_artifacts=True)
    print(f"Best full-feature model: {out['best_model_name']}")
    print(out["comparison_df"].to_string(index=False))
