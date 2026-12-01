"""Unsupervised learning module: PCA dimensionality reduction & K-Means clustering."""

import json
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from src.data_loader import load_cleaned_dataset


def select_unsupervised_features(df: pd.DataFrame) -> List[str]:
    """Select numeric and symptom features while strictly excluding target and patient identifiers."""
    excluded = set(config.IDENTIFIER_COLS + [config.TARGET_COL] + config.CATEGORICAL_COLS)
    return [c for c in df.columns if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]


def run_unsupervised_analysis(
    k_min: int = 2,
    k_max: int = 8,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Run PCA and K-Means clustering strictly without target labels or identifiers."""
    df, msg = load_cleaned_dataset()
    if df is None:
        raise FileNotFoundError(msg)

    feature_cols = select_unsupervised_features(df)
    X = df[feature_cols].copy()

    prep_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_scaled = prep_pipe.fit_transform(X)

    # A. Principal Component Analysis (PCA)
    pca_full = PCA(random_state=config.RANDOM_STATE)
    pca_scores = pca_full.fit_transform(X_scaled)
    explained_var = pca_full.explained_variance_ratio_
    cum_var = np.cumsum(explained_var)

    loadings_df = pd.DataFrame(
        pca_full.components_[:2].T,
        index=feature_cols,
        columns=["PC1", "PC2"],
    )
    top_pc1 = loadings_df["PC1"].abs().sort_values(ascending=False).head(8).index.tolist()
    top_pc2 = loadings_df["PC2"].abs().sort_values(ascending=False).head(8).index.tolist()

    pca_results = {
        "n_features": len(feature_cols),
        "features_used": feature_cols,
        "explained_variance_ratio": [round(float(v), 5) for v in explained_var],
        "cumulative_variance_ratio": [round(float(v), 5) for v in cum_var],
        "pc1_pc2_total_variance_pct": round(float(cum_var[1] * 100), 2) if len(cum_var) >= 2 else 0.0,
        "top_pc1_loadings": [{"feature": f, "loading": round(float(loadings_df.loc[f, "PC1"]), 4)} for f in top_pc1],
        "top_pc2_loadings": [{"feature": f, "loading": round(float(loadings_df.loc[f, "PC2"]), 4)} for f in top_pc2],
        "pc1": [round(float(v), 5) for v in pca_scores[:, 0]],
        "pc2": [round(float(v), 5) for v in pca_scores[:, 1]],
    }

    # B. K-Means Clustering (Elbow & Silhouette across k_min..k_max)
    k_metrics: List[Dict[str, Any]] = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=config.RANDOM_STATE, n_init=20)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        k_metrics.append({"k": k, "inertia": round(float(km.inertia_), 2), "silhouette_score": round(sil, 4)})

    best_k = int(max(k_metrics, key=lambda item: item["silhouette_score"])["k"])
    final_kmeans = KMeans(n_clusters=best_k, random_state=config.RANDOM_STATE, n_init=20)
    cluster_labels = final_kmeans.fit_predict(X_scaled)

    X_imputed = pd.DataFrame(
        prep_pipe.named_steps["imputer"].transform(X),
        columns=feature_cols,
        index=df.index,
    )
    X_imputed["Cluster"] = cluster_labels

    available_symptoms = [c for c in config.BINARY_COLS if c in X_imputed.columns]
    key_numeric = [
        c
        for c in [
            "Age (yrs)",
            "BMI",
            "Cycle length(days)",
            "Waist:Hip Ratio",
            "AMH(ng/mL)",
            "LH(mIU/mL)",
            "FSH(mIU/mL)",
            "Follicle No. (L)",
            "Follicle No. (R)",
        ]
        if c in X_imputed.columns
    ]

    # Top symptom combinations across cohort and per cluster
    combo_cols = [c for c in ["Weight gain(Y/N)", "hair growth(Y/N)", "Skin darkening (Y/N)", "Hair loss(Y/N)", "Pimples(Y/N)"] if c in X_imputed.columns]

    def _combo_label(row: pd.Series) -> str:
        active = [config.PLAIN_ENGLISH_LABELS.get(c, c).split(" (")[0] for c in combo_cols if round(float(row[c])) == 1]
        return " + ".join(active) if active else "No Recorded Core Symptoms"

    X_imputed["SymptomCombo"] = X_imputed.apply(_combo_label, axis=1)
    top_overall_combos = (
        X_imputed["SymptomCombo"].value_counts().head(8).reset_index().rename(columns={"index": "combination", "SymptomCombo": "combination", "count": "count"})
    )
    # Normalize columns across pandas versions
    top_overall_combos.columns = ["combination", "count"]

    cluster_summaries: List[Dict[str, Any]] = []
    for cl in sorted(X_imputed["Cluster"].unique()):
        sub = X_imputed[X_imputed["Cluster"] == cl]
        top_cl_combos = sub["SymptomCombo"].value_counts().head(3).to_dict()
        entry: Dict[str, Any] = {
            "cluster_id": int(cl),
            "cluster_label": f"Statistical Pattern {int(cl) + 1}",
            "patient_count": int(len(sub)),
            "pct_of_dataset": round(float(len(sub) / len(X_imputed) * 100), 1),
            "mean_features": {c: round(float(sub[c].mean()), 2) for c in key_numeric},
            "symptom_prevalence_pct": {c: round(float(sub[c].mean() * 100), 1) for c in available_symptoms},
            "top_symptom_combinations": [{"combination": str(k), "count": int(v)} for k, v in top_cl_combos.items()],
        }
        if config.TARGET_COL in df.columns:
            pcos_rate = float(df.loc[sub.index, config.TARGET_COL].mean() * 100)
            entry["exploratory_pcos_positive_rate_pct"] = round(pcos_rate, 1)
        cluster_summaries.append(entry)

    clustering_results = {
        "optimal_k": best_k,
        "selection_method": "Maximum Silhouette Score evaluated alongside Elbow Inertia across k=2..8",
        "k_evaluation": k_metrics,
        "cluster_labels": [int(c) for c in cluster_labels],
        "cluster_summaries": cluster_summaries,
        "top_symptom_combinations": top_overall_combos.to_dict(orient="records"),
        "disclaimer": (
            "These clusters represent exploratory statistical feature groupings derived strictly without "
            "PCOS (Y/N) target labels or patient identifiers. Statistical clusters do NOT represent "
            "medically confirmed PCOS subtypes or clinical phenotypes."
        ),
    }

    if save_artifacts:
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({"preprocessor": prep_pipe, "pca": pca_full, "features": feature_cols}, config.MODELS_DIR / "pca_pipeline.joblib")
        joblib.dump({"preprocessor": prep_pipe, "kmeans": final_kmeans, "features": feature_cols}, config.MODELS_DIR / "kmeans_pipeline.joblib")
        with open(config.PCA_RESULTS_PATH, "w", encoding="utf-8") as f:
            json.dump(pca_results, f, indent=2)
        with open(config.CLUSTERING_RESULTS_PATH, "w", encoding="utf-8") as f:
            json.dump(clustering_results, f, indent=2)

    return {
        "pca_results": pca_results,
        "clustering_results": clustering_results,
        "feature_cols": feature_cols,
    }


if __name__ == "__main__":
    res = run_unsupervised_analysis(save_artifacts=True)
    print(f"Optimal K: {res['clustering_results']['optimal_k']}")
    print(f"PC1+PC2 variance: {res['pca_results']['pc1_pc2_total_variance_pct']}%")
