"""Tests for PCA, K-Means clustering (target excluded), and SHAP explainability."""

import json

import config
from src.clustering import select_unsupervised_features
from src.data_loader import load_cleaned_dataset


def test_unsupervised_excludes_target_and_identifiers():
    df, _ = load_cleaned_dataset()
    feats = select_unsupervised_features(df)
    assert config.TARGET_COL not in feats
    for id_col in config.IDENTIFIER_COLS:
        assert id_col not in feats


def test_pca_and_clustering_reports():
    with open(config.PCA_RESULTS_PATH, "r", encoding="utf-8") as f:
        pca = json.load(f)
    assert len(pca["pc1"]) == 541
    assert len(pca["top_pc1_loadings"]) > 0

    with open(config.CLUSTERING_RESULTS_PATH, "r", encoding="utf-8") as f:
        clust = json.load(f)
    assert 2 <= clust["optimal_k"] <= 8
    assert len(clust["cluster_labels"]) == 541
    assert sum(cs["patient_count"] for cs in clust["cluster_summaries"]) == 541


def test_global_xai_summary_report():
    with open(config.XAI_GLOBAL_PATH, "r", encoding="utf-8") as f:
        xai = json.load(f)
    assert len(xai["global_shap_importance"]) == 41
    assert len(xai["permutation_importance_by_model"]) == 6
    assert len(xai["test_shap_samples"]) > 0
