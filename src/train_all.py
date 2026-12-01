"""End-to-end training & analytics pipeline runner for PCOS INSIGHT."""

from src.clustering import run_unsupervised_analysis
from src.data_cleaning import run_data_cleaning
from src.explainability import compute_global_xai_summary
from src.preprocessing import generate_preprocessing_summary
from src.supervised_models import run_full_model_training
from src.symptom_model import run_symptom_model_training


def main() -> None:
    print("[1/6] Cleaning raw Excel dataset and generating audit reports...")
    clean_res = run_data_cleaning(save_outputs=True)
    summary = clean_res["summary"]
    print(f"      Cleaned shape: {summary['cleaned_rows']} rows x {summary['cleaned_columns']} cols")

    print("[2/6] Generating leak-free feature preprocessing summary...")
    generate_preprocessing_summary(clean_res["df_cleaned"], save_outputs=True)

    print("[3/6] Training and evaluating 6 full-feature supervised ML models...")
    full_res = run_full_model_training(save_artifacts=True)
    print(f"      Best full-feature model: {full_res['best_model_name']}")

    print("[4/6] Training and evaluating separate symptom-only screening models...")
    sym_res = run_symptom_model_training(full_comparison_df=full_res["comparison_df"], save_artifacts=True)
    print(f"      Best symptom-only model: {sym_res['best_model_name']}")

    print("[5/6] Running PCA dimensionality reduction and K-Means clustering...")
    unsup_res = run_unsupervised_analysis(save_artifacts=True)
    print(f"      Optimal K: {unsup_res['clustering_results']['optimal_k']} | PC1+PC2 variance: {unsup_res['pca_results']['pc1_pc2_total_variance_pct']}%")

    print("[6/6] Computing SHAP global explainability & cross-model permutation importance...")
    xai_res = compute_global_xai_summary(save_artifacts=True)
    print(f"      Explainer: {xai_res['explainer_method']}")
    print("All pipelines completed successfully.")


if __name__ == "__main__":
    main()
