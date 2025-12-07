#src/train_lda.py

from pathlib import Path
from data.data_pipeline import load_data
from models.lda_model import (
    evaluate_lda,
    fit_full_model,
    extract_feature_influence,
    simulate_prevalence,
    noise_robustness,
)


def run_lda_analysis(results_root: str = "results"):
    """
    High-level LDA pipeline.
    - Uses the same data loader as other models.
    - Performs cross-validated metrics, feature influence,
      prevalence simulation, and noise robustness.
    """
    #load dataset (same as SVM / LogReg)
    X, y = load_data()

    #create a subfolder for LDA results
    results_dir = Path(results_root) / "plots" / "lda"
    results_dir.mkdir(parents=True, exist_ok=True)

    #cross-validated metrics + misclassified + ROC/PR
    metrics_df = evaluate_lda(X, y, results_dir)

    #fit full model and feature influence
    model = fit_full_model(X, y)
    feature_df = extract_feature_influence(model, list(X.columns), results_dir)

    #prevalence simulation
    probs_full = model.predict_proba(X)[:, 1]
    prevalence_df = simulate_prevalence(
        y_true=y,
        y_prob=probs_full,
        prevalence_list=[0.5, 0.1, 0.01, 0.001, 0.0001],
        model_name="LDA",
    )
    prevalence_df.to_csv(results_dir / "prevalence_simulation.csv", index=False)

    #noise robustness
    noise_df = noise_robustness(
        base_model=model,
        X=X,
        y=y,
        noise_levels=[0.0, 0.1, 0.25, 0.5],
    )
    noise_df.to_csv(results_dir / "noise_robustness.csv", index=False)

    print("LDA metrics:")
    print(metrics_df)

    return {
        "metrics": metrics_df,
        "feature_influence": feature_df,
        "prevalence": prevalence_df,
        "noise": noise_df,
    }


if __name__ == "__main__":
    run_lda_analysis()
