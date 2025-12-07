# models/lda_model.py

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler



def build_lda_model() -> object:
    """
    LDA wrapped in a pipeline with StandardScaler,
    same idea as your original code.
    """
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())


def cross_validated_predictions(
    model, X: pd.DataFrame, y: pd.Series, skf: StratifiedKFold
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return predicted labels and probabilities via cross_val_predict.
    Uses threading backend like in your original script.
    """
    with parallel_backend("threading"):
        y_pred = cross_val_predict(model, X, y, cv=skf, n_jobs=1)
        y_prob = cross_val_predict(
            model, X, y, cv=skf, method="predict_proba", n_jobs=1
        )[:, 1]
    return y_pred, y_prob

def evaluate_lda(
    X: pd.DataFrame,
    y: pd.Series,
    results_dir: Path,
) -> pd.DataFrame:
    """
    Cross-validated LDA evaluation.
    Saves:
      - metrics.csv
      - misclassified.csv (if any)
      - roc_pr_lda.png
    """
    results_dir.mkdir(parents=True, exist_ok=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model = build_lda_model()

    y_pred, y_prob = cross_validated_predictions(model, X, y, skf)

    #metrics similar to your original full_analysis/evaluate_models
    metrics_df = pd.DataFrame(
        [
            {
                "model": "LDA",
                "accuracy": accuracy_score(y, y_pred),
                "precision": precision_score(y, y_pred),
                "recall_benign": recall_score(y, y_pred),          # benign = 1
                "recall_malignant": recall_score(y, y_pred, pos_label=0),
                "roc_auc": roc_auc_score(y, y_prob),
                "avg_precision": average_precision_score(y, y_prob),
            }
        ]
    )
    metrics_df.to_csv(results_dir / "metrics.csv", index=False)

    # Save misclassified samples (if any)
    miss_idx = np.where(y != y_pred)[0]
    if len(miss_idx):
        df_miss = X.iloc[miss_idx].copy()
        df_miss["true"] = y.iloc[miss_idx].values
        df_miss["pred"] = y_pred[miss_idx]
        df_miss["prob"] = y_prob[miss_idx]
        df_miss.reset_index().rename(columns={"index": "sample_idx"}).to_csv(
            results_dir / "misclassified.csv", index=False
        )

    # ROC & PR curves
    plot_curves(y, y_prob, "LDA", results_dir)

    return metrics_df


def plot_curves(
    y_true: pd.Series,
    y_prob: np.ndarray,
    model_name: str,
    results_dir: Path,
) -> None:
    """Save ROC and PR curves for the model."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # ROC
    axes[0].plot(fpr, tpr, label=model_name)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title(f"ROC - {model_name}")

    # PR
    axes[1].plot(recall, precision, label=model_name)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title(f"Precision-Recall - {model_name}")

    fig.tight_layout()
    fig.savefig(results_dir / f"roc_pr_{model_name.lower()}.png", dpi=150)
    plt.close(fig)


# ---------- Full-data fit & feature influence ----------

def fit_full_model(X: pd.DataFrame, y: pd.Series) -> object:
    """
    Fit LDA on full data (after scaling) for feature influence analysis.
    """
    model = build_lda_model()
    with parallel_backend("threading"):
        model.fit(X, y)
    return model


def extract_feature_influence(
    model: object,
    feature_names: List[str],
    results_dir: Path,
) -> pd.DataFrame:
    """
    Collect coefficients/loadings for LDA and save to feature_influence.csv.
    """
    # model is a pipeline: [scaler, lda]
    coef = model[-1].coef_[0]
    records = [
        {"model": "LDA", "feature": f, "influence": val}
        for f, val in zip(feature_names, coef)
    ]
    df = pd.DataFrame.from_records(records)
    df.to_csv(results_dir / "feature_influence.csv", index=False)
    return df


def simulate_prevalence(
    y_true: pd.Series,
    y_prob: np.ndarray,
    prevalence_list: List[float],
    model_name: str,
) -> pd.DataFrame:
    """
    Adjust predicted probabilities to simulate different disease prevalence.
    Uses Bayes rule on odds, like your original code.
    """
    records = []
    odds = y_prob / (1 - y_prob + 1e-9)

    for prev in prevalence_list:
        adj_prob = (prev * odds) / ((1 - prev) + prev * odds)
        for threshold in [0.3, 0.5, 0.7, 0.9]:
            y_pred = (adj_prob >= threshold).astype(int)
            prec = precision_score(y_true, y_pred)
            rec = recall_score(y_true, y_pred)
            f1 = 2 * prec * rec / (prec + rec + 1e-9)
            records.append(
                {
                    "model": model_name,
                    "prevalence": prev,
                    "threshold": threshold,
                    "precision": prec,
                    "recall": rec,
                    "f1": f1,
                }
            )
    return pd.DataFrame.from_records(records)



def noise_robustness(
    base_model,
    X: pd.DataFrame,
    y: pd.Series,
    noise_levels: List[float],
) -> pd.DataFrame:
    """
    Evaluate model under added Gaussian noise to features.
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    records = []

    for noise in noise_levels:
        X_noisy = X + np.random.normal(scale=noise, size=X.shape)
        y_pred, y_prob = cross_validated_predictions(base_model, X_noisy, y, skf)
        records.append(
            {
                "noise_std": noise,
                "accuracy": accuracy_score(y, y_pred),
                "precision": precision_score(y, y_pred),
                "recall": recall_score(y, y_pred),
                "roc_auc": roc_auc_score(y, y_prob),
            }
        )

    return pd.DataFrame.from_records(records)
