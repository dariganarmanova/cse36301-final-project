# models/gnb_model.py

import os
from typing import Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import confusion_matrix, roc_curve

from models.shared_metrics import compute_metrics, run_cv


def train_gnb(
    X,
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    X_train_s,
    X_val_s,
    X_test_s,
    results_dir="results",
) -> Dict:
    """
    Full Gaussian Naive Bayes training pipeline:
      - baseline model
      - hyperparameter tuning (var_smoothing)
      - evaluation on test
      - 5-fold CV on training data
      - saving results + plots
    """

    print("\n=== Gaussian Naive Bayes (GNB) ===")

    # ----------------------------------------------------------------------
    # 1. BASELINE MODEL
    # ----------------------------------------------------------------------
    baseline = GaussianNB()
    baseline.fit(X_train_s, y_train)

    val_pred = baseline.predict(X_val_s)
    val_proba = baseline.predict_proba(X_val_s)[:, 1]

    baseline_metrics = compute_metrics(y_val, val_pred, val_proba)

    print("\n--- Baseline Validation Metrics (GNB) ---")
    for k, v in baseline_metrics.items():
        print(f"{k}: {v:.4f}")

    # ----------------------------------------------------------------------
    # 2. GRID SEARCH (var_smoothing tuning)
    # ----------------------------------------------------------------------
    param_grid = {"var_smoothing": np.logspace(-12, -6, 7)}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    gnb_grid = GridSearchCV(
        GaussianNB(),
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )

    gnb_grid.fit(X_train_s, y_train)
    best_gnb = gnb_grid.best_estimator_

    print(f"\nBest parameters: {gnb_grid.best_params_}")
    print(f"Best CV F1: {gnb_grid.best_score_:.4f}")

    # ----------------------------------------------------------------------
    # 3. TEST EVALUATION (TUNED MODEL)
    # ----------------------------------------------------------------------
    test_pred = best_gnb.predict(X_test_s)
    test_proba = best_gnb.predict_proba(X_test_s)[:, 1]

    test_metrics = compute_metrics(y_test, test_pred, test_proba)

    print("\n=== Test Metrics (GaussianNB) ===")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")

    # ----------------------------------------------------------------------
    # 4. CROSS-VALIDATION ON TRAIN SET
    # ----------------------------------------------------------------------
    cv_scores = run_cv(best_gnb, X_train_s, y_train, scoring="f1")

    print("\n--- 5-Fold CV F1 Scores (GNB) ---")
    print(cv_scores)
    print(f"Mean: {cv_scores.mean():.4f}, Std: {cv_scores.std():.4f}")

    # ----------------------------------------------------------------------
    # 5. SAVE RESULTS (TXT + CSV)
    # ----------------------------------------------------------------------
    save_gnb_results(
        X,
        X_train,
        X_val,
        X_test,
        baseline_metrics,
        test_metrics,
        cv_scores,
        gnb_grid.best_params_,
        results_dir,
    )

    # ----------------------------------------------------------------------
    # 6. VISUALIZATION
    # ----------------------------------------------------------------------
    save_gnb_plots(
        y_test,
        test_pred,
        test_proba,
        test_metrics,
        cv_scores,
        results_dir,
    )

    return {
        "baseline_val_metrics": baseline_metrics,
        "test_metrics": test_metrics,
        "cv_scores": cv_scores,
        "best_params": gnb_grid.best_params_,
        "best_cv_f1": gnb_grid.best_score_,
    }


# ======================================================================
#                             SAVE RESULTS
# ======================================================================

def save_gnb_results(
    X,
    X_train,
    X_val,
    X_test,
    baseline_metrics,
    test_metrics,
    cv_scores,
    best_params,
    results_dir,
):
    txt_dir = os.path.join(results_dir, "txt")
    csv_dir = os.path.join(results_dir, "csv")
    os.makedirs(txt_dir, exist_ok=True)
    os.makedirs(csv_dir, exist_ok=True)

    # TXT file
    txt_path = os.path.join(txt_dir, "gnb_results.txt")
    with open(txt_path, "w") as f:
        f.write("=== Gaussian Naive Bayes Results ===\n\n")
        f.write("1. Dataset Info\n")
        f.write(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}\n\n")

        f.write("2. Best Hyperparameters:\n")
        f.write(str(best_params) + "\n\n")

        f.write("3. Baseline Validation Metrics:\n")
        for k, v in baseline_metrics.items():
            f.write(f"{k}: {v:.4f}\n")
        f.write("\n")

        f.write("4. Final Test Metrics:\n")
        for k, v in test_metrics.items():
            f.write(f"{k}: {v:.4f}\n")
        f.write("\n")

        f.write("5. CV Scores (F1):\n")
        f.write(
            f"Mean={cv_scores.mean():.4f}, Std={cv_scores.std():.4f}, Scores={cv_scores}\n"
        )

    # CSV with test performance
    metrics_df = pd.DataFrame([test_metrics])
    metrics_df.to_csv(os.path.join(csv_dir, "gnb_test_metrics.csv"), index=False)


# ======================================================================
#                             PLOTTING
# ======================================================================

def save_gnb_plots(
    y_test,
    y_test_pred,
    y_test_proba,
    test_metrics,
    cv_scores,
    results_dir,
):
    plots_dir = os.path.join(results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    plt.style.use("default")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # (1) ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_test_proba)
    axes[0].plot(fpr, tpr, label=f"AUC={test_metrics['ROC-AUC']:.3f}")
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    axes[0].set_title("ROC Curve (GaussianNB)")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].legend()

    # (2) Confusion Matrix
    cm = confusion_matrix(y_test, y_test_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1])
    axes[1].set_title("Confusion Matrix (GaussianNB)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    # (3) CV F1 Scores Boxplot
    sns.boxplot(data=pd.DataFrame({"GNB F1": cv_scores}), ax=axes[2])
    axes[2].set_title("5-Fold CV F1 Score Distribution")

    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "gnb_visualization.png"), dpi=300)
    plt.close()
