# models/logreg_model.py

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix, roc_curve

from models.shared_metrics import compute_metrics, run_cv


def train_logreg(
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
    results_dir: str = "results",
):
    print("\n=== Logistic Regression ===")

    # ---------- Baseline Logistic Regression (on scaled features) ----------
    baseline = LogisticRegression(
        max_iter=5000,
        random_state=42,
        n_jobs=-1,
        solver="liblinear",
    )
    baseline.fit(X_train_s, y_train)

    val_pred = baseline.predict(X_val_s)
    val_proba = baseline.predict_proba(X_val_s)[:, 1]
    baseline_metrics = compute_metrics(y_val, val_pred, val_proba)

    # ---------- Hyperparameter tuning (improved model) ----------
    param_grid = {
        "C": [0.001, 0.01, 0.1, 1, 10, 100],
        "penalty": ["l1", "l2"],
        "solver": ["liblinear", "saga"],
    }

    tuned_base = LogisticRegression(
        max_iter=5000,
        random_state=42,
        n_jobs=-1,
    )

    grid = GridSearchCV(
        estimator=tuned_base,
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    grid.fit(X_train_s, y_train)
    best_lr = grid.best_estimator_

    # ---------- Test metrics of improved model ----------
    test_pred = best_lr.predict(X_test_s)
    test_proba = best_lr.predict_proba(X_test_s)[:, 1]
    test_metrics = compute_metrics(y_test, test_pred, test_proba)

    # ---------- Cross-validation ----------
    cv_scores = run_cv(best_lr, X_train_s, y_train, scoring="f1", folds=5)

    # ---------- Save results ----------
    save_logreg_results(
        X,
        X_train,
        X_val,
        X_test,
        baseline_metrics,
        test_metrics,
        cv_scores,
        grid.best_params_,
        results_dir,
    )

    # ---------- Plots (ROC, confusion matrix, coefficients) ----------
    save_logreg_plots(
        X,
        test_metrics,
        y_test,
        test_pred,
        test_proba,
        best_lr,
        cv_scores,
        results_dir,
    )

    return {
        "baseline_metrics": baseline_metrics,
        "test_metrics": test_metrics,
        "cv_scores": cv_scores,
        "best_params": grid.best_params_,
    }


def save_logreg_results(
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

    txt_path = os.path.join(txt_dir, "logreg_results.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=== Wisconsin Breast Cancer - Logistic Regression Results ===\n\n")
        f.write("1. Dataset Information\n")
        f.write(f"Total data: {X.shape[0]} samples, {X.shape[1]} features\n")
        f.write(
            f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}\n\n"
        )

        f.write("2. Logistic Regression Model\n")
        f.write(f"Best hyperparameters: {best_params}\n\n")

        f.write("Validation Baseline Performance:\n")
        for k, v in baseline_metrics.items():
            f.write(f"  {k}: {v:.4f}\n")

        f.write("\nTest Final Performance (Tuned):\n")
        for k, v in test_metrics.items():
            f.write(f"  {k}: {v:.4f}\n")

        f.write(
            f"\n3. 5-Fold Cross Validation (F1-score): "
            f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}\n"
        )

    csv_path = os.path.join(csv_dir, "logreg_test_metrics.csv")
    pd.DataFrame([test_metrics]).to_csv(csv_path, index=False)


def save_logreg_plots(
    X,
    test_metrics,
    y_test,
    test_pred,
    test_proba,
    best_lr,
    cv_scores,
    results_dir,
):
    plots_dir = os.path.join(results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, test_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC={test_metrics['ROC-AUC']:.3f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.title("Logistic Regression ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "logreg_roc.png"), dpi=200)
    plt.close()

    # Confusion matrix
    cm = confusion_matrix(y_test, test_pred)
    plt.figure(figsize=(4, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Logistic Regression Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "logreg_confusion_matrix.png"), dpi=200)
    plt.close()

    # Coefficients bar plot
    if hasattr(best_lr, "coef_"):
        coef = best_lr.coef_[0]
        coef_series = pd.Series(coef, index=X.columns).sort_values()
        plt.figure(figsize=(8, 10))
        coef_series.plot(kind="barh")
        plt.title("Logistic Regression Coefficients (Tuned Model)")
        plt.xlabel("Weight")
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "logreg_coefficients.png"), dpi=200)
        plt.close()
