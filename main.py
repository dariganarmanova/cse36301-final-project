# main.py

from src.train_svm import run_svm_training
from src.train_logreg import run_logreg_training
from src.train_lda import run_lda_analysis
from src.train_gnb import run_gnb_training   # <-- NEW


def main():
    print("=== Running SVM Pipeline ===")
    svm_results = run_svm_training(results_dir="results")
    print("SVM test metrics:", svm_results["test_metrics"])

    print("\n=== Running Logistic Regression Pipeline ===")
    logreg_results = run_logreg_training(results_dir="results")
    print("LogReg test metrics:", logreg_results["test_metrics"])

    print("\n=== Running LDA Analysis ===")
    lda_results = run_lda_analysis(results_root="results")
    print("LDA metrics:")
    print(lda_results["metrics"])

    print("\n=== Running Gaussian Naive Bayes Pipeline ===")
    gnb_results = run_gnb_training(results_dir="results")
    print("GNB test metrics:", gnb_results["test_metrics"])


if __name__ == "__main__":
    main()
