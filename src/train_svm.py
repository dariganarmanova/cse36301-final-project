# src/train_svm.py

from data.data_pipeline import load_data, split_data, scale_data
from models.svm_model import train_svm


def run_svm_training(results_dir: str = "results"):
    X, y = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    X_train_s, X_val_s, X_test_s, scaler = scale_data(X_train, X_val, X_test)

    results = train_svm(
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
        results_dir=results_dir,
    )
    return results
