# src/train_gnb.py
from data.data_pipeline import load_data, split_data, scale_data
from models.gnb_model import train_gnb


def run_gnb_training(results_dir: str = "results"):
    """
    Wrapper to:
      - load & split data
      - scale features
      - train GaussianNB
      - save metrics / plots
    """
    #load full dataset
    X, y = load_data()

    #split into Train / Val / Test
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    #apply Standard Scaling
    X_train_s, X_val_s, X_test_s, scaler = scale_data(X_train, X_val, X_test)

    #run the actual GNB model pipeline from models/gnb_model.py
    results = train_gnb(
        X=X,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        X_train_s=X_train_s,
        X_val_s=X_val_s,
        X_test_s=X_test_s,
        results_dir=results_dir,
    )

    return results


if __name__ == "__main__":
    # python -m src.train_gnb
    run_gnb_training()
