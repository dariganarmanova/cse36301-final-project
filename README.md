# Breast Cancer Classification

This project compares several machine learning models on the **Wisconsin Breast Cancer Dataset**:

- Support Vector Machine (SVM)
- Logistic Regression
- Linear Discriminant Analysis (LDA)
- Gaussian Naive Bayes (GNB)

All models share the **same data pipeline** (same split, same scaling), so their results are directly comparable.

---

## Project Structure

```
machine_learning/
│
├── main.py
│
├── data/
│   ├── __init__.py
│   └── data_pipeline.py
│
├── models/
│   ├── __init__.py
│   ├── shared_metrics.py
│   ├── svm_model.py
│   ├── logreg_model.py
│   ├── lda_model.py
│   └── gnb_model.py
│
├── src/
│   ├── __init__.py
│   ├── train_svm.py
│   ├── train_logreg.py
│   ├── train_lda.py
│   └── train_gnb.py
│
└── results/
    ├── txt/
    ├── csv/
    └── plots/
```

---

## 🔹 Component Overview

### `main.py`

Single entry point for the whole project. Running:

```bash
python main.py
```

will:

1. Train & evaluate SVM
2. Train & evaluate Logistic Regression
3. Run LDA analysis
4. Train & evaluate Gaussian Naive Bayes

and print test metrics for all models.

---

### `data/`

**`data_pipeline.py`**

Contains the shared data preparation steps:

- **`load_data()`** — Loads the Wisconsin Breast Cancer dataset from sklearn
- **`split_data(X, y)`** — Splits into train/validation/test with a 60/20/20 ratio using stratified splits
- **`scale_data(X_train, X_val, X_test)`** — Applies StandardScaler, fitted only on the training set, and transforms validation and test

All models use this same pipeline to ensure a fair comparison.

---

### `models/`

Model definitions and shared utilities.

**`shared_metrics.py`**

- **`compute_metrics(y_true, y_pred, y_proba)`** — Returns Accuracy, Precision, Recall, F1, and ROC-AUC
- **`run_cv(model, X, y, scoring="f1")`** — Runs stratified k-fold cross validation and returns scores

**`svm_model.py`**

Implements the SVM pipeline:

- Baseline SVM
- Hyperparameter tuning with GridSearchCV
- Test evaluation
- CV scores
- Saves TXT, CSV, and plots (ROC curve, confusion matrix, etc.)

**`logreg_model.py`**

Implements Logistic Regression:

- Baseline LR on scaled features
- Hyperparameter tuning (C, penalty, solver)
- Test metrics + CV
- Coefficient plots and evaluation plots

**`lda_model.py`**

Implements Linear Discriminant Analysis:

- Cross-validated predictions
- Global metrics (accuracy, precision, recall, ROC-AUC, average precision)
- Misclassified samples
- Feature influence
- Prevalence simulation
- Noise robustness
- ROC and Precision–Recall curves

**`gnb_model.py`**

Implements Gaussian Naive Bayes:

- Baseline GNB
- Hyperparameter tuning (`var_smoothing`)
- Test metrics
- Cross-validation
- TXT + CSV outputs
- ROC, confusion matrix, and CV-score boxplot

---

### `src/`

High-level training scripts that orchestrate the pipeline:

- **`train_svm.py`** — Loads & splits data, scales it, and calls `train_svm()` from `svm_model.py`
- **`train_logreg.py`** — Same as above, but for Logistic Regression
- **`train_lda.py`** — Loads data and runs the full LDA analysis (metrics, feature influence, prevalence & noise experiments)
- **`train_gnb.py`** — Loads & splits data, scales, and calls `train_gnb()` from `gnb_model.py`

`main.py` simply imports and calls these functions in sequence.

---

### `results/`

Automatically created when you run the project.

**`results/txt/`**

Text summaries per model:

- `svm_results.txt`
- `logreg_results.txt`
- `gnb_results.txt`

**`results/csv/`**

CSV tables of metrics per model:

- `svm_test_metrics.csv`
- `logreg_test_metrics.csv`
- `gnb_test_metrics.csv`
- Various LDA-related CSVs (metrics, feature influence, simulations, etc.)

**`results/plots/`**

Visualizations:

- ROC curves
- Confusion matrices
- Cross-validation score boxplots
- LDA-specific plots (ROC/PR, etc.)

---

## 🛠 Installation & Setup

### 1. Clone / download the project

```bash
cd /path/to/where/you/want/it
git clone <this-repo> machine_learning
cd machine_learning
```

(or just place the files into a folder called `machine_learning`)

### 2. Create a virtual environment

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell or CMD):**

```bash
python -m venv venv
venv\Scripts\activate
```

Your prompt should now start with `(venv)`.

### 3. Install dependencies

Make sure `requirements.txt` is in the project root, then:

```bash
pip install -r requirements.txt
```

**`requirements.txt`** contains:

```
numpy
pandas
matplotlib
seaborn
scikit-learn
joblib
```

---

## Running the Project

From the project root (where `main.py` is), with the virtual environment activated:

```bash
python main.py
```

You should see console output like:

- SVM test metrics
- Logistic Regression test metrics (with some sklearn warnings about `n_jobs`, which can be safely ignored)
- LDA metrics
- Gaussian Naive Bayes metrics

After it finishes, check the `results/` folder for:

- TXT summaries
- CSV metrics
- Plots

---

## Notes

- All models use **identical train/val/test splits** and the **same scaling**, so performance comparisons are fair
- Logistic Regression may print warnings about:

  - `n_jobs` not affecting liblinear
  - `max_iter` convergence on some hyperparameter combinations

  These are warnings, not errors, and the final tuned model still trains and evaluates correctly.
