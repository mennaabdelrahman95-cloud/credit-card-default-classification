# Credit Card Default Classification

**Course:** Machine Learning — Group Project
**Task:** Binary classification — predicting whether a credit card client will default on their payment next month
**Dataset:** [Default of Credit Card Clients (Taiwan)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) — UCI Machine Learning Repository

![Python](https://img.shields.io/badge/Python-3.x-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-yellow)

## Group Members

| Name | ID |
|---|---|
| Menna Tallah Abdelrahman | 2300924 |
| Malak Mostafa | 2300713 |
| Malak Hamdi | 2300449 |

## Overview

This project builds and compares three classification models to predict credit card payment default using a real-world dataset of 30,000 clients from Taiwan. The notebook walks through the full ML pipeline — from raw data to a final model comparison and error analysis — with an emphasis on correctly handling class imbalance and preventing data leakage.

## Dataset

- **30,000 rows**, **25 columns**, all numeric — no missing values.
- Features include credit limit, demographic info (age, education, marriage), and 6 months of payment history and bill amounts.
- **Target:** `default payment next month` (binary) — imbalanced at ~77.9% non-defaulters vs. ~22.1% defaulters.

## Pipeline

1. **Data Understanding** — structure, missing values, class balance.
2. **Data Preprocessing**
   - Dropped the non-predictive `ID` column.
   - Corrected undocumented category codes in `EDUCATION` and `MARRIAGE`.
   - Stratified **70/15/15 train/validation/test split** performed *before* any scaling or resampling, to avoid data leakage.
   - **StandardScaler** fit on the training set only, then applied to validation/test.
   - **SMOTE** applied to the training set only, to correct class imbalance (16,355 → 16,355 balanced classes; validation/test sets left untouched to reflect real-world distribution).
3. **Exploratory Data Analysis** — 4 visualizations covering class distribution, default rate by education, default rate by age, and correlated payment features.
4. **Modeling** — three models trained on the balanced training set, evaluated on the validation set:
   - **Logistic Regression** (baseline) — fast, interpretable, coefficients show feature importance.
   - **Decision Tree** (`max_depth=5`) — captures non-linear relationships while controlling overfitting.
   - **Shallow Neural Network** (`MLPClassifier`, 64 → 32 hidden layers, ReLU, early stopping) — learns more complex decision boundaries.
5. **Model Comparison** — Accuracy, F1-score, and ROC-AUC compared across all three models, with ROC curves plotted together.
6. **Error Analysis** — misclassified samples from the best-performing model examined to identify systematic failure patterns.

## Results

| Model | Accuracy | F1-Score | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 66.58% | 0.4551 | 0.7150 |
| Decision Tree | **75.40%** | **0.4934** | **0.7471** |
| Neural Network | 71.42% | 0.4815 | 0.7386 |

**Best model: Decision Tree** — highest accuracy, F1-score, and ROC-AUC across all three metrics.

### Key findings from error analysis
- Misclassified clients tend to have borderline `PAY_0` (payment status) values.
- Misclassified clients tend to have lower `LIMIT_BAL` (less financial buffer).
- False negatives (missed defaulters) are the more costly error type in a banking context, and were examined specifically for this reason.

## Tech Stack

- **Python 3**, **pandas**, **NumPy**
- **scikit-learn** — preprocessing, models, metrics
- **imbalanced-learn** (SMOTE)
- **matplotlib**, **seaborn** — visualization
- **Jupyter Notebook**

## Getting Started

### Requirements
```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn openpyxl xlrd jupyter
```

### Run it
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
jupyter notebook credit_card_default_classification_final.ipynb
```

## Project Structure

```
├── credit_card_default_classification_final.ipynb   # Full analysis notebook
└── default of credit card clients.xls                # Raw dataset (UCI)
```
