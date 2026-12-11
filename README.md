# CM2604 Machine Learning — Telco Customer Churn Prediction

**Module:** CM2604 — Machine Learning (Semester 1, 2026/2027)  
**Institution:** Robert Gordon University (RGU) / Informatics Institute of Technology (IIT), Sri Lanka  
**Author:** Edric Samson Leon  
**Repository URL:** [https://github.com/edricsamsonleon/CM2604-telco-churn-prediction](https://github.com/edricsamsonleon/CM2604-telco-churn-prediction)

---

## Project Overview

This repository contains the end-to-end supervised binary classification pipeline developed for **CM2604 Individual Coursework (Part 01)**. The objective is to predict telecommunications subscriber attrition (`Churn = Yes` vs. `No`) using the benchmark **IBM Telco Customer Churn** dataset ($n = 7,043$ records across $21$ attributes), enabling proactive customer retention strategies.

### Key Workflow & Technical Highlights
1. **Exploratory Data Analysis (`notebooks/01_eda_and_preprocessing.ipynb`):**
   * Identified a **73.46% vs. 26.54%** class imbalance ($5,174$ retained vs. $1,869$ churned subscribers).
   * Detected and resolved **11 whitespace-corrupted records** in `TotalCharges` corresponding to newly onboarded customers (`tenure = 0`).
   * Quantified primary churn drivers: month-to-month contracts ($42.7\%$), fiber-optic internet ($41.9\%$), electronic check payments ($45.3\%$), and absence of technical support ($41.6\%$).
2. **Leakage-Free Preprocessing & Modeling (`notebooks/02_modeling_and_evaluation.ipynb`):**
   * Partitioned data via a stratified 80/20 holdout split ($5,634$ training; $1,409$ testing; `random_state=42`).
   * Encapsulated median imputation (`SimpleImputer`), Z-score standardization (`StandardScaler`), and one-hot encoding (`OneHotEncoder(drop='first')`) inside a Scikit-Learn `ColumnTransformer` fitted strictly on training folds.
   * Compared **K-Nearest Neighbors (KNN)**, **Logistic Regression**, and **Random Forest** across **Setting 1 (Baseline defaults)** and **Setting 2 (5-fold Stratified `GridSearchCV` optimizing F1-Score with `class_weight="balanced"`)**.

---

## Repository Structure

```text
CM2604-telco-churn-prediction/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv    # Raw IBM Telco Customer Churn dataset (7,043 rows)
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb          # Exploratory Data Analysis & visual diagnostics
│   └── 02_modeling_and_evaluation.ipynb        # Preprocessing pipeline, GridSearchCV tuning & evaluation
├── outputs/
│   └── figures/                                # High-resolution (300 DPI) report visualizations
│       ├── fig1_churn_distribution.png
│       ├── fig2_numerical_boxplots.png
│       ├── fig3_categorical_churn_drivers.png
│       ├── fig4_correlation_heatmap.png
│       ├── fig5a_baseline_confusion_matrices.png
│       ├── fig5_confusion_matrices.png
│       ├── fig6_roc_curves.png
│       └── fig7_feature_importance.png
├── .gitignore
└── README.md
```

---

## Experimental Results Summary ($n = 1,409$ Holdout Test Set)

| Experimental Setting | Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Setting 1: Baseline** | KNN | 0.7630 | 0.5538 | 0.5508 | 0.5523 | 0.7929 |
| **Setting 1: Baseline** | Logistic Regression | **0.8055** | **0.6572** | 0.5588 | 0.6040 | **0.8421** |
| **Setting 1: Baseline** | Random Forest | 0.7857 | 0.6216 | 0.4920 | 0.5493 | 0.8242 |
| **Setting 2: Tuned** | KNN | 0.7906 | 0.6152 | 0.5642 | 0.5886 | 0.8281 |
| **Setting 2: Tuned** | Logistic Regression | 0.7424 | 0.5096 | **0.7834** | 0.6175 | 0.8412 |
| **Setting 2: Tuned** | Random Forest | 0.7573 | 0.5292 | 0.7754 | **0.6291** | 0.8413 |

* **Selected Model:** **Tuned Random Forest** (`n_estimators=200`, `max_depth=10`, `min_samples_split=2`, `class_weight='balanced'`) achieved the highest **F1-Score ($0.6291$)** and **ROC-AUC ($0.8413$)**, capturing **$290$ of $374$ actual churners ($77.54\%$ Recall)** while maintaining fewer false positives ($258$) than Tuned Logistic Regression ($282$).

---

## Setup & Reproduction Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/edricsamsonleon/CM2604-telco-churn-prediction.git
   cd CM2604-telco-churn-prediction
   ```
2. **Install dependencies:**
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```
3. **Run the notebooks in order:**
   * Open and execute all cells in `notebooks/01_eda_and_preprocessing.ipynb`.
   * Open and execute all cells in `notebooks/02_modeling_and_evaluation.ipynb`.
   * All results are deterministically reproducible via `RANDOM_STATE = 42`.

---

## Dataset Citation

IBM and BlastChar (2018) *Telco Customer Churn dataset*. Kaggle. Available at: [https://www.kaggle.com/datasets/blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)