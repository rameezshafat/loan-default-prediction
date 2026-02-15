
---

# Loan Default Prediction Using Ensemble Machine Learning

## Overview

This project develops and evaluates machine learning models to predict the probability of loan default using structured financial data. The problem is formulated as a binary classification task, where the objective is to classify borrowers as either default or non-default.

The project focuses on building a reliable credit risk modeling pipeline with proper preprocessing, feature engineering, hyperparameter tuning, and threshold optimization.

---

## Problem Definition

Loan default prediction is a credit risk assessment problem. The key objective is to minimize financial exposure caused by misclassification:

* False negatives lead to direct financial loss.
* False positives lead to missed business opportunities.

Model performance is evaluated using:

* AUC-ROC to measure ranking quality.
* F1-score to balance precision and recall under class imbalance.

The classification threshold is optimized based on validation performance instead of using a fixed 0.5 cutoff.

---

## Dataset

The dataset is sourced from the Kaggle Playground Series (Loan Default Dataset) and contains over 100,000 anonymized loan records.

Features include:

* Numerical variables such as loan amount, income, interest rate.
* Categorical variables such as loan grade, employment type, and loan purpose.

The dataset is anonymized and contains no personally identifiable information.

---

## Methodology

### Preprocessing

* Removal of duplicate records
* Median imputation for missing values
* Train-test split prior to transformation
* Standardization of numerical features
* One-hot encoding of categorical variables

### Feature Engineering

* Debt-to-Income ratio
* Loan-to-Income ratio
* Loan burden indicator
* Credit-related derived features

### Models Evaluated

* Majority class baseline
* Logistic Regression
* Gradient Boosting
* Tuned Random Forest

Hyperparameter tuning was performed using GridSearchCV. The classification threshold was selected to maximize F1-score on validation data.

---

## Results

| Model               | AUC-ROC | F1-Score |
| ------------------- | ------- | -------- |
| Logistic Regression | 0.9172  | 0.6543   |
| Gradient Boosting   | 0.9395  | 0.7865   |
| Random Forest       | 0.9315  | 0.7948   |

The tuned Random Forest model was selected based on its superior F1-score and balanced performance across evaluation metrics.

---

## Business Implications

The model demonstrates improved detection of high-risk borrowers, reducing expected financial losses. False negatives were identified as the most financially costly prediction error.

This project reflects a practical credit risk modeling workflow suitable for structured financial datasets.

---

## Repository Structure

```
loan-default-prediction/
│
├── data/         # Dataset 
├── notebooks/    # Full modeling workflow
├── report/       # Final project report
```

---

## How to Run

Clone the repository:

```
git clone https://github.com/rameezshafat/loan-default-prediction.git
cd loan-default-prediction
```

Install dependencies:

```
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

Launch Jupyter Notebook and open the notebook in the notebooks directory.

---

