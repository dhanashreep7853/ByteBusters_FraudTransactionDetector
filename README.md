

\# BYTE BUSTERS | Zero Day Fraud Intelligence



An AI/ML-based fraud detection project developed for SuperNova QuantumHack 2026.



\## About the Project



Zero Day Fraud Intelligence is a machine learning project designed to identify potentially fraudulent financial transactions using transaction-related features.



The project uses CatBoost classification to distinguish between legitimate and potentially fraudulent transactions.



\## Problem Statement



Financial fraud detection is challenging because fraudulent transactions represent a small proportion of all transactions. The model must identify suspicious activity while balancing false alarms and missed fraud cases.



\## Tech Stack



\- Python

\- Pandas

\- NumPy

\- Scikit-learn

\- CatBoost

\- Streamlit

\- Plotly



\## Machine Learning Approach



1\. Data inspection and preprocessing

2\. Handling missing values

3\. Handling categorical features

4\. Class imbalance experiments

5\. Model comparison: CatBoost, LightGBM and XGBoost

6\. Feature engineering experiments

7\. Stratified 5-fold cross-validation

8\. Hyperparameter tuning

9\. Probability threshold optimization

10\. Final model training and test predictions



\## Best Model Configuration



| Parameter | Value |

|---|---|

| Algorithm | CatBoost Classifier |

| Tree depth | 4 |

| Learning rate | 0.04 |

| L2 regularization | 5 |

| Class weighting | SqrtBalanced |

| Optimized threshold | 0.345998 |



\## Validation Results



| Metric | Score |

|---|---:|

| Precision | 0.2794 |

| Recall | 0.4640 |

| F1 Score | 0.3488 |



These are pooled out-of-fold validation results, not hidden test results.



\## Model Comparison



| Model | F1 Score |

|---|---:|

| CatBoost | 0.3426 |

| LightGBM | 0.3088 |

| XGBoost | 0.3103 |



\## Dashboard



The project includes an interactive Streamlit dashboard for exploring model results and transaction predictions.



\## Run Locally



Install dependencies:



```bash

pip install -r requirements.txt

