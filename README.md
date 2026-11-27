# Tata Steel Machine Failure Prediction

Predicting machine failures from operating sensor readings so maintenance can be planned **before** a breakdown happens.
AlmaBetter Machine Learning capstone project (classification).

## Problem
Only **1.57%** of machines in the data fail. A model that never predicts a failure would still be 98% accurate, so the project is built around **recall, F2-score and PR-AUC** instead of accuracy.

## Dataset
- `data/train.csv.zip` has 136,429 labelled readings: product type (L/M/H), air and process temperature, rotational speed, torque, tool wear, `Machine failure`, and 5 failure-mode flags.
- `data/test.csv.zip` has 90,954 unlabelled readings, used only for the final predictions.

## Approach
1. Cleaning: removed 1,134 duplicate rows, renamed columns, and excluded the failure-mode flags (they are only known after a failure, so using them would be data leakage).
2. EDA: 15 charts (univariate, bivariate and multivariate) and 3 hypothesis tests (Welch t-test, chi-square, Mann-Whitney U).
3. Feature engineering: temperature difference and mechanical power. Process temperature was dropped (infinite VIF), and strain was dropped because cross-validation showed it added no value.
4. Imbalance: SMOTE, class weights and no handling were compared. SMOTE made results worse, so the project used stratified CV, PR-AUC tuning, class weight as a hyperparameter, and an F2-optimal decision threshold.
5. Models: Logistic Regression, Random Forest, XGBoost and LightGBM, all tuned with Grid or Randomized Search CV.
6. Explainability: built-in feature importance and SHAP.

## Results (held-out test set)
| Model (tuned) | ROC-AUC | PR-AUC | Recall | Precision |
|---|---|---|---|---|
| Logistic Regression | 0.86 | 0.32 | 0.51 | 0.21 |
| Random Forest | 0.92 | 0.50 | 0.62 | 0.38 |
| XGBoost | 0.93 | 0.49 | 0.63 | 0.37 |
| **LightGBM (final)** | **0.93** | **0.49** | **0.63** | **0.38** |

The final model catches **63% of failures**, and **38% of its alerts are real failures**. That is about **24x better than random inspection**.

## Key insights
- Machines fail when mechanical power falls outside a safe band of about **4–7 kW**.
- Failure risk jumps after about **200 minutes of tool wear**. A worn tool at 60+ Nm torque fails in about 69% of cases.
- A process-to-air temperature gap below **about 8.6 K** (poor heat dissipation) raises the failure rate to 8–11%.
- L-type products cause most overstrain failures.

## How to run
Open `Tata_Steel_Machine_Failure_Prediction.ipynb` in Google Colab and choose **Runtime → Run all**. The notebook loads the zipped CSVs from this repo's `data/` folder automatically (pandas unzips them).

## Tech stack
Python, pandas, NumPy, Matplotlib, Seaborn, SciPy, scikit-learn, XGBoost, LightGBM, imbalanced-learn, SHAP, joblib
