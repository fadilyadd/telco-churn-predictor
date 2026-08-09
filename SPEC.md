# Telco Customer Churn Predictor

## Overview

Predict customer churn for a telecommunications company using real IBM Telco Customer Churn data (7,043 customers, 21 features). Analyze which factors drive churn and build an interpretable ML model for the business team.

## Dataset

**Source**: [IBM Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
**Records**: 7,043 customers | **Features**: 21 (demographics, services, billing)

## Objective

- Predict which customers will discontinue service (churn)
- Identify key churn drivers (interpretability matters)
- Provide actionable insights for retention strategy

## Tech Stack

- Python 3.11, pandas, numpy, scikit-learn
- matplotlib, seaborn (visualization)
- xgboost, lightgbm (gradient boosting)
- fastapi, uvicorn (API)

## Milestones

- [x] EDA: Churn rate, demographics, service usage patterns
- [x] Feature engineering: Tenure groups, charge ratios, service bundles
- [x] Modeling: Baseline Logistic Regression → Random Forest → XGBoost
- [x] Model comparison with ROC-AUC, Precision-Recall, Confusion Matrix
- [x] Feature importance analysis
- [x] Business recommendations
- [x] FastAPI deployment

## Run

```bash
pip install -r requirements.txt
python demo.py          # EDA + training
uvicorn api.main:app --reload --port 8001
```
