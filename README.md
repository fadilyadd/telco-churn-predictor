# Telco Customer Churn Predictor

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-green.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange.svg)](https://xgboost.readthedocs.io/)

> Predict which telecom customers will churn. Identify key churn drivers with interpretable ML models trained on real IBM Telco data.

## Dataset

**Source**: [IBM Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **7,043 customers** | 21 features | **26.5% churn rate**
- Demographics, services, billing, contract type, payment method

## Quick Start

```bash
pip install -r requirements.txt
python demo.py
```

## Results

```
Model                    Accuracy   Precision   Recall   F1      AUC
----------------------------------------------------------------
Logistic Regression       71.8%      48.1%    79.7%   60.0%   0.817
Random Forest ★           74.7%      51.6%    75.4%   61.2%   0.831
XGBoost                   73.7%      50.3%    75.4%   60.3%   0.818
LightGBM                  74.1%      50.8%    73.8%   60.2%   0.817

Best: Random Forest  F1=61.2%, AUC=0.831
```

## Key Findings

| Factor | Impact on Churn |
|--------|----------------|
| **Contract type** | Month-to-month contracts have significantly higher churn |
| **Tenure** | New customers (<12 months) are most at risk |
| **Internet Service** | Fiber optic customers churn more (price-sensitive) |
| **Monthly Charges** | Higher charges relative to average = higher churn |
| **Payment Method** | Electronic check customers churn more |

## Architecture

```
Raw Data (7,043 customers)
       │
       ▼
  Data Cleaning
  • Fix TotalCharges blanks
  • Encode SeniorCitizen
  • Map Churn → 0/1
       │
       ▼
  Feature Engineering
  • Tenure groups (0-12m, 12-24m, etc.)
  • Is new customer flag
  • Charges ratio / monthly vs avg
  • Service bundle count
  • Contract risk flag
  • Auto-payment flag
       │
       ▼
  4 Models Trained
  Logistic Regression | Random Forest | XGBoost | LightGBM
       │
       ▼
  Best Model: Random Forest
  F1=61.2%, AUC=0.831
       │
       ▼
  Feature Importance Analysis
  → Business Recommendations
```

## API

```bash
uvicorn api.main:app --reload --port 8001
```

```bash
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Male", "tenure": 6, "Contract": "Month-to-month",
    "InternetService": "Fiber optic", "MonthlyCharges": 89.95,
    "PaymentMethod": "Electronic check"
  }'
```

## Project Structure

```
telco-churn-predictor/
├── demo.py              # EDA + training + prediction demo
├── requirements.txt
├── src/
│   ├── loader.py        # Data loading & cleaning
│   ├── feature_engineering.py  # Feature creation
│   ├── models.py        # Model training & evaluation
│   └── pipeline.py      # End-to-end pipeline
├── api/
│   └── main.py          # FastAPI REST API
├── data/                # Dataset (from Kaggle)
└── docs/
    └── architecture.md
```

## License

MIT
