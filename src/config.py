"""
src/config.py — Telco Churn Predictor Configuration
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODELS_DIR = PROJECT_ROOT / "models"

# Target
TARGET = "Churn"

# Categorical columns
CAT_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]

# Numerical columns
NUM_COLS = [
    "tenure", "MonthlyCharges", "TotalCharges",
]

# Feature engineering
TENURE_BINS = [0, 12, 24, 48, 72, 100]
TENURE_LABELS = ["0-12m", "12-24m", "24-48m", "48-72m", "72m+"]

# Model hyperparameters
MODEL_PARAMS = {
    "logistic_regression": {
        "C": 1.0, "max_iter": 1000, "class_weight": "balanced", "random_state": 42,
    },
    "random_forest": {
        "n_estimators": 200, "max_depth": 10, "min_samples_leaf": 5,
        "class_weight": "balanced", "random_state": 42, "n_jobs": -1,
    },
    "xgboost": {
        "n_estimators": 200, "max_depth": 5, "learning_rate": 0.1,
        "scale_pos_weight": 3, "random_state": 42,
        "eval_metric": "auc", "use_label_encoder": False,
    },
    "lightgbm": {
        "n_estimators": 200, "max_depth": 5, "learning_rate": 0.1,
        "class_weight": "balanced", "random_state": 42, "verbose": -1,
    },
}

# Evaluation metrics
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
