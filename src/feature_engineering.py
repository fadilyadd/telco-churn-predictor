"""
src/feature_engineering.py — Feature engineering for Telco Churn
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from .config import CAT_COLS, NUM_COLS, TENURE_BINS, TENURE_LABELS


class ChurnFeatureEngineer:
    """Feature engineering pipeline for Telco Churn data."""

    def __init__(self):
        self.label_encoders: dict = {}
        self.scaler = StandardScaler()
        self.feature_names: list = []

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply all feature engineering transformations."""
        X = X.copy()

        # 1. Tenure group
        if "tenure" in X.columns:
            X["tenure_group"] = pd.cut(
                X["tenure"],
                bins=TENURE_BINS,
                labels=TENURE_LABELS,
                include_lowest=True,
            ).astype(str)
            X["is_new_customer"] = (X["tenure"] <= 12).astype(int)
            X["is_loyal"] = (X["tenure"] >= 48).astype(int)

        # 2. Charges ratio
        if "MonthlyCharges" in X.columns and "TotalCharges" in X.columns:
            X["charge_per_month"] = X["TotalCharges"] / X["tenure"].replace(0, 1)
            X["monthly_vs_avg"] = X["MonthlyCharges"] - X["MonthlyCharges"].mean()
            X["high_monthly"] = (X["MonthlyCharges"] > X["MonthlyCharges"].quantile(0.75)).astype(int)

        # 3. Service bundles
        internet_services = [
            "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies",
        ]
        available = [s for s in internet_services if s in X.columns]
        X["n_internet_addons"] = X[available].apply(
            lambda row: sum(row.isin(["Yes", "Fiber optic"])), axis=1
        )
        X["has_phone_and_internet"] = (
            (X.get("PhoneService", "No") == "Yes").astype(int) &
            (X.get("InternetService", "No") != "No").astype(int)
        ).astype(int)

        # 4. Contract risk
        if "Contract" in X.columns:
            X["is_mtm"] = (X["Contract"] == "Month-to-month").astype(int)

        # 5. Payment method risk
        if "PaymentMethod" in X.columns:
            X["auto_payment"] = X["PaymentMethod"].apply(
                lambda x: 1 if "automatic" in str(x).lower() else 0
            )

        return X

    def encode_categoricals(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Label encode categorical columns."""
        X = X.copy()
        encoded_cols = []

        for col in X.select_dtypes(include=["object"]).columns:
            if fit:
                le = LabelEncoder()
                X[f"{col}_enc"] = le.fit_transform(X[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders.get(col)
                if le:
                    # Handle unseen categories
                    known = set(le.classes_)
                    X[col] = X[col].apply(
                        lambda x: x if x in known else le.classes_[0]
                    )
                    X[f"{col}_enc"] = le.transform(X[col].astype(str))
                else:
                    X[f"{col}_enc"] = 0
            encoded_cols.append(f"{col}_enc")

        self.feature_names = encoded_cols
        return X[encoded_cols]

    def get_engineered_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Get final feature matrix (categoricals + engineered)."""
        X = self.transform(X)
        return self.encode_categoricals(X, fit=True)
