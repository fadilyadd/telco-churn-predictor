"""
src/loader.py — Load and clean the Telco Churn dataset
"""
import pandas as pd
import numpy as np
from pathlib import Path

from .config import CAT_COLS, NUM_COLS, TARGET, DATA_FILE


def load_data(path: str | Path = None) -> pd.DataFrame:
    """Load raw Telco Customer Churn data."""
    if path is None:
        path = DATA_FILE
    df = pd.read_csv(path)
    print(f"[Loader] Loaded {len(df)} rows, {len(df.columns)} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and preprocess the dataset."""
    df = df.copy()

    # Drop customerID (not useful for modeling)
    df = df.drop(columns=["customerID"], errors="ignore")

    # TotalCharges: replace blanks/NaN with 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # SeniorCitizen: convert to string for consistency
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # Target: encode Churn (Yes=1, No=0)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Fill any remaining NaN
    for col in CAT_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    for col in NUM_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    print(f"[Loader] Cleaned: {len(df)} rows, {df['Churn'].sum()} churn ({df['Churn'].mean():.1%})")
    return df


def get_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split features and target."""
    y = df[TARGET]
    X = df.drop(columns=[TARGET], errors="ignore")
    return X, y


def basic_stats(df: pd.DataFrame) -> dict:
    """Compute basic dataset statistics."""
    stats = {
        "total_customers": len(df),
        "churn_count": int(df[TARGET].sum()),
        "churn_rate": round(float(df[TARGET].mean()), 4),
        "avg_monthly_charges": round(float(df["MonthlyCharges"].mean()), 2),
        "avg_tenure": round(float(df["tenure"].mean()), 1),
        "n_male": int((df["gender"] == "Male").sum()),
        "n_senior": int((df["SeniorCitizen"] == "Yes").sum()),
        "n_fiber": int((df["InternetService"] == "Fiber optic").sum()),
        "n_month_to_month": int((df["Contract"] == "Month-to-month").sum()),
    }
    return stats
