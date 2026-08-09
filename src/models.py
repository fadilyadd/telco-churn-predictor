"""
src/models.py — Train and evaluate churn prediction models
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix,
    roc_curve, precision_recall_curve,
)
import xgboost as xgb
import lightgbm as lgb
import joblib
from pathlib import Path

from .config import MODEL_PARAMS


class ChurnModelTrainer:
    """Train and evaluate multiple churn prediction models."""

    def __init__(self):
        self.models: dict = {}
        self.results: dict = {}
        self.best_model = None
        self.best_name = None

    def train_all(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """
        Train all models and return comparison results.
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        configs = {
            "logistic_regression": LogisticRegression(**MODEL_PARAMS["logistic_regression"]),
            "random_forest": RandomForestClassifier(**MODEL_PARAMS["random_forest"]),
            "xgboost": xgb.XGBClassifier(**MODEL_PARAMS["xgboost"]),
            "lightgbm": lgb.LGBMClassifier(**MODEL_PARAMS["lightgbm"]),
        }

        print(f"\n{'─' * 55}")
        print(f"  Training {len(configs)} models on {len(X_train)} samples...")
        print(f"{'─' * 55}")
        print(f"  {'Model':<25} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7}")
        print(f"  {'-'*55}")

        for name, model in configs.items():
            model.fit(X_train, y_train)
            self.models[name] = model

            # Predictions
            y_pred = model.predict(X_test)
            y_proba = self._get_proba(model, X_test)

            # Metrics
            metrics = {
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "recall": recall_score(y_test, y_pred, zero_division=0),
                "f1": f1_score(y_test, y_pred, zero_division=0),
                "roc_auc": roc_auc_score(y_test, y_proba),
                "avg_precision": average_precision_score(y_test, y_proba),
            }
            self.results[name] = {
                "metrics": metrics,
                "y_test": y_test,
                "y_pred": y_pred,
                "y_proba": y_proba,
                "X_test": X_test,
            }

            print(f"  {name:<25} {metrics['accuracy']:>7.1%} "
                  f"{metrics['precision']:>7.1%} {metrics['recall']:>7.1%} "
                  f"{metrics['f1']:>7.1%} {metrics['roc_auc']:>7.3f}")

        # Find best by F1 (good for imbalanced churn)
        best_f1 = max(self.results, key=lambda k: self.results[k]["metrics"]["f1"])
        self.best_name = best_f1
        self.best_model = self.models[best_f1]

        print(f"{'─' * 55}")
        print(f"  Best model: {best_f1} (F1={self.results[best_f1]['metrics']['f1']:.1%})")
        return self.results

    def _get_proba(self, model, X) -> np.ndarray:
        """Get probability predictions."""
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)[:, 1]
        return model.decision_function(X)

    def get_feature_importance(self, model_name: str = None) -> pd.DataFrame:
        """Get feature importance from the best model."""
        model_name = model_name or self.best_name
        model = self.models.get(model_name)

        if model is None:
            return pd.DataFrame()

        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_[0])
        else:
            return pd.DataFrame()

        if hasattr(self, "feature_names"):
            names = self.feature_names
        else:
            names = [f"feature_{i}" for i in range(len(importances))]

        df = pd.DataFrame({
            "feature": names,
            "importance": importances,
        }).sort_values("importance", ascending=False)
        return df

    def predict_single(self, X_row: pd.Series) -> dict:
        """Predict churn for a single customer."""
        if self.best_model is None:
            return {"error": "No model trained"}

        proba = self._get_proba(self.best_model, X_row.values.reshape(1, -1))[0]
        prediction = int(proba >= 0.5)

        return {
            "churn_probability": round(float(proba), 3),
            "will_churn": bool(prediction),
            "risk_level": "high" if proba >= 0.7 else "medium" if proba >= 0.4 else "low",
        }

    def save(self, path: str):
        """Save all models and results."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.models, path / "models.joblib")
        joblib.dump(self.results, path / "results.joblib")
        print(f"[Models] Saved to {path}")

    def load(self, path: str):
        """Load models and results."""
        path = Path(path)
        self.models = joblib.load(path / "models.joblib")
        self.results = joblib.load(path / "results.joblib")
        # Reconstruct best
        best_f1 = max(self.results, key=lambda k: self.results[k]["metrics"]["f1"])
        self.best_name = best_f1
        self.best_model = self.models[best_f1]
        print(f"[Models] Loaded from {path}")
