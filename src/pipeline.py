"""
src/pipeline.py — Full Telco Churn Pipeline
"""
import pandas as pd
from dataclasses import dataclass

from .loader import load_data, clean_data, basic_stats
from .feature_engineering import ChurnFeatureEngineer
from .models import ChurnModelTrainer


@dataclass
class ChurnAnalysis:
    """Complete churn analysis output."""
    stats: dict
    feature_importance: pd.DataFrame
    model_results: dict
    best_model_name: str


class TelcoChurnPipeline:
    """
    End-to-end Telco Customer Churn prediction pipeline.

    Usage:
        pipeline = TelcoChurnPipeline()
        result = pipeline.run(data_path="data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
        print(result.stats)
        print(result.feature_importance.head(10))
    """

    def __init__(self):
        self.fe = ChurnFeatureEngineer()
        self.trainer = ChurnModelTrainer()
        self.result = None

    def run(self, data_path: str = None) -> ChurnAnalysis:
        """
        Run full pipeline: load → clean → engineer → train → evaluate.
        """
        # 1. Load & clean
        df = load_data(data_path)
        df = clean_data(df)

        # 2. Stats
        stats = basic_stats(df)

        # 3. Feature engineering
        X = df.drop(columns=["Churn"], errors="ignore")
        X_feat = self.fe.get_engineered_features(X)
        y = df["Churn"]

        # 4. Train models
        results = self.trainer.train_all(X_feat, y)

        # 5. Feature importance
        importance = self.trainer.get_feature_importance()

        result = ChurnAnalysis(
            stats=stats,
            feature_importance=importance,
            model_results=results,
            best_model_name=self.trainer.best_name,
        )
        self.result = result
        return result

    def predict(self, customer_data: dict) -> dict:
        """Predict churn for a single customer dict."""
        df = pd.DataFrame([customer_data])
        X = self.fe.transform(df)
        X_enc = self.fe.encode_categoricals(X, fit=False)
        return self.trainer.predict_single(X_enc.iloc[0])
