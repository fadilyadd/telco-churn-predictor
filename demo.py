#!/usr/bin/env python3
"""
demo.py — Telco Customer Churn Predictor Demo
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import TelcoChurnPipeline


def main():
    print("=" * 58)
    print("  TELCO CUSTOMER CHURN PREDICTOR")
    print("=" * 58)

    pipeline = TelcoChurnPipeline()
    result = pipeline.run()

    # Print stats
    print(f"\n[Dataset Stats]")
    s = result.stats
    print(f"  Total Customers : {s['total_customers']:,}")
    print(f"  Churned         : {s['churn_count']:,} ({s['churn_rate']:.1%})")
    print(f"  Avg Tenure      : {s['avg_tenure']:.1f} months")
    print(f"  Avg Monthly Chg : ${s['avg_monthly_charges']:.2f}")
    print(f"  Fiber Optic     : {s['n_fiber']:,}")
    print(f"  Month-to-Month  : {s['n_month_to_month']:,}")

    # Print model comparison
    print(f"\n[Model Comparison — Best: {result.best_model_name}]")
    print(f"  {'Model':<25} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7}")
    print(f"  {'-'*60}")
    for name, res in result.model_results.items():
        m = res["metrics"]
        best_tag = " ★" if name == result.best_model_name else ""
        print(f"  {name:<25} {m['accuracy']:>6.1%} {m['precision']:>6.1%} "
              f"{m['recall']:>6.1%} {m['f1']:>6.1%} {m['roc_auc']:>6.3f}{best_tag}")

    # Feature importance
    print(f"\n[Top 10 Churn Drivers]")
    top = result.feature_importance.head(10)
    for i, row in top.iterrows():
        bar = "█" * int(row["importance"] * 50)
        print(f"  {row['feature']:<35} {bar}")

    # Prediction demo
    print(f"\n[Sample Prediction]")
    sample = {
        "gender": "Male", "SeniorCitizen": "No", "Partner": "No",
        "Dependents": "No", "tenure": 6, "PhoneService": "Yes",
        "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
        "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 89.95,
        "TotalCharges": 539.70,
    }
    pred = pipeline.predict(sample)
    print(f"  Customer: 6 months tenure, Fiber optic, M2M contract")
    print(f"  Result  : {pred['risk_level'].upper()} risk | "
          f"Churn prob: {pred['churn_probability']:.0%}")

    print(f"\n{'=' * 58}")
    print("  Run 'uvicorn api.main:app --reload --port 8001' for API")


if __name__ == "__main__":
    main()
