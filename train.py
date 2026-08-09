#!/usr/bin/env python3
"""
train.py — Retrain Telco Churn model and save the best model to models/churn_model.pkl
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import joblib

from src.pipeline import TelcoChurnPipeline


def main():
    print("=" * 58)
    print("  TELCO CHURN MODEL — TRAINING SCRIPT")
    print("=" * 58)

    # 1. Run full pipeline
    pipeline = TelcoChurnPipeline()
    result = pipeline.run()

    # 2. Print results summary
    print(f"\n[Dataset]")
    s = result.stats
    print(f"  Customers : {s['total_customers']:,}  |  Churn rate: {s['churn_rate']:.1%}")

    print(f"\n[Model Results — Best: {result.best_model_name}]")
    print(f"  {'Model':<25} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7}")
    print(f"  {'-' * 60}")
    for name, res in result.model_results.items():
        m = res["metrics"]
        tag = " ★" if name == result.best_model_name else ""
        print(f"  {name:<25} {m['accuracy']:>6.1%} {m['precision']:>6.1%} "
              f"{m['recall']:>6.1%} {m['f1']:>6.1%} {m['roc_auc']:>6.3f}{tag}")

    # 3. Save the best model + feature engineerer + trainer
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    model_path = models_dir / "churn_model.pkl"
    save_obj = {
        "pipeline": pipeline,
        "best_model_name": result.best_model_name,
        "best_model": pipeline.trainer.best_model,
        "stats": result.stats,
        "feature_importance": result.feature_importance,
    }
    joblib.dump(save_obj, model_path)
    print(f"\n[Model saved] {model_path}  ({model_path.stat().st_size / 1024:.1f} KB)")

    # 4. Top feature drivers
    print(f"\n[Top 10 Churn Drivers]")
    top = result.feature_importance.head(10)
    for _, row in top.iterrows():
        bar = "█" * int(row["importance"] * 50)
        print(f"  {row['feature']:<35} {bar}")

    print(f"\n{'=' * 58}")
    print("  Training complete.")
    print("=" * 58)


if __name__ == "__main__":
    main()
