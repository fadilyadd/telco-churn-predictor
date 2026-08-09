#!/usr/bin/env python3
"""
server.py — Flask API for Telco Churn Predictor
Endpoints: /predict (POST), /health (GET)
Port: 5003 | Host: 0.0.0.0
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from flask import Flask, request, jsonify
from src.pipeline import TelcoChurnPipeline

app = Flask(__name__)

# Singleton pipeline — trained once, reused for all requests
_pipeline = None


def get_pipeline() -> TelcoChurnPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = TelcoChurnPipeline()
        _pipeline.run()
    return _pipeline


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({"status": "healthy", "service": "telco-churn-predictor"})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict churn for a customer.

    Expected JSON body (all fields optional with defaults):
    {
        "gender": "Male",
        "SeniorCitizen": "No",
        "Partner": "No",
        "Dependents": "No",
        "tenure": 6,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 89.95,
        "TotalCharges": 539.70
    }

    Returns:
    {
        "churn_probability": 0.732,
        "will_churn": true,
        "risk_level": "high"
    }
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Request body must be JSON"}), 400

        p = get_pipeline()
        result = p.predict(data)
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Starting Telco Churn API server on http://0.0.0.0:5002")
    app.run(host="0.0.0.0", port=5002, debug=False)
