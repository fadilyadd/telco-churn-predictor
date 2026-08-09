"""
api/main.py — FastAPI for Telco Churn Predictor
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.pipeline import TelcoChurnPipeline

app = FastAPI(
    title="Telco Customer Churn Predictor",
    description="Predict customer churn and identify key churn drivers.",
    version="1.0.0",
)

_pipeline = None


def get_pipeline() -> TelcoChurnPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = TelcoChurnPipeline()
        _pipeline.run()
    return _pipeline


class CustomerRequest(BaseModel):
    gender: str = "Male"
    SeniorCitizen: str = "No"
    Partner: str = "No"
    Dependents: str = "No"
    tenure: int = Field(ge=0, le=100)
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "DSL"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "No"
    StreamingMovies: str = "No"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}


@app.get("/stats")
async def stats():
    p = get_pipeline()
    return p.result.stats


@app.post("/predict")
async def predict(req: CustomerRequest):
    try:
        p = get_pipeline()
        result = p.predict(req.model_dump())
        return {"prediction": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root():
    return {
        "message": "Telco Customer Churn Predictor API",
        "docs": "/docs",
        "endpoints": ["/health", "/stats", "/predict"],
    }
