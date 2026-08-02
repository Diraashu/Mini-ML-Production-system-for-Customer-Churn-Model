"""FastAPI inference service for the churn model."""
import sys
sys.path.append(".")
import json

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from src.ml.data import clean
from src.ml.features import build_features

app = FastAPI(title="Churn Prediction API")

# Load once at startup, not per request (latency!)
model = joblib.load("models/model_current.joblib")
with open("models/current_version.json") as f:
    VERSION_INFO = json.load(f)


class CustomerInput(BaseModel):
    """One customer, same fields as the raw data (minus ID and Churn).
    Defaults describe a typical high-risk customer, so /docs is
    pre-filled and easy to demo."""
    gender: str = "Female"
    SeniorCitizen: int = 0
    Partner: str = "No"
    Dependents: str = "No"
    tenure: int = 2
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "No"
    StreamingMovies: str = "No"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = 85.0
    TotalCharges: float = 170.0


@app.get("/health")
def health():
    """Liveness check - also handy for monitoring later."""
    return {"status": "ok", **VERSION_INFO}


@app.post("/predict")
def predict(customer: CustomerInput):
    df = pd.DataFrame([customer.model_dump()])
    df = build_features(clean(df))          # SAME shared code as training
    proba = float(model.predict_proba(df)[:, 1][0])
    return {
        "churn_probability": round(proba, 4),
        "churn_prediction": int(proba >= 0.5),
        "model_version": VERSION_INFO["model_version"],
        "model_type": VERSION_INFO["model_type"],
    }