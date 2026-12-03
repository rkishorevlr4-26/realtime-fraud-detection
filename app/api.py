import time
from pathlib import Path
from typing import Dict, List
import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

app = FastAPI(
    title="Real-Time Credit Card Fraud Detection API",
    description="Low-latency fraud scoring microservice combining Cost-Sensitive XGBoost, Isolation Forest anomaly detection, and SHAP explainability.",
    version="1.0.0",
)

# Load production artifacts once at startup
xgb_model = xgb.XGBClassifier()
xgb_model.load_model(MODELS_DIR / "xgb_fraud_model.json")

artifacts = joblib.load(MODELS_DIR / "fraud_scoring_artifacts.joblib")
iso_forest = artifacts["iso_forest"]
iso_min = artifacts["iso_min"]
iso_max = artifacts["iso_max"]
OPTIMAL_THRESHOLD = artifacts["optimal_threshold"]
FEATURE_COLS = artifacts["feature_cols"]

explainer = shap.TreeExplainer(xgb_model)


class TransactionRequest(BaseModel):
    tx_id: str = Field(..., example="TXN_984210")
    features: Dict[str, float] = Field(
        ..., description="Dictionary mapping all 37 engineered feature names to scaled values."
    )


class FraudPredictionResponse(BaseModel):
    tx_id: str
    fraud_probability: float
    anomaly_score: float
    decision: str
    threshold_used: float
    top_risk_drivers: List[Dict[str, float]]
    latency_ms: float


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model": "Cost-Sensitive XGBoost + IsolationForest",
        "optimal_threshold": round(OPTIMAL_THRESHOLD, 4),
        "expected_features": len(FEATURE_COLS),
    }


@app.post("/predict", response_model=FraudPredictionResponse)
def predict_fraud(payload: TransactionRequest):
    start_time = time.perf_counter()

    missing = [col for col in FEATURE_COLS if col not in payload.features]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required features ({len(missing)}): {missing[:5]}...",
        )

    # Order features identically to training schema
    row = pd.DataFrame([[payload.features[col] for col in FEATURE_COLS]], columns=FEATURE_COLS)

    # 1. Supervised Cost-Sensitive XGBoost Fraud Probability
    fraud_prob = float(xgb_model.predict_proba(row)[0, 1])

    # 2. Unsupervised Isolation Forest Anomaly Score (0 to 1)
    raw_iso = float(-iso_forest.decision_function(row)[0])
    anomaly_score = float(np.clip((raw_iso - iso_min) / (iso_max - iso_min + 1e-8), 0.0, 1.0))

    # 3. Tiered Banking Decision Policy
    if fraud_prob >= OPTIMAL_THRESHOLD:
        decision = "BLOCK"
    elif fraud_prob >= OPTIMAL_THRESHOLD * 0.5 or anomaly_score >= 0.85:
        decision = "STEP_UP_OTP"
    else:
        decision = "APPROVE"

    # 4. Local SHAP Attribution (Top 3 Risk Drivers)
    shap_vals = explainer.shap_values(row)[0]
    top_indices = np.argsort(np.abs(shap_vals))[::-1][:3]
    top_drivers = [
        {FEATURE_COLS[idx]: round(float(shap_vals[idx]), 4)} for idx in top_indices
    ]

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return FraudPredictionResponse(
        tx_id=payload.tx_id,
        fraud_probability=round(fraud_prob, 4),
        anomaly_score=round(anomaly_score, 4),
        decision=decision,
        threshold_used=round(OPTIMAL_THRESHOLD, 4),
        top_risk_drivers=top_drivers,
        latency_ms=latency_ms,
    )
