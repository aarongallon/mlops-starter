from __future__ import annotations

import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.datasets import load_breast_cancer

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))

app = FastAPI(title="MLOps Starter API", version="0.1.0")


class PredictRequest(BaseModel):
    features: list[float] = Field(..., description="30 numeric features")


class PredictResponse(BaseModel):
    prediction: int
    label: str


def _load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Train with: python src/train.py")
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_path": str(MODEL_PATH)}


@app.get("/example")
def example_payload():
    dataset = load_breast_cancer(as_frame=True)
    row = dataset.data.iloc[0].tolist()
    return {"features": row}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    if len(payload.features) != 30:
        raise HTTPException(status_code=400, detail="Expected 30 features")

    model = _load_model()
    frame = pd.DataFrame([payload.features])
    pred = int(model.predict(frame)[0])
    label = "malignant" if pred == 0 else "benign"

    return PredictResponse(prediction=pred, label=label)
