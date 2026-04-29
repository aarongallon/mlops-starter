from __future__ import annotations

from pathlib import Path
import json

import joblib
import mlflow
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"


def load_data(random_state: int = 42):
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data
    y = dataset.target
    return train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=y)


def train_model(random_state: int = 42):
    X_train, X_test, y_train, y_test = load_data(random_state=random_state)

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=random_state,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds)),
        "recall": float(recall_score(y_test, preds)),
        "f1": float(f1_score(y_test, preds)),
    }

    return model, metrics


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    mlflow.set_experiment("mlops-starter")
    with mlflow.start_run(run_name="rf-baseline"):
        mlflow.log_params({"model": "RandomForestClassifier", "n_estimators": 200, "max_depth": 8})

        model, metrics = train_model(random_state=42)

        mlflow.log_metrics(metrics)

        joblib.dump(model, MODEL_PATH)
        with METRICS_PATH.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        mlflow.log_artifact(str(MODEL_PATH))
        mlflow.log_artifact(str(METRICS_PATH))

    print(f"Saved model to {MODEL_PATH}")
    print(f"Metrics: {metrics}")


if __name__ == "__main__":
    main()
