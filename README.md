# MLOps Starter Project

A hands-on starter MLOps project that covers:
- model training with experiment tracking (MLflow)
- artifact versioning readiness (DVC)
- model serving with FastAPI
- CI tests with GitHub Actions

## Project layout

- `src/train.py` - trains classifier, logs to MLflow, saves model artifact
- `app/main.py` - FastAPI prediction API
- `tests/` - basic API and training tests
- `monitoring/data_quality.py` - simple data drift proxy check script

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
uvicorn app.main:app --reload
```

Open docs at `http://127.0.0.1:8000/docs`.

## MLflow

Run:

```bash
mlflow ui
```

Then open `http://127.0.0.1:5000`.

## DVC (optional setup)

```bash
git init
dvc init
dvc add models/model.joblib
```

