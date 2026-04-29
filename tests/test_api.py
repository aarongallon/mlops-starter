from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200


def test_predict_bad_length():
    resp = client.post("/predict", json={"features": [1.0, 2.0]})
    assert resp.status_code == 400
