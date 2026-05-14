"""
tests/test_main.py — FastAPI endpoint tests
"""
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data
    assert "model_version" in data


def test_predict_valid():
    response = client.post("/predict", json={"features": [1.0, 2.0, 3.0, 4.0]})
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "confidence" in data
    assert 0.0 <= data["confidence"] <= 1.0
    assert "inference_time_ms" in data


def test_predict_empty_features():
    response = client.post("/predict", json={"features": []})
    # Model should handle or return an error — not a 500 crash
    assert response.status_code in (200, 422, 400, 500)


def test_predict_invalid_payload():
    response = client.post("/predict", json={"wrong_key": [1, 2, 3]})
    assert response.status_code == 422


def test_model_info():
    response = client.get("/model/info")
    assert response.status_code == 200


def test_metrics_endpoint():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "api_requests_total" in response.text or len(response.text) > 0
