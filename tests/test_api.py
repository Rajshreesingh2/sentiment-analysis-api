import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from src.api.main import app

client = TestClient(app)

MOCK_RESULT = {
    "text": "This product is amazing!",
    "sentiment": "positive",
    "confidence": 0.97,
    "positive_probability": 0.97,
    "negative_probability": 0.03,
    "cached": False,
}


# ── Health ─────────────────────────────────────────────────────────────────────

def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "docs" in response.json()


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "model_type" in data


# ── Single Prediction ──────────────────────────────────────────────────────────

@patch("src.api.endpoints.prediction_service")
def test_predict_positive(mock_service):
    mock_service.predict_single.return_value = MOCK_RESULT
    response = client.post("/predict", json={"text": "This product is amazing!"})
    assert response.status_code == 200
    data = response.json()
    assert data["sentiment"] == "positive"
    assert 0.0 <= data["confidence"] <= 1.0


@patch("src.api.endpoints.prediction_service")
def test_predict_negative(mock_service):
    mock_result = {**MOCK_RESULT, "text": "Terrible experience.", "sentiment": "negative",
                   "confidence": 0.91, "positive_probability": 0.09, "negative_probability": 0.91}
    mock_service.predict_single.return_value = mock_result
    response = client.post("/predict", json={"text": "Terrible experience."})
    assert response.status_code == 200
    assert response.json()["sentiment"] == "negative"


def test_predict_empty_text():
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 422


def test_predict_whitespace_only():
    response = client.post("/predict", json={"text": "   "})
    assert response.status_code == 422


def test_predict_too_long():
    response = client.post("/predict", json={"text": "a" * 6000})
    assert response.status_code == 422


# ── Batch Prediction ───────────────────────────────────────────────────────────

@patch("src.api.endpoints.prediction_service")
def test_batch_predict(mock_service):
    mock_service.predict_batch.return_value = [MOCK_RESULT, {**MOCK_RESULT, "sentiment": "negative"}]
    response = client.post("/batch", json={"texts": ["Great!", "Awful!"]})
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 2
    assert len(data["results"]) == 2


def test_batch_empty():
    response = client.post("/batch", json={"texts": []})
    assert response.status_code == 422
