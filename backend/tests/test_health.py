"""Unit tests for Step 1 backend health and mock-score endpoints."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_returns_ok() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_mock_score_returns_two_measure_alphatex() -> None:
    response = client.get("/api/mock-score")
    assert response.status_code == 200
    data = response.json()
    assert data["bpm"] == 90
    assert data["time_signature"] == "4/4"
    assert data["instrument"] == "guitar"
    assert "\\instrument 25" in data["alphatex"]
    assert "|" in data["alphatex"]
