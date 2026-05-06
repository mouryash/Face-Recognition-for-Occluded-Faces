import pytest
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)

def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert "models" in data

def test_status():
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert "models_loaded" in data
    assert "detections" in data

def test_users():
    response = client.get("/api/users")
    assert response.status_code == 200
    assert "users" in response.json()

def test_analytics():
    response = client.get("/api/analytics")
    assert response.status_code == 200
    data = response.json()
    assert "total_detections" in data
    assert "known_detections" in data
    assert "unknown_detections" in data
    assert "alerts_today" in data