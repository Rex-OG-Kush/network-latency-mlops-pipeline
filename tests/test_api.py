from fastapi.testclient import TestClient
from src.app import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict_healthy_link():
    payload = {
        "latency_ms": 18.5,
        "jitter_ms": 2.1,
        "packet_loss_pct": 0.0,
        "bandwidth_util_pct": 42.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "HEALTHY"
    assert data["degradation_risk_score"] < 0.5


def test_predict_degraded_link():
    payload = {
        "latency_ms": 115.0,
        "jitter_ms": 24.0,
        "packet_loss_pct": 4.5,
        "bandwidth_util_pct": 94.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "DEGRADED"
    assert data["degradation_risk_score"] >= 0.5
