# ISP Network Latency & Degradation MLOps Pipeline

End-to-end Machine Learning Operations (MLOps) service that predicts ISP link degradation from Layer 2/3 telemetry metrics (`latency_ms`, `jitter_ms`, `packet_loss_pct`, `bandwidth_util_pct`).

## Architecture & Stack
- **ML Training (`src/train.py`):** Scikit-learn Random Forest classifier trained on network telemetry with automated model artifact serialization (`joblib`).
- **API Serving (`src/app.py`):** High-performance REST API built with **FastAPI** and Pydantic input validation (`/health` and `/predict`).
- **Containerization (`Dockerfile`):** Lightweight `python:3.11-slim` Linux container packaging the training pipeline and inference server.
- **CI/CD Automation (`.github/workflows/ci-cd.yml`):** Automated GitHub Actions workflow running `pytest` unit tests and Docker image builds on every commit.

## Quickstart (Local or Docker)
```bash
# Run with Docker
docker build -t network-latency-mlops .
docker run -p 8000:8000 network-latency-mlops

# Test prediction endpoint
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"latency_ms": 95.0, "jitter_ms": 18.0, "packet_loss_pct": 3.2, "bandwidth_util_pct": 88.0}'
```
