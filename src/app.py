import sqlite3
from datetime import datetime, timezone
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.train import MODEL_PATH, train_and_save

DB_PATH = Path("data/predictions.db")

app = FastAPI(
    title="ISP Network Latency & Degradation MLOps API",
    description="Predicts link degradation from Layer 2/3 telemetry and logs inference audits to SQL.",
    version="1.1.0",
)


class TelemetryInput(BaseModel):
    latency_ms: float = Field(..., ge=0, description="Round-trip latency in milliseconds")
    jitter_ms: float = Field(..., ge=0, description="Packet delay variation in milliseconds")
    packet_loss_pct: float = Field(..., ge=0, le=100, description="Packet loss percentage")
    bandwidth_util_pct: float = Field(..., ge=0, le=100, description="Interface utilization %")


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inference_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                jitter_ms REAL NOT NULL,
                packet_loss_pct REAL NOT NULL,
                bandwidth_util_pct REAL NOT NULL,
                status TEXT NOT NULL,
                risk_score REAL NOT NULL
            )
            """
        )


def log_prediction(telemetry: TelemetryInput, status: str, risk_score: float) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO inference_logs (
                timestamp_utc, latency_ms, jitter_ms, packet_loss_pct,
                bandwidth_util_pct, status, risk_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                telemetry.latency_ms,
                telemetry.jitter_ms,
                telemetry.packet_loss_pct,
                telemetry.bandwidth_util_pct,
                status,
                risk_score,
            ),
        )


def load_model():
    if not Path(MODEL_PATH).exists():
        train_and_save()
    return joblib.load(MODEL_PATH)


init_db()
model = load_model()


@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None, "sql_logging": "active"}


@app.post("/predict")
def predict_link_health(telemetry: TelemetryInput):
    try:
        input_df = pd.DataFrame([telemetry.model_dump()])
        prediction = int(model.predict(input_df)[0])
        probability = round(float(model.predict_proba(input_df)[0][1]), 4)
        status = "DEGRADED" if prediction == 1 else "HEALTHY"

        log_prediction(telemetry, status, probability)

        return {
            "status": status,
            "degradation_risk_score": probability,
            "recommended_action": (
                "Trigger NOC alert & inspect MikroTik/core routing path"
                if prediction == 1
                else "Normal operation"
            ),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/logs")
def get_recent_logs(limit: int = 10):
    """Queries recent inference records from the SQL audit database."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM inference_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return {"count": len(rows), "recent_predictions": [dict(row) for row in rows]}
