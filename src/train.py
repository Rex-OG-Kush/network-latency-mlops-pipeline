from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "network_health_model.joblib"


def generate_telemetry_data(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Simulates ISP router/link telemetry metrics (latency, jitter, packet loss, utilization)."""
    rng = np.random.default_rng(seed)
    latency_ms = rng.normal(loc=28.0, scale=15.0, size=n_samples).clip(5.0, 250.0)
    jitter_ms = rng.normal(loc=4.0, scale=3.5, size=n_samples).clip(0.5, 60.0)
    packet_loss_pct = rng.exponential(scale=0.6, size=n_samples).clip(0.0, 15.0)
    bandwidth_util_pct = rng.uniform(10.0, 99.0, size=n_samples)

    # Label 1 = Degraded link (high latency, jitter, or packet loss), 0 = Healthy link
    degraded = (
        (latency_ms > 65.0)
        | (jitter_ms > 12.0)
        | (packet_loss_pct > 2.0)
        | ((bandwidth_util_pct > 90.0) & (latency_ms > 45.0))
    ).astype(int)

    return pd.DataFrame(
        {
            "latency_ms": latency_ms,
            "jitter_ms": jitter_ms,
            "packet_loss_pct": packet_loss_pct,
            "bandwidth_util_pct": bandwidth_util_pct,
            "degraded": degraded,
        }
    )


def train_and_save() -> None:
    df = generate_telemetry_data()
    features = ["latency_ms", "jitter_ms", "packet_loss_pct", "bandwidth_util_pct"]
    X = df[features]
    y = df["degraded"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print("Model Evaluation Report:")
    print(classification_report(y_test, preds))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved trained model to {MODEL_PATH}")


if __name__ == "__main__":
    train_and_save()
