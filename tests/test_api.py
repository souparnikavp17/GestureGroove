"""Tests for the FastAPI /predict endpoint."""

from fastapi.testclient import TestClient
import numpy as np

from backend.main import app


def _sample_landmarks() -> list[list[float]]:
    rng = np.random.default_rng(7)
    pts = rng.normal(0.5, 0.05, size=(21, 3))
    pts[0] = [0.5, 0.7, 0.0]
    pts[9] = [0.5, 0.5, 0.0]
    return pts.tolist()


def test_predict_valid_landmarks():
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            json={"landmarks": _sample_landmarks(), "handedness": "Right"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "gesture" in body
        assert 0.0 <= body["confidence"] <= 1.0
        assert "mapped_action" in body["metadata"]


def test_predict_rejects_wrong_landmark_count():
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            json={"landmarks": [[0.1, 0.2, 0.0]] * 20},
        )
        assert resp.status_code == 422
