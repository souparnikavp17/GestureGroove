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


def test_render_sessions(monkeypatch):
    from urllib.parse import parse_qs, urlparse
    monkeypatch.setenv("RENDER_EXTERNAL_URL", "https://demo.onrender.com")
    monkeypatch.delenv("SPOTIFY_BACKEND_REDIRECT_URI", raising=False)
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "demo")
    with TestClient(app, base_url="https://demo.onrender.com") as client:
        assert client.get("/health").status_code == 200
        assert client.get("/").status_code == 200
        login = client.get("/auth/login", follow_redirects=False)
        query = parse_qs(urlparse(login.headers["location"]).query)
        assert query["redirect_uri"] == ["https://demo.onrender.com/auth/callback"]
        first = app.state.sessions[client.cookies["gg_session"]][1]
        assert first.token_cache_path is None
        assert query["state"][0] in first._pending_verifiers
        client.cookies.clear()
        client.get("/auth/login", follow_redirects=False)
        assert client.get("/auth/callback", params={
            "code": "fake", "state": query["state"][0]
        }).status_code == 400
