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


def test_device_discovery_and_gateway_recovery(monkeypatch):
    from unittest.mock import Mock
    from backend.spotify_client import SpotifyClient
    monkeypatch.setattr("backend.spotify_client.time.sleep", lambda _: None)
    spotify = SpotifyClient("test", "test")
    spotify.access_token = "test"
    spotify.expires_at = float("inf")
    responses = [
        Mock(status_code=204),
        Mock(status_code=200, json=lambda: {"devices": [{"id": "desktop"}]}),
        Mock(status_code=502),
        Mock(status_code=200, json=lambda: {"device": {"id": "desktop"}, "is_playing": True}),
    ]
    send = Mock(side_effect=responses)
    monkeypatch.setattr(spotify, "_send", send)
    assert spotify.play_pause() == "playing"
    assert send.call_args_list[2].kwargs["params"] == {"device_id": "desktop"}
    assert send.call_count == 4


def test_spotify_failure_is_json(monkeypatch):
    from backend.spotify_client import SpotifyClient, SpotifyUnavailable
    def unavailable(self):
        raise SpotifyUnavailable("Spotify unavailable")
    monkeypatch.setattr(SpotifyClient, "play_pause", unavailable)
    with TestClient(app) as client:
        response = client.post("/control", json={"action": "play_pause"})
        assert response.status_code == 502
        assert response.json()["detail"] == "Spotify unavailable"


def test_gateway_fallback_uses_active_player(monkeypatch):
    from unittest.mock import Mock, call
    from backend.spotify_client import SpotifyClient, SpotifyUnavailable
    monkeypatch.setattr("backend.spotify_client.time.sleep", lambda _: None)
    client = SpotifyClient("test", "test")
    client.current_track = Mock(return_value={"device": {"id": "desktop"}, "is_playing": True})
    client._request = Mock(side_effect=[SpotifyUnavailable(), None])
    assert client.play_pause() == "paused"
    assert client._request.call_args_list == [
        call("PUT", "/me/player/pause", params={"device_id": "desktop"}),
        call("PUT", "/me/player/pause"),
    ]


def test_resume_after_two_gateway_failures(monkeypatch):
    from unittest.mock import Mock, call
    from backend.spotify_client import SpotifyClient, SpotifyUnavailable
    monkeypatch.setattr("backend.spotify_client.time.sleep", lambda _: None)
    client = SpotifyClient("test", "test")
    client.current_track = Mock(return_value={"device": {"id": "desktop"}, "is_playing": False})
    client._request = Mock(side_effect=[SpotifyUnavailable(), SpotifyUnavailable(), None])
    assert client.play_pause() == "playing"
    assert client._request.call_args == call("PUT", "/me/player",
                                           json={"device_ids": ["desktop"], "play": True})


def test_no_retry_on_changed_device(monkeypatch):
    import pytest
    from unittest.mock import Mock
    from backend.spotify_client import SpotifyClient, SpotifyUnavailable, SpotifyError
    monkeypatch.setattr("backend.spotify_client.time.sleep", lambda _: None)
    client = SpotifyClient("test", "test")
    client.current_track = Mock(side_effect=[
        {"device": {"id": name}, "is_playing": True} for name in ("desktop", "phone")
    ])
    client._request = Mock(side_effect=SpotifyUnavailable())
    with pytest.raises(SpotifyError, match="changed devices"):
        client.play_pause()
    assert client._request.call_count == 1


def test_gestures_dispatch_to_spotify(monkeypatch):
    import httpx
    from backend.spotify_client import SpotifyClient
    commands = []
    def send(transport, request):
        commands.append((request.method, request.url.path.split("/v1")[1]))
        return httpx.Response(204)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    monkeypatch.setattr(SpotifyClient, "current_track", lambda self: {
        "device": {"id": "test", "volume_percent": 42},
        "track": {"uri": "spotify:track:test", "name": "test"}, "is_playing": True})
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "test")
    with TestClient(app, base_url="https://example.org") as client:
        client.get("/auth/login", follow_redirects=False)
        spotify = app.state.sessions[client.cookies["gg_session"]][1]
        spotify.access_token = "test"
        spotify.expires_at = float("inf")
        for gesture in ["open_palm", "pinch", "two_fingers", "thumbs_up", "swipe_left"]:
            assert client.post("/control", json={"gesture": gesture}).status_code == 200
    assert commands == [("PUT", "/me/player/pause"), ("PUT", "/me/player/volume"),
                        ("POST", "/me/player/next"), ("PUT", "/me/library"),
                        ("POST", "/me/player/previous")]
