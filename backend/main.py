"""
Phase 6: FastAPI Backend for GestureGroove.

Endpoints:
    POST /predict      -> Classify 21 hand landmarks into a gesture + confidence
    POST /control      -> Execute a Spotify action (from gesture or explicit action)
    GET  /auth/login   -> Redirect user to Spotify PKCE login
    GET  /auth/callback -> Handle Spotify OAuth callback & store tokens
    GET  /now-playing  -> Return current track, device, and auth status
"""

from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi import Request
from threading import Lock
import secrets
import time
from fastapi.responses import FileResponse, RedirectResponse, JSONResponse
from requests import RequestException
from fastapi.staticfiles import StaticFiles
import joblib
from pydantic import BaseModel, Field

from backend.landmarks import NUM_LANDMARKS, normalize_landmarks
from backend.spotify_client import SpotifyClient, SpotifyError, SpotifyUnavailable

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_PATH = PROJECT_ROOT / "backend" / "gesture_config.json"
FRONTEND_DIR = PROJECT_ROOT / "frontend"


class PredictRequest(BaseModel):
    landmarks: list[list[float]] = Field(
        ...,
        min_length=NUM_LANDMARKS,
        max_length=NUM_LANDMARKS,
        description="Exactly 21 [x, y, z] hand landmarks.",
    )
    handedness: str | None = Field(default="Right", description="'Left' or 'Right'")


class PredictResponse(BaseModel):
    gesture: str
    confidence: float
    metadata: dict[str, Any]


class ControlRequest(BaseModel):
    gesture: str | None = None
    action: str | None = None


def _load_gesture_config() -> dict[str, str]:
    if not CONFIG_PATH.exists():
        return {}
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML model, scaler, gesture config, and session storage once at startup."""
    app.state.classifier = joblib.load(MODELS_DIR / "gesture_model.joblib")
    app.state.scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    app.state.gesture_config = _load_gesture_config()

    app.state.sessions = {}
    yield
    app.state.sessions.clear()


app = FastAPI(title="GestureGroove API", lifespan=lifespan)
SESSION_TTL = 12 * 3600
session_lock = Lock()


def new_client():
    origin = os.getenv("RENDER_EXTERNAL_URL") or "http://127.0.0.1:8000"
    return SpotifyClient(
        client_id=os.getenv("SPOTIFY_CLIENT_ID", "").strip(),
        redirect_uri=os.getenv("SPOTIFY_BACKEND_REDIRECT_URI") or origin.rstrip("/") + "/auth/callback",
    )


def session_client(request: Request):
    with session_lock:
        entry = app.state.sessions.get(request.cookies.get("gg_session"))
        if entry and entry[0] > time.monotonic():
            return entry[1]
    return new_client()


@app.exception_handler(RequestException)
async def spotify_network_error(request: Request, exc: RequestException):
    return JSONResponse(status_code=502, content={"detail": "Spotify did not respond correctly. Try again shortly."})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    """Normalize 21 landmarks and return the predicted gesture + confidence."""
    try:
        features = normalize_landmarks(req.landmarks, handedness=req.handedness)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    scaled = app.state.scaler.transform(features.reshape(1, -1))
    probs = app.state.classifier.predict_proba(scaled)[0]
    best_idx = int(probs.argmax())
    gesture = str(app.state.classifier.classes_[best_idx])
    confidence = float(probs[best_idx])

    return PredictResponse(
        gesture=gesture,
        confidence=round(confidence, 4),
        metadata={
            "handedness": req.handedness,
            "mapped_action": app.state.gesture_config.get(gesture, "none"),
        },
    )


@app.post("/control")
def control(request: Request, req: ControlRequest) -> dict[str, Any]:
    """Execute a Spotify playback/library action."""
    action = req.action
    if not action and req.gesture:
        action = app.state.gesture_config.get(req.gesture)

    if not action or action == "none":
        return {"status": "ignored", "current_track": None}

    spotify = session_client(request)
    action_map = {
        "play_pause": spotify.play_pause,
        "next": spotify.next,
        "previous": spotify.previous,
        "like": spotify.like,
        "toggle_mute": spotify.toggle_mute,
    }
    fn = action_map.get(action)
    if not fn:
        raise HTTPException(status_code=400, detail=f"Unknown action: {action}")

    try:
        status = fn()
    except SpotifyUnavailable as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except SpotifyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        track_info = spotify.current_track()
    except (SpotifyError, RequestException):
        track_info = None
    return {"status": status, "current_track": track_info}


@app.get("/auth/login")
def auth_login() -> RedirectResponse:
    """Redirect the browser to Spotify's OAuth PKCE authorization page."""
    spotify = new_client()
    if not spotify.client_id:
        raise HTTPException(status_code=500, detail="SPOTIFY_CLIENT_ID is not configured.")
    response = RedirectResponse(url=spotify.get_auth_url())
    sid = secrets.token_urlsafe(32)
    with session_lock:
        sessions = app.state.sessions
        now = time.monotonic()
        while sessions:
            oldest = next(iter(sessions))
            if len(sessions) < 1024 and sessions[oldest][0] > now:
                break
            del sessions[oldest]
        sessions[sid] = (now + SESSION_TTL, spotify)
    response.set_cookie("gg_session", sid, max_age=SESSION_TTL, httponly=True,
                        secure=spotify.redirect_uri.startswith("https://"), samesite="lax")
    return response


@app.get("/auth/callback")
def auth_callback(request: Request, code: str | None = None, state: str | None = None, error: str | None = None):
    """Handle Spotify's OAuth callback and redirect back to the frontend."""
    if error:
        raise HTTPException(status_code=400, detail=f"Spotify auth error: {error}")
    if not code or not state:
        raise HTTPException(status_code=400, detail="Missing code or state parameter.")
    try:
        session_client(request).handle_callback(code=code, state=state)
    except SpotifyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return RedirectResponse(url="/")


@app.get("/now-playing")
def now_playing(request: Request) -> dict[str, Any]:
    """Return authentication status and currently playing track."""
    spotify = session_client(request)
    if not spotify.is_authenticated():
        return {"authenticated": False, "is_playing": False, "device": None, "track": None}
    try:
        info = spotify.current_track()
        return {"authenticated": True, **info}
    except SpotifyError as exc:
        return {"authenticated": True, "error": str(exc), "is_playing": False, "track": None}


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def serve_index():
        index_file = FRONTEND_DIR / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return {"message": "GestureGroove API is running. Frontend not built yet."}
