"""
Phase 5: Spotify Web API Client (OAuth 2.0 PKCE + Playback Controls).

Provides SpotifyClient with:
- PKCE login URL generation, callback token exchange, and automatic token refresh
- play_pause(), next(), previous(), like(), toggle_mute(), current_track()
- Graceful handling of no active device (204/404) and Premium-only /
  unsupported-volume errors (403).
"""

import base64
import hashlib
import json
from pathlib import Path
import secrets
import time
import urllib.parse
from typing import Any

import requests

SPOTIFY_AUTH_URL = "https://accounts.spotify.com/authorize"
SPOTIFY_TOKEN_URL = "https://accounts.spotify.com/api/token"
SPOTIFY_API_BASE = "https://api.spotify.com/v1"

SCOPES = " ".join([
    "user-read-playback-state",
    "user-modify-playback-state",
    "user-read-currently-playing",
    "user-library-modify",
])


class SpotifyError(Exception):
    """Raised for user-facing Spotify API errors (e.g., not logged in, no device)."""


class SpotifyClient:
    """Manages Spotify OAuth 2.0 PKCE tokens and playback control."""

    def __init__(
        self,
        client_id: str,
        redirect_uri: str,
        token_cache_path: Path | None = None,
    ) -> None:
        self.client_id = client_id
        self.redirect_uri = redirect_uri
        self.token_cache_path = token_cache_path

        self.access_token: str | None = None
        self.refresh_token: str | None = None
        self.expires_at: float = 0.0

        # PKCE state for in-flight login
        self._pending_verifiers: dict[str, str] = {}
        # Remember volume before muting
        self._previous_volume: int = 50
        # Reuse TCP/TLS connections to Spotify across requests
        self._http = requests.Session()
        self.last_track_state: dict[str, Any] | None = None

        self._load_tokens()

    # ------------------------------------------------------------------
    # OAuth 2.0 PKCE
    # ------------------------------------------------------------------
    def is_authenticated(self) -> bool:
        return bool(self.access_token or self.refresh_token)

    def get_auth_url(self) -> str:
        """Generate a Spotify PKCE authorization URL and remember its code_verifier."""
        code_verifier = secrets.token_urlsafe(64)
        digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
        code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
        state = secrets.token_urlsafe(16)
        self._pending_verifiers[state] = code_verifier

        params = urllib.parse.urlencode({
            "client_id": self.client_id,
            "response_type": "code",
            "redirect_uri": self.redirect_uri,
            "scope": SCOPES,
            "state": state,
            "code_challenge_method": "S256",
            "code_challenge": code_challenge,
        })
        return f"{SPOTIFY_AUTH_URL}?{params}"

    def handle_callback(self, code: str, state: str) -> None:
        """Exchange the authorization code for access + refresh tokens."""
        code_verifier = self._pending_verifiers.pop(state, None)
        if not code_verifier:
            raise SpotifyError("Invalid or expired OAuth state. Please log in again.")

        resp = self._http.post(
            SPOTIFY_TOKEN_URL,
            data={
                "grant_type": "authorization_code",
                "client_id": self.client_id,
                "code": code,
                "redirect_uri": self.redirect_uri,
                "code_verifier": code_verifier,
            },
            timeout=10,
        )
        resp.raise_for_status()
        self._store_token_response(resp.json())

    def _refresh_access_token(self) -> None:
        """Use the refresh_token to get a fresh access_token."""
        if not self.refresh_token:
            raise SpotifyError("Not authenticated with Spotify. Please log in.")

        resp = self._http.post(
            SPOTIFY_TOKEN_URL,
            data={
                "grant_type": "refresh_token",
                "client_id": self.client_id,
                "refresh_token": self.refresh_token,
            },
            timeout=10,
        )
        if resp.status_code >= 400:
            raise SpotifyError("Session expired. Please log in to Spotify again.")
        self._store_token_response(resp.json())

    def _store_token_response(self, data: dict[str, Any]) -> None:
        self.access_token = data["access_token"]
        if "refresh_token" in data:
            self.refresh_token = data["refresh_token"]
        expires_in = int(data.get("expires_in", 3600))
        self.expires_at = time.time() + expires_in - 30
        self._save_tokens()

    def _save_tokens(self) -> None:
        if self.token_cache_path is None:
            return
        self.token_cache_path.write_text(
            json.dumps({
                "access_token": self.access_token,
                "refresh_token": self.refresh_token,
                "expires_at": self.expires_at,
            }),
            encoding="utf-8",
        )

    def _load_tokens(self) -> None:
        if self.token_cache_path is None or not self.token_cache_path.exists():
            return
        try:
            data = json.loads(self.token_cache_path.read_text(encoding="utf-8"))
            self.access_token = data.get("access_token")
            self.refresh_token = data.get("refresh_token")
            self.expires_at = float(data.get("expires_at", 0.0))
        except (OSError, ValueError):
            pass

    # ------------------------------------------------------------------
    # HTTP helper
    # ------------------------------------------------------------------
    def _request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        if not self.is_authenticated():
            raise SpotifyError("Not logged in to Spotify.")

        if time.time() >= self.expires_at:
            self._refresh_access_token()

        headers = kwargs.pop("headers", {})
        headers["Authorization"] = f"Bearer {self.access_token}"
        url = f"{SPOTIFY_API_BASE}{path}"

        resp = self._http.request(method, url, headers=headers, timeout=10, **kwargs)
        if resp.status_code == 401 and self.refresh_token:
            self._refresh_access_token()
            headers["Authorization"] = f"Bearer {self.access_token}"
            resp = self._http.request(method, url, headers=headers, timeout=10, **kwargs)

        if resp.status_code == 404:
            raise SpotifyError("No active Spotify device found. Open Spotify and play a track.")
        if resp.status_code == 403:
            raise SpotifyError(
                "Spotify rejected this action (requires Premium or device does not support it)."
            )
        resp.raise_for_status()
        return resp

    # ------------------------------------------------------------------
    # Playback & Library Actions
    # ------------------------------------------------------------------
    def current_track(self) -> dict[str, Any]:
        """Return simplified info about the currently playing track and device."""
        resp = self._request("GET", "/me/player")
        if resp.status_code == 204 or not resp.text:
            state = {"is_playing": False, "device": None, "track": None}
            self.last_track_state = state
            return state

        data = resp.json()
        item = data.get("item") or {}
        device = data.get("device") or {}
        images = (item.get("album") or {}).get("images") or []
        state = {
            "is_playing": bool(data.get("is_playing", False)),
            "device": {
                "name": device.get("name"),
                "type": device.get("type"),
                "volume_percent": device.get("volume_percent"),
                "supports_volume": device.get("supports_volume", True),
            },
            "track": {
                "id": item.get("id"),
                "uri": item.get("uri"),
                "name": item.get("name"),
                "artists": ", ".join(a["name"] for a in item.get("artists", [])),
                "album_art": images[0]["url"] if images else None,
            }
            if item
            else None,
        }
        self.last_track_state = state
        return state

    def play_pause(self) -> str:
        """Toggle between play and pause."""
        state = self.current_track()
        if not state.get("device"):
            raise SpotifyError("No active Spotify device found.")
        if state["is_playing"]:
            self._request("PUT", "/me/player/pause")
            state["is_playing"] = False
            return "paused"
        self._request("PUT", "/me/player/play")
        state["is_playing"] = True
        return "playing"

    def next(self) -> str:
        """Skip to the next track."""
        self.last_track_state = None
        self._request("POST", "/me/player/next")
        return "skipped_next"

    def previous(self) -> str:
        """Go back to the previous track."""
        self.last_track_state = None
        self._request("POST", "/me/player/previous")
        return "skipped_previous"

    def like(self) -> str:
        """Save the currently playing track to the user's library (modern /me/library)."""
        state = self.current_track()
        track = state.get("track")
        if not track or not track.get("uri"):
            raise SpotifyError("No track is currently playing to like.")
        self._request("PUT", "/me/library", params={"uris": track["uri"]})
        return f"liked:{track['name']}"

    def toggle_mute(self) -> str:
        """Mute (volume=0) or restore the previous volume."""
        state = self.current_track()
        device = state.get("device")
        if not device:
            raise SpotifyError("No active Spotify device found.")
        if not device.get("supports_volume", True):
            raise SpotifyError("Active Spotify device does not support volume control.")

        current_vol = device.get("volume_percent")
        if current_vol is None:
            raise SpotifyError("Volume information unavailable for this device.")

        if current_vol > 0:
            self._previous_volume = int(current_vol)
            self._request("PUT", "/me/player/volume", params={"volume_percent": 0})
            device["volume_percent"] = 0
            return "muted"

        restore_vol = self._previous_volume if self._previous_volume > 0 else 50
        self._request("PUT", "/me/player/volume", params={"volume_percent": restore_vol})
        device["volume_percent"] = restore_vol
        return f"unmuted:{restore_vol}"
