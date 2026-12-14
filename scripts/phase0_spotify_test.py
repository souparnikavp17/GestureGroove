"""
Phase 0: Spotify OAuth 2.0 (PKCE) + Play/Pause Test Script.

This script verifies two things before we build the rest of GestureGroove:
1. You can log into Spotify from Python using OAuth 2.0 Authorization Code Flow
   with PKCE (Proof Key for Code Exchange) — no client_secret needed!
2. Your Spotify account & active device can be controlled via the Web API
   (reading the current track and toggling play/pause).

Usage:
    python scripts/phase0_spotify_test.py
"""

import base64
import hashlib
import http.server
import os
import secrets
import sys
import urllib.parse
import webbrowser
from dotenv import load_dotenv
import requests

SPOTIFY_AUTH_URL = "https://accounts.spotify.com/authorize"
SPOTIFY_TOKEN_URL = "https://accounts.spotify.com/api/token"
SPOTIFY_API_BASE = "https://api.spotify.com/v1"

# Permissions (scopes) our app needs from the user:
SCOPES = " ".join([
    "user-read-playback-state",     # Read active device, volume, play/pause state
    "user-modify-playback-state",   # Play, pause, next, previous, volume
    "user-read-currently-playing",  # Read current track title, artist, album art
    "user-library-modify",          # Like / save songs to library
])


def generate_pkce_pair() -> tuple[str, str]:
    """
    Create a PKCE (code_verifier, code_challenge) pair.

    - code_verifier: a high-entropy random secret kept in memory by this script.
    - code_challenge: SHA-256 hash of code_verifier, base64url-encoded (no '=' padding).
      We send the challenge in the login URL, and later prove we started the login
      by sending the original code_verifier when exchanging the code for a token.
    """
    code_verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return code_verifier, code_challenge


def wait_for_auth_code(host: str, port: int, expected_path: str, expected_state: str) -> str:
    """
    Start a tiny temporary HTTP server on 127.0.0.1:<port> to catch Spotify's
    redirect after the user clicks 'Agree' in the browser.
    """
    auth_result: dict[str, str | None] = {"code": None, "error": None}

    class CallbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != expected_path:
                self.send_response(404)
                self.end_headers()
                return

            params = urllib.parse.parse_qs(parsed.query)
            state = params.get("state", [None])[0]

            if state != expected_state:
                auth_result["error"] = "State mismatch (possible CSRF)."
            elif "error" in params:
                auth_result["error"] = params["error"][0]
            elif "code" in params:
                auth_result["code"] = params["code"][0]
            else:
                auth_result["error"] = "No authorization code returned."

            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            if auth_result["code"]:
                self.wfile.write(
                    b"<h1>Spotify login successful!</h1>"
                    b"<p>You can close this tab and return to your terminal.</p>"
                )
            else:
                self.wfile.write(
                    f"<h1>Login failed</h1><p>{auth_result['error']}</p>".encode("utf-8")
                )

        def log_message(self, format: str, *args: object) -> None:
            # Silence default HTTP server logs so terminal output stays clean.
            return

    server = http.server.HTTPServer((host, port), CallbackHandler)
    try:
        # Handle requests until we receive the callback (ignore stray favicon requests).
        while auth_result["code"] is None and auth_result["error"] is None:
            server.handle_request()
    finally:
        server.server_close()

    if auth_result["error"]:
        raise RuntimeError(f"Spotify authorization failed: {auth_result['error']}")
    assert auth_result["code"] is not None
    return auth_result["code"]


def exchange_code_for_token(
    client_id: str,
    redirect_uri: str,
    code: str,
    code_verifier: str,
) -> dict:
    """Exchange the one-time authorization code + code_verifier for access & refresh tokens."""
    response = requests.post(
        SPOTIFY_TOKEN_URL,
        data={
            "grant_type": "authorization_code",
            "client_id": client_id,
            "code": code,
            "redirect_uri": redirect_uri,
            "code_verifier": code_verifier,
        },
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def test_playback_toggle(access_token: str) -> None:
    """Read current playback state and toggle play/pause on the active device."""
    headers = {"Authorization": f"Bearer {access_token}"}

    # 1. Check current playback state
    state_resp = requests.get(f"{SPOTIFY_API_BASE}/me/player", headers=headers, timeout=10)
    if state_resp.status_code == 204:
        print("\nNo active Spotify device found!")
        print("Open Spotify on your computer or phone, play a song, and run this script again.")
        return
    state_resp.raise_for_status()

    playback = state_resp.json()
    device = playback.get("device", {})
    item = playback.get("item") or {}
    is_playing = playback.get("is_playing", False)

    track_name = item.get("name", "Unknown track")
    artists = ", ".join(a["name"] for a in item.get("artists", [])) or "Unknown artist"
    print(f"\nActive device: {device.get('name')} ({device.get('type')})")
    print(f"Current track: {track_name} — {artists}")
    print(f"Currently playing: {is_playing}")

    # 2. Toggle play / pause
    action = "pause" if is_playing else "play"
    toggle_resp = requests.put(
        f"{SPOTIFY_API_BASE}/me/player/{action}",
        headers=headers,
        timeout=10,
    )

    if toggle_resp.status_code == 403:
        print("\nError 403 Forbidden: Playback control requires a Spotify Premium account.")
        return
    if toggle_resp.status_code == 404:
        print("\nError 404: No active device found.")
        return

    toggle_resp.raise_for_status()
    print(f"Success! Sent '{action}' command to Spotify.")


def main() -> None:
    load_dotenv()

    client_id = os.getenv("SPOTIFY_CLIENT_ID", "").strip()
    redirect_uri = os.getenv(
        "SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8888/callback"
    ).strip()

    if not client_id or client_id == "your_spotify_client_id_here":
        print("ERROR: SPOTIFY_CLIENT_ID is not set.")
        print("1. Copy .env.example to .env")
        print("2. Paste your Client ID from https://developer.spotify.com/dashboard")
        sys.exit(1)

    parsed_redirect = urllib.parse.urlparse(redirect_uri)
    host = parsed_redirect.hostname or "127.0.0.1"
    port = parsed_redirect.port or 8888
    path = parsed_redirect.path or "/callback"

    code_verifier, code_challenge = generate_pkce_pair()
    state = secrets.token_urlsafe(16)

    auth_params = urllib.parse.urlencode({
        "client_id": client_id,
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "scope": SCOPES,
        "state": state,
        "code_challenge_method": "S256",
        "code_challenge": code_challenge,
    })
    auth_url = f"{SPOTIFY_AUTH_URL}?{auth_params}"

    print("Opening Spotify login in your browser...")
    print(f"If it doesn't open automatically, visit:\n{auth_url}\n")
    webbrowser.open(auth_url)

    code = wait_for_auth_code(host, port, path, state)
    tokens = exchange_code_for_token(client_id, redirect_uri, code, code_verifier)
    print("OAuth PKCE token exchange succeeded!")

    test_playback_toggle(tokens["access_token"])


if __name__ == "__main__":
    main()
