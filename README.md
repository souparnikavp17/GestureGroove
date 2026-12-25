# GestureGroove

A gesture-controlled Spotify web app powered by **MediaPipe Hands**, **scikit-learn**, **FastAPI**, and **Spotify Web API (OAuth 2.0 PKCE)**.

**[Open GestureGroove on Render](https://gesturegroove.onrender.com/)**

## Try the live app

1. Open Spotify and start a song on the device you want to control. Playback controls require Spotify Premium.
2. Open [GestureGroove](https://gesturegroove.onrender.com/), select **Connect Spotify**, and sign in with the same account.
3. Allow camera access and keep the GestureGroove tab visible. Hold an open palm to pause, then lower your hand before repeating the gesture.

If the app has been idle, the first visit may take a moment while the free Render service starts. If Spotify disconnects after a restart, select **Connect Spotify** again.

## Gestures

| Gesture | Type | Spotify Action |
| :--- | :--- | :--- |
| Open Palm | Static | Play / Pause |
| Thumbs Up | Static | Like Song (`PUT /v1/me/library`) |
| Two Fingers | Static | Next Track |
| Pinch | Static | Mute / Unmute (remembers previous volume) |
| Swipe Left | Dynamic (wrist x over 15 frames) | Previous Track |
| Neutral | Static | No action |

## Run locally

1. **Create & activate virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure Spotify:**
   - Create an app in the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard).
   - Add Redirect URIs:
     - `http://127.0.0.1:8000/auth/callback` (web app)
     - `http://127.0.0.1:8888/callback` (Phase 0 CLI test)
   - Copy `.env.example` to `.env` and set `SPOTIFY_CLIENT_ID`.

3. **Run the web app:**
   ```bash
   uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
   ```
   Open **http://127.0.0.1:8000** in your browser, click **Connect Spotify**, and start controlling playback with your hand!

## Training Your Own Model
```bash
python data_collection/collect_data.py   # Run 2-3+ sessions
python training/train.py                 # Session-based split + model comparison
```

## Running Tests
```bash
pytest -v
```

## How gesture detection works
- **Local inference** — On this branch, `frontend/classifier.js` classifies hand landmarks in the browser. If the classifier cannot load, the app sends landmarks to the FastAPI `/predict` endpoint.
- **Timing** — The app smooths predictions over three frames, requires a 120 ms hold, and waits 600 ms between actions.
- **Tab visibility** — Webcam processing uses `requestAnimationFrame`, so detection can pause when the tab is hidden or minimized.
