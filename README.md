# GestureGroove

A gesture-controlled Spotify web app powered by **MediaPipe Hands**, **scikit-learn**, **FastAPI**, and **Spotify Web API (OAuth 2.0 PKCE)**.

## Gestures
| Gesture | Type | Spotify Action |
| :--- | :--- | :--- |
| Open Palm | Static | Play / Pause |
| Thumbs Up | Static | Like Song (`PUT /v1/me/library`) |
| Two Fingers | Static | Next Track |
| Pinch | Static | Mute / Unmute (remembers previous volume) |
| Swipe Left | Dynamic (wrist x over 15 frames) | Previous Track |
| Neutral | Static | No action |

## Quick Start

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
