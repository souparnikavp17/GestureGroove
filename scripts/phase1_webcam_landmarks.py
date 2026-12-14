"""
Phase 1: MediaPipe Hand Landmarks on Webcam.

Opens your webcam with OpenCV, mirrors the image, detects up to 1 hand using
MediaPipe Tasks HandLandmarker, and draws the 21 3D landmarks + connections.

Controls:
    q  - Quit the window

Usage:
    python scripts/phase1_webcam_landmarks.py
"""

from pathlib import Path
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"


def ensure_model_downloaded(model_path: Path = MODEL_PATH) -> Path:
    """Download the official MediaPipe hand_landmarker.task model if missing."""
    if model_path.exists():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe HandLandmarker model to {model_path}...")
    urllib.request.urlretrieve(MODEL_URL, model_path)
    print("Download complete!")
    return model_path


def draw_hand_landmarks(frame, result: vision.HandLandmarkerResult) -> None:
    """Draw the 21 hand landmarks, skeleton connections, and handedness label."""
    if not result.hand_landmarks:
        return

    height, width, _ = frame.shape
    connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

    for hand_idx, landmarks in enumerate(result.hand_landmarks):
        # Convert normalized [0..1] coordinates to pixel coordinates for drawing.
        points = [
            (int(lm.x * width), int(lm.y * height))
            for lm in landmarks
        ]

        # Draw skeleton lines between connected landmarks.
        for conn in connections:
            cv2.line(frame, points[conn.start], points[conn.end], (0, 200, 100), 2)

        # Draw each landmark dot (highlight wrist=0 and middle_mcp=9 in blue).
        for idx, pt in enumerate(points):
            color = (255, 140, 0) if idx in (0, 9) else (0, 255, 255)
            radius = 6 if idx in (0, 9) else 4
            cv2.circle(frame, pt, radius, color, -1)

        # Show handedness ("Left" or "Right") near the wrist.
        if result.handedness and hand_idx < len(result.handedness):
            handedness = result.handedness[hand_idx][0]
            label = f"{handedness.category_name} ({handedness.score:.2f})"
            wx, wy = points[0]
            cv2.putText(
                frame,
                label,
                (max(10, wx - 40), max(30, wy + 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )


def main() -> None:
    model_path = ensure_model_downloaded()

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError(
            "Could not open webcam (index 0). Check camera permissions or connection."
        )

    prev_time = time.perf_counter()
    start_ms = time.monotonic_ns() // 1_000_000

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        print("Webcam started. Press 'q' in the video window to quit.")
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read frame from webcam. Exiting.")
                break

            # Mirror horizontally so moving your hand right moves it right on screen.
            frame = cv2.flip(frame, 1)

            # OpenCV uses BGR; MediaPipe expects RGB.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # VIDEO mode requires a strictly increasing timestamp in milliseconds.
            timestamp_ms = (time.monotonic_ns() // 1_000_000) - start_ms
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            draw_hand_landmarks(frame, result)

            # Compute and display FPS.
            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(
                frame,
                f"FPS: {fps:.1f} | Press 'q' to quit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2,
            )

            cv2.imshow("GestureGroove - Phase 1 (MediaPipe Landmarks)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
