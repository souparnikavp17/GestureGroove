"""
Phase 4: Real-Time Gesture Inference + Smoothing + Dynamic Swipe Detection.

Combines:
1. Static gesture classification (SVM/RF/MLP loaded from models/gesture_model.joblib)
2. Confidence thresholding + majority vote over the last N frames
3. Hold-to-trigger (~0.4s) + post-action cooldown (1.5s)
4. Rule-based dynamic swipe-left detection from wrist x-position over ~15 frames

Controls:
    q  - Quit

Usage:
    python scripts/phase4_realtime_inference.py
"""

from collections import Counter, deque
from pathlib import Path
import sys
import time

import cv2
import joblib
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.landmarks import mediapipe_to_list, normalize_landmarks

MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
CLASSIFIER_PATH = PROJECT_ROOT / "models" / "gesture_model.joblib"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.joblib"


class SwipeDetector:
    """Detects a fast leftwards wrist swipe over the last ~15 frames."""

    def __init__(self, window_size: int = 15, min_delta_x: float = -0.10) -> None:
        self.wrist_xs: deque[float] = deque(maxlen=window_size)
        self.min_delta_x = min_delta_x
        self._missed_frames = 0

    def update(self, wrist_x: float | None) -> bool:
        if wrist_x is None:
            self._missed_frames += 1
            if self._missed_frames > 4:
                self.wrist_xs.clear()
            return False
        self._missed_frames = 0
        self.wrist_xs.append(wrist_x)
        if len(self.wrist_xs) < 3:
            return False
        # On a mirrored webcam frame, swiping left moves wrist_x from right -> left (negative delta).
        delta_x = self.wrist_xs[-1] - max(self.wrist_xs)
        if delta_x <= self.min_delta_x:
            self.wrist_xs.clear()
            return True
        return False


class GestureDebouncer:
    """Majority vote + confidence threshold + hold-to-trigger + cooldown."""

    def __init__(
        self,
        window_size: int = 4,
        confidence_threshold: float = 0.70,
        hold_seconds: float = 0.25,
        cooldown_seconds: float = 0.8,
    ) -> None:
        self.history: deque[str] = deque(maxlen=window_size)
        self.confidence_threshold = confidence_threshold
        self.hold_seconds = hold_seconds
        self.cooldown_seconds = cooldown_seconds

        self.current_candidate: str = "neutral"
        self.candidate_start: float = 0.0
        self.last_trigger_time: float = 0.0

    def update(self, raw_gesture: str, confidence: float, now: float) -> tuple[str, float, str | None]:
        """
        Return (smoothed_gesture, hold_progress_0_to_1, triggered_gesture_or_None).
        """
        gated = raw_gesture if confidence >= self.confidence_threshold else "neutral"
        self.history.append(gated)
        smoothed = Counter(self.history).most_common(1)[0][0]

        if now - self.last_trigger_time < self.cooldown_seconds:
            self.current_candidate = "neutral"
            return smoothed, 0.0, None

        if smoothed == "neutral":
            self.current_candidate = "neutral"
            return smoothed, 0.0, None

        if smoothed != self.current_candidate:
            self.current_candidate = smoothed
            self.candidate_start = now
            return smoothed, 0.0, None

        elapsed = now - self.candidate_start
        progress = min(1.0, elapsed / self.hold_seconds)
        if elapsed >= self.hold_seconds:
            self.last_trigger_time = now
            self.current_candidate = "neutral"
            self.history.clear()
            return smoothed, 1.0, smoothed

        return smoothed, progress, None


def main() -> None:
    classifier = joblib.load(CLASSIFIER_PATH)
    scaler = joblib.load(SCALER_PATH)

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    debouncer = GestureDebouncer()
    swipe_detector = SwipeDetector()
    last_action_text = "None"
    last_action_time = 0.0
    start_ms = time.monotonic_ns() // 1_000_000

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        print("Real-time inference started. Press 'q' to quit.")
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = (time.monotonic_ns() // 1_000_000) - start_ms
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            now = time.perf_counter()
            raw_gesture = "neutral"
            confidence = 0.0
            wrist_x = None

            if result.hand_landmarks:
                lms = result.hand_landmarks[0]
                wrist_x = float(lms[0].x)
                handedness = (
                    result.handedness[0][0].category_name
                    if result.handedness and result.handedness[0]
                    else "Right"
                )
                try:
                    features = normalize_landmarks(mediapipe_to_list(lms), handedness=handedness)
                    scaled = scaler.transform(features.reshape(1, -1))
                    probs = classifier.predict_proba(scaled)[0]
                    best_idx = int(probs.argmax())
                    raw_gesture = str(classifier.classes_[best_idx])
                    confidence = float(probs[best_idx])
                except ValueError:
                    pass

                # Draw landmarks
                h, w, _ = frame.shape
                pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
                for conn in vision.HandLandmarksConnections.HAND_CONNECTIONS:
                    cv2.line(frame, pts[conn.start], pts[conn.end], (0, 200, 100), 2)
                for pt in pts:
                    cv2.circle(frame, pt, 4, (0, 255, 255), -1)

            smoothed, progress, triggered = debouncer.update(raw_gesture, confidence, now)

            # Check dynamic swipe-left (respecting cooldown)
            if swipe_detector.update(wrist_x) and (now - debouncer.last_trigger_time >= debouncer.cooldown_seconds):
                triggered = "swipe_left"
                debouncer.last_trigger_time = now

            if triggered:
                last_action_text = f"{triggered} @ {time.strftime('%H:%M:%S')}"
                last_action_time = now
                print(f"TRIGGERED: {triggered}")

            # Draw HUD
            cv2.putText(frame, f"Raw: {raw_gesture} ({confidence:.2f})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Smoothed: {smoothed}", (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2)

            # Hold progress bar
            bar_w = int(200 * progress)
            cv2.rectangle(frame, (10, 78), (210, 96), (80, 80, 80), -1)
            cv2.rectangle(frame, (10, 78), (10 + bar_w, 96), (0, 220, 120), -1)

            action_color = (0, 255, 255) if (now - last_action_time < 2.0) else (180, 180, 180)
            cv2.putText(frame, f"Last trigger: {last_action_text}", (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.65, action_color, 2)

            cv2.imshow("GestureGroove - Phase 4 (Real-Time Inference)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
