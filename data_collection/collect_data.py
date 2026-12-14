"""
Phase 2: Interactive Webcam Data Collection Script.

Records normalized 63-feature hand landmark vectors into a CSV file with a
session_id column so Phase 3 can split train/test data BY SESSION (preventing
near-duplicate consecutive frames from leaking into the test set).

Controls:
    0  -> Select label: neutral (no action)
    1  -> Select label: open_palm (play/pause)
    2  -> Select label: thumbs_up (like song)
    3  -> Select label: two_fingers (next track)
    4  -> Select label: pinch (mute/unmute)
    r  -> Toggle continuous recording ON / OFF
    s  -> Save a single frame
    q  -> Quit

Usage:
    python data_collection/collect_data.py
    python data_collection/collect_data.py --session-id session_02
"""

import argparse
from collections import Counter
import csv
from datetime import datetime
from pathlib import Path
import sys
import time
import uuid

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

# Allow running directly as `python data_collection/collect_data.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.landmarks import FEATURE_DIM, mediapipe_to_list, normalize_landmarks

MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
DEFAULT_CSV_PATH = PROJECT_ROOT / "data_collection" / "gestures.csv"

KEY_TO_LABEL = {
    ord("0"): "neutral",
    ord("1"): "open_palm",
    ord("2"): "thumbs_up",
    ord("3"): "two_fingers",
    ord("4"): "pinch",
}

CSV_HEADER = ["session_id", "label", "handedness"] + [f"f{i}" for i in range(FEATURE_DIM)]


def load_existing_counts(csv_path: Path) -> Counter:
    """Count existing samples per label in the CSV file."""
    counts: Counter = Counter()
    if not csv_path.exists():
        return counts
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if "label" in row:
                counts[row["label"]] += 1
    return counts


def ensure_csv_header(csv_path: Path) -> None:
    """Create the CSV file with header if it does not exist or is empty."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)


def draw_hud(
    frame,
    session_id: str,
    current_label: str,
    recording: bool,
    session_counts: Counter,
    total_counts: Counter,
) -> None:
    """Draw instructions, recording status, and sample counts onto the frame."""
    h, w, _ = frame.shape

    # Semi-transparent dark banner on the left
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (340, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    status_text = "RECORDING" if recording else "PAUSED"
    status_color = (0, 0, 255) if recording else (0, 200, 255)

    lines = [
        (f"Session: {session_id}", (220, 220, 220)),
        (f"Status:  {status_text}", status_color),
        (f"Label:   {current_label}", (0, 255, 120)),
        ("", (255, 255, 255)),
        ("Keys: 0=neutral  1=open_palm", (200, 200, 200)),
        ("2=thumbs_up  3=two_fingers  4=pinch", (200, 200, 200)),
        ("r=toggle record  s=1 frame  q=quit", (200, 200, 200)),
        ("", (255, 255, 255)),
        ("Counts (session / total):", (255, 220, 100)),
    ]
    for label in KEY_TO_LABEL.values():
        lines.append((f"  {label:12s}: {session_counts[label]:3d} / {total_counts[label]:4d}", (230, 230, 230)))

    y = 26
    for text, color in lines:
        if text:
            cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        y += 22


def draw_landmarks(frame, result: vision.HandLandmarkerResult) -> None:
    """Draw detected hand landmarks and connections."""
    if not result.hand_landmarks:
        return
    h, w, _ = frame.shape
    for landmarks in result.hand_landmarks:
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        for conn in vision.HandLandmarksConnections.HAND_CONNECTIONS:
            cv2.line(frame, pts[conn.start], pts[conn.end], (0, 200, 100), 2)
        for pt in pts:
            cv2.circle(frame, pt, 4, (0, 255, 255), -1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect normalized hand gesture data.")
    parser.add_argument(
        "--session-id",
        default=f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}",
        help="Unique session identifier (default: timestamp + random hex).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help=f"Output CSV path (default: {DEFAULT_CSV_PATH}).",
    )
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"MediaPipe model not found at {MODEL_PATH}. "
            "Run `python scripts/phase1_webcam_landmarks.py` first to download it."
        )

    ensure_csv_header(args.output)
    total_counts = load_existing_counts(args.output)
    session_counts: Counter = Counter()

    current_label = "neutral"
    recording = False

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

    start_ms = time.monotonic_ns() // 1_000_000

    with (
        vision.HandLandmarker.create_from_options(options) as landmarker,
        args.output.open("a", newline="", encoding="utf-8") as csv_file,
    ):
        writer = csv.writer(csv_file)
        print(f"Data collection started. Session ID: {args.session_id}")
        print(f"Saving to: {args.output}")

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = (time.monotonic_ns() // 1_000_000) - start_ms
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            draw_landmarks(frame, result)
            draw_hud(frame, args.session_id, current_label, recording, session_counts, total_counts)
            cv2.imshow("GestureGroove - Phase 2 (Data Collection)", frame)

            key = cv2.waitKey(1) & 0xFF
            capture_once = False

            if key == ord("q"):
                break
            elif key in KEY_TO_LABEL:
                current_label = KEY_TO_LABEL[key]
                print(f"Label set to: {current_label}")
            elif key == ord("r"):
                recording = not recording
                print(f"Recording: {'ON' if recording else 'OFF'}")
            elif key == ord("s"):
                capture_once = True

            if (recording or capture_once) and result.hand_landmarks:
                raw_lms = mediapipe_to_list(result.hand_landmarks[0])
                handedness = (
                    result.handedness[0][0].category_name
                    if result.handedness and result.handedness[0]
                    else "Right"
                )
                try:
                    features = normalize_landmarks(raw_lms, handedness=handedness)
                except ValueError:
                    continue

                row = [args.session_id, current_label, handedness] + [
                    f"{val:.6f}" for val in features
                ]
                writer.writerow(row)
                csv_file.flush()
                session_counts[current_label] += 1
                total_counts[current_label] += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nSession {args.session_id} finished. Samples collected this session:")
    for label, count in session_counts.items():
        print(f"  {label}: {count}")


if __name__ == "__main__":
    main()
