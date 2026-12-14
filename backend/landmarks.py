"""
Shared hand landmark normalization module for GestureGroove.

Used by:
- data_collection/collect_data.py (to save normalized features to CSV)
- training/ (to train classifiers consistently)
- backend/ (to preprocess incoming /predict requests)
- tests/ (unit tests)

Why normalize?
Raw MediaPipe landmarks are in [0, 1] image coordinates, which change whenever
you move your hand closer/farther from the camera or shift left/right on screen.
By translating the wrist to (0, 0, 0), mirroring left hands to right, and
dividing by hand size (wrist-to-middle-finger-base distance), the same gesture
produces nearly identical feature vectors regardless of position, scale, or hand.
"""

from typing import Sequence
import numpy as np

NUM_LANDMARKS = 21
COORDS_PER_LANDMARK = 3
FEATURE_DIM = NUM_LANDMARKS * COORDS_PER_LANDMARK  # 63

WRIST_INDEX = 0
MIDDLE_MCP_INDEX = 9  # Base of the middle finger


def mediapipe_to_list(mp_landmarks: Sequence[object]) -> list[list[float]]:
    """Convert MediaPipe NormalizedLandmark objects into [[x, y, z], ...] lists."""
    return [[float(lm.x), float(lm.y), float(lm.z)] for lm in mp_landmarks]


def normalize_landmarks(
    landmarks: Sequence[Sequence[float]] | np.ndarray,
    handedness: str | None = None,
) -> np.ndarray:
    """
    Normalize 21 3D hand landmarks into a flat 63-element feature vector.

    Steps:
    1. Validate shape is (21, 3).
    2. Translate so the wrist (landmark 0) is the origin (0, 0, 0).
    3. If handedness is "Left", mirror x-coordinates so all hands match "Right".
    4. Scale by hand size = distance from wrist (0) to middle finger base (9).
    5. Flatten to shape (63,).
    """
    coords = np.asarray(landmarks, dtype=np.float32)
    if coords.shape != (NUM_LANDMARKS, COORDS_PER_LANDMARK):
        raise ValueError(
            f"Expected landmarks shape ({NUM_LANDMARKS}, {COORDS_PER_LANDMARK}), "
            f"got {coords.shape}."
        )
    if not np.all(np.isfinite(coords)):
        raise ValueError("Landmarks contain NaN or infinite values.")

    # 1. Wrist as origin
    relative = coords - coords[WRIST_INDEX]

    # 2. Mirror left hands to right so the classifier learns one canonical hand shape
    if handedness and handedness.strip().lower() == "left":
        relative[:, 0] = -relative[:, 0]

    # 3. Scale by hand size (distance from wrist to middle finger MCP)
    hand_size = float(np.linalg.norm(relative[MIDDLE_MCP_INDEX]))
    if hand_size < 1e-6:
        raise ValueError("Degenerate landmarks: wrist-to-middle-MCP distance is ~0.")

    normalized = relative / hand_size
    return normalized.reshape(FEATURE_DIM)
