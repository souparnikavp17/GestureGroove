"""Unit tests for the shared landmark normalization module."""

import numpy as np
import pytest

from backend.landmarks import FEATURE_DIM, normalize_landmarks


def _make_sample_hand(offset=(0.2, 0.3, 0.0), scale=0.1) -> np.ndarray:
    """Create a synthetic 21x3 hand with wrist at offset and middle MCP at offset + (0, -scale, 0)."""
    rng = np.random.default_rng(42)
    hand = rng.normal(0.0, 0.5, size=(21, 3)).astype(np.float32) * scale
    hand[0] = np.array(offset, dtype=np.float32)
    hand[9] = np.array(offset, dtype=np.float32) + np.array([0.0, -scale, 0.0], dtype=np.float32)
    return hand


def test_normalize_landmarks_shape_and_origin():
    hand = _make_sample_hand(offset=(0.5, 0.6, 0.1), scale=0.2)
    vec = normalize_landmarks(hand, handedness="Right")

    assert vec.shape == (FEATURE_DIM,)
    # Wrist (index 0) must be at origin (0, 0, 0)
    np.testing.assert_allclose(vec[0:3], [0.0, 0.0, 0.0], atol=1e-6)
    # Distance from wrist (0) to middle MCP (9) must be 1.0
    middle_mcp = vec[9 * 3 : 9 * 3 + 3]
    np.testing.assert_allclose(np.linalg.norm(middle_mcp), 1.0, atol=1e-5)


def test_translation_and_scale_invariance():
    hand_small = _make_sample_hand(offset=(0.1, 0.2, 0.0), scale=0.05)
    # Shift and scale the exact same hand
    hand_large = (hand_small - hand_small[0]) * 3.0 + np.array([0.7, 0.8, 0.2], dtype=np.float32)

    vec_small = normalize_landmarks(hand_small, handedness="Right")
    vec_large = normalize_landmarks(hand_large, handedness="Right")

    np.testing.assert_allclose(vec_small, vec_large, atol=1e-5)


def test_left_hand_mirrors_to_right():
    right_hand = _make_sample_hand(offset=(0.4, 0.5, 0.0), scale=0.15)
    left_hand = right_hand.copy()
    # Mirror x around wrist
    left_hand[:, 0] = 2 * right_hand[0, 0] - right_hand[:, 0]

    vec_right = normalize_landmarks(right_hand, handedness="Right")
    vec_left = normalize_landmarks(left_hand, handedness="Left")

    np.testing.assert_allclose(vec_right, vec_left, atol=1e-5)


def test_invalid_landmark_count_raises():
    with pytest.raises(ValueError, match="Expected landmarks shape"):
        normalize_landmarks([[0.0, 0.0, 0.0]] * 20)


def test_degenerate_hand_scale_raises():
    zero_hand = np.zeros((21, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="Degenerate landmarks"):
        normalize_landmarks(zero_hand)
