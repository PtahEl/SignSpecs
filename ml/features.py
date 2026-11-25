"""Frame features built on ml/normalize.py. Shared by extraction (training) and the RTX server.

Inputs are MediaPipe Holistic-style landmarks already converted to isotropic units
(normalize.mediapipe_to_isotropic). Missing parts are None.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ml import normalize as N

POSE_NOSE, POSE_L_SHOULDER, POSE_R_SHOULDER = 0, 11, 12
SIGN_DIM = 2 * N.FEATURE_DIM + 6  # dominant hand 63 + other hand 63 + 2 wrists × 3 context = 132


def pick_dominant(left: Optional[np.ndarray], right: Optional[np.ndarray]) -> tuple[Optional[np.ndarray], bool]:
    """Pick the fingerspelling hand: the only hand present, else the higher wrist (image y is down).

    Returns (points, is_left). "left"/"right" here are the signer's anatomical hands.
    """
    if left is None and right is None:
        return None, False
    if left is None:
        return right, False
    if right is None:
        return left, True
    return (left, True) if left[0, 1] < right[0, 1] else (right, False)


def wrist_context(hand: Optional[np.ndarray], pose: Optional[np.ndarray], is_left: bool) -> np.ndarray:
    """Wrist position relative to the nose, divided by shoulder width (mirrored for left-dominant)."""
    if hand is None or pose is None:
        return np.zeros(3, dtype=np.float32)
    sw = float(np.linalg.norm(pose[POSE_L_SHOULDER] - pose[POSE_R_SHOULDER]))
    if sw < 1e-6:
        return np.zeros(3, dtype=np.float32)
    v = (hand[0] - pose[POSE_NOSE]) / sw
    if is_left:
        v = v * np.array([-1.0, 1.0, 1.0])
    return v.astype(np.float32)


def fingerspell_frame(left, right) -> tuple[Optional[np.ndarray], Optional[np.ndarray], bool]:
    """→ (63 hand feats or None, 69 static feats or None, is_left)."""
    hand, is_left = pick_dominant(left, right)
    if hand is None:
        return None, None, False
    return N.normalize_flat(hand, is_left), N.static_features(hand, is_left), is_left


def sign_frame(left, right, pose) -> tuple[np.ndarray, bool]:
    """132-float sign feature vector (zeros where a part is missing) and whether any hand was used."""
    dom, is_left = pick_dominant(left, right)
    other = (right if is_left else left) if dom is not None else None
    out = np.zeros(SIGN_DIM, dtype=np.float32)
    if dom is None:
        return out, False
    d = N.normalize_flat(dom, is_left)
    if d is not None:
        out[: N.FEATURE_DIM] = d
    if other is not None:
        o = N.normalize_flat(other, not is_left)
        if o is not None:
            out[N.FEATURE_DIM: 2 * N.FEATURE_DIM] = o
    out[126:129] = wrist_context(dom, pose, is_left)
    out[129:132] = wrist_context(other, pose, is_left)
    return out, d is not None
