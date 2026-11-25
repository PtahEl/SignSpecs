"""Hand normalization — the Python reference implementation of docs/normalization.md.

Used by training (ml/), evaluation, and the RTX server (server/ imports this module directly).
lens/Scripts/Normalize.ts must match it; parity is checked against shared/fixtures.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

NORMALIZATION_VERSION = 1
NUM_POINTS = 21
FEATURE_DIM = NUM_POINTS * 3  # 63
ANGLE_DIM = 23
EPS = 1e-6

WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 5, 9, 17

# (finger name, chain of MediaPipe indices from the wrist to the tip)
FINGER_CHAINS = (
    ("thumb", (0, 1, 2, 3, 4)),
    ("index", (0, 5, 6, 7, 8)),
    ("middle", (0, 9, 10, 11, 12)),
    ("ring", (0, 13, 14, 15, 16)),
    ("pinky", (0, 17, 18, 19, 20)),
)
FINGER_NAMES = tuple(name for name, _ in FINGER_CHAINS)
# proximal bones used for spread between adjacent fingers
SPREAD_PAIRS = (((5, 6), (9, 10)), ((9, 10), (13, 14)), ((13, 14), (17, 18)))


def mediapipe_to_isotropic(points: np.ndarray, width: float, height: float) -> np.ndarray:
    """MediaPipe normalized image landmarks → isotropic pixel units (x*W, y*H, z*W)."""
    p = np.asarray(points, dtype=np.float64).copy()
    p[..., 0] *= width
    p[..., 1] *= height
    p[..., 2] *= width
    return p


def normalize_hand(points: Sequence[Sequence[float]], is_left: bool) -> Optional[np.ndarray]:
    """21×3 landmarks → (21, 3) canonical hand-local coordinates, or None if degenerate."""
    p = np.asarray(points, dtype=np.float64).reshape(NUM_POINTS, 3).copy()
    if not np.all(np.isfinite(p)):
        return None
    if is_left:
        p[:, 0] = -p[:, 0]
    p = p - p[WRIST]
    s = float(np.linalg.norm(p[MIDDLE_MCP]))
    if s < EPS:
        return None
    p = p / s
    y = p[MIDDLE_MCP] / np.linalg.norm(p[MIDDLE_MCP])
    a = p[INDEX_MCP] - p[PINKY_MCP]
    x = a - np.dot(a, y) * y
    nx = float(np.linalg.norm(x))
    if nx < EPS:
        return None
    x = x / nx
    z = np.cross(x, y)
    rot = np.stack([x, y, z], axis=0)  # rows are the new axes
    return p @ rot.T


def hand_axes(points: Sequence[Sequence[float]], is_left: bool) -> Optional[np.ndarray]:
    """Orientation features (6 floats): the canonical y axis (wrist → middle MCP) and z axis
    (palm normal) expressed in the INPUT frame (after left→right mirroring).

    Normalization removes orientation on purpose, but some letters differ mainly by it
    (G/Q, K/P, H/U). Input frame convention for these features: image axes (x right, y down,
    z away from the camera). See docs/normalization.md "Orientation features".
    """
    p = np.asarray(points, dtype=np.float64).reshape(NUM_POINTS, 3).copy()
    if not np.all(np.isfinite(p)):
        return None
    if is_left:
        p[:, 0] = -p[:, 0]
    p = p - p[WRIST]
    ny = float(np.linalg.norm(p[MIDDLE_MCP]))
    if ny < EPS:
        return None
    y = p[MIDDLE_MCP] / ny
    a = p[INDEX_MCP] - p[PINKY_MCP]
    x = a - np.dot(a, y) * y
    nx = float(np.linalg.norm(x))
    if nx < EPS:
        return None
    z = np.cross(x / nx, y)
    return np.concatenate([y, z])


def static_features(points, is_left: bool) -> Optional[np.ndarray]:
    """Static-letter model input: 63 normalized coords + 6 orientation floats = 69 (float32)."""
    q = normalize_hand(points, is_left)
    if q is None:
        return None
    return np.concatenate([q.reshape(FEATURE_DIM), hand_axes(points, is_left)]).astype(np.float32)


STATIC_DIM = FEATURE_DIM + 6


def normalize_flat(points, is_left: bool) -> Optional[np.ndarray]:
    q = normalize_hand(points, is_left)
    return None if q is None else q.reshape(FEATURE_DIM).astype(np.float32)


def _unit(v: np.ndarray) -> Optional[np.ndarray]:
    n = float(np.linalg.norm(v))
    return None if n < EPS else v / n


def _angle(u: np.ndarray, v: np.ndarray) -> float:
    uu, vv = _unit(u), _unit(v)
    if uu is None or vv is None:
        return 0.0
    return math.acos(max(-1.0, min(1.0, float(np.dot(uu, vv)))))


def flexion_angles(q: np.ndarray) -> np.ndarray:
    """15 flexion angles (radians): 3 per finger, thumb→pinky, proximal→distal."""
    out = []
    for _, chain in FINGER_CHAINS:
        for k in range(1, 4):
            i, j, l = chain[k - 1], chain[k], chain[k + 1]
            out.append(_angle(q[j] - q[i], q[l] - q[j]))
    return np.asarray(out, dtype=np.float64)


def finger_curls(flex: np.ndarray) -> np.ndarray:
    f = flex.reshape(5, 3)
    return np.clip(f.mean(axis=1) / (math.pi / 2), 0.0, 1.0)


def finger_spreads(q: np.ndarray) -> np.ndarray:
    out = []
    for (a0, a1), (b0, b1) in SPREAD_PAIRS:
        u = (q[a1] - q[a0]).copy()
        v = (q[b1] - q[b0]).copy()
        u[2] = 0.0
        v[2] = 0.0
        out.append(_angle(u, v))
    return np.asarray(out, dtype=np.float64)


def angle_features(q: np.ndarray) -> np.ndarray:
    """23 floats: 15 flexions, 5 curls, 3 spreads (see docs/normalization.md)."""
    q = np.asarray(q, dtype=np.float64).reshape(NUM_POINTS, 3)
    flex = flexion_angles(q)
    return np.concatenate([flex, finger_curls(flex), finger_spreads(q)])


def normalize_sequence(frames: np.ndarray, is_left: Sequence[bool] | bool) -> tuple[np.ndarray, np.ndarray]:
    """(T, 21, 3) → ((T, 63) float32, (T,) bool valid mask). Invalid frames are zero-filled."""
    frames = np.asarray(frames, dtype=np.float64)
    T = frames.shape[0]
    lefts = [is_left] * T if isinstance(is_left, (bool, np.bool_)) else list(is_left)
    out = np.zeros((T, FEATURE_DIM), dtype=np.float32)
    valid = np.zeros(T, dtype=bool)
    for t in range(T):
        v = normalize_flat(frames[t], bool(lefts[t]))
        if v is not None:
            out[t] = v
            valid[t] = True
    return out, valid
