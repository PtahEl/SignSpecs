"""Synthetic hand skeletons for tests and fixtures ONLY.

These are geometric stand-ins (a right hand built from per-finger curl and spread), not ASL data.
Never train a shipped model on them and never report accuracy measured on them.
"""
from __future__ import annotations

import math

import numpy as np

# finger base offsets from the wrist in a canonical right hand (palm facing +z, fingers +y), cm-ish
_BASES = {
    "thumb": np.array([2.0, 1.0, 0.5]),
    "index": np.array([2.2, 8.0, 0.0]),
    "middle": np.array([0.0, 8.5, 0.0]),
    "ring": np.array([-1.8, 8.0, 0.0]),
    "pinky": np.array([-3.4, 7.2, 0.0]),
}
_LENGTHS = {
    "thumb": (3.5, 3.0, 2.5, 2.2),
    "index": (4.0, 2.5, 2.0),
    "middle": (4.4, 2.8, 2.2),
    "ring": (4.0, 2.6, 2.0),
    "pinky": (3.2, 2.0, 1.8),
}
_SPLAY = {"index": 0.12, "middle": 0.0, "ring": -0.12, "pinky": -0.25}


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def make_hand(curls=(0, 0, 0, 0, 0), spread: float = 1.0) -> np.ndarray:
    """Right hand, 21×3, in MediaPipe order. curls: thumb..pinky in [0, 1]; spread scales splay."""
    pts = np.zeros((21, 3))
    # thumb: chain from wrist, bending towards the palm (−x, +z)
    c = curls[0]
    d = np.array([0.55, 0.83, 0.0])
    p = np.zeros(3)
    for k, L in enumerate(_LENGTHS["thumb"]):
        p = p + d * L
        pts[1 + k] = p
        d = _rot_z(0.45 * c) @ _rot_x(0.25 * c) @ d
    idx = 5
    for fi, name in enumerate(("index", "middle", "ring", "pinky")):
        c = curls[fi + 1]
        base = _BASES[name]
        pts[idx] = base
        d = _rot_z(-_SPLAY[name] * spread) @ np.array([0.0, 1.0, 0.0])
        p = base.copy()
        for k, L in enumerate(_LENGTHS[name]):
            d = _rot_x(c * math.pi / 2 * (0.9 if k == 0 else 1.0)) @ d  # flex towards the palm (+z)
            p = p + d * L
            pts[idx + 1 + k] = p
        idx += 4
    return pts


def random_rigid(points: np.ndarray, rng: np.random.Generator, scale_range=(0.5, 3.0)) -> np.ndarray:
    """Apply a random rotation, scale and translation (what a camera viewpoint change does)."""
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    s = rng.uniform(*scale_range)
    t = rng.normal(scale=20.0, size=3)
    return (points @ q.T) * s + t


def mirror_x(points: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64).copy()
    p[:, 0] = -p[:, 0]
    return p
