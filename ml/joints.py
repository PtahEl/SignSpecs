"""Joint naming shared by every part of SignSpecs.

MEDIAPIPE_NAMES: the 21 MediaPipe Hand landmarks, by index.
SIK_TO_MEDIAPIPE: Spectacles Interaction Kit TrackedHand keypoint names → MediaPipe index.
Mirrors lens/Scripts/HandPose.ts (SIK_JOINT_TO_MEDIAPIPE). Both are unit-tested against
shared/joint_map.json so they cannot drift apart.

The SIK names come from SIK's TrackedHand keypoints (wrist, thumbToWrist, thumbBaseJoint, …).
Verify against the SIK version bundled with your Lens Studio 5.23+ project before relying on it.
"""
from __future__ import annotations

import json
from pathlib import Path

MEDIAPIPE_NAMES = (
    "WRIST",
    "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_MCP", "INDEX_PIP", "INDEX_DIP", "INDEX_TIP",
    "MIDDLE_MCP", "MIDDLE_PIP", "MIDDLE_DIP", "MIDDLE_TIP",
    "RING_MCP", "RING_PIP", "RING_DIP", "RING_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
)

_MAP_PATH = Path(__file__).resolve().parent.parent / "shared" / "joint_map.json"


def load_joint_map() -> dict:
    return json.loads(_MAP_PATH.read_text(encoding="utf-8"))


_JM = load_joint_map()
SIK_TO_MEDIAPIPE: dict[str, int] = dict(_JM["sik_to_mediapipe"])
SIK_DROPPED: tuple[str, ...] = tuple(_JM["sik_dropped"])


def sik_to_landmarks(joints: dict[str, tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """{sik_name: (x, y, z)} → 21 points in MediaPipe order. Raises KeyError if one is missing."""
    out: list = [None] * 21
    for name, idx in SIK_TO_MEDIAPIPE.items():
        out[idx] = tuple(joints[name])
    return out
