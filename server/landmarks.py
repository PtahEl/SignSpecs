"""Whole-body landmarks (hands + face + pose) with MediaPipe Holistic.

Frames are processed in memory and dropped. Nothing here writes images or video anywhere.

Output units are isotropic pixels (x·W, y·H, z·W), image axes (x right, y down), which is what
ml/normalize.py expects. "left_hand" / "right_hand" follow MediaPipe Holistic's labels; check once
with the webcam test (raise your RIGHT hand, the overlay should say "dominant: right") and set
`swap_hands` in server/config.local.json if they come out reversed.

RTMPose / MMPose (Apache 2.0) is the planned comparison detector; it would implement the same
`process(frame) -> Landmarks` interface. Do not use Ultralytics YOLO here (AGPL-3.0).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np


@dataclass
class Landmarks:
    left_hand: Optional[np.ndarray] = None   # (21, 3)
    right_hand: Optional[np.ndarray] = None  # (21, 3)
    pose: Optional[np.ndarray] = None        # (33, 3)
    face: Optional[np.ndarray] = None        # (468, 3)
    width: int = 0
    height: int = 0

    def signer_head_anchor(self) -> Optional[tuple[float, float]]:
        """Top of the signer's head in normalized image coords [0, 1] (for placing the subtitle)."""
        if self.face is not None:
            top = self.face[np.argmin(self.face[:, 1])]
            return float(top[0] / self.width), float(top[1] / self.height)
        if self.pose is not None:
            nose = self.pose[0]
            sw = float(np.linalg.norm(self.pose[11, :2] - self.pose[12, :2]))
            return float(nose[0] / self.width), float(max(0.0, nose[1] - 0.6 * sw) / self.height)
        return None


def _to_array(lm_list, w: int, h: int) -> Optional[np.ndarray]:
    if lm_list is None:
        return None
    return np.array([[p.x * w, p.y * h, p.z * w] for p in lm_list.landmark], dtype=np.float64)


class HolisticExtractor:
    def __init__(self, static_image_mode: bool = False, model_complexity: int = 1, swap_hands: bool = False):
        import mediapipe as mp  # imported lazily so tests run without mediapipe

        self._mp = mp
        self._kw = dict(static_image_mode=static_image_mode, model_complexity=model_complexity,
                        refine_face_landmarks=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.swap_hands = swap_hands
        self._h = mp.solutions.holistic.Holistic(**self._kw)

    def process(self, frame_bgr: np.ndarray) -> Landmarks:
        import cv2

        h, w = frame_bgr.shape[:2]
        res = self._h.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        left = _to_array(res.left_hand_landmarks, w, h)
        right = _to_array(res.right_hand_landmarks, w, h)
        if self.swap_hands:
            left, right = right, left
        return Landmarks(left, right, _to_array(res.pose_landmarks, w, h), _to_array(res.face_landmarks, w, h), w, h)

    def reset(self) -> None:
        """Forget tracking state (call between unrelated clips)."""
        self._h.close()
        self._h = self._mp.solutions.holistic.Holistic(**self._kw)


def decode_jpeg(data: bytes) -> Optional[np.ndarray]:
    import cv2

    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def read_video_frames(path: Path) -> Iterator[np.ndarray]:
    """Dataset videos only (training). Live frames never touch disk."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()
