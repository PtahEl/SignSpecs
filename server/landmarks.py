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


HOLISTIC_TASK_URL = ("https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
                     "holistic_landmarker/float16/latest/holistic_landmarker.task")
HOLISTIC_TASK_PATH = Path(__file__).resolve().parent.parent / "models" / "mediapipe" / "holistic_landmarker.task"


def ensure_holistic_model(path: Path = HOLISTIC_TASK_PATH) -> Path:
    """Download Google's Holistic Landmarker model (Apache 2.0) once into models/mediapipe/."""
    if not path.exists():
        import urllib.request

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(HOLISTIC_TASK_URL, tmp)
        tmp.replace(path)
    return path


def _pts(lms, w: int, h: int, px: int = 0, py: int = 0) -> Optional[np.ndarray]:
    if not lms:
        return None
    return np.array([[p.x * w - px, p.y * h - py, p.z * w] for p in lms], dtype=np.float64)


class HolisticExtractor:
    """MediaPipe Holistic. Uses the Tasks API (mediapipe >= 0.10.14, the only API in 1.x) and falls back
    to the legacy `mp.solutions.holistic` where only that exists.

    `process()` treats consecutive calls as one video stream (tracking on). Call `reset()` between clips.
    """

    def __init__(self, static_image_mode: bool = False, model_complexity: int = 1, swap_hands: bool = False,
                 model_path: Optional[Path] = None):
        import mediapipe as mp  # imported lazily so tests run without mediapipe

        self._mp = mp
        self.swap_hands = swap_hands
        self.static_image_mode = static_image_mode
        self._legacy = not hasattr(mp, "tasks") or not hasattr(mp.tasks.vision, "HolisticLandmarker")
        if self._legacy:
            self._kw = dict(static_image_mode=static_image_mode, model_complexity=model_complexity,
                            refine_face_landmarks=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        else:
            self._model_path = ensure_holistic_model(model_path or HOLISTIC_TASK_PATH)
        self._h = self._make()
        self._ts = 0

    def _make(self):
        mp = self._mp
        if self._legacy:
            return mp.solutions.holistic.Holistic(**self._kw)
        v = mp.tasks.vision
        mode = v.RunningMode.IMAGE if self.static_image_mode else v.RunningMode.VIDEO
        opts = v.HolisticLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self._model_path)), running_mode=mode,
            min_face_detection_confidence=0.5, min_pose_detection_confidence=0.5, min_hand_landmarks_confidence=0.5)
        return v.HolisticLandmarker.create_from_options(opts)

    def process(self, frame_bgr: np.ndarray, timestamp_ms: Optional[int] = None) -> Landmarks:
        import cv2

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self._legacy:
            res = self._h.process(rgb)
            left = _to_array(res.left_hand_landmarks, w, h)
            right = _to_array(res.right_hand_landmarks, w, h)
            pose = _to_array(res.pose_landmarks, w, h)
            face = _to_array(res.face_landmarks, w, h)
        else:
            # The Tasks graph assumes a square ROI when it projects landmarks back; pad to a square so
            # x/y stay correct on portrait/landscape frames, then undo the padding below.
            side = max(h, w)
            px, py = (side - w) // 2, (side - h) // 2
            if px or py:
                rgb = cv2.copyMakeBorder(rgb, py, side - h - py, px, side - w - px, cv2.BORDER_CONSTANT, value=0)
            img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            if self.static_image_mode:
                res = self._h.detect(img)
            else:
                # VIDEO mode needs strictly increasing timestamps
                ts = int(timestamp_ms) if timestamp_ms is not None else self._ts + 33
                self._ts = ts = max(ts, self._ts + 1)
                res = self._h.detect_for_video(img, ts)
            left, right, pose, face = (_pts(x, side, side, px, py) for x in (
                res.left_hand_landmarks, res.right_hand_landmarks, res.pose_landmarks, res.face_landmarks))
        if self.swap_hands:
            left, right = right, left
        return Landmarks(left, right, pose, face, w, h)

    def reset(self) -> None:
        """Forget tracking state (call between unrelated clips)."""
        self._h.close()
        self._h = self._make()
        self._ts = 0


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
