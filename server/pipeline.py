"""Frame → landmarks → features → recognizer → subtitle events. Shared by ws_server and the webcam test.

Privacy: a frame lives only inside `process_frame`. It is never written, logged or forwarded.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np

from ml import features as F
from ml import normalize as N
from server.classify import Recognizer
from server.decoder import Event, SubtitleDecoder
from server.landmarks import Landmarks

SIGN_WINDOW = 32
SIGN_EVERY = 4            # run the sign model every N frames
SIGN_MOTION_MIN = 0.02    # mean wrist movement per frame (shoulder widths) that suggests a sign
SIGN_COOLDOWN_S = 1.0


class Extractor(Protocol):
    def process(self, frame_bgr: np.ndarray) -> Landmarks: ...


@dataclass
class FrameResult:
    events: list[Event]
    hand_seen: bool
    dominant: Optional[str]
    anchor: Optional[tuple[float, float]]  # signer head top, normalized image coords
    guess: Optional[tuple[str, float]]

    def to_json(self, t: float, line: str) -> dict:
        return {"type": "frame", "timestamp": t, "hand_seen": self.hand_seen, "dominant": self.dominant,
                "anchor": self.anchor, "line": line,
                "guess": None if self.guess is None else {"text": self.guess[0], "confidence": round(self.guess[1], 3)}}


class TranslatePipeline:
    def __init__(self, extractor: Optional[Extractor], recognizer: Recognizer, decoder: SubtitleDecoder):
        self.extractor = extractor
        self.rec = recognizer
        self.dec = decoder
        self.sign_buf: deque = deque(maxlen=SIGN_WINDOW)
        self.n = 0
        self.last_sign_t = -1e9

    def reset(self) -> None:
        self.dec.reset()
        self.sign_buf.clear()

    def process_frame(self, frame_bgr: np.ndarray, t: float) -> FrameResult:
        assert self.extractor is not None
        lm = self.extractor.process(frame_bgr)
        return self.process_landmarks(lm, t)

    def process_landmarks(self, lm: Landmarks, t: float) -> FrameResult:
        self.n += 1
        hand, is_left = F.pick_dominant(lm.left_hand, lm.right_hand)
        feats63 = guess = None
        if hand is not None:
            feats63 = N.normalize_flat(hand, is_left)
            g = self.rec.letter(hand, is_left)
            guess = None if g is None else (g.letter, g.confidence)
        sign = self._maybe_sign(lm, t)
        events = self.dec.step(t, guess, feats63, sign)
        return FrameResult(events, hand is not None, None if hand is None else ("left" if is_left else "right"),
                           lm.signer_head_anchor(), guess)

    def process_hand_points(self, points: np.ndarray, is_left: bool, t: float) -> FrameResult:
        """Landmarks computed elsewhere (Path A/B on the Specs send 21 joints instead of a frame)."""
        lm = Landmarks(left_hand=points if is_left else None, right_hand=None if is_left else points)
        return self.process_landmarks(lm, t)

    def _maybe_sign(self, lm: Landmarks, t: float) -> Optional[tuple[str, float]]:
        if self.rec.signs is None:
            return None
        v, _ = F.sign_frame(lm.left_hand, lm.right_hand, lm.pose)
        self.sign_buf.append(v)
        if len(self.sign_buf) < SIGN_WINDOW or self.n % SIGN_EVERY or t - self.last_sign_t < SIGN_COOLDOWN_S:
            return None
        w = np.stack(self.sign_buf)
        motion = float(np.mean(np.linalg.norm(np.diff(w[:, 126:129], axis=0), axis=1)))
        if motion < SIGN_MOTION_MIN:
            return None
        r = self.rec.sign(w)
        if r is not None and r[1] >= self.dec.thr:
            self.last_sign_t = t
            self.sign_buf.clear()
            return r
        return None
