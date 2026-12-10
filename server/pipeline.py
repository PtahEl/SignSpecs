"""Frame → landmarks → features → recognizer → subtitle events. Shared by ws_server and the webcam test.

Privacy: a frame lives only inside `process_frame`. It is never written, logged or forwarded.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np

from ml import features as F
from ml import normalize as N
from server.classify import Recognizer
from server.decoder import Event, SubtitleDecoder
from server.landmarks import Landmarks

SIGN_WINDOW = F.SEGMENT_FRAMES
SEG_END_GAP_S = 0.30      # hands down/away this long ends a sign segment
SEG_MAX_S = 3.0           # a segment longer than this is classified and restarted
SEG_MIN_FRAMES = 6        # shorter segments are ignored (a hand passing through)
resample_segment = F.resample_segment


class Extractor(Protocol):
    def process(self, frame_bgr: np.ndarray, timestamp_ms: Optional[int] = None) -> Landmarks: ...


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
    def __init__(self, extractor: Optional[Extractor], recognizer: Recognizer, decoder: SubtitleDecoder,
                 sign_threshold: float = 0.7, letters: bool = True):
        self.extractor = extractor
        self.sign_thr = sign_threshold
        self.letters = letters
        self.rec = recognizer
        self.dec = decoder
        self.seg: list[np.ndarray] = []
        self.seg_start = self.seg_last = 0.0
        self.seg_letters = 0
        self.n = 0
        self.last_sign: Optional[tuple[str, float]] = None

    def reset(self) -> None:
        self.dec.reset()
        self.seg = []
        self.seg_letters = 0

    def process_frame(self, frame_bgr: np.ndarray, t: float) -> FrameResult:
        assert self.extractor is not None
        lm = self.extractor.process(frame_bgr, int(t * 1000))
        return self.process_landmarks(lm, t)

    def process_landmarks(self, lm: Landmarks, t: float) -> FrameResult:
        self.n += 1
        hand, is_left = F.pick_dominant(lm.left_hand, lm.right_hand)
        feats63 = guess = None
        if hand is not None:
            feats63 = N.normalize_flat(hand, is_left)
            g = self.rec.letter(hand, is_left)
            guess = None if g is None else (g.letter, g.confidence)
        sign, ended, rejected_conf = self._segment_step(lm, t)
        if sign is not None and self.seg_letters:
            self.dec.discard_partial(self.seg_letters)  # letters guessed mid-sign were part of the sign
        use_letters = self.letters and sign is None
        events = self.dec.step(t, guess if use_letters else None, feats63, sign)
        if self.rec.signs is not None:
            # with a sign model, "not recognized" is decided per segment (below), not per held handshape
            events = [e for e in events if e.type != "not_recognized"]
        if ended and sign is None and self.seg_letters == 0:
            events.append(self.dec.not_recognized(t, rejected_conf))
        self.seg_letters += sum(1 for e in events if e.type == "letter")
        if ended or not self.seg:
            self.seg_letters = 0
        return FrameResult(events, hand is not None, None if hand is None else ("left" if is_left else "right"),
                           lm.signer_head_anchor(), guess)

    def process_hand_points(self, points: np.ndarray, is_left: bool, t: float) -> FrameResult:
        """Landmarks computed elsewhere (Path A/B on the Specs send 21 joints instead of a frame)."""
        lm = Landmarks(left_hand=points if is_left else None, right_hand=None if is_left else points)
        return self.process_landmarks(lm, t)

    def _segment_step(self, lm: Landmarks, t: float) -> tuple[Optional[tuple[str, float]], bool, float]:
        """Hand-activity segmentation: a segment runs from hands up to hands down (or SEG_MAX_S).

        When a segment ends, the whole segment is time-resampled and classified once.
        Returns (sign or None, whether a real segment just ended, best rejected confidence).
        Lesson from earlier ASL recognisers: classify whole segments rather than every sliding window,
        and keep an "other" class so movement that is not a known sign is rejected instead of guessed.
        """
        if self.rec.signs is None:
            return None, False, 0.0
        v, ok = F.sign_frame(lm.left_hand, lm.right_hand, lm.pose)
        active = F.is_active(v, ok)
        if active:
            if not self.seg:
                self.seg_start = t
            self.seg.append(v)
            self.seg_last = t
        if not self.seg or (t - self.seg_last < SEG_END_GAP_S and t - self.seg_start < SEG_MAX_S):
            return None, False, 0.0
        seg, self.seg = np.stack(self.seg), []
        if len(seg) < SEG_MIN_FRAMES:
            return None, False, 0.0
        r = self.rec.sign(resample_segment(seg))
        if r is None:
            return None, True, 0.0
        label, conf = r
        if label == "other" or conf < self.sign_thr:
            return None, True, (0.0 if label == "other" else conf)
        self.last_sign = r
        return (self.rec.display(label), conf), True, 0.0
