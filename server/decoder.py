"""Turns per-frame guesses into subtitle events. Pure logic, no I/O; unit-tested.

Rules (all times in seconds, from frame timestamps):
* A letter counts once its top guess has been held for `letter_hold_s` with mean confidence at or
  above `confidence_threshold`. The same letter again needs a "release" in between (a different
  guess, a low-confidence frame, or the hand leaving), so a held B is one B, not BBBB.
* A hand held still with low confidence for `letter_hold_s` gives one "not recognized" event,
  instead of a guess.
* `word_pause_s` without a counted letter ends the word. If the CTC model is loaded, the word is
  re-decoded from all of its frames (which also catches J, Z and double letters) and the final
  word replaces the provisional letters.
* A recognised sign (from the sign model) is emitted as a whole word.

Every event carries the brief's fields: text, confidence, letter_or_sign, timestamp.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

NOT_RECOGNIZED = "not recognized"


@dataclass
class Event:
    type: str            # "letter" | "word" | "sign" | "not_recognized"
    text: str            # what to show for this event
    confidence: float
    letter_or_sign: str  # "letter" | "word" | "sign" | "none"
    timestamp: float
    line: str = ""       # the whole current subtitle line after this event
    partial: str = ""    # letters of the word in progress
    source: str = ""

    def to_json(self) -> dict:
        return {"event": self.type, "text": self.text, "confidence": round(self.confidence, 3),
                "letter_or_sign": self.letter_or_sign, "timestamp": self.timestamp,
                "line": self.line, "partial": self.partial, "source": self.source}


@dataclass
class _Run:
    letter: Optional[str] = None
    start: float = 0.0
    confs: list = field(default_factory=list)
    emitted: bool = False


class SubtitleDecoder:
    def __init__(self, confidence_threshold=0.6, letter_hold_s=0.25, word_pause_s=0.8, max_line_words=8,
                 respell: Optional[Callable[[np.ndarray], Optional[tuple[str, float]]]] = None):
        self.thr = confidence_threshold
        self.hold = letter_hold_s
        self.pause = word_pause_s
        self.max_words = max_line_words
        self.respell = respell
        self.reset()

    def reset(self) -> None:
        self.words: list[str] = []
        self.partial: list[str] = []
        self.partial_confs: list[float] = []
        self.word_frames: list[np.ndarray] = []
        self.run = _Run()
        self.low_since: Optional[float] = None
        self.low_reported = False
        self.last_letter_t: Optional[float] = None

    @property
    def line(self) -> str:
        words = self.words + (["".join(self.partial)] if self.partial else [])
        return " ".join(words)

    def _ev(self, type_, text, conf, kind, t, source="") -> Event:
        return Event(type_, text, conf, kind, t, self.line, "".join(self.partial), source)

    def _push_word(self, word: str) -> None:
        self.words.append(word)
        if len(self.words) > self.max_words:
            self.words = self.words[-self.max_words:]

    def _end_word(self, t: float) -> Optional[Event]:
        if not self.partial:
            self.word_frames = []
            return None
        word = "".join(self.partial)
        conf = float(np.mean(self.partial_confs))
        source = "letters"
        if self.respell is not None and len(self.word_frames) >= 4:
            r = self.respell(np.stack(self.word_frames))
            if r is not None and r[1] >= self.thr:
                word, conf, source = r[0].upper(), r[1], "ctc"
        self.partial, self.partial_confs, self.word_frames = [], [], []
        self._push_word(word)
        return self._ev("word", word, conf, "word", t, source)

    def discard_partial(self, n: int) -> None:
        """Drop the last n provisional letters (they turned out to be part of a sign)."""
        n = min(n, len(self.partial))
        if n:
            del self.partial[-n:]
            del self.partial_confs[-n:]
            if not self.partial:
                self.word_frames = []

    def not_recognized(self, t: float, conf: float = 0.0) -> Event:
        """A signing segment that matched nothing confidently: say so instead of guessing."""
        return self._ev("not_recognized", NOT_RECOGNIZED, conf, "none", t, "sign_model")

    def step(self, t: float, guess: Optional[tuple[str, float]], feats63: Optional[np.ndarray] = None,
             sign: Optional[tuple[str, float]] = None) -> list[Event]:
        """One frame. guess = (letter, confidence) or None if no usable hand."""
        out: list[Event] = []
        if feats63 is not None and (self.partial or guess is not None):
            self.word_frames.append(feats63)

        if sign is not None and sign[1] >= self.thr:
            e = self._end_word(t)
            if e:
                out.append(e)
            self._push_word(sign[0])
            out.append(self._ev("sign", sign[0], sign[1], "sign", t, "sign_model"))
            self.run = _Run()
            self.last_letter_t = t
            return out

        if guess is None:
            self.run = _Run()
            self.low_since = None
            self.low_reported = False
        else:
            letter, conf = guess
            if conf < self.thr:
                if self.run.letter is not None and self.run.emitted:
                    self.run = _Run()  # release: allows the same letter again
                self.low_since = t if self.low_since is None else self.low_since
                if not self.low_reported and t - self.low_since >= self.hold:
                    self.low_reported = True
                    out.append(self._ev("not_recognized", NOT_RECOGNIZED, conf, "none", t))
            else:
                self.low_since = None
                self.low_reported = False
                if letter != self.run.letter:
                    self.run = _Run(letter, t, [conf])
                else:
                    self.run.confs.append(conf)
                if not self.run.emitted and t - self.run.start >= self.hold and np.mean(self.run.confs) >= self.thr:
                    self.run.emitted = True
                    c = float(np.mean(self.run.confs))
                    self.partial.append(letter)
                    self.partial_confs.append(c)
                    self.last_letter_t = t
                    out.append(self._ev("letter", letter, c, "letter", t))

        if self.partial and self.last_letter_t is not None and t - self.last_letter_t >= self.pause:
            if self.run.letter is None or self.run.emitted:
                e = self._end_word(t)
                if e:
                    out.append(e)
        return out
