"""Label sets, all derived from shared/vocabulary.json so every component agrees."""
from __future__ import annotations

import json
from pathlib import Path

VOCAB_PATH = Path(__file__).resolve().parent.parent / "shared" / "vocabulary.json"


def load_vocabulary() -> dict:
    return json.loads(VOCAB_PATH.read_text(encoding="utf-8"))


_V = load_vocabulary()
ENTRIES = _V["entries"]
LETTERS = [e["gloss"] for e in ENTRIES if e["kind"] == "letter"]  # A..Z
STATIC_LETTERS = [e["gloss"] for e in ENTRIES if e["kind"] == "letter" and not e["motion"]]  # 24, no J/Z
MOTION_LETTERS = [e["gloss"] for e in ENTRIES if e["kind"] == "letter" and e["motion"]]  # J, Z
SIGNS = [e for e in ENTRIES if e["kind"] == "sign"]
SIGN_IDS = [e["id"] for e in SIGNS]
COVERAGE_STATEMENT = _V["coverage_statement"]

# CTC alphabet for fingerspelling: index 0 is the CTC blank. Lower-case a-z, space, apostrophe.
# FSboard phrases contain other characters (digits, punctuation); see ctc_target().
CTC_BLANK = 0
CTC_CHARS = list("abcdefghijklmnopqrstuvwxyz '")
CTC_INDEX = {c: i + 1 for i, c in enumerate(CTC_CHARS)}
CTC_NUM_CLASSES = len(CTC_CHARS) + 1


def ctc_target(phrase: str) -> list[int] | None:
    """Phrase → CTC label ids, or None if it contains characters outside CTC_CHARS.

    Phrases with digits or symbols are skipped rather than silently edited, because dropping
    characters would misalign the remaining letters with the video frames.
    """
    out = []
    for ch in phrase.lower():
        if ch not in CTC_INDEX:
            return None
        out.append(CTC_INDEX[ch])
    return out


def ctc_decode_ids(ids) -> str:
    return "".join(CTC_CHARS[i - 1] for i in ids if i != CTC_BLANK)
