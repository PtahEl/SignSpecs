"""Classifiers behind one interface. Uses the trained ONNX models when present, accelerated by
TensorRT through onnxruntime's TensorrtExecutionProvider (engines cached in models/trt_cache),
falling back to CUDA, then CPU. With no trained static model it uses template matching (model v0),
so the full pipeline can be demoed before any dataset is downloaded.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from ml import labels as L
from ml import normalize as N
from ml import templates as T
from ml.ctc_align import greedy_decode

log = logging.getLogger("signspecs.classify")


@dataclass
class LetterGuess:
    letter: str
    confidence: float
    source: str  # "mlp" | "template"


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def make_session(path: Path, providers: list[str], trt_cache: Path):
    import onnxruntime as ort

    avail = set(ort.get_available_providers())
    chosen = []
    for p in providers:
        if p not in avail:
            continue
        if p == "TensorrtExecutionProvider":
            trt_cache.mkdir(parents=True, exist_ok=True)
            chosen.append((p, {"trt_engine_cache_enable": True, "trt_engine_cache_path": str(trt_cache), "trt_fp16_enable": True}))
        else:
            chosen.append(p)
    sess = ort.InferenceSession(str(path), providers=chosen or ["CPUExecutionProvider"])
    log.info("%s → %s", path.name, sess.get_providers())
    return sess


def _check_meta(path: Path) -> dict:
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if meta and meta.get("normalization_version") != N.NORMALIZATION_VERSION:
        raise RuntimeError(f"{path.name} was trained with normalization v{meta.get('normalization_version')}, "
                           f"server uses v{N.NORMALIZATION_VERSION}. Re-export the model.")
    return meta


class Recognizer:
    def __init__(self, static_path: Optional[Path], ctc_path: Optional[Path], signs_path: Optional[Path],
                 providers: list[str], trt_cache: Path):
        self.templates = T.load_templates()
        self.static = self.ctc = self.signs = None
        self.sign_labels: list[str] = []
        self.sign_text = {e["id"]: e.get("english", e["gloss"]) for e in L.SIGNS}
        if static_path and static_path.exists():
            _check_meta(static_path)
            self.static = make_session(static_path, providers, trt_cache)
        if ctc_path and ctc_path.exists():
            _check_meta(ctc_path)
            self.ctc = make_session(ctc_path, providers, trt_cache)
        if signs_path and signs_path.exists():
            self.sign_labels = _check_meta(signs_path).get("labels", L.SIGN_IDS)
            self.signs = make_session(signs_path, providers, trt_cache)

    @property
    def status(self) -> dict:
        return {"static": "mlp" if self.static else "template_v0 (draft, not advisor-reviewed)",
                "fingerspell_ctc": bool(self.ctc), "signs": bool(self.signs), "coverage": L.COVERAGE_STATEMENT}

    def letter(self, hand: np.ndarray, is_left: bool) -> Optional[LetterGuess]:
        if self.static is not None:
            f = N.static_features(hand, is_left)
            if f is None:
                return None
            p = _softmax(self.static.run(None, {"input": f[None].astype(np.float32)})[0][0])
            k = int(p.argmax())
            return LetterGuess(L.STATIC_LETTERS[k], float(p[k]), "mlp")
        m = T.match(hand, is_left, self.templates)
        return None if m is None else LetterGuess(m.letter, m.confidence, "template")

    def spell(self, feats63: np.ndarray) -> Optional[tuple[str, float]]:
        """Re-decode a whole word segment (T, 63) with the CTC model → (text, confidence)."""
        if self.ctc is None or len(feats63) < 4:
            return None
        lp = self.ctc.run(None, {"input": feats63[None].astype(np.float32)})[0][0]
        ids, confs = greedy_decode(lp, L.CTC_BLANK)
        text = L.ctc_decode_ids(ids).strip()
        if not text:
            return None
        return text, float(math.prod(confs) ** (1 / len(confs)))  # geometric mean

    def display(self, label: str) -> str:
        """Sign id → subtitle text (the vocabulary's English gloss)."""
        return self.sign_text.get(label, label)

    def sign(self, window132: np.ndarray) -> Optional[tuple[str, float]]:
        if self.signs is None:
            return None
        p = _softmax(self.signs.run(None, {"input": window132[None].astype(np.float32)})[0][0])
        k = int(p.argmax())
        return self.sign_labels[k], float(p[k])
