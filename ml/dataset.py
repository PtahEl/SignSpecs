"""Processed-data format and signer-disjoint splits.

Processed shard format (`.npz`, no pickles), written by ml/extract.py:
    feats      (N_frames, D) float16   per-frame features (63 for hand-only, 132 for sign features)
    static     (N_frames, 69) float16  optional static-letter features (hand + orientation)
    valid      (N_frames,) bool        frame had a usable hand
    offsets    (S + 1,) int64          sequence s is frames offsets[s]:offsets[s+1]
    label      (S,) str                phrase (fingerspelling) or sign id (signs)
    signer     (S,) str                anonymized signer / participant id from the dataset
    source     (S,) str                dataset name + version, e.g. "fsboard" or "popsign_v1_0"
Optional per-frame labels for static training:
    frame_label (N_frames,) int16      index into labels.STATIC_LETTERS, -1 = unlabeled
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass
class Sequence:
    feats: np.ndarray
    valid: np.ndarray
    label: str
    signer: str
    source: str
    static: np.ndarray | None = None
    frame_label: np.ndarray | None = None


def write_shard(path: Path, seqs: list[Sequence]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
    for i, s in enumerate(seqs):
        offsets[i + 1] = offsets[i] + len(s.feats)
    arrays = dict(
        feats=np.concatenate([s.feats for s in seqs]).astype(np.float16),
        valid=np.concatenate([s.valid for s in seqs]).astype(bool),
        offsets=offsets,
        label=np.array([s.label for s in seqs]),
        signer=np.array([s.signer for s in seqs]),
        source=np.array([s.source for s in seqs]),
    )
    if all(s.static is not None for s in seqs):
        arrays["static"] = np.concatenate([s.static for s in seqs]).astype(np.float16)
    if all(s.frame_label is not None for s in seqs):
        arrays["frame_label"] = np.concatenate([s.frame_label for s in seqs]).astype(np.int16)
    np.savez_compressed(path, **arrays)


def read_shard(path: Path) -> list[Sequence]:
    z = np.load(path, allow_pickle=False)
    off = z["offsets"]
    out = []
    for i in range(len(off) - 1):
        a, b = int(off[i]), int(off[i + 1])
        out.append(Sequence(
            feats=z["feats"][a:b].astype(np.float32),
            valid=z["valid"][a:b],
            label=str(z["label"][i]),
            signer=str(z["signer"][i]),
            source=str(z["source"][i]),
            static=z["static"][a:b].astype(np.float32) if "static" in z else None,
            frame_label=z["frame_label"][a:b] if "frame_label" in z else None,
        ))
    return out


def read_dir(directory: Path) -> list[Sequence]:
    seqs: list[Sequence] = []
    for p in sorted(Path(directory).glob("*.npz")):
        seqs.extend(read_shard(p))
    return seqs


def signer_bucket(signer: str, seed: int = 0) -> float:
    """Deterministic value in [0, 1) per signer, so a split never depends on file order."""
    h = hashlib.sha256(f"{seed}:{signer}".encode()).hexdigest()
    return int(h[:8], 16) / 2**32


def signer_split(signers: Iterable[str], val_frac=0.1, test_frac=0.1, seed=0) -> dict[str, str]:
    """signer → 'train' | 'val' | 'test'. Whole signers only: one signer never spans two splits."""
    out = {}
    for s in sorted(set(signers)):
        b = signer_bucket(s, seed)
        out[s] = "test" if b < test_frac else "val" if b < test_frac + val_frac else "train"
    return out


def split_sequences(seqs: list[Sequence], val_frac=0.1, test_frac=0.1, seed=0) -> dict[str, list[Sequence]]:
    assign = signer_split((s.signer for s in seqs), val_frac, test_frac, seed)
    parts: dict[str, list[Sequence]] = {"train": [], "val": [], "test": []}
    for s in seqs:
        parts[assign[s.signer]].append(s)
    assert_signer_disjoint(parts)
    return parts


def assert_signer_disjoint(parts: dict[str, list[Sequence]]) -> None:
    names = list(parts)
    sets = {k: {s.signer for s in v} for k, v in parts.items()}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            both = sets[names[i]] & sets[names[j]]
            if both:
                raise AssertionError(f"signers in both {names[i]} and {names[j]}: {sorted(both)[:5]}")
