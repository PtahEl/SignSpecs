"""Replace the draft letter templates with ones measured from labelled frames.

    python -m ml.build_templates --data data/processed/recorded --out shared/templates_measured.json

Uses frames with a frame_label (Record Mode captures from consenting signers, or CTC-aligned
FSboard frames from train_static.py). Output has the same schema as shared/templates_draft.json,
with "source": "measured". The ASL advisor still reviews it before launch.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml import labels as L  # noqa: E402
from ml.dataset import read_dir  # noqa: E402
from ml.templates import pointing_from_axes  # noqa: E402
from ml import normalize as N  # noqa: E402


def build(data: Path) -> dict:
    by_letter: dict[int, list] = {}
    for s in read_dir(data):
        if s.frame_label is None or s.static is None:
            continue
        for t in np.flatnonzero((s.frame_label >= 0) & s.valid):
            by_letter.setdefault(int(s.frame_label[t]), []).append(s.static[t])
    letters = {}
    for k, rows in sorted(by_letter.items()):
        X = np.stack(rows)
        feats = np.stack([N.angle_features(x[:63].reshape(21, 3)) for x in X])
        pointing = [pointing_from_axes(x[63:69]) for x in X]
        letters[L.STATIC_LETTERS[k]] = {
            "curls": np.median(feats[:, 15:20], axis=0).round(3).tolist(),
            "spread_rad": float(np.median(feats[:, 20:23].mean(axis=1)).round(3)),
            "pointing": max(set(pointing), key=pointing.count),
            "n_frames": len(rows),
        }
    return {"version": "measured", "source": "measured", "reviewed_by_advisor": False, "letters": letters}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    doc = build(a.data)
    a.out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"{len(doc['letters'])} letters → {a.out}")


if __name__ == "__main__":
    main()
