"""Export trained models to ONNX (+ a JSON sidecar the server and Lens read).

    python -m ml.export_onnx static      runs/static/model.pt      models/static_letters.onnx
    python -m ml.export_onnx fingerspell runs/fs_ctc/model.pt      models/fingerspell_ctc.onnx
    python -m ml.export_onnx signs       runs/signs/model.pt       models/signs.onnx --classes-from runs/signs/report.json

The ONNX files feed TensorRT on the RTX server (ml/export_tensorrt.py, or onnxruntime's TensorRT
provider) and stay usable for a SnapML on-device test (Path B). Opset 17 keeps both happy;
the static model uses a fixed [1, 69] input because SnapML prefers static shapes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml import labels as L  # noqa: E402
from ml import normalize as N  # noqa: E402
from ml.models import FingerspellCTC, SignGRU, SignSegmentNet, StaticLetterMLP  # noqa: E402

OPSET = 17


def export(kind: str, ckpt: Path | None, out: Path, classes: list[str] | None = None, model=None, arch: str = "gru") -> dict:
    if kind == "static":
        model = model or StaticLetterMLP(in_dim=N.STATIC_DIM, num_classes=len(L.STATIC_LETTERS))
        dummy, dyn = torch.zeros(1, N.STATIC_DIM), None
        meta = {"labels": L.STATIC_LETTERS, "input": [1, N.STATIC_DIM], "output": "logits"}
    elif kind == "fingerspell":
        model = model or FingerspellCTC(num_classes=L.CTC_NUM_CLASSES)
        dummy = torch.zeros(1, 90, N.FEATURE_DIM)
        dyn = {"input": {1: "time"}, "output": {1: "time"}}
        meta = {"labels": ["<blank>"] + L.CTC_CHARS, "input": [1, "T", N.FEATURE_DIM], "output": "log_probs", "blank": 0}
    elif kind == "signs":
        classes = classes or L.SIGN_IDS
        model = model or (SignSegmentNet(num_classes=len(classes)) if arch == "segment" else SignGRU(num_classes=len(classes)))
        dummy, dyn = torch.zeros(1, 32, 132), None
        meta = {"labels": classes, "input": [1, 32, 132], "output": "logits", "arch": arch,
                "input_meaning": "one hands-up segment, time-resampled to 32 frames (ml/features.resample_segment)"}
    else:
        raise ValueError(kind)
    if ckpt is not None:
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, dummy, str(out), input_names=["input"], output_names=["output"],
                      dynamic_axes=dyn, opset_version=OPSET, dynamo=False)
    meta.update(kind=kind, normalization_version=N.NORMALIZATION_VERSION, opset=OPSET,
                coverage_statement=L.COVERAGE_STATEMENT)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["static", "fingerspell", "signs"])
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--arch", choices=["gru", "segment"], default="gru", help="signs only: SignGRU or SignSegmentNet")
    ap.add_argument("--classes-from", type=Path, default=None, help="report.json with a 'classes' list")
    a = ap.parse_args()
    classes = json.loads(a.classes_from.read_text())["classes"] if a.classes_from else None
    print(export(a.kind, a.checkpoint, a.out, classes, arch=a.arch))


if __name__ == "__main__":
    main()
