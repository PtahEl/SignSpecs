"""Accuracy metrics. Every number that reaches docs/accuracy.md comes from these functions,
run on held-out signers only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray, names: list[str]) -> dict:
    out = {"overall": float((y_true == y_pred).mean()) if len(y_true) else None, "n": int(len(y_true)), "per_class": {}}
    for i, n in enumerate(names):
        m = y_true == i
        out["per_class"][n] = {"n": int(m.sum()), "accuracy": float((y_pred[m] == i).mean()) if m.any() else None}
    return out


def confusion(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> np.ndarray:
    c = np.zeros((k, k), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        c[t, p] += 1
    return c


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def character_error_rate(refs: list[str], hyps: list[str]) -> float | None:
    total = sum(len(r) for r in refs)
    if total == 0:
        return None
    return sum(edit_distance(r, h) for r, h in zip(refs, hyps)) / total


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def markdown_table(report: dict, title: str) -> str:
    lines = [f"### {title}", "", f"Held-out signers: {report.get('test_signers', '?')}, samples: {report['n']}, "
             f"overall accuracy: {report['overall']:.3f}" if report.get("overall") is not None else "no samples", "",
             "| Class | n | Accuracy |", "|---|---|---|"]
    for name, v in report["per_class"].items():
        acc = "—" if v["accuracy"] is None else f"{v['accuracy']:.3f}"
        lines.append(f"| {name} | {v['n']} | {acc} |")
    return "\n".join(lines) + "\n"
