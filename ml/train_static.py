"""Static fingerspelling letters (A–Z without J, Z): small MLP on 69 per-frame features.

FSboard labels phrases, not frames, so frame labels come from one of:
  --labels-from-ctc runs/fs_ctc/model.pt   align each phrase to its frames with the CTC model
                                           and keep confidently aligned letter frames
  (shards with a frame_label array)        e.g. our own Record Mode captures, consenting signers

    python -m ml.train_static --data data/processed/fsboard --labels-from-ctc runs/fs_ctc/model.pt --out runs/static
    python -m ml.train_static --data data/processed/recorded --out runs/static_recorded

Hold-out is by whole signer. The report lists per-letter accuracy on held-out signers only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml import labels as L  # noqa: E402
from ml.ctc_align import forced_align  # noqa: E402
from ml.dataset import Sequence, read_dir, split_sequences  # noqa: E402
from ml.metrics import confusion, markdown_table, per_class_accuracy, write_report  # noqa: E402
from ml.models import FingerspellCTC, StaticLetterMLP  # noqa: E402

CTC_MIN_POSTERIOR = 0.6


def frames_from_ctc(seqs: list[Sequence], ctc_path: Path) -> list[Sequence]:
    """Fill frame_label for each sequence by CTC forced alignment. Keeps only static letters."""
    model = FingerspellCTC(num_classes=L.CTC_NUM_CLASSES)
    model.load_state_dict(torch.load(ctc_path, map_location="cpu"))
    model.eval()
    static_idx = {L.CTC_INDEX[c.lower()]: i for i, c in enumerate(L.STATIC_LETTERS)}
    out = []
    with torch.no_grad():
        for s in seqs:
            tgt = L.ctc_target(s.label)
            if not tgt or s.static is None:
                continue
            lp = model(torch.from_numpy(s.feats)[None])[0].numpy()
            path = forced_align(lp, tgt, L.CTC_BLANK)
            if path is None:
                continue
            fl = np.full(len(path), -1, np.int16)
            post = np.exp(lp[np.arange(len(path)), path])
            for t, k in enumerate(path):
                if k in static_idx and s.valid[t] and post[t] >= CTC_MIN_POSTERIOR:
                    fl[t] = static_idx[k]
            s.frame_label = fl
            out.append(s)
    return out


def to_xy(seqs: list[Sequence]) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for s in seqs:
        if s.frame_label is None or s.static is None:
            continue
        m = (s.frame_label >= 0) & s.valid
        X.append(s.static[m])
        y.append(s.frame_label[m].astype(np.int64))
    if not X:
        return np.zeros((0, 69), np.float32), np.zeros(0, np.int64)
    return np.concatenate(X), np.concatenate(y)


def train(seqs: list[Sequence], out: Path, epochs=40, batch_size=512, lr=1e-3, seed=0) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    parts = split_sequences(seqs, seed=seed)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = (to_xy(parts[k]) for k in ("train", "val", "test"))
    print(f"frames: train {len(ytr)}, val {len(yva)}, test {len(yte)}")
    if len(ytr) == 0:
        sys.exit("no labelled frames — see the docstring for where frame labels come from")
    model = StaticLetterMLP(in_dim=Xtr.shape[1], num_classes=len(L.STATIC_LETTERS))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # class-balanced loss: fingerspelled text is dominated by e, a, o, …
    counts = np.bincount(ytr, minlength=len(L.STATIC_LETTERS)).astype(np.float64)
    w = torch.tensor(np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / len(counts), 0), dtype=torch.float32)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    best = (-1.0, None)
    for ep in range(epochs):
        model.train()
        perm = torch.from_numpy(rng.permutation(len(yt)))
        for i in range(0, len(perm), batch_size):
            b = perm[i: i + batch_size]
            x = Xt[b] + 0.01 * torch.randn_like(Xt[b])
            loss = torch.nn.functional.cross_entropy(model(x), yt[b], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = _acc(model, Xva, yva)
        print(f"epoch {ep + 1}: val acc {acc}")
        if acc is not None and acc > best[0]:
            best = (acc, {k: v.clone() for k, v in model.state_dict().items()})
    if best[1] is not None:
        model.load_state_dict(best[1])
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    pred = _predict(model, Xte)
    report = per_class_accuracy(yte, pred, L.STATIC_LETTERS)
    report.update(task="static_letters_mlp", classes=L.STATIC_LETTERS, in_dim=int(Xtr.shape[1]),
                  test_signers=len({s.signer for s in parts["test"]}), val_accuracy=best[0] if best[1] is not None else None,
                  confusion=confusion(yte, pred, len(L.STATIC_LETTERS)).tolist() if len(yte) else None)
    write_report(out / "report.json", report)
    (out / "report.md").write_text(markdown_table(report, "Static letters (held-out signers)"), encoding="utf-8")
    return report


@torch.no_grad()
def _predict(model, X: np.ndarray) -> np.ndarray:
    model.eval()
    if len(X) == 0:
        return np.zeros(0, np.int64)
    return model(torch.from_numpy(X)).argmax(-1).numpy()


def _acc(model, X, y):
    return None if len(y) == 0 else float((_predict(model, X) == y).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--labels-from-ctc", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    seqs = read_dir(a.data)
    if a.labels_from_ctc:
        seqs = frames_from_ctc(seqs, a.labels_from_ctc)
    report = train(seqs, a.out, epochs=a.epochs, seed=a.seed)
    print(json.dumps({k: v for k, v in report.items() if k != "confusion"}, indent=2)[:3000])


if __name__ == "__main__":
    main()
