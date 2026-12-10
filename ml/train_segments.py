"""Train the sign model on whole signing segments (what the server classifies).

    python -m ml.train_segments --data data/processed/popsign_v1_0 --out runs/signs_seg
    python -m ml.export_onnx signs runs/signs_seg/model.pt models/signs.onnx --classes-from runs/signs_seg/report.json --arch segment

Each clip is cut to its active frames (hands up, ml/features.is_active) and time-resampled to
SEGMENT_FRAMES, exactly as server/pipeline.py does live. Classes are our vocabulary signs found in
the data plus "other" (non-vocabulary PopSign signs), so unknown movement is rejected, not guessed.

Splits: PopSign's own train / test folders (different participants); validation = 15 % of the
training signers. The report is measured on the test participants only.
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

from ml import features as F  # noqa: E402
from ml.dataset import Sequence, read_shard, split_sequences  # noqa: E402
from ml.metrics import markdown_table, per_class_accuracy, write_report  # noqa: E402
from ml.models import SignSegmentNet  # noqa: E402

OTHER = "other"


def load_split(data: Path, split: str) -> list[Sequence]:
    seqs = []
    for p in sorted((data / split).glob("*.npz")):
        seqs += read_shard(p)
    for p in sorted((data / "_other").glob(f"*/{split}/*.npz")):
        seqs += read_shard(p)
    for s in seqs:  # PopSign names one participant both "gtsignstudy4a.8037" and "4a.8037"
        s.signer = s.signer.replace("gtsignstudy", "")
    return seqs


def segments(seqs: list[Sequence]) -> list[tuple[np.ndarray, str, str]]:
    out = []
    for s in seqs:
        seg = F.active_span(s.feats, s.valid)
        if seg is not None and len(seg) >= 6:
            out.append((seg, s.label, s.signer))
    return out


def augment_segment(seg: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random trim of the segment ends (where the segmenter may cut early/late), then resample."""
    T = len(seg)
    a = rng.integers(0, max(1, int(0.15 * T)) + 1)
    b = T - rng.integers(0, max(1, int(0.15 * T)) + 1)
    if b - a < 6:
        a, b = 0, T
    seg = seg[a:b]
    if rng.random() < 0.5 and len(seg) >= 18:  # the Specs stream ~10-15 fps and the server drops frames when busy
        k = int(rng.integers(2, 4))
        seg = seg[int(rng.integers(0, k))::k]
    x = F.resample_segment(seg)
    x = x * (1 + 0.05 * rng.standard_normal()) + 0.01 * rng.standard_normal(x.shape)
    if rng.random() < 0.15:  # the other hand drops out sometimes
        x = x.copy()
        x[:, 63:126] = 0
        x[:, 129:132] = 0
    return x.astype(np.float32)


def to_xy(items, ids, rng=None):
    X = np.stack([augment_segment(s, rng) if rng is not None else F.resample_segment(s) for s, _, _ in items])
    y = np.array([ids.index(lab) for _, lab, _ in items])
    return torch.from_numpy(X.astype(np.float32)), torch.from_numpy(y)


def train(data: Path, out: Path, epochs: int, batch: int, lr: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tr_seqs, te_seqs = load_split(data, "train"), load_split(data, "test")
    both = {s.signer for s in tr_seqs} & {s.signer for s in te_seqs}
    if both:
        print(f"note: {len(both)} participants appear in both PopSign train and test; removing them from train")
        tr_seqs = [s for s in tr_seqs if s.signer not in both]
    parts = split_sequences(tr_seqs, val_frac=0.15, test_frac=0.0, seed=seed)
    tr, va, te = segments(parts["train"]), segments(parts["val"]), segments(te_seqs)
    ids = sorted({lab for _, lab, _ in tr} - {OTHER}) + [OTHER]
    print({"train": len(tr), "val": len(va), "test": len(te)}, "classes:", ids)
    counts = np.bincount([ids.index(l) for _, l, _ in tr], minlength=len(ids))
    wts = torch.tensor(counts.sum() / (len(ids) * np.maximum(counts, 1)), dtype=torch.float32)
    model = SignSegmentNet(in_dim=F.SIGN_DIM, num_classes=len(ids))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xva, yva = to_xy(va, ids)
    best = (-1.0, None)
    for ep in range(epochs):
        model.train()
        Xtr, ytr = to_xy(tr, ids, rng)
        perm = torch.from_numpy(rng.permutation(len(ytr)))
        for i in range(0, len(perm), batch):
            b = perm[i: i + batch]
            loss = torch.nn.functional.cross_entropy(model(Xtr[b]), ytr[b], weight=wts, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            acc = float((model(Xva).argmax(-1) == yva).float().mean()) if len(yva) else 0.0
        print(f"epoch {ep + 1}: loss {loss.item():.3f} val acc {acc:.3f}", flush=True)
        if acc >= best[0]:
            best = (acc, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    model.eval()
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    if not te:
        report = {"note": "no test split extracted yet", "classes": ids, "val_acc": best[0], "arch": "SignSegmentNet",
                  "task": "signs_segment"}
        write_report(out / "report.json", report)
        return report
    Xte, yte = to_xy(te, ids)
    with torch.no_grad():
        p = torch.softmax(model(Xte), -1).numpy()
    pred = p.argmax(-1)
    report = per_class_accuracy(yte.numpy(), pred, ids)
    # accuracy when "below threshold" counts as rejected (what the subtitles do)
    for thr in (0.5, 0.6, 0.7, 0.8):
        keep = p.max(-1) >= thr
        vocab = yte.numpy() != ids.index(OTHER)
        shown = keep & (pred != ids.index(OTHER))
        report[f"at_{thr}"] = {
            "vocab_shown_correct": float(((pred == yte.numpy()) & shown & vocab).sum() / max(1, vocab.sum())),
            "vocab_shown_wrong": float(((pred != yte.numpy()) & shown & vocab).sum() / max(1, vocab.sum())),
            "other_shown_as_sign": float((shown & ~vocab).sum() / max(1, (~vocab).sum())),
        }
    report.update(task="signs_segment", arch="SignSegmentNet", classes=ids, window=F.SEGMENT_FRAMES, in_dim=F.SIGN_DIM,
                  val_acc=best[0], train_clips=len(tr), test_clips=len(te),
                  test_signers=len({s for _, _, s in te}), source="PopSign ASL v1.0 (CC BY 4.0), game split")
    write_report(out / "report.json", report)
    (out / "report.md").write_text(markdown_table(report, "Signs (held-out PopSign test participants)"), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "popsign_v1_0")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "signs_seg")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    r = train(a.data, a.out, a.epochs, a.batch, a.lr, a.seed)
    print(json.dumps({k: v for k, v in r.items() if k != "confusion"}, indent=1)[:3000])


if __name__ == "__main__":
    main()
