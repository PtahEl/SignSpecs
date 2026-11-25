"""Sequence models: fingerspelling CTC (J, Z, double letters, whole words) and isolated signs.

    python -m ml.train_motion fingerspell --data data/processed/fsboard --out runs/fs_ctc
    python -m ml.train_motion signs --data data/processed/popsign_v1_0 --out runs/signs

Splits are by signer (ml/dataset.py); the test signers are never seen in training. The final
report (runs/<name>/report.json) is measured on those held-out signers only.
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
from ml.ctc_align import greedy_decode  # noqa: E402
from ml.dataset import Sequence, read_dir, split_sequences  # noqa: E402
from ml.metrics import character_error_rate, markdown_table, per_class_accuracy, write_report  # noqa: E402
from ml.models import FingerspellCTC, SignGRU  # noqa: E402

FPS = 30
SIGN_WINDOW = 32  # ~1 s at 30 fps


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------- fingerspelling (CTC) ----------

def fs_items(seqs: list[Sequence], max_len: int = 600):
    items = []
    for s in seqs:
        tgt = L.ctc_target(s.label)
        if not tgt or len(s.feats) > max_len or len(s.feats) < len(tgt):
            continue
        items.append((s.feats, tgt, s.label.lower()))
    return items


def fs_batches(items, batch_size: int, shuffle: bool, rng: np.random.Generator):
    order = rng.permutation(len(items)) if shuffle else np.arange(len(items))
    for i in range(0, len(order), batch_size):
        b = [items[j] for j in order[i: i + batch_size]]
        T = max(len(x[0]) for x in b)
        x = np.zeros((len(b), T, b[0][0].shape[1]), np.float32)
        for k, (f, _, _) in enumerate(b):
            x[k, : len(f)] = f
        yield (torch.from_numpy(x), torch.tensor([len(f) for f, _, _ in b]),
               torch.tensor([t for _, tg, _ in b for t in tg]), torch.tensor([len(tg) for _, tg, _ in b]),
               [txt for _, _, txt in b])


def augment(x: torch.Tensor) -> torch.Tensor:
    """Light augmentation in normalized space: small noise and per-sequence scale jitter."""
    return x * (1 + 0.05 * torch.randn(x.shape[0], 1, 1)) + 0.01 * torch.randn_like(x)


def train_fingerspell(data: Path, out: Path, epochs: int, batch_size: int, lr: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    parts = split_sequences(read_dir(data), seed=seed)
    items = {k: fs_items(v) for k, v in parts.items()}
    print({k: len(v) for k, v in items.items()})
    dev = _device()
    model = FingerspellCTC(num_classes=L.CTC_NUM_CLASSES).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ctc = torch.nn.CTCLoss(blank=L.CTC_BLANK, zero_infinity=True)
    best = (float("inf"), None)
    for ep in range(epochs):
        model.train()
        for x, xl, y, yl, _ in fs_batches(items["train"], batch_size, True, rng):
            lp = model(augment(x).to(dev)).transpose(0, 1)  # (T, B, C)
            loss = ctc(lp, y.to(dev), xl.to(dev), yl.to(dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        cer = evaluate_fingerspell(model, items["val"], dev)
        print(f"epoch {ep + 1}: val CER {cer}")
        if cer is not None and cer < best[0]:
            best = (cer, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    if best[1] is not None:
        model.load_state_dict(best[1])
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    report = {
        "task": "fingerspell_ctc", "val_cer": best[0] if best[1] is not None else None,
        "test_cer": evaluate_fingerspell(model, items["test"], dev),
        "test_signers": len({s.signer for s in parts["test"]}), "test_sequences": len(items["test"]),
        "charset": L.CTC_CHARS, "fps_assumed": FPS,
    }
    write_report(out / "report.json", report)
    return report


@torch.no_grad()
def evaluate_fingerspell(model, items, dev) -> float | None:
    if not items:
        return None
    model.eval()
    refs, hyps = [], []
    for x, xl, _, _, txt in fs_batches(items, 32, False, np.random.default_rng(0)):
        lp = model(x.to(dev)).cpu().numpy()
        for k in range(len(txt)):
            ids, _ = greedy_decode(lp[k, : int(xl[k])], L.CTC_BLANK)
            hyps.append(L.ctc_decode_ids(ids))
            refs.append(txt[k])
    return character_error_rate(refs, hyps)


# ---------- isolated signs ----------

def sign_windows(seqs: list[Sequence], ids: list[str]):
    """One SIGN_WINDOW-frame window per clip, centred on the frames with hands."""
    X, y = [], []
    for s in seqs:
        if s.label not in ids:
            continue
        idx = np.flatnonzero(s.valid)
        if len(idx) == 0:
            continue
        c = int(idx[len(idx) // 2])
        a = max(0, c - SIGN_WINDOW // 2)
        w = s.feats[a: a + SIGN_WINDOW]
        if len(w) < SIGN_WINDOW:
            w = np.concatenate([w, np.zeros((SIGN_WINDOW - len(w), w.shape[1]), np.float32)])
        X.append(w)
        y.append(ids.index(s.label))
    return np.asarray(X, np.float32), np.asarray(y, np.int64)


def train_signs(data: Path, out: Path, epochs: int, batch_size: int, lr: float, seed: int) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    seqs = [s for p in sorted(Path(data).glob("*")) if p.is_dir() for s in read_dir(p)] or read_dir(data)
    ids = sorted({s.label for s in seqs})
    parts = split_sequences(seqs, seed=seed)
    sets = {k: sign_windows(v, ids) for k, v in parts.items()}
    print({k: len(v[1]) for k, v in sets.items()}, "classes:", ids)
    dev = _device()
    model = SignGRU(in_dim=sets["train"][0].shape[-1], num_classes=len(ids)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    Xtr, ytr = map(torch.from_numpy, sets["train"])
    for ep in range(epochs):
        model.train()
        perm = torch.from_numpy(rng.permutation(len(ytr)))
        for i in range(0, len(perm), batch_size):
            b = perm[i: i + batch_size]
            loss = torch.nn.functional.cross_entropy(model(augment(Xtr[b]).to(dev)), ytr[b].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"epoch {ep + 1} done")
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    report = _eval_classifier(model, *sets["test"], ids, dev)
    report.update(task="signs_gru", classes=ids, window=SIGN_WINDOW, in_dim=int(Xtr.shape[-1]),
                  test_signers=len({s.signer for s in parts["test"]}))
    write_report(out / "report.json", report)
    (out / "report.md").write_text(markdown_table(report, "Isolated signs (held-out signers)"), encoding="utf-8")
    return report


@torch.no_grad()
def _eval_classifier(model, X, y, names, dev) -> dict:
    model.eval()
    if len(y) == 0:
        return per_class_accuracy(np.array([], int), np.array([], int), names)
    pred = model(torch.from_numpy(X).to(dev)).argmax(-1).cpu().numpy()
    return per_class_accuracy(y, pred, names)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["fingerspell", "signs"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    fn = train_fingerspell if a.task == "fingerspell" else train_signs
    print(json.dumps(fn(a.data, a.out, a.epochs, a.batch_size, a.lr, a.seed), indent=2)[:2000])


if __name__ == "__main__":
    main()
