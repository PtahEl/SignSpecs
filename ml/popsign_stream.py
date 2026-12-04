"""Stream PopSign v1.0 tars and extract sign features without keeping the videos.

    python -m ml.popsign_stream --split train --every 5 --max 300 --signs hello thankyou ...
    python -m ml.popsign_stream --split test --every 5 --max 60 --keep-demo 3 ...

Each per-sign .tar is read as a stream; only every Nth clip (spread over many signers) is
written to a temp file, run through the same Holistic extractor as the server, and deleted.
`--keep-demo N` keeps N clips per sign in data/demo/popsign/ (git-ignored) for the video demo.
PopSign ASL v1.0, CC BY 4.0 (Starner et al., NeurIPS 2023 Datasets & Benchmarks).
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.download import POPSIGN_BASE  # noqa: E402

DATA = ROOT / "data"
MAX_SIDE = 960  # downscale before landmarks: faster, and normalization is scale-free


def popsign_signer(name: str) -> str:
    """PopSign clips are named <participant>-<gloss>-<timestamp>-<n>.mp4."""
    return name.split("-")[0].replace("gtsignstudy", "")


def clip_features(det, path: Path):
    import cv2

    from ml import features as F
    from server.landmarks import read_video_frames

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    rows, valid = [], []
    for i, frame in enumerate(read_video_frames(path)):
        h, w = frame.shape[:2]
        s = MAX_SIDE / max(h, w)
        if s < 1:
            frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        lm = det.process(frame, int(i * 1000 / fps))
        v, ok = F.sign_frame(lm.left_hand, lm.right_hand, lm.pose)
        rows.append(v)
        valid.append(ok)
    det.reset()
    return (np.stack(rows), np.array(valid)) if rows else (None, None)


def run_one(sign: str, label: str, split: str, every: int, max_n: int, keep_demo: int, out: Path, offset: int = 0) -> str:
    from ml.dataset import Sequence, write_shard
    from server.landmarks import HolisticExtractor

    det = HolisticExtractor()
    url = f"{POPSIGN_BASE}/game/{split}/{sign}.tar"
    seqs, k, kept = [], 0, 0
    demo_dir = DATA / "demo" / "popsign" / split
    with tempfile.TemporaryDirectory() as td:
        # Download the tar first: slow per-clip processing on a live stream gets the connection reset.
        local = Path(td) / "clips.tar"
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=120) as r, open(local, "wb") as fh:
                    shutil.copyfileobj(r, fh, length=1 << 20)
                break
            except OSError:
                if attempt == 3:
                    raise
        with tarfile.open(local, mode="r|") as tar:
            for m in tar:
                if not m.isfile() or not m.name.endswith(".mp4"):
                    continue
                k += 1
                if (k - 1) % every != offset:
                    continue
                f = tar.extractfile(m)
                tmp = Path(td) / Path(m.name).name
                with open(tmp, "wb") as fh:
                    shutil.copyfileobj(f, fh)
                feats, valid = clip_features(det, tmp)
                if feats is not None:
                    seqs.append(Sequence(feats, valid, label, popsign_signer(tmp.name), "popsign_v1_0"))
                if kept < keep_demo:
                    demo_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy(tmp, demo_dir / f"{label}__{tmp.name}")
                    kept += 1
                tmp.unlink()
                if len(seqs) >= max_n:
                    break
    if seqs:
        write_shard(out / split / (f"{label}.npz" if offset == 0 else f"{label}__o{offset}.npz"), seqs)
    return f"{split}/{sign} (offset {offset}): {len(seqs)} clips, {len({s.signer for s in seqs})} signers"


def main() -> None:
    from ml.labels import SIGNS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signs", nargs="*", default=None, help="PopSign gloss folder names; default = our vocabulary")
    ap.add_argument("--other", nargs="*", default=[], help="non-vocabulary PopSign signs, labelled 'other'")
    ap.add_argument("--split", default="train")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--max", type=int, default=300)
    ap.add_argument("--offsets", type=int, nargs="*", default=[0], help="extra passes: clip k is used when (k-1) %% every == offset")
    ap.add_argument("--max-other", type=int, default=80)
    ap.add_argument("--keep-demo", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=DATA / "processed" / "popsign_v1_0")
    a = ap.parse_args()
    g2id = {e["popsign_v1_gloss"].lower(): e["id"] for e in SIGNS if e.get("popsign_v1_gloss")}
    jobs = [(s, g2id.get(s, s), a.max, a.keep_demo, o) for s in (a.signs or list(g2id)) for o in a.offsets]
    jobs += [(s, "other", a.max_other, 0, o) for s in a.other for o in a.offsets]
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_one, s, lab, a.split, a.every, mx, kd if o == 0 else 0,
                          a.out if lab != "other" else a.out / "_other" / s, o) for s, lab, mx, kd, o in jobs]
        for f in futs:
            try:
                print(f.result(), flush=True)
            except Exception as e:  # noqa: BLE001 — one failed tar should not lose the others
                print(f"FAILED: {e!r}", flush=True)


if __name__ == "__main__":
    main()
