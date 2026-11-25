"""Raw dataset → processed shards (see ml/dataset.py for the format).

    python -m ml.extract fsboard --inspect                 # print the schema first
    python -m ml.extract fsboard --width 1080 --height 1920
    python -m ml.extract popsign --category game           # runs MediaPipe on the videos

FSboard ships MediaPipe landmarks. This loader expects the "wide" parquet layout used by Google's
Kaggle ASL releases: one row per frame, columns `x_right_hand_0 … z_right_hand_20`,
`x_left_hand_*`, `x_pose_*`, with a metadata CSV giving the sequence id, phrase and participant.
The exact FSboard schema has NOT been verified yet (the data is not downloaded). Run `--inspect`
first; if the columns differ, adjust COLUMN_PATTERNS / META_KEYS below.

Image size matters: MediaPipe x/y are normalized by width/height separately, so we convert to
isotropic units before normalizing (docs/normalization.md). Pass the dataset's real frame size.

PopSign ships videos. Landmarks are extracted with the same detector the server uses
(server/landmarks.py), so training and live inference see identical inputs. Videos are read from
data/raw and never copied anywhere else.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml import features as F  # noqa: E402
from ml import normalize as N  # noqa: E402
from ml.dataset import Sequence, write_shard  # noqa: E402

DATA = ROOT / "data"
COLUMN_PATTERNS = {"right": "{ax}_right_hand_{i}", "left": "{ax}_left_hand_{i}", "pose": "{ax}_pose_{i}"}
META_KEYS = {
    "sequence": ("sequence_id", "seq_id", "id"),
    "phrase": ("phrase", "text", "label"),
    "signer": ("participant_id", "signer_id", "user_id", "participant"),
    "file": ("path", "file", "file_id", "parquet"),
}


def _pick(cols, options):
    for o in options:
        if o in cols:
            return o
    return None


def _part(df_row_block, part: str, n: int) -> np.ndarray:
    """Frames × n × 3 array for one body part (NaN where missing)."""
    cols = [COLUMN_PATTERNS[part].format(ax=ax, i=i) for i in range(n) for ax in ("x", "y", "z")]
    present = [c for c in cols if c in df_row_block.columns]
    if len(present) != len(cols):
        return np.full((len(df_row_block), n, 3), np.nan)
    return df_row_block[cols].to_numpy(dtype=np.float64).reshape(len(df_row_block), n, 3)


def _usable(points: np.ndarray) -> np.ndarray | None:
    return None if np.isnan(points).any() else points


def extract_fsboard(src: Path, out: Path, width: int, height: int, inspect: bool, holistic_left_is_signer_left: bool) -> None:
    import pandas as pd

    metas = sorted(src.rglob("*.csv"))
    parquets = sorted(src.rglob("*.parquet"))
    if inspect or not metas or not parquets:
        print(f"{len(metas)} csv, {len(parquets)} parquet under {src.name}/")
        for m in metas[:3]:
            print(m.name, list(pd.read_csv(m, nrows=2).columns))
        for p in parquets[:1]:
            df = pd.read_parquet(p)
            print(p.name, df.shape, "index:", df.index.name, "columns:", list(df.columns)[:12], "…")
        return
    meta = pd.concat([pd.read_csv(m) for m in metas], ignore_index=True)
    k = {name: _pick(meta.columns, opts) for name, opts in META_KEYS.items()}
    if not k["sequence"] or not k["phrase"] or not k["signer"]:
        sys.exit(f"metadata columns not recognised: {list(meta.columns)} — update META_KEYS")
    by_seq = meta.set_index(k["sequence"])
    for p in parquets:
        df = pd.read_parquet(p)
        seq_col = "sequence_id" if "sequence_id" in df.columns else None
        groups = df.groupby(seq_col) if seq_col else df.groupby(level=0)
        seqs = []
        for seq_id, block in groups:
            if seq_id not in by_seq.index:
                continue
            row = by_seq.loc[seq_id]
            right = N.mediapipe_to_isotropic(_part(block, "right", 21), width, height)
            left = N.mediapipe_to_isotropic(_part(block, "left", 21), width, height)
            if not holistic_left_is_signer_left:
                left, right = right, left
            feats = np.zeros((len(block), N.FEATURE_DIM), np.float32)
            static = np.zeros((len(block), N.STATIC_DIM), np.float32)
            valid = np.zeros(len(block), bool)
            for t in range(len(block)):
                f63, f69, _ = F.fingerspell_frame(_usable(left[t]), _usable(right[t]))
                if f63 is not None and f69 is not None:
                    feats[t], static[t], valid[t] = f63, f69, True
            seqs.append(Sequence(feats, valid, str(row[k["phrase"]]), str(row[k["signer"]]), "fsboard", static=static))
        if seqs:
            write_shard(out / f"{p.stem}.npz", seqs)
            print(f"{p.name}: {len(seqs)} sequences")


def extract_popsign(src: Path, out: Path, category: str) -> None:
    sys.path.insert(0, str(ROOT / "server"))
    from server.landmarks import HolisticExtractor, read_video_frames

    from ml.labels import SIGNS

    gloss_to_id = {e["popsign_v1_gloss"].lower(): e["id"] for e in SIGNS if e.get("popsign_v1_gloss")}
    det = HolisticExtractor(static_image_mode=False)
    for split_dir in sorted((src / category).glob("*")):
        for sign_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            sign_id = gloss_to_id.get(sign_dir.name.lower())
            if sign_id is None:
                continue
            seqs = []
            for video in sorted(sign_dir.rglob("*.mp4")):
                signer = video.name.split("--")[0]  # PopSign names clips <participant_id>--<start>-.mp4
                rows, valid = [], []
                for frame in read_video_frames(video):
                    lm = det.process(frame)
                    v, ok = F.sign_frame(lm.left_hand, lm.right_hand, lm.pose)
                    rows.append(v)
                    valid.append(ok)
                det.reset()
                if rows:
                    seqs.append(Sequence(np.stack(rows), np.array(valid), sign_id, signer, "popsign_v1_0"))
            if seqs:
                write_shard(out / split_dir.name / f"{sign_dir.name}.npz", seqs)
                print(f"{split_dir.name}/{sign_dir.name}: {len(seqs)} clips")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="dataset", required=True)
    f = sub.add_parser("fsboard")
    f.add_argument("--src", type=Path, default=DATA / "raw" / "fsboard")
    f.add_argument("--out", type=Path, default=DATA / "processed" / "fsboard")
    f.add_argument("--width", type=int, required=False, default=0, help="source frame width in pixels")
    f.add_argument("--height", type=int, required=False, default=0, help="source frame height in pixels")
    f.add_argument("--inspect", action="store_true")
    f.add_argument("--swap-hands", action="store_true", help="if the dataset's left/right labels are the image's, not the signer's")
    p = sub.add_parser("popsign")
    p.add_argument("--src", type=Path, default=DATA / "raw" / "popsign_v1_0")
    p.add_argument("--out", type=Path, default=DATA / "processed" / "popsign_v1_0")
    p.add_argument("--category", default="game")
    a = ap.parse_args()
    if a.dataset == "fsboard":
        if not a.inspect and (a.width <= 0 or a.height <= 0):
            sys.exit("pass --width and --height (the FSboard frame size; check the dataset card)")
        extract_fsboard(a.src, a.out, a.width, a.height, a.inspect, not a.swap_hands)
    else:
        extract_popsign(a.src, a.out, a.category)


if __name__ == "__main__":
    main()
