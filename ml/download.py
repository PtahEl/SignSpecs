"""Scripted dataset downloads into the git-ignored data/ folder.

    python -m ml.download popsign --signs hello thankyou please yes no water bad minemy
    python -m ml.download popsign --all-vocab --dry-run
    python -m ml.download fsboard            # needs Kaggle credentials, see below

Only CC BY 4.0 sources are scripted here (FSboard, PopSign ASL v1.0). Record the exact version
you downloaded in DATA_SOURCES.md.

NOT scripted on purpose (each needs the project owner's approval and a license acceptance first):
  TODO(license): ASL Citizen — Microsoft Research License, research/evaluation only.
  TODO(license): NVIDIA Signs — apply for access, then read and accept its license.
  TODO(license): Kaggle asl-signs / asl-fingerspelling competitions — competition rules.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# PopSign v1.0 download layout, from the dataset's own guide
# (signdata.cc.gatech.edu/view/guides/downloading_popsign): one .tar of videos per sign per split.
POPSIGN_BASE = "https://signdata.cc.gatech.edu/data/popsign_v1_0"
POPSIGN_CATEGORIES = ("game", "non-game")
POPSIGN_SPLITS = ("train", "val", "test")

# Kaggle dataset id given in the FSboard paper (arXiv 2407.15806): kaggle.com/datasets/googleai/fsboard
FSBOARD_KAGGLE_ID = "googleai/fsboard"


def popsign_vocab_signs() -> list[str]:
    sys.path.insert(0, str(ROOT))
    from ml.labels import SIGNS

    return [e["popsign_v1_gloss"].lower() for e in SIGNS if e.get("popsign_v1_gloss")]


def _head_size(url: str) -> int | None:
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            n = r.headers.get("Content-Length")
            return int(n) if n else None
    except Exception as e:  # noqa: BLE001 — report and continue
        print(f"  ! HEAD failed for {url}: {e}")
        return None


def _fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.replace(dest)


def download_popsign(signs: list[str], category: str, splits: list[str], dry_run: bool, extract: bool) -> None:
    total = 0
    for split in splits:
        for sign in signs:
            url = f"{POPSIGN_BASE}/{category}/{split}/{sign}.tar"
            dest = DATA / "raw" / "popsign_v1_0" / category / split / f"{sign}.tar"
            size = _head_size(url)
            total += size or 0
            print(f"{'[dry-run] ' if dry_run else ''}{url}  ({(size or 0) / 1e9:.2f} GB)")
            if dry_run:
                continue
            if dest.exists() and (size is None or dest.stat().st_size == size):
                print("  already downloaded")
            else:
                _fetch(url, dest)
            if extract:
                out = dest.with_suffix("")
                out.mkdir(parents=True, exist_ok=True)
                with tarfile.open(dest) as t:
                    t.extractall(out, filter="data")
    print(f"total: {total / 1e9:.2f} GB")


def download_fsboard(dry_run: bool) -> None:
    dest = DATA / "raw" / "fsboard"
    cmd = ["kaggle", "datasets", "download", "-d", FSBOARD_KAGGLE_ID, "-p", str(dest), "--unzip"]
    print("FSboard is CC BY 4.0, hosted on Kaggle.")
    print("Kaggle needs an account and an API token (kaggle.json). Creating the account and")
    print("accepting any Kaggle terms is the project owner's call — this script does not do either.")
    print("Command:", " ".join(cmd))
    if dry_run:
        return
    if shutil.which("kaggle") is None:
        sys.exit("kaggle CLI not found: pip install kaggle, then put your token in ~/.kaggle/kaggle.json")
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="dataset", required=True)
    p = sub.add_parser("popsign")
    p.add_argument("--signs", nargs="*", default=None, help="PopSign sign folder names (lower case)")
    p.add_argument("--all-vocab", action="store_true", help="every SignSpecs sign that PopSign v1.0 has")
    p.add_argument("--category", choices=POPSIGN_CATEGORIES, default="game")
    p.add_argument("--splits", nargs="*", default=list(POPSIGN_SPLITS))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-extract", action="store_true")
    f = sub.add_parser("fsboard")
    f.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dataset == "popsign":
        signs = popsign_vocab_signs() if a.all_vocab or not a.signs else a.signs
        download_popsign(signs, a.category, a.splits, a.dry_run, not a.no_extract)
    else:
        download_fsboard(a.dry_run)


if __name__ == "__main__":
    main()
