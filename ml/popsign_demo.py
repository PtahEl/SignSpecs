"""Build a demo "conversation" video from one held-out PopSign participant.

    python -m ml.popsign_demo --participant <id from the test split> --signs hello minemy water please \
        --out data/demo/demo_sequence.mp4

Streams the PopSign *test* tars (participants never used for training), keeps that participant's
first clip of each sign, and joins them with a short blank gap (PopSign clips are isolated signs,
so the gap stands in for the signer's hands dropping between signs). The order you give is the
order in the video. Output stays in the git-ignored data/ folder.
PopSign ASL v1.0, CC BY 4.0 (Starner et al., NeurIPS 2023 Datasets & Benchmarks).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.download import POPSIGN_BASE  # noqa: E402
from ml.popsign_stream import popsign_signer  # noqa: E402


def fetch_clip(sign: str, participant: str, dest_dir: Path, split: str = "test") -> Path | None:
    url = f"{POPSIGN_BASE}/game/{split}/{sign}.tar"
    with urllib.request.urlopen(url, timeout=120) as r, tarfile.open(fileobj=r, mode="r|") as tar:
        for m in tar:
            name = Path(m.name).name
            if m.isfile() and name.endswith(".mp4") and popsign_signer(name) == participant.replace("gtsignstudy", ""):
                dest = dest_dir / f"{sign}.mp4"
                with open(dest, "wb") as fh:
                    shutil.copyfileobj(tar.extractfile(m), fh)
                return dest
    return None


def join(clips: list[Path], out: Path, gap_s: float, height: int) -> None:
    import imageio_ffmpeg

    exe = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    inputs, parts = [], []
    for i, c in enumerate(clips):
        inputs += ["-i", str(c)]
        parts.append(f"[{i}:v]scale=-2:{height},fps=30,setsar=1,format=yuv420p,"
                     f"tpad=stop_duration={gap_s}:stop_mode=add:color=black[v{i}]")
    graph = ";".join(parts) + ";" + "".join(f"[v{i}]" for i in range(len(clips))) + f"concat=n={len(clips)}:v=1:a=0[out]"
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([exe, "-y", "-loglevel", "error", *inputs, "-filter_complex", graph, "-map", "[out]",
                    "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-movflags", "+faststart", str(out)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant", required=True)
    ap.add_argument("--signs", nargs="+", required=True, help="PopSign gloss folder names, in video order")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "demo" / "demo_sequence.mp4")
    ap.add_argument("--gap", type=float, default=0.8)
    ap.add_argument("--height", type=int, default=960)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        clips = []
        for s in a.signs:
            c = fetch_clip(s, a.participant, Path(td))
            print(f"{s}: {'found' if c else 'not found for this participant'}", flush=True)
            if c:
                clips.append(c)
        if not clips:
            sys.exit("no clips found")
        join(clips, a.out, a.gap, a.height)
    print(a.out)


if __name__ == "__main__":
    main()
