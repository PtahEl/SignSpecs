"""Video-file mode: run Translate on a recorded clip and get subtitles back.

    python -m server.video_file clip.mp4                      # → data/out/clip.subtitled.mp4, .srt, .events.json
    python -m server.video_file clip.mp4 --fps 15             # process 15 frames/s (closer to the Specs stream)
    python -m server.video_file clip.mp4 --no-letters         # signs only (fingerspelling off)
    python -m server.video_file a.mp4 b.mp4 --out somewhere/  # several clips

Uses exactly the same pipeline as the live server (MediaPipe Holistic → ml/normalize.py →
classifiers → subtitle decoder), with each frame's timestamp taken from the video, so a clip gives
the same subtitles every run. The annotated copy shows the subtitle above the signer, the live
guess with confidence, and the hand landmarks, so you can see why a sign was or was not caught.

Only use clips of people who agreed to be filmed, or datasets whose license allows it (see
DATA_SOURCES.md). Outputs go to the git-ignored data/out/ folder; never commit them.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml import labels as L  # noqa: E402
from server.config import load_config  # noqa: E402

OUT = ROOT / "data" / "out"
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def srt_time(t: float) -> str:
    ms = max(0, int(round(t * 1000)))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def build_srt(events: list[dict], duration: float, hold_s: float = 2.5) -> str:
    """One cue per finished word / sign / 'not recognized', shown until the next cue (max hold_s)."""
    shown = [e for e in events if e["event"] in ("word", "sign", "not_recognized")]
    out = []
    for i, e in enumerate(shown):
        start = e["timestamp"]
        end = min(start + hold_s, shown[i + 1]["timestamp"] if i + 1 < len(shown) else duration)
        end = max(end, start + 0.4)
        text = f"[{e['text']}]" if e["event"] == "not_recognized" else e["text"]
        out.append(f"{len(out) + 1}\n{srt_time(start)} --> {srt_time(end)}\n{text}  ({round(100 * e['confidence'])}%)\n")
    return "\n".join(out)


def _draw(frame, lm, res, line: str, last: Optional[dict], t: float, status: str) -> None:
    import cv2

    h, w = frame.shape[:2]
    s = max(0.5, min(w, h) / 720)
    font = cv2.FONT_HERSHEY_SIMPLEX
    if lm is not None:
        for pts, col in ((lm.left_hand, (255, 180, 0)), (lm.right_hand, (0, 200, 255))):
            if pts is None:
                continue
            for a, b in HAND_EDGES:
                cv2.line(frame, (int(pts[a, 0]), int(pts[a, 1])), (int(pts[b, 0]), int(pts[b, 1])), col, max(1, int(2 * s)))
    cv2.rectangle(frame, (0, 0), (w, int(34 * s)), (0, 0, 0), -1)
    cv2.putText(frame, f"SignSpecs Translate  |  video file  |  {t:5.1f}s", (8, int(24 * s)), font, 0.6 * s, (0, 200, 255), 1)
    # subtitle above the signer's head
    text = line or "..."
    anchor = res.anchor if res is not None else None
    x, y = (int(anchor[0] * w), int(anchor[1] * h) - int(20 * s)) if anchor else (w // 2, int(110 * s))
    fs = 1.3 * s
    (tw, th), _ = cv2.getTextSize(text, font, fs, max(1, int(2.5 * s)))
    while tw > w - 24 and " " in text:  # subtitle style: keep the newest words that fit
        text = text.split(" ", 1)[1]
        (tw, th), _ = cv2.getTextSize(text, font, fs, max(1, int(2.5 * s)))
    x0 = max(6, min(w - tw - 6, x - tw // 2))
    y0 = max(int(80 * s), y)
    cv2.rectangle(frame, (x0 - 10, y0 - th - 12), (x0 + tw + 10, y0 + 12), (20, 20, 20), -1)
    cv2.putText(frame, text, (x0, y0), font, fs, (255, 255, 255), max(1, int(2.5 * s)))
    # last event with confidence, live guess, coverage
    y = h - int(14 * s)
    cv2.rectangle(frame, (0, h - int(92 * s)), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, status[:110], (8, y), font, 0.45 * s, (180, 180, 180), 1)
    g = f"live letter guess: {res.guess[0]} {res.guess[1]:.2f}" if res is not None and res.guess else "live letter guess: -"
    cv2.putText(frame, g, (8, y - int(24 * s)), font, 0.55 * s, (200, 255, 200), 1)
    if last is not None:
        col = (120, 120, 255) if last["event"] == "not_recognized" else (120, 255, 120)
        cv2.putText(frame, f"last: {last['event']} '{last['text']}' {round(100 * last['confidence'])}%",
                    (8, y - int(50 * s)), font, 0.65 * s, col, max(1, int(2 * s)))


def process_video(path: Path, out_dir: Path, fps: Optional[float], letters: Optional[bool], write_video: bool,
                  make_pipeline=None, quiet: bool = False) -> dict:
    import cv2

    from server.ws_server import build_pipeline_factory

    cfg = load_config()
    if letters is not None:
        cfg.letters = "on" if letters else "off"
    pipe = (make_pipeline or build_pipeline_factory(cfg))()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"could not open {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, round(src_fps / fps)) if fps else 1
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = path.stem
    raw_video = out_dir / f"{stem}.subtitled.raw.mp4"
    writer = None
    events: list[dict] = []
    status = f"recognizer: letters={pipe.rec.status['static'] if pipe.letters else 'off'}  signs={'on' if pipe.rec.signs else 'off'}"
    lm = res = None
    last = None
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = i / src_fps
            if i % step == 0:
                lm = pipe.extractor.process(frame, int(t * 1000))
                res = pipe.process_landmarks(lm, t)
                for e in res.events:
                    d = e.to_json()
                    d["timestamp"] = round(t, 3)
                    events.append(d)
                    last = d
                    if not quiet:
                        print(f"{t:6.2f}s  {d['event']:<15} {d['text']!r:<20} {d['confidence']:.2f}   line: {d['line']}")
            if write_video:
                if writer is None:
                    hh, ww = frame.shape[:2]
                    writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (ww, hh))
                _draw(frame, lm, res, pipe.dec.line, last, t, status)
                writer.write(frame)
            i += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    duration = i / src_fps
    # close any word still in progress at the end of the clip
    for e in pipe.dec.step(duration + pipe.dec.pause + 0.01, None):
        d = e.to_json()
        d["timestamp"] = round(duration, 3)
        events.append(d)
    final_line = pipe.dec.line
    (out_dir / f"{stem}.srt").write_text(build_srt(events, duration), encoding="utf-8")
    summary = {"video": path.name, "duration_s": round(duration, 2), "frames": i, "processed_every": step,
               "recognizer": pipe.rec.status, "letters": pipe.letters, "final_line": final_line,
               "signs": [e["text"] for e in events if e["event"] == "sign"],
               "words": [e["text"] for e in events if e["event"] == "word"],
               "not_recognized": sum(1 for e in events if e["event"] == "not_recognized"),
               "coverage": L.COVERAGE_STATEMENT, "events": events}
    (out_dir / f"{stem}.events.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if write_video and raw_video.exists():
        final = out_dir / f"{stem}.subtitled.mp4"
        if _to_h264(raw_video, final):
            raw_video.unlink()
        else:
            raw_video.replace(final)
        summary["output_video"] = str(final)
    return summary


def _ffmpeg() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return None


def _to_h264(src: Path, dst: Path) -> bool:
    """Re-encode to H.264 so the result plays in any browser or phone (OpenCV writes MPEG-4 Part 2)."""
    exe = _ffmpeg()
    if not exe:
        return False
    r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "23", "-preset", "veryfast", "-movflags", "+faststart", str(dst)])
    return r.returncode == 0 and dst.exists()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--fps", type=float, default=None, help="frames per second to process (default: every frame)")
    ap.add_argument("--letters", dest="letters", action="store_true", default=None, help="fingerspelling on (default: auto)")
    ap.add_argument("--no-letters", dest="letters", action="store_false", help="signs only")
    ap.add_argument("--no-video", action="store_true", help="only write .srt and .events.json")
    a = ap.parse_args()
    for v in a.videos:
        s = process_video(v, a.out, a.fps, a.letters, not a.no_video)
        print(f"\n{v.name}: {s['final_line']!r}  signs={s['signs']}  words={s['words']}  not_recognized={s['not_recognized']}")
        print(f"  → {a.out / (v.stem + '.srt')}" + (f", {s.get('output_video')}" if s.get("output_video") else ""))


if __name__ == "__main__":
    main()
