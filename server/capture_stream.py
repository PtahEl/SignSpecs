"""Webcam test mode: try Translate mode on the PC alone, before the glasses.

    python -m server.capture_stream                       # local: webcam → pipeline → on-screen subtitle
    python -m server.capture_stream --send ws://127.0.0.1:8765 --token <token>
                                                          # pretend to be the Specs: stream JPEGs to ws_server
    python -m server.capture_stream --send ws://127.0.0.1:8765 --video clip.mp4
                                                          # same, but stream a recorded clip at its own speed
                                                          # (for subtitles burned into a copy: server/video_file.py)

Point the webcam at a person fingerspelling (or at yourself). The window shows the landmarks,
the current guess with confidence, and the subtitle line above the signer's head.
Press R to clear the line, Q or Esc to quit. Nothing is recorded: frames stay in memory only.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml import labels as L  # noqa: E402
from server.config import load_config  # noqa: E402

BANNER = "SignSpecs Translate: " + L.COVERAGE_STATEMENT


def _draw(frame, res, line, guess_text):
    import cv2

    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 28), (0, 0, 0), -1)
    cv2.putText(frame, "● TRANSLATE ACTIVE (not recording)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)
    anchor = res.anchor if res else None
    x, y = (int(anchor[0] * w), int(anchor[1] * h) - 20) if anchor else (w // 2, 70)
    text = line or "…"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    x0 = max(4, min(w - tw - 4, x - tw // 2))
    y0 = max(60, y)
    cv2.rectangle(frame, (x0 - 6, y0 - th - 8), (x0 + tw + 6, y0 + 8), (20, 20, 20), -1)
    cv2.putText(frame, text, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(frame, guess_text, (8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 1)
    cv2.putText(frame, BANNER[:90], (8, h - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)


def run_local(camera: int) -> None:
    import cv2

    from server.ws_server import build_pipeline_factory

    cfg = load_config()
    pipe = build_pipeline_factory(cfg)()
    print("recognizer:", pipe.rec.status)
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        sys.exit(f"could not open camera {camera}")
    t0 = time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = pipe.process_frame(frame, time.monotonic() - t0)
            for e in res.events:
                print(json.dumps(e.to_json()))
            g = f"guess: {res.guess[0]} {res.guess[1]:.2f}" if res.guess else "guess: (no hand)"
            g += f"   dominant: {res.dominant or '-'}   static model: {pipe.rec.status['static']}"
            _draw(frame, res, pipe.dec.line, g)
            cv2.imshow("SignSpecs webcam test", frame)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("r"):
                pipe.reset()
    finally:
        cap.release()
        cv2.destroyAllWindows()


async def run_sender(url: str, token: str, camera, fps: float, quality: int) -> None:
    import cv2
    import websockets

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        sys.exit(f"could not open {camera}")
    is_file = isinstance(camera, str)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    skip = max(1, round(src_fps / fps)) if is_file else 1
    n = 0
    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "hello", "token": token, "client": "webcam-test"}))
        print(await ws.recv())

        async def recv():
            async for m in ws:
                d = json.loads(m)
                if d.get("type") != "frame":
                    print(d)

        rt = asyncio.create_task(recv())
        t0 = time.monotonic()
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                n += 1
                if is_file and (n - 1) % skip:
                    continue
                ts = (n - 1) / src_fps if is_file else time.monotonic() - t0
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                await ws.send(json.dumps({"type": "frame", "ts": int(ts * 1000),
                                          "jpeg_b64": base64.b64encode(buf.tobytes()).decode()}))
                await asyncio.sleep(max(0.0, ts - (time.monotonic() - t0)) if is_file else 1 / fps)
            if is_file:
                await asyncio.sleep(2.0)  # let the last events arrive
        finally:
            rt.cancel()
            cap.release()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", default=None, help="stream this video file instead of the webcam (with --send)")
    ap.add_argument("--send", default=None, help="ws:// URL of a running ws_server")
    ap.add_argument("--token", default="")
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--quality", type=int, default=70)
    a = ap.parse_args()
    if a.send:
        asyncio.run(run_sender(a.send, a.token or load_config().shared_token, a.video or a.camera, a.fps, a.quality))
    else:
        run_local(a.camera)


if __name__ == "__main__":
    main()
