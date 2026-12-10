"""WebSocket server: the Specs stream camera frames in, subtitle events come back.

    python -m server.ws_server                       # uses .env / server/config.local.json
    python -m server.ws_server --port 8765 --no-token

Protocol (all text messages are JSON):
  client → server
    {"type": "hello", "token": "...", "client": "specs", "lens_version": "0.1.0"}
    {"type": "frame", "ts": <ms>, "jpeg_b64": "<base64 JPEG>"}              # Path C
    <binary message: raw JPEG bytes>                                         # Path C, cheaper
    {"type": "hand", "ts": <ms>, "is_left": false, "points": [[x,y,z]×21]}   # Path A/B: joints only
    {"type": "reset"}                                                        # clear the subtitle line
  server → client
    {"type": "welcome", "status": {...}, "coverage": "..."}
    {"type": "event", "event": "letter|word|sign|not_recognized", "text", "confidence", "letter_or_sign", "timestamp", "line", "partial", ...}
    {"type": "frame", "timestamp", "hand_seen", "dominant", "anchor": [x, y] | null, "guess"}
    {"type": "error", "message": "..."}

Only the newest frame is processed: if inference is busy, older frames are dropped, which keeps
latency low on Wi-Fi. Frames are decoded in memory and discarded; nothing is stored.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from ml import labels as L  # noqa: E402
from server.config import Config, load_config, public_summary  # noqa: E402

log = logging.getLogger("signspecs.ws")


def parse_message(msg, max_bytes: int) -> dict:
    """Validate one client message → {"kind": ..., ...}. Raises ValueError on bad input."""
    if isinstance(msg, (bytes, bytearray)):
        if len(msg) > max_bytes:
            raise ValueError("frame too large")
        return {"kind": "jpeg", "data": bytes(msg), "ts": None}
    d = json.loads(msg)
    t = d.get("type")
    if t == "hello":
        return {"kind": "hello", "token": str(d.get("token", ""))}
    if t == "frame":
        raw = base64.b64decode(d["jpeg_b64"], validate=True)
        if len(raw) > max_bytes:
            raise ValueError("frame too large")
        return {"kind": "jpeg", "data": raw, "ts": d.get("ts")}
    if t == "hand":
        pts = np.asarray(d["points"], dtype=np.float64)
        if pts.shape != (21, 3):
            raise ValueError("hand.points must be 21×3")
        return {"kind": "hand", "points": pts, "is_left": bool(d.get("is_left", False)), "ts": d.get("ts")}
    if t == "reset":
        return {"kind": "reset"}
    raise ValueError(f"unknown message type {t!r}")


class Session:
    """One connected client. Holds its own decoder state; shares the models."""

    def __init__(self, ws, make_pipeline, cfg: Config):
        self.ws = ws
        self.pipe = make_pipeline()
        self.cfg = cfg
        self.authed = not cfg.shared_token
        self.latest: Optional[dict] = None
        self.wake = asyncio.Event()
        self.t0 = time.monotonic()

    def _t(self, ts) -> float:
        return float(ts) / 1000.0 if ts is not None else time.monotonic() - self.t0

    async def send(self, obj: dict) -> None:
        await self.ws.send(json.dumps(obj))

    async def reader(self) -> None:
        async for raw in self.ws:
            try:
                m = parse_message(raw, self.cfg.max_frame_bytes)
            except Exception as e:  # noqa: BLE001
                await self.send({"type": "error", "message": f"bad message: {e}"})
                continue
            if m["kind"] == "hello":
                if self.cfg.shared_token and m["token"] != self.cfg.shared_token:
                    await self.send({"type": "error", "message": "bad token"})
                    await self.ws.close()
                    return
                self.authed = True
                await self.send({"type": "welcome", "status": self.pipe.rec.status, "coverage": L.COVERAGE_STATEMENT})
                continue
            if not self.authed:
                await self.send({"type": "error", "message": "send hello with the token first"})
                continue
            if m["kind"] == "reset":
                self.pipe.reset()
                continue
            self.latest = m  # newest wins; an unprocessed older frame is simply dropped
            self.wake.set()

    async def worker(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            await self.wake.wait()
            self.wake.clear()
            m, self.latest = self.latest, None
            if m is None:
                continue
            t = self._t(m.get("ts"))
            try:
                res = await loop.run_in_executor(None, self._infer, m, t)
            except Exception:  # noqa: BLE001 — keep the session alive, report the failure
                log.exception("inference failed")
                await self.send({"type": "error", "message": "inference failed (see server log)"})
                continue
            if res is None:
                continue
            for e in res.events:
                await self.send({"type": "event", **e.to_json()})
            await self.send(res.to_json(t, self.pipe.dec.line))

    def _infer(self, m: dict, t: float):
        if m["kind"] == "hand":
            return self.pipe.process_hand_points(m["points"], m["is_left"], t)
        from server.landmarks import decode_jpeg

        frame = decode_jpeg(m["data"])
        m["data"] = None
        if frame is None:
            return None
        try:
            return self.pipe.process_frame(frame, t)
        finally:
            del frame


async def serve(cfg: Config, make_pipeline) -> None:
    import websockets

    async def handler(ws):
        peer = "client"  # do not log IP addresses
        log.info("%s connected", peer)
        s = Session(ws, make_pipeline, cfg)
        worker = asyncio.create_task(s.worker())
        try:
            await s.reader()
        except websockets.ConnectionClosed:
            pass
        finally:
            worker.cancel()
            log.info("%s disconnected", peer)

    async with websockets.serve(handler, cfg.host, cfg.port, max_size=cfg.max_frame_bytes * 2):
        log.info("listening on port %d (token %s)", cfg.port, "on" if cfg.shared_token else "OFF")
        await asyncio.Future()


def letters_on(cfg: Config, rec) -> bool:
    v = str(cfg.letters).lower()
    if v in ("on", "true", "1"):
        return True
    if v in ("off", "false", "0"):
        return False
    return rec.static is not None or rec.signs is None


def build_pipeline_factory(cfg: Config):
    from server.classify import Recognizer
    from server.decoder import SubtitleDecoder
    from server.landmarks import HolisticExtractor
    from server.pipeline import TranslatePipeline

    rec = Recognizer(cfg.path(cfg.static_model), cfg.path(cfg.ctc_model), cfg.path(cfg.signs_model),
                     cfg.providers, cfg.path(cfg.trt_cache_dir))
    log.info("recognizer: %s", rec.status)

    def make():
        dec = SubtitleDecoder(cfg.confidence_threshold, cfg.letter_hold_s, cfg.word_pause_s, cfg.max_line_words,
                              respell=rec.spell if rec.ctc else None)
        return TranslatePipeline(HolisticExtractor(swap_hands=cfg.swap_hands), rec, dec,
                                 sign_threshold=cfg.sign_threshold, letters=letters_on(cfg, rec))

    return make


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int)
    ap.add_argument("--no-token", action="store_true", help="disable the shared-token check (private network only)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = load_config()
    if a.port:
        cfg.port = a.port
    if a.no_token:
        cfg.shared_token = ""
    log.info("config: %s", public_summary(cfg))
    asyncio.run(serve(cfg, build_pipeline_factory(cfg)))


if __name__ == "__main__":
    main()
