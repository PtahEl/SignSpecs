import asyncio
import base64
import json

import numpy as np
import pytest

from ml import synthetic as S
from server.classify import Recognizer
from server.config import Config
from server.decoder import SubtitleDecoder
from server.landmarks import Landmarks
from server.pipeline import TranslatePipeline
from server.ws_server import parse_message, serve


def _upright(curls, spread=0.2):
    h = S.make_hand(curls, spread) * 10 + np.array([300, 300, 0])
    h[:, 1] = 600 - h[:, 1]
    h[:, 2] = -h[:, 2]
    return h


class FakeExtractor:
    """Stands in for MediaPipe: every frame shows the same right hand (letter B-like) and a face."""

    def __init__(self, hand):
        self.hand = hand

    def process(self, frame, timestamp_ms=None):
        face = np.array([[320.0, 100.0, 0.0], [330.0, 140.0, 0.0]])
        return Landmarks(right_hand=self.hand, face=face, width=640, height=480)


def make_pipe(hand=None, thr=0.3):
    rec = Recognizer(None, None, None, ["CPUExecutionProvider"], None)
    return TranslatePipeline(FakeExtractor(hand if hand is not None else _upright((0.8, 0, 0, 0, 0))), rec,
                             SubtitleDecoder(confidence_threshold=thr))


def test_parse_messages():
    assert parse_message(json.dumps({"type": "hello", "token": "t"}), 10)["kind"] == "hello"
    jpg = base64.b64encode(b"\xff\xd8abc").decode()
    assert parse_message(json.dumps({"type": "frame", "jpeg_b64": jpg, "ts": 5}), 100)["data"] == b"\xff\xd8abc"
    assert parse_message(b"\xff\xd8", 100)["kind"] == "jpeg"
    with pytest.raises(ValueError):
        parse_message(b"x" * 101, 100)
    with pytest.raises(ValueError):
        parse_message(json.dumps({"type": "hand", "points": [[0, 0, 0]] * 20}), 100)
    with pytest.raises(ValueError):
        parse_message(json.dumps({"type": "nope"}), 100)


def test_recognizer_falls_back_to_templates_without_models():
    rec = Recognizer(None, None, None, ["CPUExecutionProvider"], None)
    assert rec.status["static"].startswith("template_v0")
    g = rec.letter(_upright((0.8, 0, 0, 0, 0)), False)
    assert g.letter == "B" and g.source == "template"


def test_pipeline_end_to_end_with_fake_detector():
    pipe = make_pipe()
    events = []
    for i in range(20):
        r = pipe.process_frame(np.zeros((480, 640, 3), np.uint8), i / 30)
        events += r.events
    assert [e.text for e in events] == ["B"]
    assert r.anchor == pytest.approx((0.5, 100 / 480))
    assert r.dominant == "right"


def test_pipeline_accepts_joint_points_from_device():
    pipe = make_pipe()
    evs = []
    for i in range(20):
        evs += pipe.process_hand_points(_upright((0.8, 0, 0, 0, 0)), False, i / 30).events
    assert [e.text for e in evs] == ["B"]


def test_websocket_roundtrip_with_token():
    websockets = pytest.importorskip("websockets")
    cfg = Config(host="127.0.0.1", port=0, shared_token="secret")

    async def run():
        import server.ws_server as W

        # serve on an ephemeral port
        started = asyncio.Event()
        holder = {}

        async def handler_factory():
            pass

        async def go():
            async def handler(ws):
                s = W.Session(ws, make_pipe, cfg)
                worker = asyncio.create_task(s.worker())
                try:
                    await s.reader()
                finally:
                    worker.cancel()

            async with websockets.serve(handler, "127.0.0.1", 0) as srv:
                holder["port"] = srv.sockets[0].getsockname()[1]
                started.set()
                await asyncio.Future()

        task = asyncio.create_task(go())
        await started.wait()
        url = f"ws://127.0.0.1:{holder['port']}"
        async with websockets.connect(url) as ws:
            # frames before hello are refused
            await ws.send(json.dumps({"type": "hand", "points": [[0, 0, 0]] * 21}))
            assert json.loads(await ws.recv())["type"] == "error"
            await ws.send(json.dumps({"type": "hello", "token": "secret"}))
            welcome = json.loads(await ws.recv())
            assert welcome["type"] == "welcome" and "does not translate ASL" in welcome["coverage"]
            got = []
            for i in range(20):
                await ws.send(json.dumps({"type": "hand", "ts": i * 33, "is_left": False,
                                          "points": _upright((0.8, 0, 0, 0, 0)).tolist()}))
                await asyncio.sleep(0.01)
            deadline = asyncio.get_running_loop().time() + 3
            while asyncio.get_running_loop().time() < deadline:
                try:
                    d = json.loads(await asyncio.wait_for(ws.recv(), 0.5))
                except asyncio.TimeoutError:
                    break
                got.append(d)
            events = [d for d in got if d["type"] == "event"]
            assert events and events[0]["text"] == "B" and events[0]["letter_or_sign"] == "letter"
            assert {"text", "confidence", "letter_or_sign", "timestamp"} <= set(events[0])
        async with websockets.connect(url) as ws:
            await ws.send(json.dumps({"type": "hello", "token": "wrong"}))
            assert json.loads(await ws.recv())["message"] == "bad token"
        task.cancel()

    asyncio.run(run())
