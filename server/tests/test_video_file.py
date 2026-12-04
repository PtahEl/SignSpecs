import numpy as np

from ml import features as F
from server.video_file import build_srt, srt_time


def test_srt_time():
    assert srt_time(0) == "00:00:00,000"
    assert srt_time(3725.5) == "01:02:05,500"


def test_build_srt_cues():
    ev = [{"event": "letter", "text": "B", "confidence": 0.9, "timestamp": 0.5},
          {"event": "sign", "text": "hello", "confidence": 0.91, "timestamp": 1.0},
          {"event": "not_recognized", "text": "not recognized", "confidence": 0.3, "timestamp": 2.0},
          {"event": "word", "text": "AB", "confidence": 0.8, "timestamp": 9.0}]
    srt = build_srt(ev, duration=10.0)
    cues = srt.strip().split("\n\n")
    assert len(cues) == 3  # letters are not cues; words / signs / not recognized are
    assert "hello  (91%)" in cues[0] and "00:00:01,000 --> 00:00:02,000" in cues[0]
    assert "[not recognized]" in cues[1]
    assert cues[2].endswith("AB  (80%)")


def test_resample_and_active():
    seg = np.arange(10, dtype=np.float32)[:, None].repeat(F.SIGN_DIM, 1)
    r = F.resample_segment(seg)
    assert r.shape == (F.SEGMENT_FRAMES, F.SIGN_DIM) and r[0, 0] == 0 and r[-1, 0] == 9
    v = np.zeros(F.SIGN_DIM, np.float32)
    v[127] = 1.0
    assert F.is_active(v, True) and not F.is_active(v, False)
    v[127] = 4.0  # hand resting low
    assert not F.is_active(v, True)
