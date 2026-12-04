"""Server settings: defaults < server/config.local.json (git-ignored) < environment / .env."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    host: str = "0.0.0.0"
    port: int = 8765
    shared_token: str = ""  # empty = no token check (only for a trusted, private network)
    # recognition
    confidence_threshold: float = 0.6   # below this a held handshape shows "not recognized"
    sign_threshold: float = 0.7         # a sign segment below this shows "not recognized"
    letters: str = "auto"               # fingerspelling: "on" | "off" | "auto" (off while letters are only
                                        # the draft templates and a sign model is loaded: they add noise)
    letter_hold_s: float = 0.25         # a letter must be held this long to count
    word_pause_s: float = 0.8           # this long with no confident letter ends the word
    max_line_words: int = 8
    swap_hands: bool = False            # set if the detector's left/right are the image's, not the signer's
    # models (missing files fall back: static → template v0; CTC / signs → disabled)
    static_model: str = "models/static_letters.onnx"
    ctc_model: str = "models/fingerspell_ctc.onnx"
    signs_model: str = "models/signs.onnx"
    providers: list[str] = field(default_factory=lambda: ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"])
    trt_cache_dir: str = "models/trt_cache"
    max_frame_bytes: int = 2_000_000

    def path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else ROOT / p


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def load_config() -> Config:
    cfg = Config()
    local = ROOT / "server" / "config.local.json"
    if local.exists():
        for k, v in json.loads(local.read_text(encoding="utf-8")).items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    _load_dotenv(ROOT / ".env")
    env = {"SIGNSPECS_SERVER_HOST": "host", "SIGNSPECS_SERVER_PORT": "port", "SIGNSPECS_SHARED_TOKEN": "shared_token",
           "SIGNSPECS_CONFIDENCE_THRESHOLD": "confidence_threshold"}
    for k, attr in env.items():
        if k in os.environ:
            cur = getattr(cfg, attr)
            setattr(cfg, attr, type(cur)(os.environ[k]))
    return cfg


def public_summary(cfg: Config) -> dict:
    d = asdict(cfg)
    d["shared_token"] = "set" if cfg.shared_token else "not set"
    return d
