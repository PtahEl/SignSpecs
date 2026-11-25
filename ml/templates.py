"""Model v0: template matching on per-finger angles. Mirrors lens/Scripts/TemplateMatcher.ts.

Explainable and needs no ML: each static letter has a target (5 curls, a spread, a pointing
direction). The score drives both recognition (server fallback, Practice Partner) and the
per-finger feedback in Guide Hands ("bend your index finger more").
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ml import normalize as N

TEMPLATES_PATH = Path(__file__).resolve().parent.parent / "shared" / "templates_draft.json"
CURL_WEIGHTS = (0.6, 1.0, 1.0, 1.0, 1.0)
SPREAD_WEIGHT = 4.0
POINTING_PENALTY = 0.35
TAU = 0.25            # distance → confidence scale: conf = exp(-d / TAU)
FEEDBACK_DELTA = 0.25  # curl difference that triggers a per-finger hint


@dataclass
class FingerHint:
    finger: str
    delta: float  # observed curl − target curl
    message: str


@dataclass
class Match:
    letter: str
    confidence: float
    distance: float
    hints: list[FingerHint]


def load_templates(path: Path = TEMPLATES_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["letters"]


def pointing_from_axes(axes: np.ndarray | list[float]) -> str:
    """axes = hand_axes(...) in image convention (y down). Uses the wrist → middle-knuckle direction."""
    y_img = float(axes[1])
    if y_img < -0.5:
        return "up"
    if y_img > 0.5:
        return "down"
    return "side"


def describe(points, is_left: bool) -> dict | None:
    q = N.normalize_hand(points, is_left)
    ax = N.hand_axes(points, is_left)
    if q is None or ax is None:
        return None
    f = N.angle_features(q)
    return {"curls": f[15:20].tolist(), "spread_rad": float(np.mean(f[20:23])), "pointing": pointing_from_axes(ax)}


def distance(obs: dict, tpl: dict) -> float:
    d = sum(w * (o - t) ** 2 for w, o, t in zip(CURL_WEIGHTS, obs["curls"], tpl["curls"]))
    d += SPREAD_WEIGHT * (obs["spread_rad"] - tpl["spread_rad"]) ** 2
    if obs.get("pointing") and tpl.get("pointing") and obs["pointing"] != tpl["pointing"]:
        d += POINTING_PENALTY
    return d


def hints(obs: dict, tpl: dict) -> list[FingerHint]:
    out = []
    for name, o, t in zip(N.FINGER_NAMES, obs["curls"], tpl["curls"]):
        delta = o - t
        if abs(delta) >= FEEDBACK_DELTA:
            label = "thumb" if name == "thumb" else f"{name} finger"
            msg = f"straighten your {label}" if delta > 0 else f"bend your {label} more"
            out.append(FingerHint(name, round(delta, 3), msg))
    sd = obs["spread_rad"] - tpl["spread_rad"]
    if sd > 0.15:
        out.append(FingerHint("spread", round(sd, 3), "bring your fingers together"))
    elif sd < -0.15:
        out.append(FingerHint("spread", round(sd, 3), "spread your fingers apart"))
    if obs.get("pointing") and tpl.get("pointing") and obs["pointing"] != tpl["pointing"]:
        out.append(FingerHint("pointing", 0.0, f"point your hand {tpl['pointing']}"))
    return out


def match(points, is_left: bool, templates: dict | None = None) -> Match | None:
    templates = templates or load_templates()
    obs = describe(points, is_left)
    if obs is None:
        return None
    best = min(templates.items(), key=lambda kv: distance(obs, kv[1]))
    d = distance(obs, best[1])
    return Match(best[0], math.exp(-d / TAU), d, hints(obs, best[1]))


def score_against(points, is_left: bool, letter: str, templates: dict | None = None) -> Match | None:
    """Teach mode: how close is this hand to one target letter, and what to fix."""
    templates = templates or load_templates()
    obs = describe(points, is_left)
    if obs is None or letter not in templates:
        return None
    d = distance(obs, templates[letter])
    return Match(letter, math.exp(-d / TAU), d, hints(obs, templates[letter]))
