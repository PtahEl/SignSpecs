"""Generate shared/fixtures/normalization_cases.json from the Python reference.

    python -m ml.make_fixtures

The fixtures are replayed by ml/tests/test_fixtures.py and lens/tests/parity.test.mjs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ml import normalize as N
from ml import synthetic as S

OUT = Path(__file__).resolve().parent.parent / "shared" / "fixtures" / "normalization_cases.json"
TPL_OUT = OUT.parent / "template_cases.json"


def build_cases(seed: int = 7) -> list[dict]:
    rng = np.random.default_rng(seed)
    shapes = [
        (0, 0, 0, 0, 0), (1, 1, 1, 1, 1), (0, 0, 1, 1, 1), (1, 0, 0, 1, 1),
        (0.5, 0.3, 0.6, 0.9, 0.1), (0.2, 1, 0, 1, 0), (1, 0, 0, 0, 0),
    ]
    cases = []
    for i, curls in enumerate(shapes):
        for j in range(3):
            hand = S.make_hand(curls, spread=rng.uniform(0.3, 1.5))
            is_left = bool((i + j) % 2)
            if is_left:
                hand = S.mirror_x(hand)
            raw = S.random_rigid(hand, rng)
            q = N.normalize_hand(raw, is_left)
            cases.append({
                "name": f"shape{i}_view{j}",
                "is_left": is_left,
                "input": raw.round(6).tolist(),
            })
    # degenerate case: all points identical → invalid
    cases.append({"name": "degenerate_zero_palm", "is_left": False, "input": [[1.0, 2.0, 3.0]] * 21})
    # recompute expected from the rounded inputs so fixtures are exactly reproducible
    for c in cases:
        q = N.normalize_hand(np.array(c["input"]), c["is_left"])
        c["expected"] = None if q is None else q.reshape(-1).tolist()
        c["expected_angles"] = None if q is None else N.angle_features(q).tolist()
        ax = N.hand_axes(np.array(c["input"]), c["is_left"])
        c["expected_axes"] = None if ax is None else ax.tolist()
    return cases


def build_template_cases(cases: list[dict]) -> list[dict]:
    from ml import templates as T

    tpls = T.load_templates()
    out = []
    for c in cases:
        m = T.match(np.array(c["input"]), c["is_left"], tpls)
        if m is None:
            out.append({"name": c["name"], "match": None})
            continue
        s = T.score_against(np.array(c["input"]), c["is_left"], "L", tpls)
        out.append({"name": c["name"], "match": {"letter": m.letter, "distance": m.distance, "confidence": m.confidence,
                                                   "hints": [h.message for h in m.hints]},
                    "vs_L": {"distance": s.distance, "hints": [h.message for h in s.hints]}})
    return out


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = {"normalization_version": N.NORMALIZATION_VERSION, "tolerance": 1e-5, "cases": build_cases()}
    OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"wrote {len(doc['cases'])} cases to {OUT.name}")
    tdoc = {"templates": "shared/templates_draft.json", "tolerance": 1e-6, "cases": build_template_cases(doc["cases"])}
    TPL_OUT.write_text(json.dumps(tdoc, indent=1), encoding="utf-8")
    print(f"wrote {len(tdoc['cases'])} template cases to {TPL_OUT.name}")


if __name__ == "__main__":
    main()
