"""The committed parity fixtures must match the current Python reference."""
import json
from pathlib import Path

import numpy as np

from ml import normalize as N

FIX = Path(__file__).resolve().parents[2] / "shared" / "fixtures" / "normalization_cases.json"


def test_fixtures_match_reference():
    doc = json.loads(FIX.read_text(encoding="utf-8"))
    assert doc["normalization_version"] == N.NORMALIZATION_VERSION
    tol = doc["tolerance"]
    assert len(doc["cases"]) > 10
    for case in doc["cases"]:
        q = N.normalize_hand(np.array(case["input"]), case["is_left"])
        if case["expected"] is None:
            assert q is None, case["name"]
            continue
        np.testing.assert_allclose(q.reshape(-1), case["expected"], atol=tol, err_msg=case["name"])
        np.testing.assert_allclose(N.angle_features(q), case["expected_angles"], atol=tol, err_msg=case["name"])
        np.testing.assert_allclose(N.hand_axes(np.array(case["input"]), case["is_left"]), case["expected_axes"], atol=tol)
