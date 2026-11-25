import pytest

from ml import joints as J


def test_mapping_covers_all_21_indices_once():
    assert sorted(J.SIK_TO_MEDIAPIPE.values()) == list(range(21))
    assert len(J.MEDIAPIPE_NAMES) == 21


def test_expected_anchor_joints():
    m = J.SIK_TO_MEDIAPIPE
    assert m["wrist"] == 0
    assert m["thumbTip"] == 4
    assert m["indexKnuckle"] == 5 and J.MEDIAPIPE_NAMES[5] == "INDEX_MCP"
    assert m["middleKnuckle"] == 9
    assert m["pinkyKnuckle"] == 17
    assert m["pinkyTip"] == 20 and J.MEDIAPIPE_NAMES[20] == "PINKY_TIP"
    for f, base in (("index", 5), ("middle", 9), ("ring", 13), ("pinky", 17)):
        assert [m[f + s] for s in ("Knuckle", "MidJoint", "UpperJoint", "Tip")] == [base, base + 1, base + 2, base + 3]


def test_dropped_joints_not_mapped():
    for name in J.SIK_DROPPED:
        assert name not in J.SIK_TO_MEDIAPIPE
    assert len(J.SIK_DROPPED) == 5


def test_sik_to_landmarks_orders_points_and_ignores_extras():
    joints = {name: (float(idx), 0.0, 0.0) for name, idx in J.SIK_TO_MEDIAPIPE.items()}
    joints["thumbToWrist"] = (99.0, 99.0, 99.0)
    pts = J.sik_to_landmarks(joints)
    assert [p[0] for p in pts] == [float(i) for i in range(21)]


def test_sik_to_landmarks_missing_joint_raises():
    joints = {name: (0.0, 0.0, 0.0) for name in J.SIK_TO_MEDIAPIPE if name != "indexTip"}
    with pytest.raises(KeyError):
        J.sik_to_landmarks(joints)
