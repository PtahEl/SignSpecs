import math

import numpy as np
import pytest

from ml import normalize as N
from ml import synthetic as S


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_canonical_frame_properties(rng):
    hand = S.random_rigid(S.make_hand((0.3, 0.2, 0.5, 0.8, 0.1)), rng)
    q = N.normalize_hand(hand, is_left=False)
    assert q.shape == (21, 3)
    np.testing.assert_allclose(q[0], 0, atol=1e-9)
    np.testing.assert_allclose(q[9], [0, 1, 0], atol=1e-9)
    assert abs(q[5, 2]) < 1e-9 and abs(q[17, 2]) < 1e-9
    assert q[5, 0] > q[17, 0]  # index on +x, pinky on −x


def test_invariant_to_rotation_scale_translation(rng):
    hand = S.make_hand((0.5, 0.0, 1.0, 1.0, 0.0))
    ref = N.normalize_hand(hand, False)
    for _ in range(20):
        q = N.normalize_hand(S.random_rigid(hand, rng), False)
        np.testing.assert_allclose(q, ref, atol=1e-9)


def test_left_hand_mirrors_onto_right(rng):
    right = S.make_hand((0.2, 0.0, 0.0, 1.0, 1.0))
    left = S.mirror_x(right)
    ref = N.normalize_hand(right, False)
    q = N.normalize_hand(S.random_rigid(left, rng), True)
    np.testing.assert_allclose(q, ref, atol=1e-9)


def test_left_without_mirror_flag_differs(rng):
    right = S.make_hand((0.2, 0.0, 0.0, 1.0, 1.0))
    left = S.mirror_x(right)
    assert not np.allclose(N.normalize_hand(left, False), N.normalize_hand(right, False), atol=1e-3)


def test_degenerate_returns_none():
    assert N.normalize_hand(np.ones((21, 3)), False) is None
    bad = S.make_hand()
    bad[3] = np.nan
    assert N.normalize_hand(bad, False) is None
    # index MCP and pinky MCP collinear with the middle finger → no palm frame
    col = np.zeros((21, 3))
    col[:, 1] = np.arange(21)
    assert N.normalize_hand(col, False) is None


def test_flat_shape_and_dtype():
    v = N.normalize_flat(S.make_hand(), False)
    assert v.shape == (63,) and v.dtype == np.float32


def test_angle_features_open_vs_fist():
    open_ = N.angle_features(N.normalize_hand(S.make_hand((0, 0, 0, 0, 0)), False))
    fist = N.angle_features(N.normalize_hand(S.make_hand((1, 1, 1, 1, 1)), False))
    assert open_.shape == (N.ANGLE_DIM,)
    curls_open, curls_fist = open_[15:20], fist[15:20]
    assert np.all(curls_open[1:] < 0.15)
    assert np.all(curls_fist[1:] > 0.8)


def test_spread_increases_with_splay():
    narrow = N.angle_features(N.normalize_hand(S.make_hand(spread=0.1), False))[20:]
    wide = N.angle_features(N.normalize_hand(S.make_hand(spread=1.5), False))[20:]
    assert np.all(wide > narrow)


def test_mediapipe_to_isotropic():
    p = np.array([[0.5, 0.5, 0.1]] * 21)
    out = N.mediapipe_to_isotropic(p, 1920, 1080)
    np.testing.assert_allclose(out[0], [960, 540, 192])


def test_sequence_mask():
    frames = np.stack([S.make_hand(), np.ones((21, 3)), S.make_hand((1, 1, 1, 1, 1))])
    feats, valid = N.normalize_sequence(frames, False)
    assert feats.shape == (3, 63)
    assert valid.tolist() == [True, False, True]
    assert np.all(feats[1] == 0)


def test_angle_is_pi_for_reversed_bone():
    assert math.isclose(N._angle(np.array([1.0, 0, 0]), np.array([-1.0, 0, 0])), math.pi)
