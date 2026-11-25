import numpy as np

from ml import synthetic as S
from ml import templates as T


def _upright(curls, spread=1.0):
    # synthetic hands point +y; flip y so the hand points "up" in image convention (y down)
    h = S.make_hand(curls, spread)
    h[:, 1] = -h[:, 1]
    h[:, 2] = -h[:, 2]  # keep it a proper rotation (180° about x)
    return h


def test_draft_templates_cover_static_letters():
    from ml.labels import STATIC_LETTERS
    assert sorted(T.load_templates()) == sorted(STATIC_LETTERS)


def test_open_hand_together_matches_b_not_a():
    m = T.match(_upright((0.8, 0, 0, 0, 0), spread=0.2), False)
    assert m.letter == "B" and 0 < m.confidence <= 1


def test_feedback_names_the_wrong_finger():
    # target L (thumb + index out), but the index finger is bent
    m = T.score_against(_upright((0, 1, 1, 1, 1), spread=0.2), False, "L")
    msgs = [h.message for h in m.hints]
    assert "straighten your index finger" in msgs
    assert not any("middle" in x for x in msgs)


def test_pointing():
    assert T.pointing_from_axes([0, -0.9, 0, 0, 0, 1]) == "up"
    assert T.pointing_from_axes([0, 0.9, 0, 0, 0, 1]) == "down"
    assert T.pointing_from_axes([1, 0, 0, 0, 0, 1]) == "side"


def test_degenerate_hand_returns_none():
    assert T.match(np.ones((21, 3)), False) is None
