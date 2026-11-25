import numpy as np
import pytest

from ml import labels as L
from ml.ctc_align import forced_align, greedy_decode
from ml.dataset import Sequence, assert_signer_disjoint, read_shard, signer_split, split_sequences, write_shard
from ml.metrics import character_error_rate, per_class_accuracy


def test_vocabulary_counts():
    assert len(L.LETTERS) == 26 and L.MOTION_LETTERS == ["J", "Z"]
    assert len(L.STATIC_LETTERS) == 24 and len(L.SIGNS) == 25
    assert all(e["reviewed_by_advisor"] is False for e in L.ENTRIES)
    assert "does not translate ASL in general" in L.COVERAGE_STATEMENT


def test_ctc_target_and_decode():
    t = L.ctc_target("Hi Jo")
    assert L.ctc_decode_ids(t) == "hi jo"
    assert L.ctc_target("route 66") is None


def _onehot_logprobs(path, C):
    lp = np.full((len(path), C), np.log(1e-4))
    lp[np.arange(len(path)), path] = np.log(0.99)
    return lp


def test_greedy_decode_handles_double_letters():
    # a a _ a b  → "aab" needs a blank between the two a's
    lp = _onehot_logprobs([1, 1, 0, 1, 2, 2], 5)
    ids, conf = greedy_decode(lp)
    assert ids == [1, 1, 2] and len(conf) == 3 and min(conf) > 0.9


def test_forced_align_recovers_path():
    path = [0, 1, 1, 0, 1, 2, 0]
    lp = _onehot_logprobs(path, 4)
    got = forced_align(lp, [1, 1, 2])
    assert got.tolist() == path
    assert forced_align(lp[:2], [1, 1, 2]) is None


def test_signer_split_is_deterministic_and_disjoint():
    signers = [f"p{i}" for i in range(200)]
    a, b = signer_split(signers), signer_split(list(reversed(signers)))
    assert a == b
    assert 5 < sum(v == "test" for v in a.values()) < 40
    seqs = [Sequence(np.zeros((3, 63), np.float32), np.ones(3, bool), "x", s, "t") for s in signers for _ in range(3)]
    parts = split_sequences(seqs)
    assert_signer_disjoint(parts)
    with pytest.raises(AssertionError):
        assert_signer_disjoint({"train": seqs[:3], "test": seqs[:1]})


def test_shard_roundtrip(tmp_path):
    seqs = [Sequence(np.random.rand(5, 63).astype(np.float32), np.array([1, 1, 0, 1, 1], bool), "hello", "p1", "t",
                     static=np.random.rand(5, 69).astype(np.float32), frame_label=np.array([0, 1, -1, 2, 3], np.int16)),
            Sequence(np.random.rand(2, 63).astype(np.float32), np.ones(2, bool), "a b", "p2", "t",
                     static=np.zeros((2, 69), np.float32), frame_label=np.zeros(2, np.int16))]
    write_shard(tmp_path / "x.npz", seqs)
    back = read_shard(tmp_path / "x.npz")
    assert [s.label for s in back] == ["hello", "a b"] and [s.signer for s in back] == ["p1", "p2"]
    np.testing.assert_allclose(back[0].feats, seqs[0].feats, atol=1e-3)
    assert back[0].frame_label.tolist() == [0, 1, -1, 2, 3]


def test_metrics():
    r = per_class_accuracy(np.array([0, 0, 1]), np.array([0, 1, 1]), ["a", "b"])
    assert r["per_class"]["a"]["accuracy"] == 0.5 and r["per_class"]["b"]["accuracy"] == 1.0
    assert character_error_rate(["abc"], ["abd"]) == pytest.approx(1 / 3)
