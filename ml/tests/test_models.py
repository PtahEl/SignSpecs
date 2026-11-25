"""Classifier input/output shapes, ONNX export round-trip, and a tiny training smoke test.
Synthetic data here only checks plumbing; it says nothing about accuracy."""
import json

import numpy as np
import onnxruntime as ort
import pytest
import torch

from ml import labels as L
from ml import normalize as N
from ml.dataset import Sequence
from ml.export_onnx import export
from ml.models import FingerspellCTC, SignGRU, StaticLetterMLP


def test_static_mlp_shape():
    m = StaticLetterMLP(in_dim=N.STATIC_DIM, num_classes=len(L.STATIC_LETTERS))
    assert m(torch.zeros(4, N.STATIC_DIM)).shape == (4, 24)


def test_ctc_shape_is_causal_and_same_length():
    torch.manual_seed(0)
    m = FingerspellCTC(num_classes=L.CTC_NUM_CLASSES).eval()
    x = torch.randn(2, 50, 63)
    y = m(x)
    assert y.shape == (2, 50, L.CTC_NUM_CLASSES)
    np.testing.assert_allclose(y.exp().sum(-1).detach().numpy(), 1.0, atol=1e-5)
    # causal: changing future frames must not change earlier outputs
    x2 = x.clone()
    x2[:, 40:] = torch.randn(2, 10, 63)
    np.testing.assert_allclose(m(x2)[:, :40].detach().numpy(), y[:, :40].detach().numpy(), atol=1e-5)


def test_sign_gru_shape():
    assert SignGRU(num_classes=25)(torch.zeros(3, 32, 132)).shape == (3, 25)


@pytest.mark.parametrize("kind,shape", [("static", (1, 69)), ("fingerspell", (1, 120, 63)), ("signs", (1, 32, 132))])
def test_onnx_export_matches_torch(tmp_path, kind, shape):
    torch.manual_seed(0)
    model = {"static": StaticLetterMLP(), "fingerspell": FingerspellCTC(num_classes=L.CTC_NUM_CLASSES),
             "signs": SignGRU(num_classes=len(L.SIGN_IDS))}[kind].eval()
    out = tmp_path / f"{kind}.onnx"
    meta = export(kind, None, out, model=model)
    assert json.loads(out.with_suffix(".json").read_text())["normalization_version"] == N.NORMALIZATION_VERSION
    x = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input": x})[0]
    want = model(torch.from_numpy(x)).detach().numpy()
    np.testing.assert_allclose(got, want, atol=1e-4)
    assert len(meta["labels"]) == want.shape[-1]


def test_train_static_smoke(tmp_path):
    from ml import synthetic as S
    from ml.train_static import train

    rng = np.random.default_rng(0)
    shapes = {0: (0.1, 1, 1, 1, 1), 1: (0.8, 0, 0, 0, 0), 2: (0, 0, 1, 1, 1)}
    seqs = []
    for signer in range(30):
        frames, labels = [], []
        for k, c in shapes.items():
            for _ in range(5):
                frames.append(N.static_features(S.random_rigid(S.make_hand(c), rng), False))
                labels.append(k)
        st = np.stack(frames)
        seqs.append(Sequence(st[:, :63], np.ones(len(st), bool), "x", f"s{signer}", "synthetic",
                             static=st, frame_label=np.array(labels, np.int16)))
    rep = train(seqs, tmp_path, epochs=3)
    assert rep["test_signers"] >= 1
    assert set(rep["per_class"]) == set(L.STATIC_LETTERS)
    assert (tmp_path / "report.md").exists()
