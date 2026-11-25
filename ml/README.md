# ml/ — training pipeline

```
download → extract (landmarks → normalized shards) → train (signer-disjoint) → export ONNX → TensorRT
```

All data lives in the git-ignored `data/` folder; trained runs in `runs/`; exported models in `models/`.

```bash
pip install -r ml/requirements.txt
python -m pytest ml/tests -q

# 1. data (PopSign needs no account; FSboard needs the project owner's OK for a Kaggle account first)
python -m ml.download popsign --all-vocab --dry-run     # shows URLs and sizes
python -m ml.download popsign --all-vocab
python -m ml.download fsboard

# 2. extract
python -m ml.extract fsboard --inspect                  # check the schema before anything else
python -m ml.extract fsboard --width <W> --height <H>   # real frame size from the dataset card
python -m ml.extract popsign                            # runs MediaPipe Holistic on the videos

# 3. train (fingerspelling CTC first: it also provides frame labels for the static model)
python -m ml.train_motion fingerspell --data data/processed/fsboard --out runs/fs_ctc
python -m ml.train_static --data data/processed/fsboard --labels-from-ctc runs/fs_ctc/model.pt --out runs/static
python -m ml.train_motion signs --data data/processed/popsign_v1_0 --out runs/signs

# 4. export (then copy the numbers from runs/*/report.* into docs/accuracy.md)
python -m ml.export_onnx static      runs/static/model.pt  models/static_letters.onnx
python -m ml.export_onnx fingerspell runs/fs_ctc/model.pt  models/fingerspell_ctc.onnx
python -m ml.export_onnx signs       runs/signs/model.pt   models/signs.onnx --classes-from runs/signs/report.json
python -m ml.export_tensorrt models/static_letters.onnx --fp16          # optional, on the RTX PC
```

On the RTX 5080, install a PyTorch build for CUDA 12.8+ (pytorch.org "Get started" → CUDA 12.8)
so training uses the GPU. `ml/synthetic.py` is for tests only — never train or report on it.
