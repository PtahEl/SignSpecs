# Accuracy: how we measure, and current numbers

Rule: only numbers we have measured go here, with the date, data version, model commit and the
number of held-out signers. No estimates, no numbers from papers presented as ours.

## How it is measured

* **Held-out signers.** Splits are by whole signer (`ml/dataset.py`): a signer's data is in exactly one
  of train / val / test, and `assert_signer_disjoint` fails the run otherwise. Test numbers are on
  test signers only.
* **Static letters** (`ml/train_static.py`): per-frame accuracy per letter on test signers' frames,
  plus a confusion matrix (`runs/<run>/report.json`, `report.md`). Frame labels come from CTC forced
  alignment of FSboard phrases or from our own Record Mode takes; the report says which.
* **Fingerspelling sequences** (`ml/train_motion.py fingerspell`): character error rate (CER) of the
  greedy CTC decode on test signers' phrases.
* **Signs** (`ml/train_motion.py signs`): per-sign top-1 accuracy on test signers' clips.
* **End to end on the Specs** (the number that matters for the demo): a scripted session where a
  consenting signer, 0.5–1.5 m away, fingerspells a fixed list of names and signs each vocabulary
  sign N times. Score: % of names shown exactly right, % of signs right, % "not recognized", % wrong.
  Log the lighting, distance, server model versions, and signer's dominant hand.
  First-person (Teach mode) is measured separately from Translate mode.

## Current numbers

| Date | Model | Data | Held-out signers | Result |
|---|---|---|---|---|
| — | — | — | — | **No measured numbers yet.** Datasets are not downloaded and no model has been trained. |

The template matcher (model v0) has not been measured either; it is a draft until it is.

Tests in `ml/tests/` and `server/tests/` use synthetic hand skeletons to check plumbing (shapes,
export, decoding logic). They are not accuracy measurements and must never be reported as such.
