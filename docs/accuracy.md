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
* **Signs** (`ml/train_segments.py`): per-sign top-1 accuracy on PopSign's own test participants (never in training), plus how often a sign is shown wrong or a non-vocabulary sign is shown as one at the server's confidence threshold.
* **End to end on the Specs** (the number that matters for the demo): a scripted session where a
  consenting signer, 0.5–1.5 m away, fingerspells a fixed list of names and signs each vocabulary
  sign N times. Score: % of names shown exactly right, % of signs right, % "not recognized", % wrong.
  Log the lighting, distance, server model versions, and signer's dominant hand.
  First-person (Teach mode) is measured separately from Translate mode.

## Current numbers

| Date | Model | Data | Held-out signers | Result |
|---|---|---|---|---|
| 2026-12-04 | `models/signs.onnx` (SignSegmentNet, `ml/train_segments.py`, 60 epochs) | PopSign ASL v1.0 `game`: 8 vocabulary signs + "other" (12 non-vocabulary signs); ~1,950 training clips from 31 participants | 8 PopSign test participants, 526 clips | Top-1 **89.4%** over 9 classes. Per sign: yes 100%, no 97%, water 95%, please 92%, thank you 92%, hello 81%, my 78%, bad 70%; "other" correctly rejected 90.5%. |
| 2026-12-04 | same, with the server's 0.7 confidence rule | same | same | Vocabulary signs: **81%** shown correctly, **2.0%** shown as the wrong sign, the rest "not recognized". Non-vocabulary signs shown as a vocabulary sign: **3.6%**. |
| 2026-12-04 | same, end to end (`server.video_file --fps 12`) | two demo videos, each one held-out participant signing in a row (clips joined with a 0.8 s gap) | 2 | Participant A: 8 of 8 vocabulary signs right and the non-vocabulary sign (CAT) shown as "not recognized". Participant B: 8 of 8 right. At the full 30 fps, participant A's BAD came out "not recognized" (best guess 33%). |

Caveats: PopSign is filmed on phones, signer facing the camera, one sign per clip; these numbers say
nothing yet about the Specs camera, distance, lighting or natural continuous signing. Only 8 of our 25
signs have data. The template matcher (letters, model v0) has not been measured; it is a draft and is
switched off by default while the sign model is loaded.

Tests in `ml/tests/` and `server/tests/` use synthetic hand skeletons to check plumbing (shapes,
export, decoding logic). They are not accuracy measurements and must never be reported as such.
