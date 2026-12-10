SignSpecs — Data Sources
Every dataset or media source used for training, testing, or lessons is listed here with its license
and attribution. Raw data is never committed; it lives in the git-ignored `data/` folder.
Source	What	License	Allowed use in SignSpecs	Attribution / notes
FSboard (Google, 2024)	ASL fingerspelling, MediaPipe landmarks	CC BY 4.0	Training and evaluation	Cite Georg et al., "FSboard," CVPR 2025. Authors ask that fingerspelling recognition not be presented as sign language translation.
PopSign ASL v1.0 (Georgia Tech / Deaf Professional Arts Network)	Isolated signs, video + MediaPipe features	CC BY 4.0	Training and evaluation	Cite Starner et al., NeurIPS 2023 Datasets & Benchmarks.
ASL Citizen (Microsoft Research / Boston University)	~84k videos, 2.7k signs	Microsoft Research License	Research / evaluation only. Commercial use needs written permission (ASL_Citizen@microsoft.com)	Do not ship models trained on it without permission.
NVIDIA Signs (NVIDIA + American Society for Deaf Children + Hello Monday/DEPT)	ASL sign videos validated by fluent ASL users and interpreters	Access by application; license to confirm	Preferred training source once access and terms are confirmed	Credit NVIDIA and ASDC per their terms.
ASL-LEX	Sign linguistics (handshape, location, movement)	Check terms before use	Reference for handshape targets	
Kaggle asl-signs / asl-fingerspelling	MediaPipe landmarks	Competition rules	Not used until terms are confirmed	
Lens Studio ASL Fingerspelling template (SignAll)	Prior-art model	Snap / SignAll terms	Study only	
Lesson videos	Real signer demonstrations	To be contracted	Shown in the app	Paid, credited Deaf signer.

## Versions, access and status (updated 2026-11-25)

Nothing has been downloaded yet. Fill in the exact version / date / checksum when each is downloaded.

| Source | Where | Version | How we get it | Status |
|---|---|---|---|---|
| FSboard | Kaggle dataset `googleai/fsboard` (link from the paper, arXiv 2407.15806) | TBD at download | `python -m ml.download fsboard` (needs a Kaggle account + API token) | Not downloaded. Needs the project owner's OK to create/use a Kaggle account and accept any Kaggle terms. Paper says CC BY 4.0, 147 Deaf signers, signer-disjoint splits (117/15/15). Its use terms ask to blur faces in publications and not to identify signers. |
| PopSign ASL v1.0 | signdata.cc.gatech.edu/data/popsign_v1_0/ (per-sign .tar of videos) | v1.0, `game` category, fetched 2026-12-04 | `python -m ml.popsign_stream` (streams each tar, keeps landmarks only) | **Used (subset).** Train split: every 5th clip of hello, thankyou, please, yes, no, water, bad, minemy (~110 clips each, 31 participants) plus 70 clips each of 12 non-vocabulary signs (cat, dog, mom, dad, blue, home, drink, sleep, food, look, happy, go) as the "other" class. Test split (held-out participants): ~40 clips per sign, 8 participants. Raw videos are not kept except a few test clips in the git-ignored data/demo/. Of our 25 signs only these 8 are in PopSign; the other 17 need another source. |
| NVIDIA Signs | application | — | not scripted | TODO(license): apply for access; read the license before training. Needed for most of the 25 signs. |
| ASL Citizen | Microsoft Research | — | not scripted | TODO(license): research/evaluation only; commercial use needs written permission. |
| Kaggle asl-signs / asl-fingerspelling | Kaggle competitions | — | not scripted | TODO(license): competition rules not accepted. |

### Tools and models (not datasets)

| Tool | License | Use |
|---|---|---|
| MediaPipe Holistic Landmarker (`mediapipe` Tasks API, model `holistic_landmarker.task` from storage.googleapis.com) | Apache 2.0 | Landmarks on the RTX server and for PopSign extraction |
| onnxruntime-gpu, TensorRT | MIT; NVIDIA TensorRT license | Inference on the RTX server |
| `shared/templates_draft.json` | Ours | Draft handshape targets written from the standard ASL manual alphabet. Not measured, not advisor-reviewed. |

### Attribution text to ship (once the data is actually used)

* "This product uses the FSboard dataset (Georg et al., CVPR 2025), licensed under CC BY 4.0."
* "This product uses the PopSign ASL v1.0 dataset (Starner et al., NeurIPS 2023 Datasets & Benchmarks), licensed under CC BY 4.0."
