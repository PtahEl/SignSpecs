SignSpecs — Build Brief for Coding Agents
> Read this whole file before writing code. It is the source of truth for scope, data, and rules.
1. What SignSpecs is
Primary goal: a working, viable sign-to-subtitle translator that can also teach.
Translation with subtitles is the headline feature; Teach mode is second.
SignSpecs is a Snap Specs Lens with two modes. It is the companion to SubSpecs (live captions
for Deaf / hard-of-hearing users).
Translate mode (primary): recognizes signing from the person in front of you and shows it
as subtitles anchored above that person, the same way SubSpecs anchors speech captions to each
speaker. Subtitles build word by word, show confidence, and can be read aloud.
Teach mode (secondary): teaches ASL from a first-person view (Guide Hands on your own hands).
SubSpecs brings spoken language to Deaf people. SignSpecs brings hearing people toward sign, and lets
them understand some of it in the moment.
Honest claims only. Translate mode recognizes a specific, listed vocabulary (fingerspelling plus the
signs we have trained). Always state that coverage. Never claim to translate ASL in general:
ASL grammar also lives in the face, body and signing space, and the FSboard authors ask that
fingerspelling recognition not be presented as full sign language translation. Translate mode shows a
confidence level and says "not recognized" rather than guessing.
Publisher name everywhere public: ARt Emerged Studios.
2. Core features (round-two scope, target submit Dec 5, hard deadline Dec 7)
Priority 1 — Translate (must work by Dec 5)
Sign → subtitles. Recognize fingerspelling A–Z and the ~25 everyday signs from another person
facing the wearer at roughly 0.5–1.5 m. Subtitles appear anchored above the signer (reuse the
SubSpecs caption overlay), build word by word, and show a confidence level. Low-confidence
results show "not recognized" instead of a guess.
Fingerspelling → words. Consecutive letters join into words (names, places), with a short
pause ending the word.
Speak it aloud (optional toggle). Subtitles can be voiced so a hearing person who isn't
looking at the display still hears them.
Two-way conversation. Pair Translate mode with SubSpecs: the hearing person's speech becomes
captions for the signer (SubSpecs), and the signer's signs become subtitles for the hearing
person (SignSpecs).
Vocabulary (~25, reviewed by the ASL advisor): hello, thank you, please, sorry, yes, no, help,
bathroom, water, eat, name, my, your, again, slower, understand, don't understand, deaf, hearing,
learn, sign, friend, good, bad, nice to meet you.
Priority 2 — Teach (built on the same recognizer)
Guide Hands. A glowing guide-hand pose is drawn over the wearer's real hands from their own
point of view and forms the target handshape; per-finger highlights show what's off.
Practice Partner. Two people face each other; one signs, and the glasses confirm it.
Say it → see it. Speak a word; its lesson appears (SubSpecs speech pipeline).
Stretch
Look and learn. Look at an object and get its sign (needs camera access + object recognition).
Out of scope this round: full sentence-level ASL translation, facial grammar, and signing avatars
for core lessons (avatars get handshape and facial grammar wrong; use real signer video instead).
Translate mode: three paths, tried in this order
Start with a feasibility spike (time limit: 2 days). Record what works in BUILD_LOG.md with video.
Path A: native tracking on the camera feed. Lens Studio 5.23 notes say 3D Hand Tracking and
Hand Mesh can track on custom textures (Media Picker texture, dual camera, embedded video). Test
whether the new Specs' live camera texture can be that input, so it tracks a second person's hands.
Path B: our own hand-landmark model on-device. Run a hand-landmark model with SnapML on camera
frames, then run our sign classifier on those landmarks.
Path C: the NVIDIA brain (chosen direction for Translate mode). Stream camera frames from the
Specs over the local network (check the current Specs camera and internet/WebSocket APIs and
their permission rules) to the Forge's NVIDIA RTX 5080 desktop (RTX 5090 laptop for travel and
demos; Jetson Orin Nano Super as a portable edge box). It runs whole-body landmark detection
(hands + face + body) and our classifier accelerated with TensorRT, then sends text and
confidence back to the glasses. Highest accuracy and the only path that also sees facial
expression; needs Wi-Fi and the RTX machine running. The same server can host SubSpecs' NVIDIA
speech models, so both apps share one backend.
Detection stack for the NVIDIA brain (verify licenses before use)
Tool	Role	Notes
NVIDIA Signs dataset (NVIDIA + American Society for Deaf Children)	Training data: signs validated by fluent ASL users and interpreters	Apply for dataset access; read its license before training or shipping
TensorRT	Fast inference on RTX / Jetson	Export our ONNX models to TensorRT engines
NVIDIA TAO Toolkit (BodyPoseNet, GestureNet)	Optional: hand crops + transfer learning	GestureNet only knows ~5 gestures; useful as a base, not as a sign model
MediaPipe Holistic / Hand Landmarker	Primary landmark detector (21 points per hand + face + pose)	Matches FSboard / PopSign data format; Apache 2.0
RTMPose / MMPose (whole-body)	Alternative high-accuracy landmarks, runs well on NVIDIA GPUs	Apache 2.0; compare against MediaPipe on our clips
Orbbec Femto Mega (depth camera on the Forge)	Record our own training clips with 3D depth	Consenting signers only
Ultralytics YOLO pose	Person / hand detection	AGPL-3.0: do not use in the product without a commercial license
Server code lives in `server/` (Python, Windows + CUDA): `capture_stream.py`, `landmarks.py`,
`classify.py`, `ws_server.py`. It must use the same `ml/normalize.py` as training.
The same normalized-landmark classifier serves Teach and Translate modes. In Translate mode, the person's
hands face the camera, which matches how the datasets were filmed, so the dataset models should
transfer better here than in Teach mode.
3. Platform facts (verify against current Snap docs before relying on them)
Build in Lens Studio with TypeScript, using the Spectacles Interaction Kit (SIK).
Hand data comes from SIK `HandInputData` → `getHand()` → `TrackedHand` (per-joint 3D positions).
Target device: the new Specs (the same upcoming Specs as SubSpecs), built with the newest
Lens Studio release (5.23 or later). Do NOT use the Spectacles (2024) / Lens Studio 5.15.xx docs
or samples; APIs can differ. Check that every doc page you rely on applies to the new Specs.
SnapML on Spectacles runs custom models on-device: export the model to ONNX, import it into
Lens Studio as an ML Model asset, run it with `MLComponent`. Test on the device, not just the
desktop simulator.
Lens Studio ships an ASL Fingerspelling template (SignAll model, 2D hand tracking + SnapML).
Study it as prior art. Check whether it runs on Spectacles. Do not copy its model into our product
without confirming the license terms.
4. Data — licenses decide what we may train on
There is no single "official" ASL video authority. The most credible sources are research datasets
recorded with consenting Deaf and fluent signers, plus ASL-LEX for linguistic reference.
Dataset	Content	License	Use
FSboard (Google, 2024)	3M+ characters of fingerspelling, MediaPipe landmarks	CC BY 4.0	✅ Fingerspelling training (attribution required)
PopSign ASL v1.0 (Georgia Tech / DPAN)	Isolated signs, smartphone video + MediaPipe features	CC BY 4.0	✅ Everyday-sign training (attribution required)
ASL Citizen (Microsoft Research / BU)	~84k videos, 2.7k signs, mapped to ASL-LEX	Microsoft Research License; commercial use requires contacting Microsoft	⚠️ Research and evaluation only until Microsoft grants permission
ASL-LEX	Linguistic properties of signs (handshape, location, movement)	Check terms	Reference for handshape targets and the lesson design
Kaggle `asl-signs` / `asl-fingerspelling`	MediaPipe landmarks	Competition rules; check before any use	⚠️ Confirm terms first
Rules:
Keep a `DATA_SOURCES.md` with each dataset, its license, the exact version, and its attribution text.
Never commit raw dataset files to the repo. Download scripts only; data stays in a git-ignored `data/` folder.
Lesson videos shown to users must come from a paid, credited Deaf signer, or from a source whose
license allows redistribution in an app.
5. Technical approach
Train on hand landmarks, not raw video. The datasets above give 21 MediaPipe hand landmarks per
frame. Specs gives per-joint 3D hand data. Both reduce to "a hand skeleton," so the model runs on
landmarks and stays small enough for on-device inference.
Pipeline:
`ml/` (Python, runs on the Mac): download → extract hand landmarks → normalize → train → export ONNX.
Normalization (critical). Datasets are filmed facing the signer; Specs sees the wearer's
hands from behind and above. Convert every frame into hand-local coordinates: origin at the wrist,
scale by palm size, rotate into a canonical palm frame, and mirror left hands to right. Static
handshape then becomes mostly viewpoint-independent. Use the exact same normalization code on both sides.
Joint mapping. Write and unit-test a mapping from SIK joint names to the 21 MediaPipe landmark
indices. Any extra SIK joints are dropped.
Model v0 (ship-safe fallback): template matching. For each letter, store a normalized
reference pose and score the user's pose by per-finger angle distance. No ML needed, explainable,
and it drives the per-finger "which finger is off" feedback.
Model v1: small MLP (static letters) / small 1D-CNN or GRU over ~1 s windows (J, Z, motion
signs), trained on FSboard + PopSign, exported to ONNX for `MLComponent`.
First-person fine-tuning: record our own samples on Specs (consenting signers only) through a
debug "record mode" that saves normalized joint sequences, then fine-tune.
Feedback must come from per-finger joint angles (curl, spread, thumb position), not just a class
label. That is what lets Guide Hands say "bend your index finger more."
6. Repo layout
```
SignSpecs/
  AGENTS.md            ← this file
  README.md
  DATA_SOURCES.md
  BUILD_LOG.md         ← dated progress entries, photos/videos referenced from media/
  lens/                ← Lens Studio project (TypeScript)
    Scripts/
      HandPose.ts        SIK joints → 21-landmark array
      Normalize.ts       must match ml/normalize.py exactly
      TemplateMatcher.ts model v0
      GuideHands.ts      target pose overlay + per-finger highlights
      LessonFlow.ts      letter / sign lesson state machine
      SpeechLookup.ts    say a word → open its lesson (SubSpecs pipeline)
      RecordMode.ts      debug capture of normalized joint sequences
  ml/
    download.py  extract.py  normalize.py  train_static.py  train_motion.py  export_onnx.py
    tests/
  media/               ← build photos and videos (git LFS or external links)
```
7. Build order (each step ends with something that can be shown)
Create the project in the newest Lens Studio for the new Specs, with SIK; confirm camera-frame
access and networking. Reuse project settings and lessons learned from SubSpecs.
Translate feasibility spike (2 days max): try Paths A → B → C on a second person signing
5 letters. Pick the path; log the decision with video.
`ml/normalize.py` + the landmark pipeline; train the static-letter model on FSboard; export ONNX
→ TensorRT on the RTX server (or SnapML if on-device works).
First translation demo: a person fingerspells a name; it appears as a subtitle above them.
Add J, Z and word joining; then the ~25 everyday signs (PopSign / NVIDIA Signs data).
Subtitle polish: anchoring, word-by-word build, confidence, "not recognized", speak-aloud toggle.
Two-way conversation demo with SubSpecs.
Teach mode: `HandPose.ts`, `Normalize.ts` (parity-tested against Python), Guide Hands, Practice Partner.
Say it → see it.
Measure accuracy on held-out signers and record it in BUILD_LOG.md; polish; Devpost video;
submit by Dec 5.
8. Rules for every agent working in this repo
Privacy: commit only as `PtahEl <273569415+PtahEl@users.noreply.github.com>`. Never put a real
name, personal email, local file paths, or machine details in committed files, logs, or screenshots.
Set `git config user.name` / `user.email` in this repo before the first commit.
Keep the repo private. Record progress in `BUILD_LOG.md` the same way SubSpecs did.
Never claim general ASL translation, accuracy figures we have not measured, or Deaf community
endorsement we do not have. Describe Translate mode by its exact vocabulary.
Translate mode looks at another person: show a visible indicator while it is active, process frames
in memory only, and never store or upload video of the other person.
A Deaf ASL advisor (paid, credited) reviews the sign list, the handshape targets, and all lesson
content before public launch.
Prefer small, testable steps. Test on the Specs hardware, not only the simulator.
