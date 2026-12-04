SignSpecs — Build Log
The full story of the build, documented the same way as SubSpecs: every session gets a dated entry,
with photos and videos saved in `media/YYYY-MM-DD/` and linked here.
How to write an entry
```
## YYYY-MM-DD — <short title>
**Goal:** what this session set out to do
**Done:** what actually works now
**Media:** media/YYYY-MM-DD/<file> — what it shows
**Problems / fixes:** what broke and how it was solved
**Decisions:** anything we chose, and why
**Next:** the first step for the next session
```
Rules: write the entry at the end of every session, even a short one. Capture at least one photo or
screen recording whenever something new works on the Specs. Keep real names, personal email, local
file paths and machine details out of entries, media, and screenshots.
---
2026-11-25 — Day 0: concept and research
Goal: choose the round-two app and ground it in research before writing code.
Done:
Chose SignSpecs: a first-person ASL learning Lens for hearing people, the companion to SubSpecs
(which made the top ten in round one of Learn AR with SPECS).
Researched prior work: sign-language gloves and "translators" have drawn strong criticism from
Deaf communities for putting the effort on Deaf signers and overstating what they do. SignSpecs
is positioned as a learning tool that puts the effort on the hearing person.
Found Snap's own prior art: the Lens Studio ASL Fingerspelling template (SignAll + SnapML) and the
"Sign With Snap" phone lens. Our difference: Guide Hands from the wearer's own point of view, on glasses.
Identified training data with clear licenses: FSboard (CC BY 4.0) and PopSign ASL (CC BY 4.0).
ASL Citizen is research-only unless Microsoft grants commercial use.
Wrote AGENTS.md (build brief) for the coding agent.
Decisions:
Learning tool, not a translator. No claims of "sign language translation."
Train on hand landmarks, normalized into hand-local coordinates, so dataset video (camera facing
the signer) matches the Specs view (from behind the hands).
Ship-safe fallback: template matching with per-finger feedback; ML model as an upgrade.
A paid, credited Deaf ASL advisor reviews content before public launch.
Target device: the new Specs (same as SubSpecs), on the newest Lens Studio build.
Next: create the project with SIK in the newest Lens Studio and log live joint data from the glasses.
2026-11-25 — Decision: SignSpecs teaches and translates
Decisions:
Added Read mode: recognize signing from the person in front of the wearer, with captions
anchored above them (SubSpecs-style). Claims stay tied to the exact vocabulary we support.
Read mode runs on an NVIDIA brain: Specs stream frames to the Forge's RTX machine, which runs
landmark detection + our classifier with TensorRT and returns text. On-device paths are still tested first.
Applying for the NVIDIA Signs dataset (validated by fluent ASL users and interpreters).
Next: 2-day Read mode feasibility spike (Paths A → B → C), filmed for the log.
2026-11-25 — Decision: translator first
Decisions: the goal is a working, viable sign-to-subtitle translator that can also teach.
Translate mode (subtitles above the signer) is Priority 1; Teach mode is Priority 2 and reuses
the same recognizer. Build order rewritten so the first demo is a fingerspelled name appearing as a
subtitle above the person signing.
2026-11-25 — Day 1: Translate pipeline written end to end
Goal: go from Day 0 docs to a first build of Translate mode (Specs camera → RTX server → subtitle).
Done:
Scaffolded the repo: shared/ (vocabulary of 26 letters plus 25 signs, SIK-to-MediaPipe joint map,
draft handshape templates, parity fixtures), ml/, server/, lens/, docs/.
ML pipeline (ml/): hand-local normalization (spec in docs/normalization.md), PopSign and FSboard
download scripts, MediaPipe extraction, signer-disjoint splits, three models (static letter MLP,
fingerspelling CTC, sign GRU), ONNX and TensorRT export. Tested on synthetic data only; nothing trained yet.
RTX server (server/): WebSocket server with a shared token, MediaPipe Holistic landmarks, a recognizer
that falls back to template matching until trained models exist, and a subtitle decoder (letters
build into words, "not recognized" when unsure). Frames stay in memory and only the newest is processed.
Webcam test tool (server/capture_stream.py) to try it without Specs.
Lens (lens/): camera streaming, WebSocket client, subtitle anchored above the signer, a visible
"Translating — not recording" indicator, speak-aloud, Path A / Path B experiment scripts, and the
Teach mode foundations (Guide Hands, lesson flow, record mode).
Created the Lens Studio 5.25 project for SPECS (Base Template with Interaction Kit) and imported all
scripts: TypeScript compilation succeeded. The project is committed at lens/SignSpecs/.
Tests: 49 Python tests and 13 Node tests pass (Python and TypeScript normalization agree on shared fixtures).
Not done yet: Translate scene objects are not wired in Lens Studio; nothing has run on Specs hardware;
no model is trained; no accuracy has been measured (docs/accuracy.md stays empty until it is).
Media: media/2026-11-25/README.md lists the eight captures to take at the first hardware test.
Problems / fixes:
Lens Studio 5.25 names the Interaction Kit package InteractionKit.lspkg (singleton IK), not
SpectaclesInteractionKit.lspkg (SIK). Imports fixed; compile now succeeds.
Server events overwrote the message type field; renamed the payload key to "event".
Decisions:
Path C (stream to the RTX server) is the main Translate path; Paths A and B stay as on-device experiments.
Splits are always signer-disjoint, so accuracy reflects people the model has never seen.
Static letter labels come from CTC forced alignment over FSboard sequences.
Template matching on draft handshapes is v0 until a model is trained. Templates are drafts, not advisor-reviewed.
Development uses ws:// with Experimental APIs (not publishable). Publishing will need wss:// and
Snap's Transparent Permission for camera plus internet.
Next: run the server webcam test on the RTX PC, then wire the Translate scene and push the Lens to
Specs for the first subtitle; get PopSign downloaded and decide on FSboard (Kaggle account) to train.

---
2026-12-04 — Video in, subtitles out: first trained sign model
Goal: feed a recorded video of someone signing into the program and get subtitles back, close to a working build.
Done:
Video-file mode (`python -m server.video_file clip.mp4`): the live server pipeline run on a clip, writing a
subtitled copy (subtitle above the signer, hand landmarks, last event with confidence), an .srt and an
event log. `capture_stream --video` streams a clip to the live server as if it were the Specs.
MediaPipe 1.x has removed the old `mp.solutions` API that server/landmarks.py used, so a fresh install on
the PC would have failed. Ported to the Tasks Holistic Landmarker (frames padded to a square, which the
Tasks graph needs for correct x/y on portrait video).
Sign spotting rebuilt around segments: hands up → hands down (or 3 s), resample to 32 frames, classify
once. An "other" class (12 non-vocabulary PopSign signs) and the 0.7 confidence rule give "not recognized"
instead of a guess. Lessons applied from earlier sign-recognition work: finding where a sign starts
and ends is the hard part of continuous signing, isolated-sign models need an explicit reject class, and
accuracy only counts on signers the model has never seen.
Trained the first sign model on PopSign ASL v1.0 (8 of our 25 signs are in it): 89.4% on 8 held-out
participants (docs/accuracy.md). End to end, two held-out signers each signing a row of signs at the
Specs' frame rate: 16 of 16 vocabulary signs right, the non-vocabulary sign rejected.
Problems / fixes:
"my" was confused with "please" (flat hand on chest): adding frame-to-frame motion inside the model
fixed most of it (75% → 83% on the first check). "bad" and "thank you" had the least data: pulled 3×
more clips. Draft letter templates added junk letters during signs: letters now default to off while
only the draft templates exist ("letters": "on" in server/config.local.json brings them back).
Long PopSign downloads were reset mid-stream: the tar is now downloaded first, then processed.
Decisions: segment classification over sliding windows; train with dropped frames so 12 fps (Specs rate)
works; demo videos join isolated clips with a short blank gap, which is easier than natural signing.
Next: run the same clip on the RTX PC; test with a live signer through the Lens; get data for the other
17 signs (NVIDIA Signs application) and train a real fingerspelling model (FSboard, needs Kaggle).
