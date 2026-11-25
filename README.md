SignSpecs
An ASL-to-subtitle translator that also teaches, for Snap Specs — by ARt Emerged Studios.
SubSpecs turns speech into captions for Deaf and hard-of-hearing people. SignSpecs completes the
conversation: it recognizes signing from the person in front of you and shows it as subtitles
above them. It also teaches, with glowing Guide Hands that form each handshape over your own hands.
SignSpecs states exactly what it recognizes (fingerspelling plus a listed set of signs) and says
"not recognized" rather than guessing.
Build brief for agents: AGENTS.md
Build story: BUILD_LOG.md
Data and licenses: DATA_SOURCES.md
Status: Day 1 build (2026-11-25) — Translate mode pipeline written end to end (Specs camera → RTX
server → subtitles), running on draft templates until models are trained. Not yet tested on Specs
hardware; no accuracy measured yet. Round-two target submission: Dec 5, 2026.
Coverage: fingerspelling A–Z plus 25 listed signs (shared/vocabulary.json). Not general ASL translation.

Where things are:
server/   RTX "NVIDIA brain" (WebSocket, MediaPipe Holistic, TensorRT) — server/README.md
ml/       download → extract → train → export — ml/README.md
lens/     Lens Studio scripts for the new Specs — lens/README.md
shared/   vocabulary, joint map, templates, parity fixtures
docs/     architecture.md, normalization.md, accuracy.md
