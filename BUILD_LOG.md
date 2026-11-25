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
