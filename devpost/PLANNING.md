# SignSpecs: planning document

Submission for **Learn AR with SPECS (Round 2)** on Devpost. Publisher: ARt Emerged Studios.

## The idea
SignSpecs is a Snap Specs Lens that helps hearing and Deaf people meet in American Sign Language.
It is the companion to SubSpecs (live speech captions for Deaf and hard-of-hearing wearers):
SubSpecs brings spoken language to Deaf people, and SignSpecs brings hearing people toward sign.

## Who it's for
- Hearing people who meet Deaf signers (family, coworkers, service staff) and want to catch everyday signs.
- Beginners who want to learn to fingerspell with feedback on their own hands.

## Scope for this round (honest claims)
- **Live mode:** recognizes a listed vocabulary of 8 everyday signs (hello, thank you, please, yes, no,
  water, my, bad) and says "not recognized" outside it. 89.4% top-1 on held-out signers
  (see `docs/accuracy.md`). Runs on a companion server (`server/`) on an RTX PC, reached over ngrok.
  On-device fallback reads the wearer's own static fingerspelling (A–Y) and speaks it aloud.
- **Teaching mode:** "Intro to ASL, Stage 1" (`docs/curriculum.md`): lesson picker, units that unlock
  after tests, a purple guide hand, per-finger green/red feedback, recorded voice prompts.
- Not in scope: general ASL translation, facial grammar, sentence-level grammar. Fingerspelling
  recognition is not sign language translation.

## Plan (as built)
1. Feasibility spike: native hand tracking vs. on-device model vs. PC server (`BUILD_LOG.md`).
2. PC server: MediaPipe Holistic landmarks + our classifier (`server/`, `ml/`), WebSocket to the Lens.
3. Train on PopSign ASL v1.0 (CC BY 4.0), evaluate on held-out signers.
4. Lens (Lens Studio 5.25, TypeScript, Interaction Kit): glass Live/Teaching menu, subtitle overlay,
   Teaching course with guide hand and voice.
5. Demo video and submission.

## Data and credits
- PopSign ASL v1.0, Georgia Tech / DPAN, CC BY 4.0 (Starner et al., NeurIPS 2023 Datasets and Benchmarks).
- WebXR generic hand model, MIT (`lens/.../Models/GuideHand/LICENSE.md`).
- Voice prompts generated with ElevenLabs (voice "Bella").
- Full list: `DATA_SOURCES.md`.

## Pre-existing work disclosed
The SubSpecs caption overlay idea is reused conceptually; SignSpecs code was written for this round.
