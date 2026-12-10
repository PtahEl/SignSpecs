# Intro to ASL, Stage 1 (Teaching mode)

Teaching mode runs a short course called **Intro to ASL, Stage 1**. The outline lives in
`lens/Scripts/Curriculum.ts` and is unit-tested in `lens/tests/curriculum.test.mjs`.

## Units

| # | Unit | What happens |
|---|------|--------------|
| 0 | Welcome | Five short Deaf culture pages (ASL is its own language, eye contact, getting attention, name signs, fingerspelling's role). |
| 1 | Letters A–E | Practice with the purple guide hand, then a 3-letter test without hints. |
| 2 | Letters F–K | Same pattern. |
| 3 | Letters L–P | Same pattern. |
| 4 | Letters Q–U | Same pattern. |
| 5 | Letters V–Y | J and Z use movement, so they are shown but not checked yet. |
| 6 | First words | HI, CAB, BED, YES, LOVE, ASL, spelled letter by letter. |
| 7 | Stage test | 8 letters drawn from all 24 static letters, weighted to the ones the learner missed. Pass with 6. |

Units unlock in order: a unit opens once the one before it is passed (3 of 3 correct). Progress is
saved on the device under `signspecs.intro1.progress`. During a test the guide hand and hints are
hidden and each letter has 12 seconds.

## Why this scope

An in-person ASL 1 class typically covers the manual alphabet and fingerspelling, introductions,
numbers, greetings, basic questions with facial grammar, and Deaf culture. Stage 1 holds only the
part the glasses can check reliably today: static fingerspelling handshapes, plus culture notes.
The picker lists what comes next (numbers, greetings and introductions, questions, everyday signs).

## Review before public launch

The app shows no draft labels, but the content is still a draft. Before any public launch the
paid, credited Deaf ASL advisor must review:

- every letter target in `shared/templates_draft.json` (and the generated `lens/Scripts/Templates.ts`),
- the Welcome culture pages and the voice lines in `lens/SignSpecs/Assets/Audio/Teach/README.md`,
- the word list and the pass rules.

Do not claim fluency or certification in store text. Stage 1 teaches fingerspelling basics only.
