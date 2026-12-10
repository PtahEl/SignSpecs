import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";

const require = createRequire(import.meta.url);
const C = require("./.build/Curriculum.js");
const templates = JSON.parse(readFileSync(new URL("../../shared/templates_draft.json", import.meta.url))).letters;

let seed = 1;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);

test("every practised or tested letter has a template (J and Z only watched)", () => {
  for (const u of C.UNITS) {
    for (const l of u.letters) assert.ok(templates[l], u.id + " " + l);
    for (const w of u.words || []) for (const l of w) assert.ok(templates[l], u.id + " " + w);
  }
  const all = C.UNITS.flatMap((u) => u.letters.concat(...(u.words || []).map((w) => w.split(""))));
  assert.ok(!all.includes("J") && !all.includes("Z"));
});

test("units unlock in order after passing", () => {
  const p = new C.Progress();
  assert.ok(p.isUnlocked(0) && p.isUnlocked(1) && !p.isUnlocked(2));
  p.markPassed(1);
  assert.ok(p.isUnlocked(2) && !p.isUnlocked(3));
  assert.equal(p.current(), 0);
  p.markPassed(0);
  assert.equal(p.current(), 2);
  const q = C.Progress.parse(p.toJson());
  assert.ok(q.isPassed(1) && q.isUnlocked(2));
  assert.equal(C.Progress.parse("not json").data.passed.length, 0);
});

test("tests pick letters from the unit; stage test reviews weak letters", () => {
  const p = new C.Progress();
  const t = p.testLetters(1, rnd);
  assert.equal(t.length, C.TEST_SIZE);
  for (const l of t) assert.ok("ABCDE".includes(l));
  p.record("Q", false); p.record("Q", false); p.record("M", false);
  const s = p.testLetters(C.UNITS.length - 1, rnd);
  assert.equal(s.length, C.STAGE_TEST_SIZE);
  assert.ok(s.includes("Q") && s.includes("M"));
  p.record("M", true);
  assert.deepEqual(p.weakLetters(5), ["Q"]);
  assert.ok(C.Progress.passes(1, 3, 3) && !C.Progress.passes(1, 2, 3));
  assert.ok(C.Progress.passes(C.UNITS.length - 1, 6, 8) && !C.Progress.passes(C.UNITS.length - 1, 5, 8));
});

test("word unit practises each word letter by letter", () => {
  const i = C.UNITS.findIndex((u) => u.kind === "words");
  const steps = C.practiceSteps(i);
  assert.equal(steps[0].letter, "H");
  assert.equal(steps[0].word, "HI");
});
