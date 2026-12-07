import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const { Speller } = require("./.build/Speller.js");

function run(sp, seq) {
  // seq: [letter, seconds] at 30 fps
  const ev = [];
  let t = 0;
  for (const [l, s] of seq) for (let i = 0; i < s * 30; i++, t += 1 / 30) ev.push(...sp.feed(l, l ? 0.9 : 0, t));
  return ev;
}

test("held letters build a word, a pause finishes it", () => {
  const ev = run(new Speller(), [["H", 1], ["I", 1], [null, 2.5]]);
  assert.deepEqual(ev.map((e) => e.event + ":" + e.text), ["letter:H", "letter:I", "word:HI"]);
  assert.equal(ev[1].partial, "HI");
  assert.equal(ev[2].line, "HI");
});

test("a letter repeats only after the hand releases it", () => {
  const ev = run(new Speller(), [["L", 2], [null, 0.2], ["L", 1], [null, 3]]);
  assert.deepEqual(ev.map((e) => e.text), ["L", "L", "LL"]);
});

test("brief flickers and low confidence are ignored", () => {
  const sp = new Speller();
  const ev = [...run(sp, [["A", 0.3], ["B", 0.3]]), ...sp.feed("C", 0.2, 10)];
  assert.equal(ev.length, 0);
});
