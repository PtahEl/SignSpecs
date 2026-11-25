import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const S = require("./.build/SubtitleModel.js");

const ev = (event, text, line, partial, confidence = 0.9) =>
  ({ type: "event", event, text, confidence, letter_or_sign: event, timestamp: 0, line, partial });

test("letters build the partial word, then the word joins the line and is queued to speak", () => {
  const m = new S.SubtitleModel(0.6);
  m.applyEvent(ev("letter", "A", "A", "A"), 0);
  m.applyEvent(ev("letter", "N", "AN", "AN"), 0.3);
  let v = m.view(0.4);
  assert.equal(v.line, "");
  assert.equal(v.partial, "AN");
  m.applyEvent(ev("word", "ANA", "ANA", ""), 1.5);
  v = m.view(1.6);
  assert.equal(v.line, "ANA");
  assert.equal(v.partial, "");
  assert.deepEqual(m.spokenQueue, ["ANA"]);
});

test("words before a partial are kept apart", () => {
  const m = new S.SubtitleModel();
  m.applyEvent(ev("letter", "J", "HI J", "J"), 0);
  assert.equal(m.view(0).line, "HI");
  assert.equal(m.view(0).partial, "J");
});

test("not recognized shows for a while and reads as low confidence", () => {
  const m = new S.SubtitleModel(0.6, 1.5);
  m.applyEvent(ev("not_recognized", "not recognized", "", "", 0.3), 10);
  assert.equal(m.view(10.5).status, "not recognized");
  assert.equal(m.view(10.5).level, "low");
  assert.equal(m.view(12).status, "");
});

test("signs show their gloss", () => {
  const m = new S.SubtitleModel();
  m.applyEvent(ev("sign", "sign_thank_you", "HI sign_thank_you", ""), 0);
  assert.deepEqual(m.spokenQueue, ["thank you"]);
});

test("confidence levels and meter", () => {
  assert.equal(S.confidenceLevel(0.95, 0.6), "high");
  assert.equal(S.confidenceLevel(0.7, 0.6), "medium");
  assert.equal(S.confidenceLevel(0.4, 0.6), "low");
  assert.equal(S.confidenceMeter(0.5), "●●○○");
});

test("anchor is smoothed and times out", () => {
  const m = new S.SubtitleModel(0.6, 1.5, 0.5, 2.0);
  const f = (x, y) => ({ type: "frame", timestamp: 0, hand_seen: true, dominant: "right", anchor: [x, y], line: "", guess: null });
  m.applyFrame(f(0.4, 0.2), 0);
  m.applyFrame(f(0.6, 0.2), 0.1);
  assert.deepEqual(m.view(0.1).anchor, [0.5, 0.2]);
  assert.equal(m.view(5).anchor, null);
});
