// Parity: lens/Scripts/*.ts (compiled to tests/.build) must match the Python reference fixtures.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const N = require("./.build/Normalize.js");
const H = require("./.build/HandPose.js");
const repo = path.resolve(here, "..", "..");
const fixtures = JSON.parse(readFileSync(path.join(repo, "shared/fixtures/normalization_cases.json"), "utf8"));
const jointMap = JSON.parse(readFileSync(path.join(repo, "shared/joint_map.json"), "utf8"));

function close(a, b, tol, msg) {
  assert.equal(a.length, b.length, msg);
  for (let i = 0; i < a.length; i++) assert.ok(Math.abs(a[i] - b[i]) <= tol, `${msg} [${i}] ${a[i]} vs ${b[i]}`);
}

test("normalization version matches Python", () => {
  assert.equal(N.NORMALIZATION_VERSION, fixtures.normalization_version);
});

test("normalizeFlat and angleFeatures match every fixture", () => {
  assert.ok(fixtures.cases.length > 10);
  for (const c of fixtures.cases) {
    const flat = N.normalizeFlat(c.input, c.is_left);
    if (c.expected === null) {
      assert.equal(flat, null, c.name);
      continue;
    }
    close(flat, c.expected, fixtures.tolerance, c.name);
    const q = N.normalizeHand(c.input, c.is_left);
    close(N.angleFeatures(q), c.expected_angles, fixtures.tolerance, c.name + " angles");
    close(N.handAxes(c.input, c.is_left), c.expected_axes, fixtures.tolerance, c.name + " axes");
  }
});

test("SIK joint map matches shared/joint_map.json", () => {
  assert.deepEqual(H.SIK_JOINT_TO_MEDIAPIPE, jointMap.sik_to_mediapipe);
  assert.deepEqual(H.SIK_DROPPED_JOINTS, jointMap.sik_dropped);
});

test("sikToLandmarks orders joints and drops extras", () => {
  const pos = (name) => (name in H.SIK_JOINT_TO_MEDIAPIPE ? { x: H.SIK_JOINT_TO_MEDIAPIPE[name], y: 0, z: 0 } : { x: 99, y: 99, z: 99 });
  const pts = H.sikToLandmarks(pos);
  assert.deepEqual(pts.map((p) => p[0]), [...Array(21).keys()]);
  assert.equal(H.sikToLandmarks((n) => (n === "indexTip" ? null : { x: 0, y: 0, z: 0 })), null);
});
