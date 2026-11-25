// Checks on the Lens Studio project in lens/SignSpecs/ (no Lens Studio needed).
// 1. lens/Scripts/ (tested source) and lens/SignSpecs/Assets/Scripts/ (what Lens Studio compiles) stay identical.
// 2. The scene never carries a real server address or shared token. Those are typed in the Inspector on the
//    PC for testing and must not be committed (AGENTS.md privacy rules).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";

const lens = fileURLToPath(new URL("..", import.meta.url));
const src = join(lens, "Scripts");
const proj = join(lens, "SignSpecs", "Assets", "Scripts");

function tsFiles(dir) {
  const out = [];
  for (const n of readdirSync(dir)) {
    const p = join(dir, n);
    if (statSync(p).isDirectory()) out.push(...tsFiles(p));
    else if (n.endsWith(".ts")) out.push(p);
  }
  return out;
}

test("Lens project scripts match lens/Scripts", () => {
  const a = tsFiles(src).map((p) => relative(src, p)).sort();
  const b = tsFiles(proj).map((p) => relative(proj, p)).sort();
  assert.deepEqual(b, a, "same script list (copy lens/Scripts into lens/SignSpecs/Assets/Scripts)");
  for (const f of a) {
    assert.equal(readFileSync(join(proj, f), "utf8"), readFileSync(join(src, f), "utf8"), `${f} differs`);
  }
});

test("scene has no server address or shared token", () => {
  const scene = readFileSync(join(lens, "SignSpecs", "Assets", "Scene.scene"), "utf8");
  assert.doesNotMatch(scene, /\bwss?:\/\/(?!PC_LAN_IP)[^\s"']+/, "a real ws:// URL is saved in Scene.scene");
  assert.doesNotMatch(scene, /\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b/, "an IP address is saved in Scene.scene");
  assert.doesNotMatch(scene, /sharedToken:\s*"[^"]+"/, "a shared token is saved in Scene.scene");
});
