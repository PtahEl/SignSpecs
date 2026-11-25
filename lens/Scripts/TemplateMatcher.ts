/**
 * Model v0: template matching on per-finger angles. TypeScript port of ml/templates.py
 * (parity-tested in lens/tests/parity.test.mjs against shared/fixtures/template_cases.json).
 *
 * Templates come from shared/templates_draft.json (draft, NOT advisor-reviewed) or a measured
 * file from ml/build_templates.py. In Lens Studio, paste the JSON into a text asset or a
 * script input and pass the parsed object's `letters` to the constructor.
 *
 * Pure TypeScript, no Lens globals.
 */
import { FINGER_NAMES, Vec3, angleFeatures, handAxes, normalizeHand } from "./Normalize";

export interface LetterTemplate {
  curls: number[]; // thumb, index, middle, ring, pinky (0 straight .. 1 bent)
  spread_rad: number;
  pointing?: "up" | "side" | "down";
}

export interface FingerHint {
  finger: string;
  delta: number;
  message: string;
}

export interface Match {
  letter: string;
  confidence: number;
  distance: number;
  hints: FingerHint[];
}

export interface HandDescription {
  curls: number[];
  spread_rad: number;
  pointing: "up" | "side" | "down";
}

const CURL_WEIGHTS = [0.6, 1.0, 1.0, 1.0, 1.0];
const SPREAD_WEIGHT = 4.0;
const POINTING_PENALTY = 0.35;
const TAU = 0.25;
const FEEDBACK_DELTA = 0.25;

export function pointingFromAxes(axes: number[]): "up" | "side" | "down" {
  const y = axes[1];
  if (y < -0.5) return "up";
  if (y > 0.5) return "down";
  return "side";
}

/**
 * points: 21 landmarks. For camera frames use image axes as-is. For Lens world-space points
 * (Teach mode), pass worldToImageAxes(points) so "pointing" uses the y-down convention.
 */
export function describe(points: Vec3[], isLeft: boolean): HandDescription | null {
  const q = normalizeHand(points, isLeft);
  const ax = handAxes(points, isLeft);
  if (!q || !ax) return null;
  const f = angleFeatures(q);
  return {
    curls: f.slice(15, 20),
    spread_rad: (f[20] + f[21] + f[22]) / 3,
    pointing: pointingFromAxes(ax),
  };
}

/** Lens world (y up, z towards viewer) → image-like axes (y down, z away). A 180° turn about x. */
export function worldToImageAxes(points: Vec3[]): Vec3[] {
  return points.map((p) => [p[0], -p[1], -p[2]] as Vec3);
}

export function distance(obs: HandDescription, tpl: LetterTemplate): number {
  let d = 0;
  for (let i = 0; i < 5; i++) d += CURL_WEIGHTS[i] * Math.pow(obs.curls[i] - tpl.curls[i], 2);
  d += SPREAD_WEIGHT * Math.pow(obs.spread_rad - tpl.spread_rad, 2);
  if (obs.pointing && tpl.pointing && obs.pointing !== tpl.pointing) d += POINTING_PENALTY;
  return d;
}

export function hints(obs: HandDescription, tpl: LetterTemplate): FingerHint[] {
  const out: FingerHint[] = [];
  for (let i = 0; i < 5; i++) {
    const delta = obs.curls[i] - tpl.curls[i];
    if (Math.abs(delta) >= FEEDBACK_DELTA) {
      const name = FINGER_NAMES[i];
      const label = name === "thumb" ? "thumb" : name + " finger";
      out.push({
        finger: name,
        delta: Math.round(delta * 1000) / 1000,
        message: delta > 0 ? "straighten your " + label : "bend your " + label + " more",
      });
    }
  }
  const sd = obs.spread_rad - tpl.spread_rad;
  if (sd > 0.15) out.push({ finger: "spread", delta: Math.round(sd * 1000) / 1000, message: "bring your fingers together" });
  else if (sd < -0.15) out.push({ finger: "spread", delta: Math.round(sd * 1000) / 1000, message: "spread your fingers apart" });
  if (obs.pointing && tpl.pointing && obs.pointing !== tpl.pointing) {
    out.push({ finger: "pointing", delta: 0, message: "point your hand " + tpl.pointing });
  }
  return out;
}

export class TemplateMatcher {
  constructor(private templates: { [letter: string]: LetterTemplate }) {}

  /** Best letter for this hand (Translate fallback, Practice Partner). */
  match(points: Vec3[], isLeft: boolean): Match | null {
    const obs = describe(points, isLeft);
    if (!obs) return null;
    let best: string | null = null;
    let bestD = Infinity;
    for (const k in this.templates) {
      const d = distance(obs, this.templates[k]);
      if (d < bestD) {
        bestD = d;
        best = k;
      }
    }
    if (best === null) return null;
    return { letter: best, confidence: Math.exp(-bestD / TAU), distance: bestD, hints: hints(obs, this.templates[best]) };
  }

  /** Teach mode: score against one target letter and say which finger is off. */
  scoreAgainst(points: Vec3[], isLeft: boolean, letter: string): Match | null {
    const obs = describe(points, isLeft);
    const tpl = this.templates[letter];
    if (!obs || !tpl) return null;
    const d = distance(obs, tpl);
    return { letter, confidence: Math.exp(-d / TAU), distance: d, hints: hints(obs, tpl) };
  }
}
