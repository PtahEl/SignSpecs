/**
 * Hand normalization — TypeScript port of ml/normalize.py.
 * Spec: docs/normalization.md. Must match the Python reference to 1e-5
 * (checked by lens/tests/parity.test.mjs against shared/fixtures/normalization_cases.json).
 *
 * Pure TypeScript: no Lens Studio globals, so it runs both in the Lens and in Node tests.
 */

export const NORMALIZATION_VERSION = 1;
export const NUM_POINTS = 21;
export const FEATURE_DIM = 63;
export const ANGLE_DIM = 23;
const EPS = 1e-6;

const WRIST = 0;
const INDEX_MCP = 5;
const MIDDLE_MCP = 9;
const PINKY_MCP = 17;

export type Vec3 = [number, number, number];

export const FINGER_NAMES = ["thumb", "index", "middle", "ring", "pinky"] as const;
export type FingerName = (typeof FINGER_NAMES)[number];

const FINGER_CHAINS: number[][] = [
  [0, 1, 2, 3, 4],
  [0, 5, 6, 7, 8],
  [0, 9, 10, 11, 12],
  [0, 13, 14, 15, 16],
  [0, 17, 18, 19, 20],
];
const SPREAD_PAIRS: [number, number, number, number][] = [
  [5, 6, 9, 10],
  [9, 10, 13, 14],
  [13, 14, 17, 18],
];

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function norm(a: Vec3): number {
  return Math.sqrt(dot(a, a));
}
function scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}
function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

/** 21 points → 21 canonical hand-local points, or null if the frame is degenerate. */
export function normalizeHand(points: Vec3[], isLeft: boolean): Vec3[] | null {
  if (points.length !== NUM_POINTS) return null;
  let p: Vec3[] = [];
  for (const q of points) {
    if (!isFinite(q[0]) || !isFinite(q[1]) || !isFinite(q[2])) return null;
    p.push([isLeft ? -q[0] : q[0], q[1], q[2]]);
  }
  const w = p[WRIST];
  p = p.map((q) => sub(q, w));
  const s = norm(p[MIDDLE_MCP]);
  if (s < EPS) return null;
  p = p.map((q) => scale(q, 1 / s));
  const y = scale(p[MIDDLE_MCP], 1 / norm(p[MIDDLE_MCP]));
  const a = sub(p[INDEX_MCP], p[PINKY_MCP]);
  let x = sub(a, scale(y, dot(a, y)));
  const nx = norm(x);
  if (nx < EPS) return null;
  x = scale(x, 1 / nx);
  const z = cross(x, y);
  return p.map((q) => [dot(q, x), dot(q, y), dot(q, z)] as Vec3);
}

/**
 * Orientation features (6 floats): canonical y axis and palm normal z, in the input frame
 * after left→right mirroring. Convention: image axes (x right, y down, z away from camera).
 * Lens world space is y-up, so negate y and z of world points before calling this
 * (see docs/normalization.md "Orientation features").
 */
export function handAxes(points: Vec3[], isLeft: boolean): number[] | null {
  if (points.length !== NUM_POINTS) return null;
  const p: Vec3[] = [];
  for (const q of points) {
    if (!isFinite(q[0]) || !isFinite(q[1]) || !isFinite(q[2])) return null;
    p.push([isLeft ? -q[0] : q[0], q[1], q[2]]);
  }
  const m = sub(p[MIDDLE_MCP], p[WRIST]);
  const ny = norm(m);
  if (ny < EPS) return null;
  const y = scale(m, 1 / ny);
  const a = sub(sub(p[INDEX_MCP], p[WRIST]), sub(p[PINKY_MCP], p[WRIST]));
  let x = sub(a, scale(y, dot(a, y)));
  const nx = norm(x);
  if (nx < EPS) return null;
  x = scale(x, 1 / nx);
  const z = cross(x, y);
  return [y[0], y[1], y[2], z[0], z[1], z[2]];
}

/** Static-letter model input: 63 normalized coords + 6 orientation floats. */
export function staticFeatures(points: Vec3[], isLeft: boolean): number[] | null {
  const f = normalizeFlat(points, isLeft);
  const ax = handAxes(points, isLeft);
  return f && ax ? f.concat(ax) : null;
}
export const STATIC_DIM = FEATURE_DIM + 6;

/** Flattened 63-float feature vector (row-major), or null. */
export function normalizeFlat(points: Vec3[], isLeft: boolean): number[] | null {
  const q = normalizeHand(points, isLeft);
  if (!q) return null;
  const out: number[] = [];
  for (const v of q) out.push(v[0], v[1], v[2]);
  return out;
}

function angle(u: Vec3, v: Vec3): number {
  const nu = norm(u);
  const nv = norm(v);
  if (nu < EPS || nv < EPS) return 0;
  const c = dot(u, v) / (nu * nv);
  return Math.acos(Math.max(-1, Math.min(1, c)));
}

/** 15 flexion angles (radians), 3 per finger, thumb → pinky, proximal → distal. */
export function flexionAngles(q: Vec3[]): number[] {
  const out: number[] = [];
  for (const chain of FINGER_CHAINS) {
    for (let k = 1; k < 4; k++) {
      const i = chain[k - 1];
      const j = chain[k];
      const l = chain[k + 1];
      out.push(angle(sub(q[j], q[i]), sub(q[l], q[j])));
    }
  }
  return out;
}

/** 5 curls in [0, 1] (0 straight, 1 fully bent), thumb → pinky. */
export function fingerCurls(flex: number[]): number[] {
  const out: number[] = [];
  for (let f = 0; f < 5; f++) {
    const m = (flex[f * 3] + flex[f * 3 + 1] + flex[f * 3 + 2]) / 3;
    out.push(Math.max(0, Math.min(1, m / (Math.PI / 2))));
  }
  return out;
}

/** 3 spreads (radians) between adjacent fingers' proximal bones, in the palm plane. */
export function fingerSpreads(q: Vec3[]): number[] {
  return SPREAD_PAIRS.map(([a0, a1, b0, b1]) => {
    const u = sub(q[a1], q[a0]);
    const v = sub(q[b1], q[b0]);
    return angle([u[0], u[1], 0], [v[0], v[1], 0]);
  });
}

/** 23 floats: 15 flexions, 5 curls, 3 spreads. Input: normalized points. */
export function angleFeatures(q: Vec3[]): number[] {
  const flex = flexionAngles(q);
  return flex.concat(fingerCurls(flex), fingerSpreads(q));
}
