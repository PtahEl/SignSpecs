/**
 * Teaching mode: poses the 3D guide hand (WebXR "generic-hand" right.glb, MIT, see
 * lens/SignSpecs/Assets/Models/GuideHand/LICENSE.md) into a letter's target handshape.
 *
 * The model's 25 joints are flat siblings (children of one Armature node), so all the math runs in
 * that parent's local space and the hand can move or scale freely. The joints are named like the WebXR / OpenXR hand joints
 * ("index-finger-phalanx-proximal", ...), and each joint gets a position AND rotation.
 * For each finger we bend every joint about one axis (finger direction × palm normal) by
 * curl × a per-joint angle, and walk the rest-pose bone segments forward (simple FK).
 * The same math produced the preview video (SignSpecs-teaching/teaching-mode-preview-3d-hand.mp4).
 *
 * Curls come from shared/templates_draft.json (draft, NOT advisor-reviewed): 0 straight .. 1 bent,
 * order thumb, index, middle, ring, pinky.
 */

import { LETTER_TEMPLATES } from "./Templates";

const FINGERS = ["thumb", "index-finger", "middle-finger", "ring-finger", "pinky-finger"];
const CHAINS: { [f: string]: string[] } = {
  thumb: ["thumb-metacarpal", "thumb-phalanx-proximal", "thumb-phalanx-distal", "thumb-tip"],
};
for (const f of FINGERS.slice(1)) {
  CHAINS[f] = [f + "-phalanx-proximal", f + "-phalanx-intermediate", f + "-phalanx-distal", f + "-tip"];
}
const THUMB_ANGLES = [0.9, 0.5, 0.5]; // radians at curl = 1, per joint
const FINGER_ANGLES = [1.45, 1.6, 1.1];

interface Rest {
  obj: SceneObject;
  pos: vec3;
  rot: quat;
}

@component
export class GuideHandRig extends BaseScriptComponent {
  @input @allowUndefined @hint("Root of the imported right.glb (the joints are found by name under it)") handRoot: SceneObject;
  @input @hint("RenderMeshVisual of the hand mesh, for the glow colour") @allowUndefined handMesh: RenderMeshVisual;
  @input @hint("Optional: paste a templates JSON to override the built-in draft templates") templatesJson: string = "";
  @input @widget(new ColorWidget()) @hint("Iridescent purple: shimmers between these two") guideColorA: vec4 = new vec4(0.42, 0.2, 1.0, 0.92);
  @input @widget(new ColorWidget()) guideColorB: vec4 = new vec4(0.62, 0.22, 0.95, 0.92);
  @input @hint("Shimmer cycles per second (0 = solid colour)") shimmerSpeed: number = 0.35;

  private rest: { [name: string]: Rest } = {};
  private letters: { [k: string]: { curls: number[] } } = {};

  onAwake(): void {
    this.createEvent("UpdateEvent").bind(() => this.shimmer());
  }

  /** Cheap iridescence that works with any material: slowly sweep the base colour between A and B.
   *  For a stronger effect, give the hand a Fresnel / iridescent graph material in Lens Studio. */
  private shimmer(): void {
    if (!this.handMesh || !this.handMesh.mainPass || !this.handRoot || !this.handRoot.enabled) return;
    const u = 0.5 + 0.5 * Math.sin(getTime() * Math.PI * 2 * this.shimmerSpeed);
    const a = this.guideColorA, b = this.guideColorB;
    this.handMesh.mainPass.baseColor = new vec4(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u, a.z + (b.z - a.z) * u, a.w + (b.w - a.w) * u);
  }

  /** Show the target handshape for a letter (no-op for letters without a template, e.g. J, Z). */
  /** Set the hand (and mesh) after creation, e.g. from SignSpecsApp. */
  setHand(root: SceneObject, mesh: RenderMeshVisual | null): void {
    this.handRoot = root;
    if (mesh) this.handMesh = mesh;
    this.rest = {};
  }

  private ensure(): void {
    if (Object.keys(this.letters).length === 0) this.letters = this.templatesJson ? JSON.parse(this.templatesJson).letters || {} : (LETTER_TEMPLATES as any);
    if (!this.rest["wrist"] && this.handRoot) this.collect(this.handRoot);
  }

  showLetter(letter: string): boolean {
    this.ensure();
    const t = this.letters[letter];
    if (!t) return false;
    this.pose(t.curls);
    return true;
  }

  setVisible(on: boolean): void {
    if (this.handRoot) this.handRoot.enabled = on;
  }

  pose(curls: number[]): void {
    const r = this.rest;
    if (!r["wrist"]) return;
    // reset to rest pose
    for (const n in r) {
      const t = r[n].obj.getTransform();
      t.setLocalPosition(r[n].pos);
      t.setLocalRotation(r[n].rot);
    }
    const wrist = r["wrist"].pos;
    const im = r["index-finger-phalanx-proximal"].pos;
    const pm = r["pinky-finger-phalanx-proximal"].pos;
    const normal = im.sub(wrist).cross(pm.sub(wrist)).normalize();

    for (let i = 0; i < 5; i++) {
      const chain = CHAINS[FINGERS[i]];
      if (!chain.every((n) => r[n])) continue;
      const angles = i === 0 ? THUMB_ANGLES : FINGER_ANGLES;
      const dir = r[chain[1]].pos.sub(r[chain[0]].pos).normalize();
      const axis = dir.cross(normal).normalize();
      let cum = 0;
      let pos = r[chain[0]].pos;
      let prev: quat = quat.quatIdentity();
      for (let j = 0; j < chain.length; j++) {
        if (j < angles.length) cum += angles[j] * curls[i];
        const q = quat.angleAxis(cum, axis);
        if (j > 0) pos = pos.add(prev.multiplyVec3(r[chain[j]].pos.sub(r[chain[j - 1]].pos)));
        const t = r[chain[j]].obj.getTransform();
        t.setLocalPosition(pos);
        t.setLocalRotation(q.multiply(r[chain[j]].rot));
        prev = q;
      }
    }
  }

  private collect(o: SceneObject): void {
    if (!o) return;
    const t = o.getTransform();
    this.rest[o.name] = { obj: o, pos: t.getLocalPosition(), rot: t.getLocalRotation() };
    for (let i = 0; i < o.getChildrenCount(); i++) this.collect(o.getChild(i));
  }
}
