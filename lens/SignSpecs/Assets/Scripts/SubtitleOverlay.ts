/**
 * Shows Translate-mode subtitles anchored above the person signing, SubSpecs-style:
 * words build one at a time, the word being fingerspelled is highlighted, a confidence meter
 * follows the latest result, and unclear signing shows "not recognized" instead of a guess.
 *
 * Placement: the server returns the signer's head-top position in the camera image (normalized
 * 0..1). We turn that into a direction from the wearer's head using the camera's field of view,
 * place the subtitle `distanceCm` along it, lift it `liftCm`, and face it to the wearer.
 * If your SubSpecs caption prefab already does billboarding/anchoring, assign its Text here.
 *
 * Coverage line shown under the subtitle: "Fingerspelling A–Z + 25 signs" (never "ASL translation").
 */
import { SubtitleModel, SubtitleView, ServerEvent, ServerFrame } from "./SubtitleModel";

@component
export class SubtitleOverlay extends BaseScriptComponent {
  @input
  @allowUndefined
  @hint("Scene object that holds the subtitle (moved to sit above the signer)")
  anchorRoot: SceneObject;

  @input
  @allowUndefined
  subtitleText: Text;

  @input
  @allowUndefined
  @hint("Small text under the subtitle: confidence meter + status")
  confidenceText: Text;

  @input
  @allowUndefined
  @hint("The wearer's camera (Camera object in the scene)")
  headCamera: SceneObject;

  @input
  @hint("Approximate horizontal field of view of the RGB camera, degrees. Calibrate on device.")
  cameraHFovDeg: number = 64;

  @input
  cameraAspect: number = 1.333;

  @input
  @hint("Assumed distance to the signer (the brief targets 0.5–1.5 m)")
  distanceCm: number = 100;

  @input
  liftCm: number = 12;

  @input
  confidenceThreshold: number = 0.6;

  @input
  coverageLabel: string = "Fingerspelling A–Z + 25 signs";

  public model: SubtitleModel;

  private highColor = new vec4(1, 1, 1, 1);
  private mediumColor = new vec4(1, 0.9, 0.55, 1);
  private lowColor = new vec4(0.7, 0.7, 0.7, 1);

  onAwake(): void {
    this.model = new SubtitleModel(this.confidenceThreshold);
    this.createEvent("UpdateEvent").bind(() => this.render());
  }

  handleEvent(e: ServerEvent): void {
    this.model.applyEvent(e, getTime());
  }

  handleFrame(f: ServerFrame): void {
    this.model.applyFrame(f, getTime());
  }

  clear(): void {
    this.model.clear();
  }

  setVisible(on: boolean): void {
    if (this.anchorRoot) this.anchorRoot.enabled = on;
  }

  private render(): void {
    if (!this.model || !this.anchorRoot || !this.anchorRoot.enabled) return;
    const v = this.model.view(getTime());
    this.renderText(v);
    this.place(v);
  }

  private renderText(v: SubtitleView): void {
    if (this.subtitleText) {
      // partial word shown in brackets while it is being spelled: "MY NAME [AN"
      const parts = [];
      if (v.line) parts.push(v.line);
      if (v.partial) parts.push("[" + v.partial + "…]");
      if (v.status) parts.push("(" + v.status + ")");
      this.subtitleText.text = parts.length ? parts.join(" ") : "…";
      const c = v.level === "high" ? this.highColor : v.level === "medium" ? this.mediumColor : this.lowColor;
      this.subtitleText.textFill.color = c;
    }
    if (this.confidenceText) {
      const pct = Math.round(v.confidence * 100);
      this.confidenceText.text = (v.confidence > 0 ? v.meter + " " + pct + "%  ·  " : "") + this.coverageLabel;
    }
  }

  private place(v: SubtitleView): void {
    if (!this.headCamera) return;
    const head = this.headCamera.getTransform();
    const u = v.anchor ? v.anchor[0] : 0.5;
    const w = v.anchor ? v.anchor[1] : 0.35;
    const hf = (this.cameraHFovDeg * Math.PI) / 180;
    const vf = 2 * Math.atan(Math.tan(hf / 2) / this.cameraAspect);
    const yaw = (u - 0.5) * hf;          // + right
    const pitch = (0.5 - w) * vf;        // + up (image y grows downwards)
    // direction in head space: forward is -Z in Lens Studio
    const dir = new vec3(Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch));
    const local = dir.uniformScale(this.distanceCm).add(new vec3(0, this.liftCm, 0));
    const world = head.getWorldTransform().multiplyPoint(local);
    const t = this.anchorRoot.getTransform();
    t.setWorldPosition(world);
    // face the wearer
    const toHead = head.getWorldPosition().sub(world).normalize();
    t.setWorldRotation(quat.lookAt(toHead.uniformScale(-1), vec3.up()));
  }
}
