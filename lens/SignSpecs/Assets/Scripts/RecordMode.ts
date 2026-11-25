/**
 * Debug "record mode": captures the WEARER's own hand joints (SIK) as normalized sequences for
 * first-person fine-tuning (AGENTS.md §5). Consenting signers only. Joints only: no camera, no
 * video, nothing about anyone else.
 *
 * Output: printed to the Lens Studio Logger as JSON lines tagged [RECORD], one per take:
 *   {"label":"B","is_left":false,"fps":30,"frames":[[63 floats], …],"axes":[[6 floats], …]}
 * Copy them into data/recorded/*.jsonl on the PC (git-ignored) and convert with
 * `python -m ml.recorded_to_shards` (TODO: write once the first takes exist).
 *
 * SIK: IK.HandInputData.getHand("left" | "right") → TrackedHand; keypoints like hand.indexTip.position.
 * Package in Lens Studio 5.25 for SPECS: InteractionKit.lspkg (import from "InteractionKit.lspkg/IK").
 */
import { IK } from "InteractionKit.lspkg/IK";
import { sikToLandmarks } from "./HandPose";
import { handAxes, normalizeFlat } from "./Normalize";
import { worldToImageAxes } from "./TemplateMatcher";

@component
export class RecordMode extends BaseScriptComponent {
  @input handedness: string = "right";
  @input @hint("Letter or sign id being recorded") label: string = "A";
  @input maxSeconds: number = 3;
  @input @allowUndefined debugText: Text;

  private recording = false;
  private frames: number[][] = [];
  private axes: number[][] = [];
  private start = 0;

  onAwake(): void {
    this.createEvent("UpdateEvent").bind(() => this.tick());
  }

  /** Call from a SIK button. */
  toggle(): void {
    if (this.recording) this.finish();
    else {
      this.recording = true;
      this.frames = [];
      this.axes = [];
      this.start = getTime();
    }
  }

  private tick(): void {
    if (!this.recording) return;
    const hand: any = IK.HandInputData.getHand(this.handedness as any);
    if (hand && hand.isTracked()) {
      const pts = sikToLandmarks((name) => (hand[name] ? hand[name].position : null));
      if (pts) {
        const isLeft = this.handedness === "left";
        const img = worldToImageAxes(pts);
        const f = normalizeFlat(img, isLeft);
        const a = handAxes(img, isLeft);
        if (f && a) {
          this.frames.push(f.map((v) => Math.round(v * 1e4) / 1e4));
          this.axes.push(a.map((v) => Math.round(v * 1e4) / 1e4));
        }
      }
    }
    if (this.debugText) this.debugText.text = "REC " + this.label + " " + this.frames.length;
    if (getTime() - this.start >= this.maxSeconds) this.finish();
  }

  private finish(): void {
    this.recording = false;
    const take = { label: this.label, is_left: this.handedness === "left", fps: 30, frames: this.frames, axes: this.axes };
    print("[RECORD] " + JSON.stringify(take));
    if (this.debugText) this.debugText.text = "saved " + this.frames.length + " frames of " + this.label;
  }
}
