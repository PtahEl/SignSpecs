/**
 * Teach mode, Guide Hands (skeleton). Scores the wearer's hand against a target letter and lights
 * per-finger highlights: green = right, red = adjust, with a hint ("bend your index finger more").
 *
 * Status: per-finger scoring + hint text work from the draft templates (TemplateMatcher).
 * TODO(next): the glowing target pose drawn over the wearer's hand needs target joint positions;
 * build them with ml/build_templates.py from recorded takes, then place guide joints with
 * denormalize() below (target normalized points → the wearer's current palm frame).
 * All targets need the Deaf ASL advisor's review before launch.
 */
import { IK } from "InteractionKit.lspkg/IK";
import { sikToLandmarks } from "./HandPose";
import { FINGER_NAMES, Vec3 } from "./Normalize";
import { Match, TemplateMatcher, worldToImageAxes } from "./TemplateMatcher";
import { LETTER_TEMPLATES } from "./Templates";

@component
export class GuideHands extends BaseScriptComponent {
  @input handedness: string = "right";
  @input targetLetter: string = "B";
  @input @hint("Optional: paste a templates JSON to override the built-in draft templates") templatesJson: string = "";
  @input @allowUndefined @hint("5 highlight objects, thumb → pinky, each with a RenderMeshVisual") fingerHighlights: SceneObject[];
  @input @allowUndefined hintText: Text;
  @input @hint("Held this long at ≥ passConfidence counts as correct") holdSeconds: number = 1.0;
  @input passConfidence: number = 0.7;

  public onCorrect: (letter: string) => void = () => {};
  /** Current correction hint ("" when the shape is right); used by TeachVoice. */
  public onHint: (hint: string) => void = () => {};
  /** Scores only while active (Teaching mode on and a letter is being practised). */
  public active = false;
  /** 0..1 while the right shape is held; 1 = counted as correct. */
  public holdProgress = 0;

  private matcher: TemplateMatcher | null = null;
  private goodSince = -1;
  private green = new vec4(0.3, 1, 0.5, 1);
  private red = new vec4(1, 0.35, 0.3, 1);

  onAwake(): void {
    this.createEvent("UpdateEvent").bind(() => this.tick());
  }

  setTarget(letter: string): void {
    this.targetLetter = letter;
    this.goodSince = -1;
    this.holdProgress = 0;
  }

  private tick(): void {
    if (!this.active) return;
    if (!this.matcher) this.matcher = new TemplateMatcher(this.templatesJson ? JSON.parse(this.templatesJson).letters : LETTER_TEMPLATES);
    const hand: any = IK.HandInputData.getHand(this.handedness as any);
    if (!hand || !hand.isTracked()) {
      if (this.hintText) this.hintText.text = "Show your " + this.handedness + " hand";
      return;
    }
    const pts = sikToLandmarks((n) => (hand[n] ? hand[n].position : null));
    if (!pts) return;
    const m = this.matcher.scoreAgainst(worldToImageAxes(pts), this.handedness === "left", this.targetLetter);
    if (!m) return;
    this.show(m);
    if (m.confidence >= this.passConfidence) {
      if (this.goodSince < 0) this.goodSince = getTime();
      this.holdProgress = Math.min(1, (getTime() - this.goodSince) / this.holdSeconds);
      if (getTime() - this.goodSince >= this.holdSeconds) {
        this.goodSince = -1;
        this.onCorrect(this.targetLetter);
      }
    } else {
      this.goodSince = -1;
      this.holdProgress = 0;
    }
  }

  private show(m: Match): void {
    const off: { [f: string]: boolean } = {};
    for (const h of m.hints) off[h.finger] = true;
    if (this.fingerHighlights) {
      for (let i = 0; i < 5 && i < this.fingerHighlights.length; i++) {
        const vis = this.fingerHighlights[i].getComponent("Component.RenderMeshVisual") as RenderMeshVisual;
        if (vis && vis.mainPass) vis.mainPass.baseColor = off[FINGER_NAMES[i]] ? this.red : this.green;
      }
    }
    this.onHint(m.hints.length ? m.hints[0].message : "");
    if (this.hintText) {
      this.hintText.text = m.hints.length ? m.hints[0].message : this.targetLetter + " ✓ hold it " + "●".repeat(Math.round(this.holdProgress * 5)) + "○".repeat(5 - Math.round(this.holdProgress * 5));
    }
  }
}

/** Target normalized points → world, in the wearer's current palm frame (origin, scale, axes). */
export function denormalize(target: Vec3[], origin: Vec3, scale: number, axes: { x: Vec3; y: Vec3; z: Vec3 }): Vec3[] {
  return target.map((q) => [
    origin[0] + scale * (q[0] * axes.x[0] + q[1] * axes.y[0] + q[2] * axes.z[0]),
    origin[1] + scale * (q[0] * axes.x[1] + q[1] * axes.y[1] + q[2] * axes.z[1]),
    origin[2] + scale * (q[0] * axes.x[2] + q[1] * axes.y[2] + q[2] * axes.z[2]),
  ] as Vec3);
}
