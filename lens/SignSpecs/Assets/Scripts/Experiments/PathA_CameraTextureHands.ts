/**
 * Path A feasibility test: native 3D Hand Tracking on the camera texture, to track the OTHER
 * person's hands (not the wearer's).
 *
 * Basis: Lens Studio 5.23 release notes, "Custom Texture Tracking for Hands — 3D Hand Tracking and
 * Hand Mesh can now track on custom textures such as a Media Picker texture, dual camera, or
 * embedded video." (lensstudio.com/download/v5-23-0). Whether the live Specs camera texture is
 * accepted as that input is exactly what this test finds out.
 *
 * Setup (Lens Studio 5.23+ project for SPECS):
 *  1. Add a "Hand Tracking 3D" object (Object Tracking 3D with a hand asset).
 *  2. In its tracking component, set the input texture to a camera texture. Easiest: this script
 *     requests one (requestCamera) and you also try assigning the Device Camera Texture asset.
 *  3. Create 21 joint attachment objects under the tracker (the hand template's joint children)
 *     and drag them into `joints` in MediaPipe order (0 wrist … 20 pinky tip, docs/normalization.md).
 *  4. Have a second person stand ~1 m in front of you, palm towards you, and run on device.
 *
 * Pass: `isTracking` turns true for THEIR hand and the logged letter guess follows their handshape.
 * The joints are also sent to the server as `hand` messages (if a TranslateClient is assigned),
 * which skips the frame upload entirely (much less Wi-Fi traffic than Path C).
 */
import { TranslateClient } from "../TranslateClient";
import { TemplateMatcher } from "../TemplateMatcher";
import { Vec3 } from "../Normalize";

@component
export class PathA_CameraTextureHands extends BaseScriptComponent {
  @input
  @hint("ObjectTracking3D component of the hand tracker")
  tracker: ObjectTracking3D;

  @input
  @hint("21 joint objects in MediaPipe order")
  joints: SceneObject[];

  @input
  trackedHandIsLeft: boolean = false;

  @input
  @allowUndefined
  client: TranslateClient;

  @input
  @hint("Paste shared/templates_draft.json here (whole file)")
  templatesJson: string = "";

  @input
  @allowUndefined
  debugText: Text;

  private matcher: TemplateMatcher | null = null;
  private lastLog = 0;

  onAwake(): void {
    if (this.templatesJson) {
      try {
        this.matcher = new TemplateMatcher(JSON.parse(this.templatesJson).letters);
      } catch (e) {
        print("PathA: bad templatesJson " + e);
      }
    }
    this.createEvent("UpdateEvent").bind(() => this.tick());
  }

  private tick(): void {
    const tracking = this.tracker ? this.tracker.isTracking() : false;
    let line = "PathA tracking=" + tracking;
    if (tracking && this.joints && this.joints.length === 21) {
      const pts: Vec3[] = this.joints.map((o) => {
        const p = o.getTransform().getWorldPosition();
        return [p.x, -p.y, -p.z] as Vec3; // world → image-like axes (see Normalize.handAxes)
      });
      if (this.client && this.client.isReady) this.client.sendHand(pts, this.trackedHandIsLeft, getTime() * 1000);
      if (this.matcher) {
        const m = this.matcher.match(pts, this.trackedHandIsLeft);
        if (m) line += " guess=" + m.letter + " " + Math.round(m.confidence * 100) + "%";
      }
    }
    if (this.debugText) this.debugText.text = line;
    if (getTime() - this.lastLog > 1) {
      this.lastLog = getTime();
      print(line);
    }
  }
}
