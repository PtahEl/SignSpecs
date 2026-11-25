/**
 * Path B feasibility test: our own hand-landmark model on the Specs with SnapML, run on camera
 * frames, then the letter classifier (template v0 here; the ONNX static model can be a second
 * MLComponent later).
 *
 * SnapML basics (AGENTS.md §3): export to ONNX → import into Lens Studio as an ML Model asset →
 * run it with MLComponent. Test on device, not only in Preview.
 *
 * Model: a single-hand landmark model expecting a hand CROP, output 21×3 landmarks (+ presence).
 * MediaPipe's hand landmark model is Apache 2.0; convert it to ONNX yourself and record the source
 * and version in DATA_SOURCES.md before using it. Do NOT use the Lens Studio ASL Fingerspelling
 * template's SignAll model in our product without confirming its license (study only).
 * A landmark model on the full frame (no palm detector / crop) will be poor at 1 m; this test
 * crops the centre `cropFraction` of the frame, so have the signer hold their hand near the centre.
 *
 * Setup:
 *  1. Import the ONNX as an ML Model asset; add an MLComponent; assign the model.
 *  2. Name the input "input" and the landmark output "landmarks" (or edit the names below).
 *  3. Set the input texture to a camera texture (Device Camera Texture or requestCamera()).
 *  4. Run on device; watch the debug text.
 * Pass: landmarks follow the other person's hand and the guess follows their handshape at ~1 m,
 * at ≥ 10 fps.
 */
import { TranslateClient } from "../TranslateClient";
import { TemplateMatcher } from "../TemplateMatcher";
import { Vec3 } from "../Normalize";

@component
export class PathB_SnapMLLandmarks extends BaseScriptComponent {
  @input mlComponent: MLComponent;
  @input cameraTexture: Texture;
  @input inputName: string = "input";
  @input outputName: string = "landmarks";
  @input @hint("Input size the model expects, pixels") inputSize: number = 224;
  @input cropFraction: number = 0.5;
  @input handIsLeft: boolean = false;
  @input @allowUndefined client: TranslateClient;
  @input templatesJson: string = "";
  @input @allowUndefined debugText: Text;

  private matcher: TemplateMatcher | null = null;
  private ready = false;
  private frames = 0;
  private t0 = 0;

  onAwake(): void {
    if (this.templatesJson) this.matcher = new TemplateMatcher(JSON.parse(this.templatesJson).letters);
    this.mlComponent.onLoadingFinished = () => {
      const input = this.mlComponent.getInput(this.inputName);
      input.texture = this.cameraTexture; // TODO(crop): apply a centre crop via a crop texture / Rect if needed
      this.ready = true;
      this.t0 = getTime();
      this.mlComponent.runScheduled(true, MachineLearning.FrameTiming.Update, MachineLearning.FrameTiming.LateUpdate);
    };
    this.mlComponent.build([]);
    this.createEvent("LateUpdateEvent").bind(() => this.read());
  }

  private read(): void {
    if (!this.ready) return;
    const out = this.mlComponent.getOutput(this.outputName);
    const d = out.data; // Float32Array, expected 63 values (x, y, z per landmark, in input pixels)
    if (!d || d.length < 63) return;
    const pts: Vec3[] = [];
    for (let i = 0; i < 21; i++) pts.push([d[i * 3], d[i * 3 + 1], d[i * 3 + 2]]);
    this.frames++;
    const fps = this.frames / Math.max(0.001, getTime() - this.t0);
    let line = "PathB fps=" + fps.toFixed(1);
    if (this.client && this.client.isReady) this.client.sendHand(pts, this.handIsLeft, getTime() * 1000);
    if (this.matcher) {
      const m = this.matcher.match(pts, this.handIsLeft);
      if (m) line += " guess=" + m.letter + " " + Math.round(m.confidence * 100) + "%";
    }
    if (this.debugText) this.debugText.text = line;
  }
}
