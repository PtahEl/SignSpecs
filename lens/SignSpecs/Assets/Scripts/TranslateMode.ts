/**
 * Translate mode controller: wires camera → server → subtitles, the active indicator and
 * speak-aloud. Call toggle() from a SIK button (or set startActive for a quick device test).
 *
 *   CameraStreamer ──JPEG──▶ TranslateClient ──ws──▶ RTX server
 *   SubtitleOverlay ◀──events/frames── TranslateClient
 *   SpeakAloud ◀── finished words (SubtitleModel.spokenQueue)
 *
 * Coverage: fingerspelling A–Z plus 25 listed signs (shared/vocabulary.json). Not general ASL.
 */
import { CameraStreamer } from "./CameraStreamer";
import { SpeakAloud } from "./SpeakAloud";
import { SubtitleOverlay } from "./SubtitleOverlay";
import { TranslateClient } from "./TranslateClient";
import { TranslateIndicator } from "./TranslateIndicator";

@component
export class TranslateMode extends BaseScriptComponent {
  @input client: TranslateClient;
  @input camera: CameraStreamer;
  @input overlay: SubtitleOverlay;
  @input indicator: TranslateIndicator;
  @input @allowUndefined speakAloud: SpeakAloud;

  @input
  @hint("Start Translate mode as soon as the Lens opens (handy for the first device test)")
  startActive: boolean = false;

  @input
  @allowUndefined
  @hint("Optional debug text for connection / camera status")
  statusText: Text;

  private active = false;

  onAwake(): void {
    this.createEvent("OnStartEvent").bind(() => this.init());
  }

  private init(): void {
    this.client.onEvent = (e) => this.overlay.handleEvent(e);
    this.client.onFrame = (f) => this.overlay.handleFrame(f);
    this.client.onStatus = (s) => this.status("server: " + s);
    this.camera.onStatus = (s) => this.status(s);
    if (this.speakAloud) this.speakAloud.bind(this.overlay.model);
    this.overlay.setVisible(false);
    this.indicator.setActive(false);
    if (this.startActive) this.setActive(true);
  }

  toggle(): void {
    this.setActive(!this.active);
  }

  toggleSpeakAloud(): void {
    if (this.speakAloud) this.status("speak aloud " + (this.speakAloud.toggle() ? "on" : "off"));
  }

  clearSubtitles(): void {
    this.overlay.clear();
    this.client.resetLine();
  }

  setActive(on: boolean): void {
    this.active = on;
    // indicator first, so the camera never runs without it
    this.indicator.setActive(on);
    this.overlay.setVisible(on);
    if (on) {
      this.client.connect();
      this.camera.start();
    } else {
      this.camera.stop();
      this.client.disconnect();
      this.overlay.clear();
    }
  }

  private status(s: string): void {
    print("[SignSpecs] " + s);
    if (this.statusText) this.statusText.text = s;
  }
}
