/**
 * Live mode without the PC: reads the WEARER's own fingerspelling with Specs hand tracking and the
 * same letter templates Teaching uses, shows it as subtitles and speaks each finished word aloud
 * (Bella for the 25 listed words, TTS for anything else). So a Deaf wearer can fingerspell and
 * the glasses voice it for a hearing person. It cannot read another person's hands: Specs hand
 * tracking follows the wearer only. That still needs the PC server (camera → RTX).
 *
 * Runs while Live is on and the server isn't connected.
 */
import { IK } from "InteractionKit.lspkg/IK";
import { sikToLandmarks } from "./HandPose";
import { Speller } from "./Speller";
import { SubtitleOverlay } from "./SubtitleOverlay";
import { TemplateMatcher, worldToImageAxes } from "./TemplateMatcher";
import { LETTER_TEMPLATES } from "./Templates";
import { TranslateClient } from "./TranslateClient";

@component
export class OnDeviceSpeller extends BaseScriptComponent {
  @input @allowUndefined overlay: SubtitleOverlay;
  @input @allowUndefined @hint("If set, the on-device reader pauses while this client is connected") client: TranslateClient;

  public active = false;
  /** true while the on-device reader is the one producing subtitles */
  public running = false;
  public onRunningChanged: (running: boolean) => void = () => {};

  private matcher = new TemplateMatcher(LETTER_TEMPLATES);
  private speller = new Speller();

  onAwake(): void {
    this.createEvent("UpdateEvent").bind(() => this.tick());
  }

  setActive(on: boolean): void {
    this.active = on;
    this.speller.reset();
    if (!on) this.setRunning(false);
  }

  private setRunning(r: boolean): void {
    if (r === this.running) return;
    this.running = r;
    this.onRunningChanged(r);
  }

  private tick(): void {
    if (!this.active || !this.overlay) return;
    const serverUp = !!(this.client && this.client.isReady);
    this.setRunning(!serverUp);
    if (serverUp) return;
    let letter: string | null = null;
    let conf = 0;
    for (const side of ["right", "left"]) {
      const hand: any = IK.HandInputData.getHand(side as any);
      if (!hand || !hand.isTracked()) continue;
      const pts = sikToLandmarks((n) => (hand[n] ? hand[n].position : null));
      if (!pts) continue;
      const m = this.matcher.match(worldToImageAxes(pts), side === "left");
      if (m && m.confidence > conf) {
        letter = m.letter;
        conf = m.confidence;
      }
    }
    for (const e of this.speller.feed(letter, conf, getTime())) this.overlay.handleEvent(e);
  }
}
