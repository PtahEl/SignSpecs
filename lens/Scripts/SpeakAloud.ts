/**
 * Optional speak-aloud toggle: voices each finished word or sign, so a hearing person who isn't
 * looking at the display still hears it.
 *
 * Uses Lens Studio's Text To Speech module asset:
 *   textToSpeechModule.synthesize(text, options, onComplete(audioTrackAsset, ...), onError(code, description))
 *   options = TextToSpeech.Options.create(); options.voiceName = TextToSpeech.VoiceNames.Sasha
 * Docs: https://docs.lensstudio.com/api/lens-scripting/TextToSpeech (namespace, SPECS: supported).
 * The synthesize() signature above is from the Lens Studio TTS guide and is NOT re-verified for
 * SPECS 5.23+; it is test item 7 in lens/README.md. TTS may need an internet connection.
 *
 * Off by default. Words are queued and spoken one at a time.
 */
import { SubtitleModel } from "./SubtitleModel";

@component
export class SpeakAloud extends BaseScriptComponent {
  @input
  @allowUndefined
  textToSpeechModule: any;

  @input
  audio: AudioComponent;

  @input
  enabledAtStart: boolean = false;

  public enabled = false;
  private model: SubtitleModel | null = null;
  private busy = false;

  onAwake(): void {
    this.enabled = this.enabledAtStart;
    this.createEvent("UpdateEvent").bind(() => this.tick());
  }

  bind(model: SubtitleModel): void {
    this.model = model;
  }

  toggle(): boolean {
    this.enabled = !this.enabled;
    if (!this.enabled && this.model) this.model.spokenQueue = [];
    return this.enabled;
  }

  private tick(): void {
    if (!this.model || this.model.spokenQueue.length === 0) return;
    if (!this.enabled) {
      this.model.spokenQueue = [];
      return;
    }
    if (this.busy || !this.textToSpeechModule || !this.audio) return;
    const text = this.model.spokenQueue.shift().toLowerCase();
    this.busy = true;
    const options = (global as any).TextToSpeech.Options.create();
    this.textToSpeechModule.synthesize(
      text,
      options,
      (track: AudioTrackAsset) => {
        this.audio.audioTrack = track;
        this.audio.setOnFinish(() => (this.busy = false));
        this.audio.play(1);
      },
      (code: number, description: string) => {
        print("SpeakAloud TTS error " + code + ": " + description);
        this.busy = false;
      },
    );
  }
}
