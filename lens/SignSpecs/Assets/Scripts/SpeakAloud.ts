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
 * Voice: the 25 listed signs (and a few common words) play pre-recorded clips of Bella
 * (ElevenLabs) from Assets/Audio/Live/<key>.mp3, e.g. thank_you.mp3. Anything else, such as a
 * fingerspelled name, falls back to Snap TTS. On by default in Live mode. Words are queued and
 * spoken one at a time.
 */
import { SubtitleModel } from "./SubtitleModel";

/** Clip names in Assets/Audio/Live (Bella). Keep in sync with shared/vocabulary.json. */
export const LIVE_CLIPS = [
  "hello", "thank_you", "please", "sorry", "yes", "no", "help", "bathroom", "water", "eat", "name",
  "my", "your", "again", "slower", "understand", "don_t_understand", "deaf", "hearing", "learn",
  "sign", "friend", "good", "bad", "nice_to_meet_you",
];

/** "Thank you" → "thank_you", "don't understand" → "don_t_understand". */
export function liveClipKey(text: string): string {
  return text.trim().toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
}

@component
export class SpeakAloud extends BaseScriptComponent {
  @input
  @allowUndefined
  textToSpeechModule: any;

  @input
  @allowUndefined
  audio: AudioComponent;

  @input
  @allowUndefined
  @hint("Optional: Bella clips; they also load from Assets/Audio/Live automatically")
  clips: AudioTrackAsset[];

  @input
  enabledAtStart: boolean = true;

  public enabled = false;
  private model: SubtitleModel | null = null;
  private busy = false;
  private byKey: { [k: string]: AudioTrackAsset } = {};
  private loaded = false;

  onAwake(): void {
    this.enabled = this.enabledAtStart;
    this.createEvent("UpdateEvent").bind(() => this.tick());
  }

  bind(model: SubtitleModel): void {
    this.model = model;
    this.loadClips();
  }

  private loadClips(): void {
    if (this.loaded) return;
    this.loaded = true;
    for (const c of this.clips || []) if (c) this.byKey[c.name.replace(/\.[a-z0-9]+$/i, "")] = c;
    for (const k of LIVE_CLIPS) {
      if (this.byKey[k]) continue;
      try {
        this.byKey[k] = requireAsset("../Audio/Live/" + k + ".mp3") as AudioTrackAsset;
      } catch (e) {
        // not bundled; falls back to TTS
      }
    }
    print("[SignSpecs] SpeakAloud: " + Object.keys(this.byKey).length + " Bella clips");
  }

  private playTrack(track: AudioTrackAsset): void {
    this.audio.audioTrack = track;
    this.audio.setOnFinish(() => (this.busy = false));
    this.audio.play(1);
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
    if (this.busy || !this.audio) return;
    const text = this.model.spokenQueue.shift().toLowerCase();
    const clip = this.byKey[liveClipKey(text)];
    if (clip) {
      this.busy = true;
      this.playTrack(clip);
      return;
    }
    if (!this.textToSpeechModule) return;
    this.busy = true;
    const options = (global as any).TextToSpeech.Options.create();
    this.textToSpeechModule.synthesize(
      text,
      options,
      (track: AudioTrackAsset) => this.playTrack(track),
      (code: number, description: string) => {
        print("SpeakAloud TTS error " + code + ": " + description);
        this.busy = false;
      },
    );
  }
}
