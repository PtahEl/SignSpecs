/**
 * Teaching mode voiceover: plays pre-recorded lines (ElevenLabs voice "Bella") for the lesson
 * prompts, finger hints, "Nice!" and "Lesson complete!". Clips are bundled, so it works offline.
 *
 * Clip names (Audio assets in Assets/Audio/Teach, drag all of them into `clips`):
 *   intro, letter_A … letter_Y (no J/Z), straighten_thumb, bend_thumb, straighten_index, bend_index,
 *   straighten_middle, bend_middle, straighten_ring, bend_ring, straighten_pinky, bend_pinky,
 *   together, apart, point_up, point_side, point_down, nice, complete
 *
 * Wiring: LessonFlow.onSay → say() for titles; GuideHands.onHint → hint() for finger hints.
 * Hints are rate-limited so the voice never nags: a hint must stay the same for holdBeforeHint
 * seconds, and hints are at least hintGapSeconds apart. Titles always win over hints.
 */
import { GuideHands } from "./GuideHands";
import { LessonFlow } from "./LessonFlow";

/** Pure: lesson / hint text → clip name, or null if there is no clip for it. */
export function clipKey(line: string): string | null {
  const s = line.toLowerCase().trim();
  if (s.indexOf("lesson:") === 0 || s.indexOf("get ready") === 0) return "intro";
  let m = s.match(/^make the letter ([a-z])$/);
  if (m) return "letter_" + m[1].toUpperCase();
  if (s.indexOf("nice") === 0) return "nice";
  if (s.indexOf("lesson complete") === 0) return "complete";
  m = s.match(/^(straighten|bend) your (thumb|index|middle|ring|pinky)/);
  if (m) return m[1] + "_" + m[2];
  if (s.indexOf("together") >= 0) return "together";
  if (s.indexOf("apart") >= 0) return "apart";
  m = s.match(/^point your hand (up|side|down)/);
  if (m) return "point_" + m[1];
  return null;
}

export const CLIP_NAMES: string[] = ["intro", "nice", "complete", "together", "apart", "point_up", "point_side", "point_down"]
  .concat("ABCDEFGHIKLMNOPQRSTUVWXY".split("").map((c) => "letter_" + c))
  .concat(...["thumb", "index", "middle", "ring", "pinky"].map((f) => ["straighten_" + f, "bend_" + f]));

@component
export class TeachVoice extends BaseScriptComponent {
  @input @allowUndefined audio: AudioComponent;
  @input @allowUndefined @hint("Optional: the clips are also loaded from Assets/Audio/Teach automatically") clips: AudioTrackAsset[];
  @input @allowUndefined lesson: LessonFlow;
  @input @allowUndefined guide: GuideHands;
  @input enabledAtStart: boolean = true;
  @input holdBeforeHint: number = 1.2;
  @input hintGapSeconds: number = 3.0;

  public enabled = true;
  private byName: { [k: string]: AudioTrackAsset } = {};
  private pendingHint = "";
  private pendingSince = 0;
  private lastHintAt = -100;
  private lastHintSpoken = "";

  private ready = false;

  onAwake(): void {
    this.enabled = this.enabledAtStart;
    this.createEvent("UpdateEvent").bind(() => this.tick());
    if (this.audio && this.lesson && this.guide) this.setup();
  }

  /** Wire to the lesson and load clips. Call after setting inputs from code. */
  setup(): void {
    if (this.ready) return;
    this.ready = true;
    for (const c of this.clips || []) if (c) this.byName[c.name.replace(/\.[a-z0-9]+$/i, "")] = c;
    for (const k of CLIP_NAMES) {
      if (this.byName[k]) continue;
      try {
        this.byName[k] = requireAsset("../Audio/Teach/" + k + ".mp3") as AudioTrackAsset;
      } catch (e) {
        // not bundled; that line stays silent
      }
    }
    print("[SignSpecs] TeachVoice: " + Object.keys(this.byName).length + " clips");
    this.lesson.onSay = (line) => this.say(line);
    this.guide.onHint = (line) => {
      if (line !== this.pendingHint) {
        this.pendingHint = line;
        this.pendingSince = getTime();
      }
    };
  }

  toggle(): boolean {
    this.enabled = !this.enabled;
    if (!this.enabled && this.audio && this.audio.isPlaying()) this.audio.stop(false);
    return this.enabled;
  }

  /** Lesson titles: interrupt whatever is playing. */
  say(line: string): void {
    this.pendingHint = "";
    this.lastHintSpoken = "";
    this.play(clipKey(line), true);
  }

  private tick(): void {
    if (!this.ready || !this.enabled || !this.pendingHint) return;
    const now = getTime();
    if (now - this.pendingSince < this.holdBeforeHint || now - this.lastHintAt < this.hintGapSeconds) return;
    if (this.audio.isPlaying() || this.pendingHint === this.lastHintSpoken) return;
    if (this.play(clipKey(this.pendingHint), false)) {
      this.lastHintAt = now;
      this.lastHintSpoken = this.pendingHint;
    }
  }

  private play(key: string | null, interrupt: boolean): boolean {
    if (!this.ready || !this.audio || !this.enabled || !key || !this.byName[key]) return false;
    if (this.audio.isPlaying()) {
      if (!interrupt) return false;
      this.audio.stop(false);
    }
    this.audio.audioTrack = this.byName[key];
    this.audio.play(1);
    return true;
  }
}
