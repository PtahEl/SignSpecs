/**
 * Teaching mode lesson state machine: intro → practice each letter with Guide Hands →
 * correct (hold) → next → done. Preview: project files SignSpecs-teaching/.
 *
 * Shows: lesson card (titleText + GuideHands' hint), letter progress (progressText),
 * the 3D target hand (GuideHandRig) and per-finger glow (GuideHands).
 * Lesson videos must come from a paid, credited Deaf signer (AGENTS.md §4); none are bundled yet.
 * Handshape targets are drafts until the Deaf ASL advisor reviews them.
 */
import { GuideHandRig } from "./GuideHandRig";
import { GuideHands } from "./GuideHands";

type State = "idle" | "intro" | "practice" | "correct" | "missed" | "done";

export interface Step {
  letter: string;
  word?: string;
}

export interface LessonResult {
  letter: string;
  ok: boolean;
}

@component
export class LessonFlow extends BaseScriptComponent {
  @input @allowUndefined guide: GuideHands;
  @input @allowUndefined titleText: Text;
  @input @allowUndefined @hint("Letter progress, e.g. ✓A  [B]  C") progressText: Text;
  @input @allowUndefined @hint("3D target hand (WebXR generic hand)") guideRig: GuideHandRig;
  @input @allowUndefined @hint("Parent of all Teaching-mode UI; shown only while a lesson runs") uiRoot: SceneObject;
  @input @hint("Comma-separated letters for this lesson") letters: string = "A,B,C,D,E";
  @input correctPauseSeconds: number = 1.0;
  @input @hint("Test mode: seconds allowed per letter before it counts as missed") testSecondsPerLetter: number = 12;

  /** Called with each line the lesson says (title changes, "Nice"), for an optional voiceover. */
  public onSay: (line: string) => void = () => {};
  /** Called when a lesson or test ends, with one result per step. */
  public onFinished: (results: LessonResult[], test: boolean) => void = () => {};

  private state: State = "idle";
  private queue: string[] = [];
  private steps: Step[] = [];
  private test = false;
  private heading = "";
  private results: LessonResult[] = [];
  private index = 0;
  private stateAt = 0;

  onAwake(): void {
    this.createEvent("UpdateEvent").bind(() => this.tick());
    this.createEvent("OnStartEvent").bind(() => {
      if (this.state === "idle") this.showUi(false);
    });
  }

  start(letters?: string[]): void {
    const q = letters || this.letters.split(",").map((s) => s.trim()).filter((s) => s.length > 0);
    this.run(q.map((l) => ({ letter: l })), false, "Lesson: " + q.join(" "));
  }

  /**
   * Run practice steps, or a test (no guide hand or hints, a time limit per letter).
   * heading is shown during the intro, e.g. "Unit 2: Letters F–K".
   */
  run(steps: Step[], test: boolean, heading: string): void {
    this.steps = steps;
    this.queue = steps.map((s) => s.letter);
    this.test = test;
    this.heading = heading;
    this.results = [];
    this.index = 0;
    this.guide.onCorrect = () => this.go("correct");
    this.showUi(true);
    this.go("intro");
  }

  /** Leave the lesson (used when switching back to Live mode). */
  stop(): void {
    this.state = "idle";
    this.guide.active = false;
    this.showUi(false);
  }

  isRunning(): boolean {
    return this.state !== "idle";
  }

  /** Open a single-item lesson (used by SpeechLookup). */
  openLesson(gloss: string): void {
    this.start([gloss.toUpperCase()]);
  }

  private showUi(on: boolean): void {
    if (this.uiRoot) this.uiRoot.enabled = on;
    if (this.guideRig) this.guideRig.setVisible(false);
  }

  private go(s: State): void {
    this.state = s;
    this.stateAt = getTime();
    const letter = this.queue[this.index];
    this.guide.active = s === "practice";
    if (s === "practice") this.guide.setTarget(letter);
    if (s === "correct" || s === "missed") this.results.push({ letter: letter, ok: s === "correct" });
    if (this.guide.hintText) this.guide.hintText.enabled = !this.test || s !== "practice";
    if (this.guideRig) {
      const show = !this.test && (s === "practice" || s === "correct") && this.guideRig.showLetter(letter);
      this.guideRig.setVisible(show);
    }
    const word = this.steps[this.index] ? this.steps[this.index].word : undefined;
    const title =
      s === "intro" ? this.heading :
      s === "practice" ? (word ? "Spell " + word + ": " : this.test ? "Test: " : "") + "Make the letter " + letter :
      s === "correct" ? "Nice — " + letter :
      s === "missed" ? "Time's up — that was " + letter :
      s === "done" ? (this.test ? "Test complete" : "Lesson complete") : "";
    if (this.titleText) this.titleText.text = title;
    if (s === "intro" && this.guide.hintText) this.guide.hintText.text = "Get ready: show your " + this.guide.handedness + " hand";
    if (s === "correct" && this.guide.hintText) {
      this.guide.hintText.text = this.index + 1 < this.queue.length ? "Next: " + this.queue[this.index + 1] : "";
    }
    if (s === "done" && this.guide.hintText) {
      const ok = this.results.filter((r) => r.ok).length;
      this.guide.hintText.text = ok + " of " + this.queue.length + " letters";
    }
    this.updateProgress();
    // speak the core line only ("Make the letter B"), so the bundled clips match
    if (title) this.onSay(s === "practice" ? "Make the letter " + letter : s === "done" ? "Lesson complete" : title);
    if (s === "done") this.onFinished(this.results.slice(), this.test);
  }

  private updateProgress(): void {
    if (!this.progressText) return;
    this.progressText.text = this.queue
      .map((l, i) => {
        const r = this.results[i];
        if (r) return (r.ok ? "✓" : "✗") + l;
        if (i === this.index && this.state === "practice") return "[" + (this.test ? "?" : l) + "]";
        return this.test ? "·" : l;
      })
      .join("  ");
  }

  private tick(): void {
    const dt = getTime() - this.stateAt;
    if (this.state === "intro" && dt > 2.5) this.go("practice");
    else if (this.state === "practice" && this.test && dt > this.testSecondsPerLetter) this.go("missed");
    else if ((this.state === "correct" || this.state === "missed") && dt > this.correctPauseSeconds) {
      this.index++;
      this.go(this.index < this.queue.length ? "practice" : "done");
    }
  }
}
