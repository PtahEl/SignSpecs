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

type State = "idle" | "intro" | "practice" | "correct" | "done";

@component
export class LessonFlow extends BaseScriptComponent {
  @input guide: GuideHands;
  @input titleText: Text;
  @input @allowUndefined @hint("Letter progress, e.g. ✓A  [B]  C") progressText: Text;
  @input @allowUndefined @hint("3D target hand (WebXR generic hand)") guideRig: GuideHandRig;
  @input @allowUndefined @hint("Parent of all Teaching-mode UI; shown only while a lesson runs") uiRoot: SceneObject;
  @input @hint("Comma-separated letters for this lesson") letters: string = "A,B,C,D,E";
  @input correctPauseSeconds: number = 1.0;

  /** Called with each line the lesson says (title changes, "Nice"), for an optional voiceover. */
  public onSay: (line: string) => void = () => {};

  private state: State = "idle";
  private queue: string[] = [];
  private index = 0;
  private stateAt = 0;

  onAwake(): void {
    this.createEvent("UpdateEvent").bind(() => this.tick());
    this.createEvent("OnStartEvent").bind(() => {
      if (this.state === "idle") this.showUi(false);
    });
  }

  start(letters?: string[]): void {
    this.queue = letters || this.letters.split(",").map((s) => s.trim()).filter((s) => s.length > 0);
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
    if (this.guideRig) {
      const show = (s === "practice" || s === "correct") && this.guideRig.showLetter(letter);
      this.guideRig.setVisible(show);
    }
    const title =
      s === "intro" ? "Lesson: " + this.queue.join(" ") :
      s === "practice" ? "Make the letter " + letter :
      s === "correct" ? "Nice — " + letter :
      s === "done" ? "Lesson complete" : "";
    if (this.titleText) this.titleText.text = title;
    if (s === "intro" && this.guide.hintText) this.guide.hintText.text = "Get ready: show your " + this.guide.handedness + " hand";
    if (s === "correct" && this.guide.hintText) {
      this.guide.hintText.text = this.index + 1 < this.queue.length ? "Next: " + this.queue[this.index + 1] : "";
    }
    if (s === "done" && this.guide.hintText) this.guide.hintText.text = this.queue.length + " of " + this.queue.length + " letters";
    this.updateProgress();
    if (title) this.onSay(title);
  }

  private updateProgress(): void {
    if (!this.progressText) return;
    const done = this.state === "correct" || this.state === "done" ? this.index + 1 : this.index;
    this.progressText.text = this.queue
      .map((l, i) => (i < done ? "✓" + l : i === this.index && this.state === "practice" ? "[" + l + "]" : l))
      .join("  ");
  }

  private tick(): void {
    const dt = getTime() - this.stateAt;
    if (this.state === "intro" && dt > 2.5) this.go("practice");
    else if (this.state === "correct" && dt > this.correctPauseSeconds) {
      this.index++;
      this.go(this.index < this.queue.length ? "practice" : "done");
    }
  }
}
