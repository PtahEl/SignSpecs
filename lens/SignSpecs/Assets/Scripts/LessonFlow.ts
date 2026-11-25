/**
 * Teach mode lesson state machine (skeleton): intro → practice each letter with Guide Hands →
 * correct (hold) → next → done. Lesson videos must come from a paid, credited Deaf signer
 * (AGENTS.md §4); none are bundled yet.
 */
import { GuideHands } from "./GuideHands";

type State = "idle" | "intro" | "practice" | "correct" | "done";

@component
export class LessonFlow extends BaseScriptComponent {
  @input guide: GuideHands;
  @input titleText: Text;
  @input @hint("Comma-separated letters for this lesson") letters: string = "A,B,C,D,E";
  @input correctPauseSeconds: number = 1.0;

  private state: State = "idle";
  private queue: string[] = [];
  private index = 0;
  private stateAt = 0;

  onAwake(): void {
    this.createEvent("UpdateEvent").bind(() => this.tick());
  }

  start(letters?: string[]): void {
    this.queue = letters || this.letters.split(",").map((s) => s.trim()).filter((s) => s.length > 0);
    this.index = 0;
    this.go("intro");
    this.guide.onCorrect = () => this.go("correct");
  }

  /** Open a single-item lesson (used by SpeechLookup). */
  openLesson(gloss: string): void {
    this.start([gloss.toUpperCase()]);
  }

  private go(s: State): void {
    this.state = s;
    this.stateAt = getTime();
    if (s === "practice") this.guide.setTarget(this.queue[this.index]);
    if (this.titleText) {
      this.titleText.text =
        s === "intro" ? "Lesson: " + this.queue.join(" ") :
        s === "practice" ? "Make the letter " + this.queue[this.index] :
        s === "correct" ? "Nice — " + this.queue[this.index] :
        s === "done" ? "Lesson complete" : "";
    }
  }

  private tick(): void {
    const dt = getTime() - this.stateAt;
    if (this.state === "intro" && dt > 2) this.go("practice");
    else if (this.state === "correct" && dt > this.correctPauseSeconds) {
      this.index++;
      this.go(this.index < this.queue.length ? "practice" : "done");
    }
  }
}
