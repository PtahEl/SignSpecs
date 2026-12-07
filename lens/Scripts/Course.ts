/**
 * Intro to ASL, Stage 1: runs the course. Shows the lesson picker, then for the chosen unit:
 * practice (guide hand, hints, voice) → unit test (no guide, time limit) → pass unlocks the next
 * unit. Missed letters are saved and come back in the Stage 1 test. Progress is stored on the
 * device with persistentStorageSystem.
 *
 * Scene: Course on the Teaching root, linked to LessonFlow, LessonPicker and an info card
 * (Text + Next button) for the Welcome unit. ModeMenu calls open() / close().
 */
import { Interactable } from "InteractionKit.lspkg/Components/Interaction/Interactable/Interactable";
import { Progress, UNITS, practiceSteps } from "./Curriculum";
import { LessonFlow, LessonResult } from "./LessonFlow";
import { LessonPicker } from "./LessonPicker";

const STORE_KEY = "signspecs.intro1.progress";

@component
export class Course extends BaseScriptComponent {
  @input @allowUndefined lesson: LessonFlow;
  @input @allowUndefined picker: LessonPicker;
  @input @allowUndefined @hint("Root of the Welcome info card") infoRoot: SceneObject;
  @input @allowUndefined infoText: Text;
  @input @allowUndefined @hint("Button (Interactable) that shows the next info page") infoNextButton: SceneObject;
  @input @allowUndefined @hint("Button (Interactable) that leaves a lesson and returns to the picker") backButton: SceneObject;

  private progress = new Progress();
  private unit = -1;
  private page = 0;
  private phase: "picker" | "info" | "practice" | "test" | "closed" = "closed";

  onAwake(): void {
    this.progress = Progress.parse(this.load());
    this.createEvent("OnStartEvent").bind(() => this.setup());
  }

  private ready = false;

  /** Wire picker, lesson and buttons. Call after setting inputs from code. */
  setup(): void {
    if (this.ready || !this.lesson || !this.picker) return;
    this.ready = true;
    this.picker.onPick = (i) => this.openUnit(i);
    this.lesson.onFinished = (r, test) => this.finished(r, test);
    this.hook(this.infoNextButton, () => this.nextPage());
    this.hook(this.backButton, () => this.showPicker(""));
    this.show(this.infoRoot, false);
    this.show(this.backButton, false);
    this.picker.setVisible(false);
  }

  /** Teaching mode on: show the picker. */
  open(): void {
    this.setup();
    this.showPicker("");
  }

  /** Teaching mode off. */
  close(): void {
    this.phase = "closed";
    this.lesson.stop();
    this.picker.setVisible(false);
    this.show(this.infoRoot, false);
    this.show(this.backButton, false);
  }

  /** Leave the current lesson and go back to the picker. */
  back(): void {
    if (this.phase !== "closed") this.showPicker("");
  }

  /** For testing in Lens Studio: wipe saved progress. */
  resetProgress(): void {
    this.progress = new Progress();
    this.save();
    if (this.phase === "picker") this.picker.render(this.progress, "Progress reset");
  }

  private showPicker(message: string): void {
    this.phase = "picker";
    this.lesson.stop();
    this.show(this.infoRoot, false);
    this.show(this.backButton, false);
    this.picker.render(this.progress, message);
    this.picker.setVisible(true);
  }

  private openUnit(i: number): void {
    if (!this.progress.isUnlocked(i)) return;
    this.unit = i;
    const u = UNITS[i];
    this.picker.setVisible(false);
    this.show(this.backButton, true);
    if (u.kind === "info") {
      this.phase = "info";
      this.page = 0;
      this.show(this.infoRoot, true);
      this.renderPage();
    } else if (u.kind === "stageTest") {
      this.startTest();
    } else {
      this.phase = "practice";
      this.lesson.run(practiceSteps(i), false, "Unit " + i + ": " + u.title);
    }
  }

  private startTest(): void {
    const u = UNITS[this.unit];
    this.phase = "test";
    this.lesson.run(this.progress.testLetters(this.unit).map((l) => ({ letter: l })), true,
      u.kind === "stageTest" ? "Stage 1 test" : "Unit " + this.unit + " test");
  }

  private finished(results: LessonResult[], test: boolean): void {
    if (this.phase === "practice" && !test) {
      // short pause on "Lesson complete", then the unit test
      const d = this.createEvent("DelayedCallbackEvent");
      d.bind(() => {
        if (this.phase === "practice") this.startTest();
      });
      d.reset(2.0);
      return;
    }
    if (this.phase !== "test") return;
    for (const r of results) this.progress.record(r.letter, r.ok);
    const ok = results.filter((r) => r.ok).length;
    const passed = Progress.passes(this.unit, ok, results.length);
    if (passed) this.progress.markPassed(this.unit);
    this.save();
    const next = this.unit + 1 < UNITS.length ? UNITS[this.unit + 1].title : "";
    const msg = passed
      ? "Passed " + ok + "/" + results.length + (next ? " · " + next + " unlocked" : " · Stage 1 complete!")
      : ok + "/" + results.length + " · practice and try again";
    const d = this.createEvent("DelayedCallbackEvent");
    d.bind(() => this.showPicker(msg));
    d.reset(2.5);
  }

  nextPage(): void {
    if (this.phase !== "info") return;
    this.page++;
    const pages = UNITS[this.unit].pages || [];
    if (this.page >= pages.length) {
      this.progress.markPassed(this.unit);
      this.save();
      this.showPicker(UNITS[this.unit + 1].title + " unlocked");
      return;
    }
    this.renderPage();
  }

  private renderPage(): void {
    const pages = UNITS[this.unit].pages || [];
    if (this.infoText) this.infoText.text = pages[this.page] + "\n\n" + (this.page + 1) + " / " + pages.length;
  }

  private load(): string {
    try {
      return global.persistentStorageSystem.store.getString(STORE_KEY);
    } catch (e) {
      return "";
    }
  }

  private save(): void {
    try {
      global.persistentStorageSystem.store.putString(STORE_KEY, this.progress.toJson());
    } catch (e) {
      print("[SignSpecs] could not save progress: " + e);
    }
  }

  private show(o: SceneObject, on: boolean): void {
    if (o) o.enabled = on;
  }

  private hook(obj: SceneObject, fn: () => void): void {
    if (!obj) return;
    const it = obj.getComponent(Interactable.getTypeName()) as Interactable;
    if (it) it.onTriggerEnd.add(() => fn());
    else print("[SignSpecs] Course: no Interactable on " + obj.name);
  }
}
