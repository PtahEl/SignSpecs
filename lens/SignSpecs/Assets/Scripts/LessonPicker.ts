/**
 * Intro to ASL lesson picker: one button per unit (8: Welcome, Letters A–E … Stage 1 test).
 * Each button is a UI Kit button (any object with an Interaction Kit Interactable) with a Text
 * child for its label. Locked units are dimmed and ignore taps.
 */
import { Interactable } from "InteractionKit.lspkg/Components/Interaction/Interactable/Interactable";
import { COMING_NEXT, Progress, STAGE_SUBTITLE, STAGE_TITLE, UNITS } from "./Curriculum";

@component
export class LessonPicker extends BaseScriptComponent {
  @input @allowUndefined @hint("Root of the picker panel") root: SceneObject;
  @input @allowUndefined @hint("One button per unit, in course order") unitButtons: SceneObject[];
  @input @allowUndefined @hint("Label Text for each button, same order") unitLabels: Text[];
  @input @allowUndefined titleText: Text;
  @input @allowUndefined @hint("Result of the last test, e.g. 'Passed 3/3 · Letters F–K unlocked'") messageText: Text;
  @input @allowUndefined comingNextText: Text;

  public onPick: (unit: number) => void = () => {};
  private progress: Progress | null = null;

  private ready = false;

  onAwake(): void {
    this.createEvent("OnStartEvent").bind(() => this.setup());
  }

  /** Hook the unit buttons. Call after setting inputs from code. */
  setup(): void {
    if (this.ready || !this.unitButtons) return;
    this.ready = true;
    this.unitButtons.forEach((b, i) => {
      if (!b) return;
      const it = b.getComponent(Interactable.getTypeName()) as Interactable;
      if (it) it.onTriggerEnd.add(() => this.pick(i));
      else print("[SignSpecs] LessonPicker: no Interactable on " + b.name);
    });
  }

  setVisible(on: boolean): void {
    if (this.root) this.root.enabled = on;
  }

  render(p: Progress, message: string): void {
    this.progress = p;
    if (this.titleText) this.titleText.text = STAGE_TITLE + "\n" + STAGE_SUBTITLE + " · Pick a lesson";
    if (this.messageText) this.messageText.text = message || "";
    if (this.comingNextText) this.comingNextText.text = COMING_NEXT;
    const cur = p.current();
    for (let i = 0; i < UNITS.length; i++) {
      const u = UNITS[i];
      const label = this.unitLabels && this.unitLabels[i];
      const locked = !p.isUnlocked(i);
      const mark = p.isPassed(i) ? "✓ " : locked ? "🔒 " : i === cur ? "▶ " : "";
      if (label) {
        label.text = mark + u.title + "\n" + u.subtitle;
        label.textFill.color = locked ? new vec4(1, 1, 1, 0.4) : i === cur ? new vec4(0.85, 0.75, 1, 1) : new vec4(1, 1, 1, 1);
      }
    }
  }

  pick(i: number): void {
    if (!this.progress || !this.progress.isUnlocked(i)) return;
    this.onPick(i);
  }
}
