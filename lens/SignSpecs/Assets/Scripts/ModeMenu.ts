/**
 * Mode menu: switches SignSpecs between Live (sign → subtitles, TranslateMode) and Teaching
 * (LessonFlow + Guide Hands). Only one mode runs at a time; Live's camera and indicator are
 * stopped before Teaching starts.
 *
 * Scene setup: two buttons (any UIKit button, or any object with an Interaction Kit
 * Interactable), e.g. "Live" and "Teaching". Link them here with TranslateMode and LessonFlow.
 */
import { Interactable } from "InteractionKit.lspkg/Components/Interaction/Interactable/Interactable";
import { LessonFlow } from "./LessonFlow";
import { TranslateMode } from "./TranslateMode";

type Mode = "none" | "live" | "teaching";

@component
export class ModeMenu extends BaseScriptComponent {
  @input translate: TranslateMode;
  @input lesson: LessonFlow;
  @input @hint("Button object with an Interactable: switches to Live") liveButton: SceneObject;
  @input @hint("Button object with an Interactable: switches to Teaching") teachingButton: SceneObject;
  @input @allowUndefined @hint("Optional label showing the current mode") modeLabel: Text;
  @input @widget(new ComboBoxWidget([new ComboBoxItem("None", "none"), new ComboBoxItem("Live", "live"), new ComboBoxItem("Teaching", "teaching")]))
  startMode: string = "none";

  private mode: Mode = "none";

  onAwake(): void {
    this.createEvent("OnStartEvent").bind(() => {
      this.hook(this.liveButton, () => this.setMode(this.mode === "live" ? "none" : "live"));
      this.hook(this.teachingButton, () => this.setMode(this.mode === "teaching" ? "none" : "teaching"));
      // wait a moment so TranslateMode / LessonFlow finish their own start-up first
      const d = this.createEvent("DelayedCallbackEvent");
      d.bind(() => this.setMode(this.startMode as Mode));
      d.reset(0.2);
    });
  }

  /** Switch modes. Tapping the active mode's button again turns it off. */
  setMode(next: Mode): void {
    if (this.mode === "live") this.translate.setActive(false);
    if (this.mode === "teaching") this.lesson.stop();
    this.mode = next;
    if (next === "live") this.translate.setActive(true);
    if (next === "teaching") this.lesson.start();
    if (this.modeLabel) this.modeLabel.text = next === "live" ? "Live" : next === "teaching" ? "Teaching" : "Choose a mode";
    print("[SignSpecs] mode: " + next);
  }

  getMode(): Mode {
    return this.mode;
  }

  private hook(obj: SceneObject, fn: () => void): void {
    if (!obj) return;
    const it = obj.getComponent(Interactable.getTypeName()) as Interactable;
    if (!it) {
      print("[SignSpecs] ModeMenu: no Interactable on " + obj.name);
      return;
    }
    it.onTriggerEnd.add(() => fn());
  }
}
