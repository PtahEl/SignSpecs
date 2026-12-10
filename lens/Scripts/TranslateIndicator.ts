/**
 * Visible indicator while Translate mode is active (AGENTS.md §8: Translate mode looks at another
 * person, so the wearer always sees that it is on). Pulses a dot + label in the wearer's view.
 * Put it on a head-locked object (child of the camera, e.g. upper-left of the view).
 *
 * This is in addition to the device's own camera LED / permission prompt, not a replacement.
 */
@component
export class TranslateIndicator extends BaseScriptComponent {
  @input
  @allowUndefined
  root: SceneObject;

  @input
  @allowUndefined
  dot: SceneObject;

  @input
  @allowUndefined
  label: Text;

  @input
  activeText: string = "● Translating — not recording";

  private active = false;

  onAwake(): void {
    this.setActive(false);
    this.createEvent("UpdateEvent").bind(() => {
      if (!this.active || !this.dot) return;
      const s = 0.85 + 0.15 * Math.sin(getTime() * 4);
      this.dot.getTransform().setLocalScale(new vec3(s, s, s));
    });
  }

  setActive(on: boolean, detail?: string): void {
    this.active = on;
    if (this.root) this.root.enabled = on;
    if (this.label) this.label.text = on ? this.activeText + (detail ? "\n" + detail : "") : "";
  }
}
