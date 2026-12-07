/**
 * SignSpecs app bootstrap: builds the Live / Teaching glass menu, the corner logo and the whole
 * "Intro to ASL" Teaching UI in code, so the scene only needs ONE object with this script.
 *
 * Scene setup (Lens Studio):
 *   1. Create an empty object "SignSpecsApp" at the scene root and add this script.
 *   2. Camera Object = the scene's Camera. Logo = Assets/Images/SignSpecs-logo-light.png.
 *      Guide Hand Prefab = the prefab inside Assets/Models/GuideHand/right.glb.
 *   3. Live: Internet Module = an Internet Module asset, Server Url + Shared Token = the RTX PC
 *      server (type them here, never commit them), TTS Module = a Text To Speech module asset
 *      (fallback voice for words without a Bella clip). Live is then built in code too.
 *      Or set Translate to an existing TranslateMode instead.
 * Voice clips load from Assets/Audio/Teach by name (TeachVoice). Letter targets are built in
 * (Templates.ts). Sizes are in centimetres; tweak the inputs if something is too big or small.
 *
 * Layout (in front of where the wearer looks when the Lens starts):
 *   Teaching card + hint (top) · lesson picker / Welcome card (middle) · guide hand card (right)
 *   Live | Teaching glass buttons (bottom) · logo small in the upper-right corner, always visible.
 */
import { Button } from "UIKit.lspkg/Scripts/Components/Button/Button";
import { Frame } from "UIKit.lspkg/Scripts/Components/Frame/Frame";
import { IMAGE_MATERIAL_ASSET } from "UIKit.lspkg/Scripts/Utility/Assets";
import { Course } from "./Course";
import { UNITS } from "./Curriculum";
import { GuideHandRig } from "./GuideHandRig";
import { GuideHands } from "./GuideHands";
import { LessonFlow } from "./LessonFlow";
import { LessonPicker } from "./LessonPicker";
import { ModeMenu } from "./ModeMenu";
import { OnDeviceSpeller } from "./OnDeviceSpeller";
import { TeachVoice } from "./TeachVoice";
import { CameraStreamer } from "./CameraStreamer";
import { SpeakAloud } from "./SpeakAloud";
import { SubtitleOverlay } from "./SubtitleOverlay";
import { TranslateClient } from "./TranslateClient";
import { TranslateIndicator } from "./TranslateIndicator";
import { TranslateMode } from "./TranslateMode";

const PX_PER_CM = 32; // UI Kit convention: text size 32 ≈ 1 cm

@component
export class SignSpecsApp extends BaseScriptComponent {
  @input @allowUndefined @hint("Leave empty to use the scene's camera") cameraObject: SceneObject;
  @input @allowUndefined logo: Texture;
  @input @allowUndefined guideHandPrefab: ObjectPrefab;
  @input @allowUndefined @hint("Optional: an existing TranslateMode. Leave empty to build Live in code") translate: TranslateMode;
  @input @allowUndefined internetModule: InternetModule;
  @input @hint("ws://<RTX PC LAN address>:8765. Type it here, never commit it") serverUrl: string = "ws://PC_LAN_IP:8765";
  @input @hint("Same value as SIGNSPECS_SHARED_TOKEN in the server's .env") sharedToken: string = "";
  @input @allowUndefined @hint("Text To Speech module: fallback voice for words without a Bella clip") ttsModule: TextToSpeechModule;
  @input @hint("Distance of the UI from the eyes (cm)") distance: number = 70;
  @input @hint("Guide hand scale (WebXR hand is ~20 cm long in metres; raise if it looks tiny)") guideHandScale: number = 1.0;
  @input @hint("Guide hand rotation (degrees) so fingers point up and the back of the hand faces you") guideHandEuler: vec3 = new vec3(0, -90, 180);
  @input @hint("Logo width in cm at the corner") logoWidth: number = 5;
  @input @widget(new ComboBoxWidget([new ComboBoxItem("None", "none"), new ComboBoxItem("Live", "live"), new ComboBoxItem("Teaching", "teaching")]))
  startMode: string = "none";

  private root: SceneObject;
  private liveLabel: Text;
  private teachLabel: Text;

  onAwake(): void {
    this.createEvent("OnStartEvent").bind(() => this.build());
  }

  /** Fill any input left empty in the Inspector from the project's own assets. */
  private fillDefaults(): void {
    if (!this.cameraObject) this.cameraObject = this.findCamera();
    if (!this.logo) {
      try {
        this.logo = requireAsset("../Images/SignSpecs-logo-light.png") as Texture;
      } catch (e) {
        print("[SignSpecs] logo not found in Assets/Images");
      }
    }
    if (!this.guideHandPrefab) {
      for (const path of ["../Models/GuideHand/right.glb", "../Models/GuideHand/right_prefab.prefab", "../Models/GuideHand/right.prefab"]) {
        try {
          const a = requireAsset(path) as any;
          if (a && typeof a.instantiate === "function") {
            this.guideHandPrefab = a as ObjectPrefab;
            break;
          }
        } catch (e) {
          // try the next path
        }
      }
      if (!this.guideHandPrefab) print("[SignSpecs] set Guide Hand Prefab in the Inspector");
    }
  }

  private findCamera(): SceneObject {
    const walk = (o: SceneObject): SceneObject | null => {
      if (o.getComponent("Component.Camera")) return o;
      for (let i = 0; i < o.getChildrenCount(); i++) {
        const r = walk(o.getChild(i));
        if (r) return r;
      }
      return null;
    };
    for (let i = 0; i < global.scene.getRootObjectsCount(); i++) {
      const r = walk(global.scene.getRootObject(i));
      if (r) return r;
    }
    return null;
  }

  private build(): void {
    this.fillDefaults();
    const camT = this.cameraObject.getTransform();
    this.root = this.obj("SignSpecsUI", this.sceneObject);
    // place the UI in front of the wearer, level, facing them
    const fwd = camT.forward.uniformScale(-1);
    const flat = new vec3(fwd.x, 0, fwd.z).normalize();
    const rt = this.root.getTransform();
    rt.setWorldPosition(camT.getWorldPosition().add(flat.uniformScale(this.distance)));
    rt.setWorldRotation(quat.lookAt(flat.uniformScale(-1), vec3.up()));

    this.buildLogo();

    // ---- Teaching: lesson card -------------------------------------------------------------
    const teachRoot = this.obj("Teaching", this.root);
    const card = this.frame("LessonCard", teachRoot, new vec2(34, 12), new vec3(0, 14, 0));
    const title = this.text("Title", card.sceneObject, "", 2.2, new vec3(0, 3, 0.5));
    const hint = this.text("Hint", card.sceneObject, "", 1.4, new vec3(0, -1, 0.5), new vec4(1, 0.8, 0.78, 1));
    const progress = this.text("Progress", card.sceneObject, "", 1.1, new vec3(0, -4.2, 0.5), new vec4(0.8, 0.85, 1, 1));
    const back = this.button("Back", card.sceneObject, "‹ Lessons", new vec3(-13, 4.5, 0.5), new vec2(8, 3));

    // ---- guide hand card ---------------------------------------------------------------------
    const handCard = this.frame("GuideHandCard", teachRoot, new vec2(14, 18), new vec3(27, 0, 0));
    this.text("Target", handCard.sceneObject, "Target", 1.1, new vec3(0, 7.5, 0.5), new vec4(0.76, 0.6, 1, 1));
    const rig = this.sceneObject.createComponent(GuideHandRig.getTypeName()) as GuideHandRig;
    if (this.guideHandPrefab) {
      const hand = this.guideHandPrefab.instantiate(handCard.sceneObject);
      const ht = hand.getTransform();
      ht.setLocalPosition(new vec3(0, -6, 1));
      ht.setLocalRotation(quat.fromEulerVec(this.guideHandEuler.uniformScale(Math.PI / 180)));
      ht.setLocalScale(vec3.one().uniformScale(this.guideHandScale));
      rig.setHand(hand, this.findMesh(hand));
    }
    const handCardObj = handCard.sceneObject;

    // ---- lesson logic ------------------------------------------------------------------------
    const guide = this.sceneObject.createComponent(GuideHands.getTypeName()) as GuideHands;
    guide.hintText = hint;
    const lesson = this.sceneObject.createComponent(LessonFlow.getTypeName()) as LessonFlow;
    lesson.guide = guide;
    lesson.titleText = title;
    lesson.progressText = progress;
    lesson.guideRig = rig;
    lesson.uiRoot = teachRoot;

    // keep the hand card in step with the rig (LessonFlow shows/hides the hand root)
    this.createEvent("UpdateEvent").bind(() => {
      const show = teachRoot.enabled && lesson.isRunning() && rig.handRoot && rig.handRoot.enabled;
      if (handCardObj.enabled !== !!show) handCardObj.enabled = !!show;
    });

    // ---- voice ---------------------------------------------------------------------------------
    const audio = this.sceneObject.createComponent("Component.AudioComponent") as AudioComponent;
    const voice = this.sceneObject.createComponent(TeachVoice.getTypeName()) as TeachVoice;
    voice.audio = audio;
    voice.lesson = lesson;
    voice.guide = guide;
    voice.setup();

    // ---- lesson picker -------------------------------------------------------------------------
    const pick = this.frame("LessonPicker", this.root, new vec2(42, 24), new vec3(0, 2, 2));
    const pickTitle = this.text("PickTitle", pick.sceneObject, "", 1.6, new vec3(-12, 9.5, 0.5));
    const message = this.text("Message", pick.sceneObject, "", 1.1, new vec3(9, 9.5, 0.5), new vec4(0.5, 1, 0.65, 1));
    const coming = this.text("ComingNext", pick.sceneObject, "", 0.8, new vec3(0, -10.5, 0.5), new vec4(1, 1, 1, 0.7));
    const unitButtons: SceneObject[] = [];
    const unitLabels: Text[] = [];
    for (let i = 0; i < UNITS.length; i++) {
      const col = i % 4, row = Math.floor(i / 4);
      const pos = new vec3(-15 + col * 10, 3 - row * 8, 0.5);
      const b = this.button("Unit" + i, pick.sceneObject, "", pos, new vec2(9.2, 6.8));
      b.button.onTriggerUp.add(() => picker.pick(i));
      unitButtons.push(b.obj);
      unitLabels.push(b.label);
    }
    const picker = this.sceneObject.createComponent(LessonPicker.getTypeName()) as LessonPicker;
    picker.root = pick.sceneObject;
    picker.unitLabels = unitLabels;
    picker.titleText = pickTitle;
    picker.messageText = message;
    picker.comingNextText = coming;

    // ---- Welcome info card ---------------------------------------------------------------------
    const info = this.frame("WelcomeCard", this.root, new vec2(34, 14), new vec3(0, 2, 2));
    const infoText = this.text("InfoText", info.sceneObject, "", 1.3, new vec3(0, 1.5, 0.5));
    const next = this.button("Next", info.sceneObject, "Next ›", new vec3(12, -5, 0.5), new vec2(7, 3));

    const course = this.sceneObject.createComponent(Course.getTypeName()) as Course;
    course.lesson = lesson;
    course.picker = picker;
    course.infoRoot = info.sceneObject;
    course.infoText = infoText;
    course.setup();
    next.button.onTriggerUp.add(() => course.nextPage());
    back.button.onTriggerUp.add(() => course.back());

    // ---- Live | Teaching menu --------------------------------------------------------------------
    const menuRoot = this.obj("ModeMenu", this.root);
    menuRoot.getTransform().setLocalPosition(new vec3(0, -16, 2));
    const live = this.button("Live", menuRoot, "Live", new vec3(-6.5, 0, 0), new vec2(12, 4.2));
    const teach = this.button("Teaching", menuRoot, "Teaching", new vec3(6.5, 0, 0), new vec2(12, 4.2));
    this.liveLabel = live.label;
    this.teachLabel = teach.label;
    const menu = this.sceneObject.createComponent(ModeMenu.getTypeName()) as ModeMenu;
    menu.translate = this.translate || this.buildLive();
    menu.lesson = lesson;
    menu.course = course;
    menu.onModeChanged = (m) => this.styleMenu(m);
    live.button.onTriggerUp.add(() => menu.setMode(menu.getMode() === "live" ? "none" : "live"));
    teach.button.onTriggerUp.add(() => menu.setMode(menu.getMode() === "teaching" ? "none" : "teaching"));

    teachRoot.enabled = false;
    pick.sceneObject.enabled = false;
    info.sceneObject.enabled = false;
    handCardObj.enabled = false;
    const d = this.createEvent("DelayedCallbackEvent");
    d.bind(() => menu.setMode(this.startMode as any));
    d.reset(0.3);
    print("[SignSpecs] app built");
  }

  /** Live mode: subtitles above the signer, the "Translating" indicator, camera → server, voice. */
  private buildLive(): TranslateMode {
    const live = this.obj("Live", this.sceneObject);

    // subtitle that floats above the signer (SubtitleOverlay moves it every frame)
    const anchor = this.obj("SubtitleAnchor", live);
    const sub = this.text("Subtitle", anchor, "", 2.4, new vec3(0, 0, 0));
    const conf = this.text("Confidence", anchor, "", 0.9, new vec3(0, -2.6, 0), new vec4(0.8, 0.85, 1, 1));

    // head-locked indicator, under the corner logo (AGENTS.md: wearer always sees Live is on)
    const ind = this.obj("LiveIndicator", this.cameraObject);
    ind.getTransform().setLocalPosition(new vec3(-15, 7, -60));
    const dot = this.text("Dot", ind, "●", 1.2, new vec3(-4.5, 0, 0), new vec4(1, 0.25, 0.3, 1));
    const label = this.text("Label", ind, "", 0.9, new vec3(1.5, 0, 0));
    label.horizontalAlignment = HorizontalAlignment.Left;

    const client = this.sceneObject.createComponent(TranslateClient.getTypeName()) as TranslateClient;
    client.internetModule = this.internetModule;
    client.serverUrl = this.serverUrl;
    client.sharedToken = this.sharedToken;
    const cam = this.sceneObject.createComponent(CameraStreamer.getTypeName()) as CameraStreamer;
    cam.client = client;
    const overlay = this.sceneObject.createComponent(SubtitleOverlay.getTypeName()) as SubtitleOverlay;
    overlay.anchorRoot = anchor;
    overlay.subtitleText = sub;
    overlay.confidenceText = conf;
    overlay.headCamera = this.cameraObject;
    const indicator = this.sceneObject.createComponent(TranslateIndicator.getTypeName()) as TranslateIndicator;
    indicator.root = ind;
    indicator.dot = dot.getSceneObject();
    indicator.label = label;
    const speakAudio = live.createComponent("Component.AudioComponent") as AudioComponent;
    const speak = this.sceneObject.createComponent(SpeakAloud.getTypeName()) as SpeakAloud;
    speak.audio = speakAudio;
    speak.textToSpeechModule = this.ttsModule;
    speak.enabled = true;

    const mode = this.sceneObject.createComponent(TranslateMode.getTypeName()) as TranslateMode;
    mode.client = client;
    mode.camera = cam;
    mode.overlay = overlay;
    mode.indicator = indicator;
    mode.speakAloud = speak;
    mode.onDevice = this.sceneObject.createComponent(OnDeviceSpeller.getTypeName()) as OnDeviceSpeller;
    mode.setup();
    if (!this.internetModule) print("[SignSpecs] Live: no PC server set, reading the wearer's fingerspelling on-device");
    return mode;
  }

  private styleMenu(mode: string): void {
    if (this.liveLabel) this.liveLabel.text = (mode === "live" ? "● " : "") + "Live";
    if (this.teachLabel) this.teachLabel.text = (mode === "teaching" ? "● " : "") + "Teaching";
  }

  /** Small logo in the upper-right of the view, always on (like SubSpecs). */
  private buildLogo(): void {
    if (!this.logo) return;
    const o = this.obj("CornerLogo", this.cameraObject);
    const img = o.createComponent("Component.Image") as Image;
    img.mainMaterial = IMAGE_MATERIAL_ASSET.clone();
    img.mainPass.baseTex = this.logo;
    img.stretchMode = StretchMode.Stretch;
    const aspect = this.logo.getHeight() / Math.max(1, this.logo.getWidth());
    const t = o.getTransform();
    t.setLocalPosition(new vec3(15, 10, -60));
    t.setLocalScale(new vec3(this.logoWidth / 2, (this.logoWidth * aspect) / 2, 1));
  }

  // ---- helpers ---------------------------------------------------------------------------------

  private obj(name: string, parent: SceneObject): SceneObject {
    const o = global.scene.createSceneObject(name);
    o.setParent(parent);
    o.layer = parent.layer;
    return o;
  }

  /** Children go on the frame object itself; Frame moves them into its content at start. */
  private frame(name: string, parent: SceneObject, size: vec2, pos: vec3): Frame {
    const o = this.obj(name, parent);
    o.getTransform().setLocalPosition(pos);
    const f = o.createComponent(Frame.getTypeName()) as Frame;
    f.innerSize = size;
    return f;
  }

  private text(name: string, parent: SceneObject, value: string, cm: number, pos: vec3, color?: vec4): Text {
    const o = this.obj(name, parent);
    o.getTransform().setLocalPosition(pos);
    const t = o.createComponent("Component.Text") as Text;
    t.size = Math.round(cm * PX_PER_CM);
    t.horizontalAlignment = HorizontalAlignment.Center;
    t.verticalAlignment = VerticalAlignment.Center;
    t.textFill.color = color || new vec4(1, 1, 1, 1);
    t.renderOrder = 10;
    t.text = value;
    return t;
  }

  private button(name: string, parent: SceneObject, label: string, pos: vec3, size: vec2): { obj: SceneObject; button: Button; label: Text } {
    const o = this.obj(name, parent);
    o.getTransform().setLocalPosition(pos);
    const b = o.createComponent(Button.getTypeName()) as Button;
    b.setVariant({ style: "Prism" });
    b.size = new vec3(size.x, size.y, 1);
    b.initialize();
    const t = this.text(name + "Label", o, label, Math.min(1.4, size.y * 0.3), new vec3(0, 0, 0.8));
    return { obj: o, button: b, label: t };
  }

  private findMesh(o: SceneObject): RenderMeshVisual | null {
    const v = o.getComponent("Component.RenderMeshVisual") as RenderMeshVisual;
    if (v) return v;
    for (let i = 0; i < o.getChildrenCount(); i++) {
      const r = this.findMesh(o.getChild(i));
      if (r) return r;
    }
    return null;
  }
}
