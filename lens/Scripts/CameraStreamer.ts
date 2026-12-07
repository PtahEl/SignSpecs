/**
 * Captures camera frames on the Specs and streams them as JPEG to the RTX server (Path C).
 * Frames are encoded in memory and sent; nothing is written to storage.
 *
 * Two capture paths (pick with `useStreamingSession`), both from the SPECS camera docs:
 *  A) CameraModule.createStreamingSession() + StreamConfig (Lens Scripting v368+):
 *     https://docs.lensstudio.com/api/lens-scripting/CameraModule
 *     https://docs.lensstudio.com/api/lens-scripting/CameraModule.StreamingSession
 *     https://docs.lensstudio.com/api/lens-scripting/CameraModule.Frame
 *     Only the two newest frames keep pixels, so the frame's texture is encoded inside onNewFrame.
 *  B) CameraModule.createCameraRequest() + requestCamera() → Texture with CameraTextureProvider.onNewFrame
 *     (the older texture path; must be called from OnStartEvent, not onAwake).
 *     https://developers.snap.com/spectacles/about-spectacles-features/apis/camera-module
 *
 * JPEG: Base64.encodeTextureAsync(texture, onSuccess, onFailure, CompressionQuality, EncodingType.Jpg)
 *     https://docs.lensstudio.com/api/lens-scripting/Base64.encodeTextureAsync
 *
 * PERMISSIONS (verify on device, see lens/README.md checklist):
 *  * CameraModule on SPECS is "Restricted when the Lens uses internet-connected APIs" (CameraModule
 *    docs). For development, enable Experimental APIs in Project Settings. To publish, a Lens that
 *    sends camera data to a backend needs Transparent Permission (permission prompt, LED blinks
 *    while capturing) and wss://, per the Spectacles permission docs.
 *  * Camera frames show the person in front of the wearer: the Lens shows TranslateIndicator while
 *    this runs, and the server processes frames in memory only.
 */
import { TranslateClient } from "./TranslateClient";

@component
export class CameraStreamer extends BaseScriptComponent {
  @input
  @allowUndefined
  client: TranslateClient;

  @input
  @hint("Use the SPECS StreamingSession API (recommended). Off = older requestCamera texture path.")
  useStreamingSession: boolean = true;

  @input
  @hint("Frames per second to send. 10–15 is plenty for fingerspelling and keeps Wi-Fi load low.")
  sendFps: number = 12;

  @input
  @hint("Smaller side of the requested texture for the requestCamera path (pixels)")
  imageSmallerDimension: number = 480;

  @input
  @widget(new ComboBoxWidget([new ComboBoxItem("MaximumCompression", 0), new ComboBoxItem("LowQuality", 1), new ComboBoxItem("IntermediateQuality", 2)]))
  jpegQuality: number = 1;

  public onStatus: (s: string) => void = () => {};
  public framesSent = 0;

  private cameraModule: CameraModule = require("LensStudio:CameraModule");
  private session: any = null;
  private texture: Texture | null = null;
  private frameReg: any = null;
  private running = false;
  private encoding = false;
  private lastSent = -1;

  onAwake(): void {
    this.createEvent("OnDestroyEvent").bind(() => this.stop());
  }

  start(): void {
    if (this.running) return;
    this.running = true;
    try {
      if (this.useStreamingSession) this.startStreaming();
      else this.startTexturePath();
    } catch (e) {
      this.running = false;
      this.onStatus("camera error: " + e);
    }
  }

  stop(): void {
    this.running = false;
    if (this.session) {
      this.session.stop();
      this.session = null;
    }
    if (this.frameReg && this.texture) {
      (this.texture.control as CameraTextureProvider).onNewFrame.remove(this.frameReg);
    }
    this.frameReg = null;
    this.texture = null;
  }

  private startStreaming(): void {
    const cams = this.cameraModule.getCameras(); // empty in Preview: test on device
    const rgb = cams.find((c: any) => c.type == CameraModule.CameraType.Rgb);
    if (!rgb) throw "no RGB camera (getCameras() is empty in Preview; run on the Specs)";
    // smallest Streaming stream (docs list 1008×756 Yuv420 on current SPECS software)
    const streams = rgb.getStreams().filter((s: any) => s.operation == CameraModule.Operation.Streaming);
    streams.sort((a: any, b: any) => a.width * a.height - b.width * b.height);
    const stream = streams[0];
    const config = new CameraModule.StreamConfig();
    config.stream = stream;
    config.minFrameRate = Math.min(15, stream.maxFrameRate);
    this.session = this.cameraModule.createStreamingSession();
    this.session.onNewFrame.add((frame: any) => this.onFrame(frame.texture, frame.getMetadata(CameraModule.MetadataKey.TimestampNs)));
    const res = this.session.start(config);
    if (res != CameraModule.Result.Success) throw "StreamingSession.start failed: " + res;
    this.onStatus("camera streaming " + stream.width + "×" + stream.height);
  }

  private startTexturePath(): void {
    const req = CameraModule.createCameraRequest();
    req.cameraId = CameraModule.CameraId.Default_Color;
    (req as any).imageSmallerDimension = this.imageSmallerDimension;
    this.texture = this.cameraModule.requestCamera(req);
    const provider = this.texture.control as CameraTextureProvider;
    this.frameReg = provider.onNewFrame.add(() => this.onFrame(this.texture, null));
    this.onStatus("camera texture path");
  }

  private onFrame(tex: Texture, tsNs: number | null): void {
    if (!this.running || !tex || this.encoding || !this.client || !this.client.isReady) return;
    const now = getTime();
    if (now - this.lastSent < 1 / this.sendFps) return;
    this.lastSent = now;
    this.encoding = true; // one frame in flight: newest-wins, never a backlog
    const tsMs = tsNs != null ? tsNs / 1e6 : now * 1000;
    Base64.encodeTextureAsync(
      tex,
      (b64: string) => {
        this.encoding = false;
        this.client.sendJpegBase64(b64, tsMs);
        this.framesSent++;
      },
      () => {
        this.encoding = false;
        this.onStatus("JPEG encode failed");
      },
      this.jpegQuality as CompressionQuality,
      EncodingType.Jpg,
    );
  }
}
