/**
 * WebSocket client to the SignSpecs RTX server (server/ws_server.py).
 *
 * API used (Lens Studio 5.23+ for SPECS):
 *   InternetModule.createWebSocket(url, protocols?, options?) → WebSocket
 *     https://docs.lensstudio.com/api/lens-scripting/InternetModule
 *   WebSocket: onopen / onmessage / onerror / onclose, send(string | Uint8Array), binaryType "blob" only
 *     https://docs.lensstudio.com/api/lens-scripting/WebSocket
 * Notes from the Spectacles WebSocket guide (developers.snap.com/spectacles/about-spectacles-features/apis/web-socket):
 *   * plain ws:// needs "Experimental APIs" enabled in Project Settings, and such Lenses cannot be published;
 *     wss:// is eligible for publishing.
 *   * In Preview, WebSocket only works with Device Type Override = Spectacles/Specs.
 * Whether a LAN address (ws://192.168.x.x) is reachable from the device is not stated in the docs:
 * it is item 3 of the Lens test checklist (lens/README.md).
 */
import { ServerEvent, ServerFrame } from "./SubtitleModel";

@component
export class TranslateClient extends BaseScriptComponent {
  @input
  @allowUndefined
  internetModule: InternetModule;

  @input
  @hint("ws://<RTX PC LAN address>:8765 — type it in the Inspector, never commit it")
  serverUrl: string = "ws://PC_LAN_IP:8765";

  @input
  @hint("Same value as SIGNSPECS_SHARED_TOKEN in the server's .env")
  sharedToken: string = "";

  @input
  reconnectSeconds: number = 2.0;

  public onEvent: (e: ServerEvent) => void = () => {};
  public onFrame: (f: ServerFrame) => void = () => {};
  public onStatus: (status: string) => void = () => {};

  private socket: WebSocket | null = null;
  private ready = false;
  private wanted = false;
  private reconnectAt = -1;

  onAwake(): void {
    this.createEvent("UpdateEvent").bind(() => this.tick());
  }

  get isReady(): boolean {
    return this.ready;
  }

  connect(): void {
    this.wanted = true;
    this.open();
  }

  disconnect(): void {
    this.wanted = false;
    this.ready = false;
    if (this.socket) this.socket.close();
    this.socket = null;
  }

  /** Base64 JPEG frame (from CameraStreamer). ts in milliseconds. */
  sendJpegBase64(b64: string, tsMs: number): void {
    if (!this.ready) return;
    this.socket.send(JSON.stringify({ type: "frame", ts: Math.round(tsMs), jpeg_b64: b64 }));
  }

  /** 21 hand joints from on-device tracking (Path A / B experiments). */
  sendHand(points: number[][], isLeft: boolean, tsMs: number): void {
    if (!this.ready) return;
    this.socket.send(JSON.stringify({ type: "hand", ts: Math.round(tsMs), is_left: isLeft, points: points }));
  }

  resetLine(): void {
    if (this.ready) this.socket.send(JSON.stringify({ type: "reset" }));
  }

  private open(): void {
    if (!this.internetModule) {
      this.onStatus("no InternetModule assigned");
      return;
    }
    this.onStatus("connecting");
    const ws = this.internetModule.createWebSocket(this.serverUrl);
    ws.binaryType = "blob";
    this.socket = ws;
    ws.onopen = () => {
      ws.send(JSON.stringify({ type: "hello", token: this.sharedToken, client: "specs", lens_version: "0.1.0" }));
    };
    ws.onmessage = async (event: WebSocketMessageEvent) => {
      let text: string;
      if (event.data instanceof Blob) text = await event.data.text();
      else text = event.data as string;
      this.handle(text);
    };
    ws.onerror = () => this.onStatus("connection error");
    ws.onclose = () => {
      this.ready = false;
      this.onStatus("disconnected");
      if (this.wanted) this.reconnectAt = getTime() + this.reconnectSeconds;
    };
  }

  private handle(text: string): void {
    let msg: any;
    try {
      msg = JSON.parse(text);
    } catch (e) {
      return;
    }
    if (msg.type === "welcome") {
      this.ready = true;
      this.onStatus("connected: " + (msg.coverage || ""));
    } else if (msg.type === "event") {
      this.onEvent(msg as ServerEvent);
    } else if (msg.type === "frame") {
      this.onFrame(msg as ServerFrame);
    } else if (msg.type === "error") {
      this.onStatus("server: " + msg.message);
    }
  }

  private tick(): void {
    if (this.reconnectAt > 0 && getTime() >= this.reconnectAt) {
      this.reconnectAt = -1;
      if (this.wanted) this.open();
    }
  }
}
