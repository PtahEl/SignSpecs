/**
 * Subtitle state for Translate mode. Pure TypeScript (no Lens globals), unit-tested in Node
 * (lens/tests/subtitle.test.mjs). SubtitleOverlay.ts renders what this produces.
 *
 * Consumes the server's messages (server/ws_server.py protocol):
 *   {type:"event", event:"letter"|"word"|"sign"|"not_recognized", text, confidence, letter_or_sign, timestamp, line, partial}
 *   {type:"frame", hand_seen, anchor:[x,y]|null, guess:{text,confidence}|null, line}
 */

export interface ServerEvent {
  type: "event";
  event: "letter" | "word" | "sign" | "not_recognized";
  text: string;
  confidence: number;
  letter_or_sign: string;
  timestamp: number;
  line: string;
  partial: string;
}

export interface ServerFrame {
  type: "frame";
  timestamp: number;
  hand_seen: boolean;
  dominant: string | null;
  anchor: [number, number] | null;
  line: string;
  guess: { text: string; confidence: number } | null;
}

export type ConfidenceLevel = "high" | "medium" | "low" | "none";

export interface SubtitleView {
  line: string;          // finished words
  partial: string;       // letters of the word being spelled (shown highlighted)
  status: string;        // e.g. "not recognized", or "" when nothing to say
  confidence: number;    // of the most recent letter/word/sign, 0..1
  level: ConfidenceLevel;
  meter: string;         // text confidence meter, e.g. "●●●○"
  anchor: [number, number] | null; // smoothed signer head position, normalized image coords
  handSeen: boolean;
}

export function confidenceLevel(c: number, threshold: number): ConfidenceLevel {
  if (c <= 0) return "none";
  if (c >= Math.max(threshold + 0.25, 0.85)) return "high";
  if (c >= threshold) return "medium";
  return "low";
}

export function confidenceMeter(c: number, steps = 4): string {
  const n = Math.max(0, Math.min(steps, Math.round(c * steps)));
  let s = "";
  for (let i = 0; i < steps; i++) s += i < n ? "●" : "○";
  return s;
}

export class SubtitleModel {
  private line = "";
  private partial = "";
  private status = "";
  private statusUntil = 0;
  private confidence = 0;
  private anchor: [number, number] | null = null;
  private anchorSeenAt = -1e9;
  private handSeen = false;
  /** Words or signs that just became final; the speak-aloud feature reads and clears this. */
  public spokenQueue: string[] = [];

  constructor(
    private threshold = 0.6,
    private statusHoldS = 1.5,
    private anchorSmoothing = 0.3, // 0 = frozen, 1 = no smoothing
    private anchorTimeoutS = 2.0,
  ) {}

  applyEvent(e: ServerEvent, now: number): void {
    this.line = wordsOnly(e.line, e.partial);
    this.partial = e.partial;
    if (e.event === "not_recognized") {
      this.status = "not recognized";
      this.statusUntil = now + this.statusHoldS;
      this.confidence = e.confidence;
      return;
    }
    this.status = "";
    this.confidence = e.confidence;
    if (e.event === "word" || e.event === "sign") this.spokenQueue.push(displayText(e));
  }

  applyFrame(f: ServerFrame, now: number): void {
    this.handSeen = f.hand_seen;
    if (f.anchor) {
      if (!this.anchor || now - this.anchorSeenAt > this.anchorTimeoutS) {
        this.anchor = [f.anchor[0], f.anchor[1]];
      } else {
        const a = this.anchorSmoothing;
        this.anchor = [this.anchor[0] + a * (f.anchor[0] - this.anchor[0]), this.anchor[1] + a * (f.anchor[1] - this.anchor[1])];
      }
      this.anchorSeenAt = now;
    }
  }

  clear(): void {
    this.line = "";
    this.partial = "";
    this.status = "";
    this.confidence = 0;
    this.spokenQueue = [];
  }

  view(now: number): SubtitleView {
    const status = now < this.statusUntil ? this.status : "";
    const anchor = now - this.anchorSeenAt <= this.anchorTimeoutS ? this.anchor : null;
    return {
      line: this.line,
      partial: this.partial,
      status,
      confidence: this.confidence,
      level: status ? "low" : confidenceLevel(this.confidence, this.threshold),
      meter: confidenceMeter(this.confidence),
      anchor,
      handSeen: this.handSeen,
    };
  }
}

/** The server's `line` includes the partial word at the end; split it off. */
function wordsOnly(line: string, partial: string): string {
  if (partial && line.endsWith(partial)) return line.slice(0, line.length - partial.length).trim();
  return line;
}

/** Sign ids look like "sign_thank_you"; show the gloss. */
export function displayText(e: { text: string; event: string }): string {
  if (e.event === "sign" && e.text.indexOf("sign_") === 0) return e.text.slice(5).replace(/_/g, " ");
  return e.text;
}
