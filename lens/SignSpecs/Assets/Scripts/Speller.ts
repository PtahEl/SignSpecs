/**
 * On-device Live fallback: turns a stream of per-frame letter guesses (TemplateMatcher on the
 * wearer's own tracked hand) into subtitle events, the same shape the RTX server sends.
 * A letter counts once it is held steadily; a pause ends the word, which is then spoken aloud.
 *
 * Pure TypeScript, no Lens globals; unit-tested in lens/tests/speller.test.mjs.
 */
import { ServerEvent } from "./SubtitleModel";

export interface SpellerOptions {
  minConfidence: number; // guess must be at least this confident
  holdSeconds: number; // ...and the same letter held this long
  wordGapSeconds: number; // no letter shape for this long ends the word
  maxWords: number; // words kept on the subtitle line
}

export const DEFAULT_SPELLER: SpellerOptions = { minConfidence: 0.7, holdSeconds: 0.8, wordGapSeconds: 1.5, maxWords: 6 };

export class Speller {
  private words: string[] = [];
  private partial = "";
  private candidate: string | null = null;
  private candidateSince = 0;
  private lastEmitted: string | null = null; // must release before the same letter repeats
  private lastLetterAt = -1;
  private lastActiveAt = -1;
  private opts: SpellerOptions;

  constructor(opts?: Partial<SpellerOptions>) {
    this.opts = { ...DEFAULT_SPELLER, ...(opts || {}) };
  }

  /** letter = best guess this frame (null when no hand). Returns events to apply, oldest first. */
  feed(letter: string | null, confidence: number, now: number): ServerEvent[] {
    const out: ServerEvent[] = [];
    const ok = letter !== null && confidence >= this.opts.minConfidence;
    if (ok) this.lastActiveAt = now;
    if (!ok) {
      this.candidate = null;
      this.lastEmitted = null;
    } else if (letter !== this.candidate) {
      this.candidate = letter;
      this.candidateSince = now;
      if (letter !== this.lastEmitted) this.lastEmitted = null;
    } else if (letter !== this.lastEmitted && now - this.candidateSince >= this.opts.holdSeconds) {
      this.lastEmitted = letter;
      this.partial += letter;
      this.lastLetterAt = now;
      out.push(this.event("letter", letter, confidence, now));
    }
    if (this.partial && now - Math.max(this.lastLetterAt, this.lastActiveAt) >= this.opts.wordGapSeconds) {
      const word = this.partial;
      this.words.push(word);
      if (this.words.length > this.opts.maxWords) this.words.shift();
      this.partial = "";
      this.lastLetterAt = -1;
      out.push(this.event("word", word, 1, now));
    }
    return out;
  }

  reset(): void {
    this.words = [];
    this.partial = "";
    this.candidate = null;
    this.lastEmitted = null;
    this.lastLetterAt = -1;
  }

  private event(kind: "letter" | "word", text: string, confidence: number, now: number): ServerEvent {
    const line = this.words.join(" ") + (this.partial ? (this.words.length ? " " : "") + this.partial : "");
    return { type: "event", event: kind, text, confidence, letter_or_sign: kind === "letter" ? "letter" : "word", timestamp: now, line, partial: this.partial };
  }
}
