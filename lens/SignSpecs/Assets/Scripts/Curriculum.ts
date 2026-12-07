/**
 * Intro to ASL, Stage 1: course outline and progress rules. Pure TypeScript (no Lens globals),
 * unit-tested in lens/tests/curriculum.test.mjs.
 *
 * DRAFT: unit content, letter targets and culture notes need review by the paid, credited Deaf
 * ASL advisor before public launch (AGENTS.md). Modeled on what typical ASL 1 classes cover
 * (fingerspelling, introductions, numbers, greetings, questions, Deaf culture); this stage only
 * contains what the glasses can check today: static fingerspelling handshapes.
 */

export type UnitKind = "info" | "letters" | "words" | "stageTest";

export interface Unit {
  id: string;
  title: string;
  subtitle: string;
  kind: UnitKind;
  /** letters practised (letters), or the pool tested (stageTest) */
  letters: string[];
  /** words to spell (words) */
  words?: string[];
  /** shown but not checked (J, Z move) */
  watchOnly?: string[];
  /** info pages (info) */
  pages?: string[];
}

export const STAGE_TITLE = "Intro to ASL";
export const STAGE_SUBTITLE = "Stage 1";
// No on-screen draft label (Landen, 2026-12-07); advisor review is tracked in docs/curriculum.md.
export const COMING_NEXT = "Coming next: Numbers 1–10 · Greetings & introductions · Questions & facial expressions · Everyday signs";

const L = (s: string) => s.split("");

export const UNITS: Unit[] = [
  {
    id: "welcome", title: "Welcome", subtitle: "Deaf culture basics", kind: "info", letters: [],
    pages: [
      "ASL is its own language, with its own grammar. It is not English on the hands.",
      "Keep eye contact while signing. Looking away can mean you stopped listening.",
      "To get someone's attention: a small wave in their view, or a light tap on the shoulder.",
      "Your face is part of ASL. Eyebrows up asks yes/no; eyebrows down asks who, what, where.",
      "This stage teaches the manual alphabet. For full ASL, learn from Deaf teachers and community.",
    ],
  },
  { id: "u1", title: "Letters A–E", subtitle: "A B C D E", kind: "letters", letters: L("ABCDE") },
  { id: "u2", title: "Letters F–K", subtitle: "F G H I K", kind: "letters", letters: L("FGHIK") },
  { id: "u3", title: "Letters L–P", subtitle: "L M N O P", kind: "letters", letters: L("LMNOP") },
  { id: "u4", title: "Letters Q–U", subtitle: "Q R S T U", kind: "letters", letters: L("QRSTU") },
  { id: "u5", title: "Letters V–Y", subtitle: "V W X Y + watch J, Z", kind: "letters", letters: L("VWXY"), watchOnly: ["J", "Z"] },
  { id: "u6", title: "Spell words", subtitle: "Short words", kind: "words", letters: [], words: ["HI", "CAB", "BED", "YES", "LOVE", "ASL"] },
  { id: "final", title: "Stage 1 test", subtitle: "Mixed letters", kind: "stageTest", letters: L("ABCDEFGHIKLMNOPQRSTUVWXY") },
];

export const TEST_SIZE = 3;
export const STAGE_TEST_SIZE = 8;
/** letters that must be right in a unit test to pass */
export const PASS_COUNT = 3;
export const STAGE_PASS_COUNT = 6;

export interface ProgressData {
  passed: string[];
  missed: { [letter: string]: number };
}

export class Progress {
  data: ProgressData;

  constructor(data?: ProgressData | null) {
    this.data = data && data.passed ? { passed: data.passed.slice(), missed: Object.assign({}, data.missed || {}) } : { passed: [], missed: {} };
  }

  static parse(json: string | null | undefined): Progress {
    try {
      return new Progress(json ? JSON.parse(json) : null);
    } catch (e) {
      return new Progress(null);
    }
  }

  toJson(): string {
    return JSON.stringify(this.data);
  }

  isPassed(i: number): boolean {
    return this.data.passed.indexOf(UNITS[i].id) >= 0;
  }

  /** Unit 0 and 1 are open; every later unit opens when the one before it is passed. */
  isUnlocked(i: number): boolean {
    if (i <= 1) return true;
    return this.isPassed(i - 1);
  }

  /** First unlocked unit not yet passed (where "Continue" goes). */
  current(): number {
    for (let i = 0; i < UNITS.length; i++) if (!this.isPassed(i)) return i;
    return UNITS.length - 1;
  }

  markPassed(i: number): void {
    if (!this.isPassed(i)) this.data.passed.push(UNITS[i].id);
  }

  /** Record a test result per letter. A miss adds weight; a later hit takes one away. */
  record(letter: string, ok: boolean): void {
    const m = this.data.missed;
    if (ok) {
      if (m[letter]) m[letter] = m[letter] - 1;
      if (m[letter] <= 0) delete m[letter];
    } else m[letter] = (m[letter] || 0) + 1;
  }

  /** Letters missed most, for review. */
  weakLetters(max: number): string[] {
    const m = this.data.missed;
    return Object.keys(m).sort((a, b) => m[b] - m[a]).slice(0, max);
  }

  /**
   * Test letters for a unit: TEST_SIZE random letters from the unit (stage test: STAGE_TEST_SIZE,
   * with up to half taken from weak letters). rnd defaults to Math.random.
   */
  testLetters(i: number, rnd: () => number = Math.random): string[] {
    const u = UNITS[i];
    if (u.kind === "words") return pick(u.words || [], 2, rnd).join("").split("");
    if (u.kind === "stageTest") {
      const weak = this.weakLetters(Math.floor(STAGE_TEST_SIZE / 2)).filter((l) => u.letters.indexOf(l) >= 0);
      const rest = pick(u.letters.filter((l) => weak.indexOf(l) < 0), STAGE_TEST_SIZE - weak.length, rnd);
      return shuffle(weak.concat(rest), rnd);
    }
    return pick(u.letters, TEST_SIZE, rnd);
  }

  /** Did a test pass? correct = number of letters made in time. */
  static passes(i: number, correct: number, total: number): boolean {
    const need = UNITS[i].kind === "stageTest" ? STAGE_PASS_COUNT : Math.min(PASS_COUNT, total);
    return correct >= need;
  }
}

/** Practice steps for a unit: letters in order, or each word letter by letter. */
export function practiceSteps(i: number): { letter: string; word?: string }[] {
  const u = UNITS[i];
  if (u.kind === "words") {
    const out: { letter: string; word?: string }[] = [];
    for (const w of u.words || []) for (const c of w.split("")) out.push({ letter: c, word: w });
    return out;
  }
  return u.letters.map((l) => ({ letter: l }));
}

function shuffle<T>(a: T[], rnd: () => number): T[] {
  const b = a.slice();
  for (let i = b.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    const t = b[i];
    b[i] = b[j];
    b[j] = t;
  }
  return b;
}

function pick<T>(a: T[], n: number, rnd: () => number): T[] {
  return shuffle(a, rnd).slice(0, Math.min(n, a.length));
}
