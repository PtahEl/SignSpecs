/**
 * Say it → see it (skeleton): the wearer speaks a word; if it is in the SignSpecs vocabulary its
 * lesson opens. Reuses the SubSpecs speech pipeline idea (ASR on device).
 *
 * TODO: wire to the ASR module used in SubSpecs (AsrModule on SPECS; see
 * docs.lensstudio.com/api/lens-scripting/topics/audio-speech) and call onTranscript() with each
 * final transcript. Matching below is pure and works today.
 */
import { LessonFlow } from "./LessonFlow";

export function matchVocabulary(transcript: string, glosses: string[]): string | null {
  const t = " " + transcript.toLowerCase().replace(/[^a-z' ]/g, " ").replace(/\s+/g, " ").trim() + " ";
  // longest gloss first, so "don't understand" wins over "understand"
  const sorted = glosses.slice().sort((a, b) => b.length - a.length);
  for (const g of sorted) if (t.indexOf(" " + g.toLowerCase() + " ") >= 0) return g;
  return null;
}

@component
export class SpeechLookup extends BaseScriptComponent {
  @input lessons: LessonFlow;
  @input @hint("Paste shared/vocabulary.json") vocabularyJson: string = "";

  private glosses: string[] = [];

  onAwake(): void {
    if (this.vocabularyJson) {
      this.glosses = JSON.parse(this.vocabularyJson).entries.filter((e: any) => e.kind === "sign").map((e: any) => e.gloss);
    }
  }

  onTranscript(text: string): void {
    const g = matchVocabulary(text, this.glosses);
    if (g) this.lessons.openLesson(g);
  }
}
