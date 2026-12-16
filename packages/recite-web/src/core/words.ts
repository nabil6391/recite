/**
 * Word positions shared by the tracker, the tajweed analysis and the aligner: PortableWord (a position that survives a change of word
 * segmentation of the ayah) and the corpus-word helpers built on it.
 */
import type { QuranCorpus } from './corpus.ts';
import { UnitLexicon } from './units.ts';
import { wordAtFraction, wordMidpoints } from './wordMap.ts';

/** A word position that survives a change of word segmentation. */
export interface PortableWord {
  surah: number;
  ayah: number;
  /** Word index in the sender's segmentation of the ayah. */
  word: number;
  /** Words in the sender's segmentation of the ayah. */
  count: number;
  /** Letter-offset midpoint of the word within the ayah, 0..1. */
  frac: number;
}

/** The plain (quran-simple style) words of an ayah in the corpus's segmentation. */
export function ayahPlainWords(c: QuranCorpus, surah: number, ayah: number): string[] {
  const first = c.ayahFirstWord(surah, ayah);
  return c.plain.slice(first, first + c.ayahWordCount(surah, ayah));
}

/** The index of a PortableWord in another segmentation `words` of its ayah: its own index if the word counts agree, else by letter fraction. */
export function wordIndexIn(words: readonly string[], at: { word: number; count: number; frac: number }): number {
  return at.count === words.length ? at.word : wordAtFraction(words, at.frac);
}

/** Corpus word `w` as a PortableWord. */
export function portableWord(c: QuranCorpus, w: number): PortableWord {
  const surah = c.wordSurah[w]!, ayah = c.wordAyah[w]!, word = c.wordInAyah[w]!;
  const words = ayahPlainWords(c, surah, ayah);
  return { surah, ayah, word, count: words.length, frac: wordMidpoints(words)[word] ?? 0 };
}

/** The corpus word of a PortableWord in the corpus's own segmentation (word clamped to the ayah's last), or -1 if no such ayah. */
export function corpusWord(c: QuranCorpus, at: { surah: number; ayah: number; word: number }): number {
  return c.hasAyah(at.surah, at.ayah) ? c.wordIndex(at.surah, at.ayah, Math.min(at.word, c.ayahWordCount(at.surah, at.ayah) - 1)) : -1;
}

/** First word and word count of the ayah of corpus word `w`. */
export function ayahOfWord(c: QuranCorpus, w: number): { first: number; count: number } {
  const sr = c.wordSurah[w]!, ay = c.wordAyah[w]!;
  return { first: c.ayahFirstWord(sr, ay), count: c.ayahWordCount(sr, ay) };
}

/** The units lexicon of the corpus's phoneme spellings (expected unit ids per word). */
export function corpusLexicon(c: QuranCorpus, units: readonly string[]): UnitLexicon {
  return new UnitLexicon(units, (w) => ayahOfWord(c, w), (w) => c.wordPhonemes(w));
}
