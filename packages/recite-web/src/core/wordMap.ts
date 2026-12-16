/**
 * Map a word position between two word segmentations of the same ayah.
 *
 * Other engines (Tilawa's Zipformer corpus) split ~6% of ayahs differently from
 * `quran-simple` — mostly the vocative: "يَـٰٓأَيُّهَا" is one Uthmani word but
 * "يا ايها" two here. Both sides normalise to (nearly) the same letters, so a
 * word is identified by where its middle falls in the ayah's letter sequence,
 * as a fraction in [0, 1). Identical word counts map one-to-one.
 */
import { normalizeText } from './normalize.ts';

/** Letter-offset midpoint of each word, as a fraction of the ayah's letters. */
export function wordMidpoints(words: readonly string[]): number[] {
  const lens = words.map((w) => Math.max(1, normalizeText(w).replaceAll(' ', '').length));
  const total = lens.reduce((a, b) => a + b, 0);
  const out: number[] = [];
  let acc = 0;
  for (const l of lens) {
    out.push((acc + l / 2) / total);
    acc += l;
  }
  return out;
}

/** Index of the word whose letter span contains `frac`. */
export function wordAtFraction(words: readonly string[], frac: number): number {
  if (words.length === 0) return 0;
  const lens = words.map((w) => Math.max(1, normalizeText(w).replaceAll(' ', '').length));
  const total = lens.reduce((a, b) => a + b, 0);
  const target = Math.min(Math.max(frac, 0), 0.999999) * total;
  let acc = 0;
  for (let i = 0; i < lens.length; i++) {
    acc += lens[i];
    if (target < acc) return i;
  }
  return lens.length - 1;
}

/** Word `index` of `from` → the corresponding word index in `to`. */
export function mapWord(from: readonly string[], index: number, to: readonly string[]): number {
  if (from.length === to.length) return Math.min(Math.max(index, 0), to.length - 1);
  const mids = wordMidpoints(from);
  return wordAtFraction(to, mids[Math.min(Math.max(index, 0), mids.length - 1)] ?? 0);
}
