/**
 * The model's units (Quran Phonetic Script runs, quran-transcript 0.6.4: 'ا2' = 'اا', 'ن4' = 'نننن') against the corpus's phoneme
 * spellings: expandUnit turns an emitted unit into corpus characters (the tracker's tokens), UnitLexicon turns a corpus word into the
 * unit ids the model should emit for it (the Viterbi follower's chain, the tajweed analysis's expected units; the aligner has its own vocab, align/vocab.ts).
 */

/** The model's output units (s8l10_P8_units.json): unit strings and the blank's index. */
export interface S8PhoneUnits { units: string[]; blank: number }

/**
 * Units of a model whose every unit is one character (catalog UnitSet form 'chars', e.g. Tilawa's manifest `tokens`): unit i =
 * chars[i - 1] around a blank at `blank` (its unit string is ''). UnitLexicon spells a run of k as that unit k times.
 */
export function charUnits(chars: string, blank = 0): S8PhoneUnits {
  const units = [...chars];
  units.splice(blank, 0, '');
  return { units, blank };
}

/** A unit's base and run count: 'ا4' -> ['ا', 4], 'ل' -> ['ل', 1] (a trailing number is the run length). */
export function parseUnit(u: string): [string, number] {
  const m = /^(.+?)(\d+)$/.exec(u);
  return m ? [m[1], Number(m[2])] : [u, 1];
}

/** 'ا2' -> 'اا', 'ں3' -> 'ںںں', 'ل' -> 'ل' (a trailing run length repeats the unit's text). */
export function expandUnit(u: string): string {
  const [c, k] = parseUnit(u);
  return c.repeat(k);
}

/**
 * Per corpus word: its expected unit ids (runs of the ayah's phoneme stream; a run crossing words belongs to the word it starts in).
 * Run units ('ا4') cover a run with the longest that fit; with single-character units (charUnits) a run of k is the unit k times.
 */
const EMPTY_I32 = new Int32Array(0);

export class UnitLexicon {
  private cache = new Map<number, Int32Array[]>();
  private best = new Map<string, number[]>(); // char -> available run lengths, longest first
  private id = new Map<string, number>();

  private ayahOf: (word: number) => { first: number; count: number };
  private phonemes: (word: number) => string;

  constructor(units: readonly string[], ayahOf: (word: number) => { first: number; count: number }, phonemes: (word: number) => string) {
    this.ayahOf = ayahOf;
    this.phonemes = phonemes;
    units.forEach((u, i) => {
      this.id.set(u, i);
      const [c, k] = parseUnit(u);
      const l = this.best.get(c) ?? [];
      l.push(k);
      l.sort((x, y) => y - x);
      this.best.set(c, l);
    });
  }

  word(w: number): Int32Array {
    const { first, count } = this.ayahOf(w);
    let a = this.cache.get(first);
    if (!a) {
      a = this.build(first, count);
      this.cache.set(first, a);
    }
    return a[w - first] ?? EMPTY_I32;
  }

  private build(first: number, count: number): Int32Array[] {
    const chars: string[] = [], owner: number[] = [];
    for (let i = 0; i < count; i++) for (const ch of this.phonemes(first + i)) { chars.push(ch); owner.push(i); }
    const out: number[][] = Array.from({ length: count }, () => []);
    for (let p = 0; p < chars.length; ) {
      let q = p;
      while (q < chars.length && chars[q] === chars[p]) q++;
      let left = q - p;
      const lens = this.best.get(chars[p]) ?? [];
      let at = p;
      while (left > 0) {
        const k = lens.find((x) => x <= left) ?? 0;
        if (!k) break; // a character the units do not have: no unit (the chain just lacks it)
        const id = this.id.get(k === 1 ? chars[p] : chars[p] + k) ?? this.id.get(chars[p]);
        if (id !== undefined) out[owner[at]].push(id);
        left -= k;
        at += k;
      }
      p = q;
    }
    return out.map((x) => Int32Array.from(x));
  }
}

