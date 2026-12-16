/**
 * Tilawa v2's token map (`tilawa-atomic-v3`, @tilawa/core 2.x `src/models-v2.json`: manifest `tokens` / `symbols`, 38 classes): blank,
 * '|' (word boundary, id 1 = `wordBoundary`), the 28 consonants, ں, the short vowels a i u, the long vowels aa ii uu (the manifest's
 * `tokens` string writes them 'A' 'I' 'U') and 'foreign' ('~').
 *
 * The SDK's tracker matches tokens against the S8 corpus's quran-transcript phoneme spelling (s8_quran.json, script 'quran-phonetic'), so
 * the runner emits each v2 token as that spelling (as asr-training tajweed/tilawa_v2/v2map.py v2_to_qps): a / i / u -> fatha / kasra /
 * damma; a long vowel -> its haraka + the corpus's two-count madd letters (ا / ۦ / ۥ, as 'مَاالِكِ'); '|' -> ' ' (charDp drops spaces);
 * 'foreign' -> nothing; the consonants and ں as they are. Gemination is not in v2's primary stream (its 'gem' aux head carries it, not run
 * here), so a geminate comes out single; charDp's alignment absorbs that.
 */

/** The 37 non-blank symbols of `tilawa-atomic-v3` as the manifest's `tokens` string writes them (token id i = V2_TOKENS[i - 1]). */
export const V2_TOKENS = '|ءبتثجحخدذرزسشصضطظعغفقكلمنهويںaiuAIU~';
/** The inventory id a v2 manifest declares (`vocab` / `inventory`). */
export const V2_INVENTORY = 'tilawa-atomic-v3';

const FATHA = 'َ', KASRA = 'ِ', DAMMA = 'ُ';
/** v2 manifest characters that are not written as themselves in the S8 corpus's spelling. */
const TO_QPS: Readonly<Record<string, string>> = {
  a: FATHA, i: KASRA, u: DAMMA,
  A: FATHA + 'اا', I: KASRA + 'ۦۦ', U: DAMMA + 'ۥۥ',
  '|': ' ', '~': '',
};

/** A v2 manifest token (one character of its `tokens`) in the S8 corpus's phoneme spelling. */
export const v2TokenToQps = (t: string): string => TO_QPS[t] ?? t;

/** Greedy v2 tokens (a string of manifest characters) in the S8 corpus's spelling, words separated by one space. */
export function v2ToQps(s: string): string {
  let out = '';
  for (const c of s) out += v2TokenToQps(c);
  return out.replace(/ +/g, ' ').trim();
}
