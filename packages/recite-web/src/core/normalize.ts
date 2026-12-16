/**
 * Arabic normalisation used by the tracker — port of `normalizeText`
 * (speech_quran_poc/lib/convert/alignment/alignment.dart:274).
 *
 * It is what defines a "word" for `globalIndex` purposes, so it must stay in
 * lockstep with the Dart original or cursor positions drift.
 */
export function normalizeText(text: string): string {
  const withoutTatweel = text.replaceAll('\u0640', '');
  const withoutDiacritics = withoutTatweel.replaceAll(/[\u064B-\u065F\u0670]/g, '');
  const folded = withoutDiacritics
    .replaceAll(/[ٱأإآٲٳٵ]/g, 'ا')
    .replaceAll('ؤ', 'و')
    .replaceAll('ئ', 'ي')
    .replaceAll('ء', '')
    .replaceAll('ى', 'ي')
    .replaceAll('ة', 'ه');
  const onlyArabic = folded.replaceAll(/[^\u0621-\u063A\u0641-\u064A\s]/g, ' ');
  return onlyArabic.replaceAll(/\s+/g, ' ').trim();
}

export function splitWords(normalized: string): string[] {
  return normalized.length === 0 ? [] : normalized.split(/\s+/);
}

/** Word count after normalisation — the unit `globalIndex` counts. */
export function wordCount(originalText: string): number {
  return splitWords(normalizeText(originalText)).length;
}

/**
 * Levenshtein edit distance. `cap` optionally bounds the result: any distance
 * greater than `cap` returns `cap + 1`, which lets callers cheaply reject.
 * Distances `<= cap` are always exact.
 *
 * NOTE: no row-wise early abort. The DP is NOT monotone between rows
 * (dist("a","ab") = 1 but dist("ab","ab") = 0), so "row min > cap" does not
 * imply the final distance exceeds the cap — aborting there drops real matches.
 *
 * Single-threaded: reuses scratch buffers so the hot loops in the ayah finder
 * don't allocate per call.
 */
let _bufA: Int32Array = new Int32Array(8);
let _bufB: Int32Array = new Int32Array(8);

export function levenshtein(a: string, b: string, cap = Number.POSITIVE_INFINITY): number {
  if (a === b) return 0;
  const m = a.length;
  const n = b.length;
  if (m === 0) return n > cap ? cap + 1 : n;
  if (n === 0) return m > cap ? cap + 1 : m;
  if (Math.abs(m - n) > cap) return cap + 1;
  if (cap < m && cap < n) return banded(a, b, cap);

  if (_bufA.length < n + 1) {
    _bufA = new Int32Array(n + 1);
    _bufB = new Int32Array(n + 1);
  }
  let prev = _bufA;
  let cur = _bufB;
  for (let j = 0; j <= n; j++) prev[j] = j;

  for (let i = 1; i <= m; i++) {
    cur[0] = i;
    const ca = a.charCodeAt(i - 1);
    for (let j = 1; j <= n; j++) {
      const cost = ca === b.charCodeAt(j - 1) ? 0 : 1;
      const sub = prev[j - 1] + cost;
      const del = prev[j] + 1;
      const ins = cur[j - 1] + 1;
      let v = sub;
      if (del < v) v = del;
      if (ins < v) v = ins;
      cur[j] = v;
    }
    const tmp = prev;
    prev = cur;
    cur = tmp;
  }
  return prev[n] > cap ? cap + 1 : prev[n];
}

/**
 * Ukkonen band: any alignment with cost <= cap stays within |i - j| <= cap, so
 * cells outside the band can be treated as +inf without changing any result
 * <= cap. O(cap * n) instead of O(m * n) — the finder/locator hot path, where
 * cap is ~30% of a ~15-char segment.
 */
function banded(a: string, b: string, cap: number): number {
  const m = a.length;
  const n = b.length;
  const INF = cap + 1;
  if (_bufA.length < n + 1) {
    _bufA = new Int32Array(n + 1);
    _bufB = new Int32Array(n + 1);
  }
  let prev = _bufA;
  let cur = _bufB;
  for (let j = 0; j <= n; j++) prev[j] = j <= cap ? j : INF;
  for (let i = 1; i <= m; i++) {
    const lo = Math.max(1, i - cap);
    const hi = Math.min(n, i + cap);
    cur[0] = i <= cap ? i : INF;
    if (lo > 1) cur[lo - 1] = INF;
    const ca = a.charCodeAt(i - 1);
    for (let j = lo; j <= hi; j++) {
      const sub = prev[j - 1] + (ca === b.charCodeAt(j - 1) ? 0 : 1);
      const del = j <= i - 1 + cap ? prev[j] + 1 : INF;
      const ins = cur[j - 1] + 1;
      let v = sub;
      if (del < v) v = del;
      if (ins < v) v = ins;
      if (v > INF) v = INF;
      cur[j] = v;
    }
    if (hi < n) cur[hi + 1] = INF;
    const tmp = prev;
    prev = cur;
    cur = tmp;
  }
  return prev[n] > cap ? cap + 1 : prev[n];
}

/** Character error rate (used by the debug panel and tests). */
export function cer(ref: string, hyp: string): number {
  if (ref.length === 0) return hyp.length === 0 ? 0 : 1;
  return levenshtein(ref, hyp) / ref.length;
}

/**
 * The letter head's text normalisation (= letter_ctc.lab_text / fa.py `_lab`): drop tatweel and the harakat U+064B..U+0670 and
 * U+065F, alef wasla -> alef, every other non-letter (outside U+0621..U+063A, U+0641..U+064A) -> space, collapse spaces.
 * fa.py also applies NFKC first; on quran-simple.txt that is a no-op (checked over all 6236 ayahs), so it is left out here
 * (Dart has no built-in NFKC). If you feed another text, NFKC-normalise it first. Read by the aligner (align/text.ts) and the letter
 * engines' Viterbi lexicon (tracker/letterLexicon.ts).
 */
export function labText(t: string): string {
  let out = '';
  for (let i = 0; i < t.length; i++) {
    const c = t.charCodeAt(i);
    if (c === 0x0640) continue; // tatweel
    if ((c >= 0x064b && c <= 0x0670) || c === 0x065f) continue; // harakat, superscript alef
    if (c === 0x0671) { out += 'ا'; continue; } // alef wasla -> alef
    const letter = (c >= 0x0621 && c <= 0x063a) || (c >= 0x0641 && c <= 0x064a);
    out += letter ? t[i] : (c === 0x20 || c === 0x09 || c === 0x0a || c === 0x0d ? t[i] : ' ');
  }
  return out.split(/\s+/).filter((w) => w.length > 0).join(' ');
}
