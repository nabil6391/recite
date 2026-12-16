/**
 * Small numeric helpers whose exact arithmetic the results depend on (ports: keep the operation order).
 */

/** x rounded to 2 decimals as Math.round(x * 100) / 100 (round half up on the scaled value). */
export function round2(x: number): number {
  return Math.round(x * 100) / 100;
}

/** Python round(x) to an integer: half to even. */
export function pyRound(x: number): number {
  const f = Math.floor(x), d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

/** Max of a[off .. off+n-1] (n >= 1): the first value, then each strictly greater one. */
export function rowMax(a: ArrayLike<number>, off: number, n: number): number {
  let m = a[off];
  for (let k = 1; k < n; k++) if (a[off + k] > m) m = a[off + k];
  return m;
}

/** Index (0 .. n-1) of the first maximum of a[off .. off+n-1] (strict '>': the first of equal maxima). */
export function rowArgmax(a: ArrayLike<number>, off: number, n: number): number {
  let b = 0;
  for (let k = 1; k < n; k++) if (a[off + k] > a[off + b]) b = k;
  return b;
}

/** Blocks of rows (each frames x K, row-major) concatenated in order into one float32 array. */
export function concatRows(rows: readonly Float32Array[]): Float32Array {
  if (rows.length === 1) return rows[0];
  let n = 0;
  for (const r of rows) n += r.length;
  const out = new Float32Array(n);
  let o = 0;
  for (const r of rows) { out.set(r, o); o += r.length; }
  return out;
}

/**
 * Greedy CTC over `n` rows of `K` log-probs from a[0]: per row its argmax (rowArgmax: the first of equal maxima), a token when it differs
 * from the previous row's best and is not `blank`; `emit(id, t)` gets it with its row t (0 .. n-1). `prev`: the best of the row before
 * this run (-1 = none); returns the last row's best, the next run's `prev`.
 */
export function greedyCtc(a: ArrayLike<number>, n: number, K: number, blank: number, prev: number, emit: (id: number, t: number) => void): number {
  for (let t = 0; t < n; t++) {
    const best = rowArgmax(a, t * K, K);
    if (best !== prev && best !== blank) emit(best, t);
    prev = best;
  }
  return prev;
}

/** Greedy CTC collapse over pre-computed frame argmax ids. */
export function greedyIds(ids: ArrayLike<number>, blank: number, prev: number, emit: (id: number, t: number) => void): number {
  for (let t = 0; t < ids.length; t++) {
    const id = ids[t];
    if (id !== prev && id !== blank) emit(id, t);
    prev = id;
  }
  return prev;
}
