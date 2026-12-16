//! Numeric, audio, and greedy CTC helpers matching `packages/recite-sdk/src/core/numeric.ts` & `audio.ts`.

pub const AUDIO_SAMPLE_RATE: usize = 16_000;
pub const AUDIO_FEED_SAMPLES: usize = 1_280;
pub const AUDIO_FRAME_SEC: f64 = 0.04;
pub const AUDIO_FRAME_SAMPLES: usize = 640;

#[inline]
pub fn round2(x: f64) -> f64 {
    let y = x * 100.0;
    let r = if y.fract() == -0.5 {
        y.ceil()
    } else {
        y.round()
    } / 100.0;
    if r == 0.0 { 0.0 } else { r }
}

/// Python-compatible half-to-even rounding (`round(x)`).
#[inline]
pub fn py_round(x: f64) -> i64 {
    let fl = x.floor();
    let d = x - fl;
    if d < 0.5 {
        fl as i64
    } else if d > 0.5 {
        (fl + 1.0) as i64
    } else {
        let i = fl as i64;
        if (i & 1) == 0 { i } else { i + 1 }
    }
}

/// Maximum value in `row`. Returns `f32::NEG_INFINITY` if empty.
#[inline]
pub fn row_max(row: &[f32]) -> f32 {
    let mut best = f32::NEG_INFINITY;
    for &v in row {
        if v > best {
            best = v;
        }
    }
    best
}

/// Index of the first maximum value in `row` (strict `>`), matching JS `rowArgmax`.
#[inline]
pub fn row_argmax(row: &[f32]) -> usize {
    if row.is_empty() {
        return 0;
    }
    let mut best_i = 0usize;
    let mut best_v = row[0];
    for (i, &v) in row.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

/// Concatenate row slices into one flat `Vec<f32>`.
pub fn concat_rows(rows: &[&[f32]]) -> Vec<f32> {
    let total: usize = rows.iter().map(|r| r.len()).sum();
    let mut out = Vec::with_capacity(total);
    for r in rows {
        out.extend_from_slice(r);
    }
    out
}

/// Greedy CTC token-ID decoding across `n_rows` frames of width `n_cols`.
/// Collapses consecutive repeats, drops `blank`, and carries `*prev` across calls.
pub fn greedy_ids(rows: &[f32], n_cols: usize, blank: i32, prev: &mut i32) -> Vec<i32> {
    if n_cols == 0 || rows.is_empty() {
        return Vec::new();
    }
    let n_rows = rows.len() / n_cols;
    let mut out = Vec::new();
    for t in 0..n_rows {
        let row = &rows[t * n_cols..(t + 1) * n_cols];
        let id = row_argmax(row) as i32;
        if id != *prev && id != blank {
            out.push(id);
        }
        *prev = id;
    }
    out
}

/// Greedy CTC text decoding using `units` table.
pub fn greedy_ctc(
    rows: &[f32],
    n_cols: usize,
    units: &[String],
    blank: i32,
    prev: &mut i32,
) -> String {
    let ids = greedy_ids(rows, n_cols, blank, prev);
    let mut out = String::new();
    for id in ids {
        if let Some(u) = units.get(id as usize) {
            out.push_str(u);
        }
    }
    out
}
