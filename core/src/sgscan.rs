//! charDp's exact semi-global scans in WebAssembly SIMD128, for the web build (recite_core.wasm): the full-Quran scan of a needle
//! (`search_full`: the best end, its first index, the runner-up away from it) and a batch of windowed alignments (`search_indexed`).
//! `SgScan` (below: one per character space, its state in the struct) is what the core's tracker runs: a `Lanes` + `Scratch` and the
//! kernels `dp` / `best` / `align`. Same numbers as the scalar loops in char_dp.rs (match +2, mismatch -1, gap 1). (Until 2026-12-10 a
//! standalone wasm module, feature module-sgscan, served the same kernels to the TypeScript tracker, removed with it.)
//!
//! The DP (row 0 and column 0 zero) for the query's last row at every reference index, H[n][j]. Lanes run different stretches of the
//! reference in lockstep ("inter-sequence" lanes over one sequence): lane l owns reference indices [l*C, l*C + C) and starts O columns
//! earlier with a zero column, as if the reference began there. That is exact once O >= 4n:
//!  - a path that consumes q query chars over w reference columns scores at most 3q - w (each diagonal step +2, every other step -1),
//!    so any path wider than 4n scores below -n;
//!  - every cell of row n is >= -n anyway (row 0 is zero in every column, then n gap steps down), in the real DP and in a lane;
//!  - so at an owned index both the real DP and the lane are the maximum over the same paths of width <= 4n (all inside the lane's
//!    columns); the made-up start column only adds paths of width > O >= 4n, which lose.
//! Lane 0 resets its column to zero where index 0 starts (the real column 0). Ties do not matter: only scores are returned.
//! The argument needs each lane's block to be at least 4n columns, because lanes 1.. start on a made-up zero column rather than the real
//! one: with a shorter block, a best path that starts at index 0 after skipping a prefix of the query for free and ends a whole block
//! away is under-scored. So streams shorter than `MIN_STREAM` (32 * MAX_QUERY: 4n for n <= 63 over 16 lanes, 4n for n <= 512 over 8
//! lanes, with room) are left to the scalar loops. The Quran's streams are 40 times longer.
//! i8x16 (16 lanes) for n <= 63 (cells stay in [-64, 126]); i16x8 (8 lanes) for n <= 512; longer queries: the caller's scalar scan.
//!
//! The SIMD is the shim's (crate::simd): wasm32 SIMD128 on the web, NEON on aarch64 (phones, Apple Silicon), SSE on x86_64 built for
//! x86-64-v3 (build.rs `recite_simd`); other native targets keep the scalar loops of char_dp.rs (the shim's portable lanes would be
//! slower than them), so this module is not built there.
#![allow(clippy::missing_safety_doc)]


use crate::simd::*;
use std::cell::RefCell;

/// The shortest stream the lanes are exact on, whatever the needle (see the module docs).
const MIN_STREAM: usize = 32 * MAX_QUERY;

const O8: usize = 256; // >= 4 * 63
const N8: usize = 63;
const O16: usize = 2048; // >= 4 * 512
/// Longest needle the kernels take.
pub const MAX_QUERY: usize = 512;
/// Id of a needle character the stream never uses (never matches; stream ids are 1..=254, padding 0).
const UNKNOWN: u8 = 255;

#[inline(always)]
fn cell8(diag: v128, up: v128, left: v128, c: v128, q: v128) -> v128 {
    let sub = v128_bitselect(i8x16_splat(2), i8x16_splat(-1), i8x16_eq(c, q));
    i8x16_max(i8x16_add(diag, sub), i8x16_sub(i8x16_max(up, left), i8x16_splat(1)))
}

#[inline(always)]
fn cell16(diag: v128, up: v128, left: v128, c: v128, q: v128) -> v128 {
    let sub = v128_bitselect(i16x8_splat(2), i16x8_splat(-1), i16x8_eq(c, q));
    i16x8_max(i16x8_add(diag, sub), i16x8_sub(i16x8_max(up, left), i16x8_splat(1)))
}

pub(crate) struct Scratch {
    res: Vec<v128>,
    qv: Vec<v128>,
    col: Vec<v128>,
    row: Vec<v128>,
    pub(crate) query: Vec<u8>,
}

/// One stream's lane layouts (the reference's ids, transposed: one vector per column), built once per reference.
pub(crate) struct Lanes {
    m: usize,
    stream: Vec<u8>,
    l8: Vec<u8>,
    c8: usize,
    l16: Vec<u8>,
    c16: usize,
}

impl Lanes {
    /// `stream`: the reference's ids (1..=255; 0 is padding). The scratch is the scans' working memory (one per Lanes).
    pub(crate) fn new(stream: Vec<u8>) -> (Lanes, Scratch) {
        let m = stream.len();
        let s = &stream;
        let c8 = m.div_ceil(16);
        let cols8 = (c8 + O8 + 3) & !3;
        let mut l8 = vec![0u8; cols8 * 16];
        let c16 = m.div_ceil(8);
        let cols16 = (c16 + O16 + 3) & !3;
        let mut l16 = vec![0u8; cols16 * 8];
        for t in 0..cols8 {
            for l in 0..16 {
                let g = (l * c8 + t) as isize - O8 as isize;
                if g >= 0 && (g as usize) < m {
                    l8[t * 16 + l] = s[g as usize];
                }
            }
        }
        for t in 0..cols16 {
            for l in 0..8 {
                let g = (l * c16 + t) as isize - O16 as isize;
                if g >= 0 && (g as usize) < m {
                    l16[t * 8 + l] = s[g as usize];
                }
            }
        }
        let z = i8x16_splat(0);
        let scratch = Scratch { res: vec![z; cols8.max(cols16)], qv: vec![z; MAX_QUERY], col: vec![z; MAX_QUERY], row: Vec::new(), query: vec![0; MAX_QUERY] };
        (Lanes { m, stream, l8, c8, l16, c16 }, scratch)
    }
}

/// One stream's lane layouts and ids (built once per character space).
pub struct SgScan {
    /// Character code -> id (1..=254), 0 = not in the stream.
    ids: Vec<u8>,
    words: Vec<i32>,
    lanes: Lanes,
    s: RefCell<Scratch>,
}

impl SgScan {
    /// None when the stream is shorter than `MIN_STREAM`, has more than 254 distinct characters, or its words are not non-decreasing (the
    /// scalar loops then).
    pub fn new(stream: &[u16], char_to_word: &[usize]) -> Option<SgScan> {
        let m = stream.len();
        if m < MIN_STREAM || char_to_word.len() < m || char_to_word.windows(2).take(m).any(|w| w[1] < w[0]) {
            return None;
        }
        let mut ids = vec![0u8; 65536];
        let mut next = 1u16;
        let mut s = vec![0u8; m];
        for (j, &c) in stream.iter().enumerate() {
            if ids[c as usize] == 0 {
                if next >= UNKNOWN as u16 {
                    return None;
                }
                ids[c as usize] = next as u8;
                next += 1;
            }
            s[j] = ids[c as usize];
        }
        let (lanes, scratch) = Lanes::new(s);
        Some(SgScan { ids, words: char_to_word[..m].iter().map(|&w| w as i32).collect(), lanes, s: RefCell::new(scratch) })
    }

    fn load(&self, s: &mut Scratch, needle: &[u16]) {
        for (i, &c) in needle.iter().enumerate() {
            let id = self.ids[c as usize];
            s.query[i] = if id == 0 { UNKNOWN } else { id };
        }
    }

    /// The full scan of `needle` (1..=MAX_QUERY characters): (best end score, its first index, the best score above 0 at an index whose
    /// word is more than `near` words from the best one's, else 0), raw: the same numbers as char_dp.rs search_full's loops.
    pub fn best(&self, needle: &[u16], near: usize) -> Option<(i32, usize, i32)> {
        let n = needle.len();
        if n == 0 || n > MAX_QUERY {
            return None;
        }
        let mut sc = self.s.borrow_mut();
        let s = &mut *sc;
        self.load(s, needle);
        Some(self.lanes.best(s, n, near.min(i32::MAX as usize) as i32, &self.words))
    }

    /// sg_align_u16(needle, stream[from..to]) for each window, raw: (best score, its end index relative to `from`, -1 = empty window).
    /// Eight windows at a time in i16x8 (fewer than four left, or a window over 30000 characters: one at a time, scalar).
    pub fn align(&self, needle: &[u16], windows: &[(usize, usize)]) -> Option<Vec<(i32, isize)>> {
        let n = needle.len();
        if n == 0 || n > MAX_QUERY {
            return None;
        }
        let mut sc = self.s.borrow_mut();
        let s = &mut *sc;
        self.load(s, needle);
        Some(self.lanes.align(s, n, windows))
    }
}

impl Lanes {
    /// The scan's row n per lane column into `res` (lane-major per column); the query's n ids are in `s.query`.
    pub(crate) fn dp(&self, s: &mut Scratch, n: usize) {
        let Scratch { res, qv, col, query: q, .. } = s;
        unsafe {
            if n <= N8 {
                for i in 0..n {
                    qv[i] = i8x16_splat(q[i] as i8);
                    col[i] = i8x16_splat(0);
                }
                let cols = self.l8.len() / 16;
                let lp = self.l8.as_ptr();
                let lane0 = u8x16(0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255);
                let mut t = 0;
                while t < cols {
                    if t == O8 {
                        for v in col[..n].iter_mut() {
                            *v = v128_and(*v, lane0);
                        }
                    }
                    let c0 = v128_load(lp.add(t * 16) as *const v128);
                    let c1 = v128_load(lp.add(t * 16 + 16) as *const v128);
                    let c2 = v128_load(lp.add(t * 16 + 32) as *const v128);
                    let c3 = v128_load(lp.add(t * 16 + 48) as *const v128);
                    let z = i8x16_splat(0);
                    let (mut u0, mut u1, mut u2, mut u3) = (z, z, z, z);
                    let mut d = z;
                    for i in 0..n {
                        let qi = qv[i];
                        let left = col[i];
                        let h0 = cell8(d, u0, left, c0, qi);
                        let h1 = cell8(u0, u1, h0, c1, qi);
                        let h2 = cell8(u1, u2, h1, c2, qi);
                        let h3 = cell8(u2, u3, h2, c3, qi);
                        col[i] = h3;
                        d = left;
                        u0 = h0;
                        u1 = h1;
                        u2 = h2;
                        u3 = h3;
                    }
                    if t + 4 > O8 {
                        res[t] = u0;
                        res[t + 1] = u1;
                        res[t + 2] = u2;
                        res[t + 3] = u3;
                    }
                    t += 4;
                }
            } else {
                for i in 0..n {
                    qv[i] = i16x8_splat(q[i] as i16);
                    col[i] = i16x8_splat(0);
                }
                let cols = self.l16.len() / 8;
                let lp = self.l16.as_ptr();
                let lane0 = u16x8(0, 65535, 65535, 65535, 65535, 65535, 65535, 65535);
                let mut t = 0;
                while t < cols {
                    if t == O16 {
                        for v in col[..n].iter_mut() {
                            *v = v128_and(*v, lane0);
                        }
                    }
                    let c0 = u16x8_extend_low_u8x16(v128_load64_zero(lp.add(t * 8) as *const u64));
                    let c1 = u16x8_extend_low_u8x16(v128_load64_zero(lp.add(t * 8 + 8) as *const u64));
                    let c2 = u16x8_extend_low_u8x16(v128_load64_zero(lp.add(t * 8 + 16) as *const u64));
                    let c3 = u16x8_extend_low_u8x16(v128_load64_zero(lp.add(t * 8 + 24) as *const u64));
                    let z = i16x8_splat(0);
                    let (mut u0, mut u1, mut u2, mut u3) = (z, z, z, z);
                    let mut d = z;
                    for i in 0..n {
                        let qi = qv[i];
                        let left = col[i];
                        let h0 = cell16(d, u0, left, c0, qi);
                        let h1 = cell16(u0, u1, h0, c1, qi);
                        let h2 = cell16(u1, u2, h1, c2, qi);
                        let h3 = cell16(u2, u3, h2, c3, qi);
                        col[i] = h3;
                        d = left;
                        u0 = h0;
                        u1 = h1;
                        u2 = h2;
                        u3 = h3;
                    }
                    if t + 4 > O16 {
                        res[t] = u0;
                        res[t + 1] = u1;
                        res[t + 2] = u2;
                        res[t + 3] = u3;
                    }
                    t += 4;
                }
            }
        }
    }

    /// The scan of the query (n ids in `s.query`, 1..=MAX_QUERY): (best end score, its first index, the best score above 0 at an index
    /// whose word (`words`, non-decreasing, one per index) is more than `near` words from the best one's, else 0), raw: the same numbers
    /// as char_dp.rs search_full's loops. Works on the lane layout: the best is a SIMD max over all columns; the runner-up the same max
    /// after the indices near the best (one interval, the words being non-decreasing) are blanked out.
    pub(crate) fn best(&self, s: &mut Scratch, n: usize, near: i32, words: &[i32]) -> (i32, usize, i32) {
        self.dp(s, n);
        let m = self.m;
        let wide = n > N8;
        let (lanes, c, o) = if wide { (8, self.c16, O16) } else { (16, self.c8, O8) };
        let res = &mut s.res;
        let get = |res: &[v128], t: usize, l: usize| -> i32 {
            unsafe {
                if wide {
                    *(res.as_ptr() as *const i16).add(t * 8 + l) as i32
                } else {
                    *(res.as_ptr() as *const i8).add(t * 16 + l) as i32
                }
            }
        };
        let blank = |res: &mut [v128], g: usize| {
            let (l, t) = (g / c, g % c + o);
            unsafe {
                if wide {
                    *(res.as_mut_ptr() as *mut i16).add(t * 8 + l) = i16::MIN
                } else {
                    *(res.as_mut_ptr() as *mut i8).add(t * 16 + l) = i8::MIN
                }
            }
        };
        let lane_max = |res: &[v128]| -> [i32; 16] {
            let mut out = [i32::MIN; 16];
            let cols = &res[o..o + c];
            if wide {
                let mut mx = i16x8_splat(i16::MIN);
                for &v in cols {
                    mx = i16x8_max(mx, v);
                }
                let a: [i16; 8] = unsafe { core::mem::transmute(mx) };
                for l in 0..8 {
                    out[l] = a[l] as i32;
                }
            } else {
                let mut mx = i8x16_splat(i8::MIN);
                for &v in cols {
                    mx = i8x16_max(mx, v);
                }
                let a: [i8; 16] = unsafe { core::mem::transmute(mx) };
                for l in 0..16 {
                    out[l] = a[l] as i32;
                }
            }
            out
        };
        for g in m..lanes * c {
            blank(res, g);
        }
        let lm = lane_max(res);
        let best = lm[..lanes].iter().copied().max().unwrap_or(i32::MIN);
        let mut bj = 0;
        for l in 0..lanes {
            if lm[l] == best {
                let mut t = o;
                while get(res, t, l) != best {
                    t += 1;
                }
                bj = l * c + t - o;
                break;
            }
        }
        let w = words;
        let wb = w[bj];
        let (lo_w, hi_w) = (wb.saturating_sub(near), wb.saturating_add(near));
        let mut lo = bj;
        while lo > 0 && w[lo - 1] >= lo_w {
            lo -= 1;
        }
        let mut hi = bj;
        while hi < m && w[hi] <= hi_w {
            hi += 1;
        }
        for g in lo..hi {
            blank(res, g);
        }
        let mut touched = [false; 16];
        if lo < hi {
            for l in (lo / c)..=((hi - 1) / c) {
                touched[l] = true;
            }
        }
        if m < lanes * c {
            touched[lanes - 1] = true;
        }
        let mut runner = 0;
        for l in 0..lanes {
            if !touched[l] {
                runner = runner.max(lm[l]);
                continue;
            }
            let mut mx = i32::MIN;
            for t in o..o + c {
                mx = mx.max(get(res, t, l));
            }
            runner = runner.max(mx);
        }
        (best, bj, runner)
    }

    /// sgAlign(query, ref.slice(from, to)) without an end cost for each window, raw: (best score, its end index relative to `from`, -1 =
    /// empty window); the query's n ids are in `s.query`. Eight windows at a time in i16x8 (fewer than four left, or a window over 30000
    /// characters: one at a time, scalar), preserving the exact tie rules.
    pub(crate) fn align(&self, s: &mut Scratch, n: usize, windows: &[(usize, usize)]) -> Vec<(i32, isize)> {
        let q = &s.query[..n];
        let st = &self.stream;
        let k = windows.len();
        let mut out = vec![(0i32, -1isize); k];
        let mut w0 = 0usize;
        while w0 + 4 <= k {
            let bw = (k - w0).min(8);
            let mut froms = [0usize; 8];
            let mut ms = [0usize; 8];
            let mut max_m = 0usize;
            for l in 0..bw {
                let (f, t) = windows[w0 + l];
                let t = t.min(st.len());
                if t > f {
                    froms[l] = f;
                    ms[l] = t - f;
                    max_m = max_m.max(t - f);
                }
            }
            if max_m == 0 {
                w0 += bw;
                continue;
            }
            if max_m > 30000 {
                break;
            }
            let row = &mut s.row;
            if row.len() < 2 * max_m + 1 {
                row.resize(2 * max_m + 1, i16x8_splat(0));
            }
            let (dp_v, ref_v) = row.split_at_mut(max_m + 1);
            for v in dp_v.iter_mut() {
                *v = i16x8_splat(0);
            }
            unsafe {
                let rp = ref_v.as_mut_ptr() as *mut i16;
                for j in 0..max_m {
                    for l in 0..8 {
                        *rp.add(j * 8 + l) = if j < ms[l] { st[froms[l] + j] as i16 } else { 0 };
                    }
                }
            }
            let mut best = [i32::MIN; 8];
            let mut best_ref = [-1isize; 8];
            for i in 0..n {
                let qc = i16x8_splat(q[i] as i16);
                let mut diag = i16x8_splat(0);
                let mut left = i16x8_splat(0);
                for j in 1..=max_m {
                    let up = dp_v[j];
                    let v = cell16(diag, up, left, ref_v[j - 1], qc);
                    diag = up;
                    dp_v[j] = v;
                    left = v;
                }
                let dp_i16 = dp_v.as_ptr() as *const i16;
                for l in 0..bw {
                    let m = ms[l];
                    if m == 0 {
                        continue;
                    }
                    if i + 1 == n {
                        for j in 1..=m {
                            let v = unsafe { *dp_i16.add(j * 8 + l) } as i32;
                            if v > best[l] {
                                best[l] = v;
                                best_ref[l] = j as isize - 1;
                            }
                        }
                    } else {
                        let v = unsafe { *dp_i16.add(m * 8 + l) } as i32;
                        if v > best[l] {
                            best[l] = v;
                            best_ref[l] = m as isize - 1;
                        }
                    }
                }
            }
            for l in 0..bw {
                if ms[l] != 0 {
                    out[w0 + l] = (best[l], best_ref[l]);
                }
            }
            w0 += bw;
        }
        for (w, &(from, to)) in windows.iter().enumerate().skip(w0) {
            let to = to.min(st.len());
            if to <= from {
                continue;
            }
            let r = &st[from..to];
            let m = r.len();
            let mut row = vec![0i32; m + 1];
            let mut best = i32::MIN;
            let mut best_ref = -1isize;
            for i in 0..n {
                let qc = q[i];
                let (mut diag, mut left) = (0i32, 0i32);
                for j in 1..=m {
                    let up = row[j];
                    let v = (diag + if qc == r[j - 1] { 2 } else { -1 }).max(up - 1).max(left - 1);
                    diag = up;
                    row[j] = v;
                    left = v;
                }
                if i + 1 == n {
                    for j in 1..=m {
                        if row[j] > best {
                            best = row[j];
                            best_ref = j as isize - 1;
                        }
                    }
                } else if row[m] > best {
                    best = row[m];
                    best_ref = m as isize - 1;
                }
            }
            out[w] = (best, best_ref);
        }
        out
    }
}

#[cfg(all(test, any(target_arch = "aarch64", target_arch = "wasm32", recite_x86simd)))]
mod tests {
    use super::*;

    /// A small deterministic generator, so the cases are the same on every run.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
    }

    /// charDp's full scan of `needle` over `stream`, the plain way: the last row of the DP (match +2, mismatch -1, gap 1), its best end
    /// score at the first index that has it, and the best score above 0 at an index more than `near` words from the best one's.
    fn scalar(stream: &[u16], words: &[usize], needle: &[u16], near: usize) -> (i32, usize, i32) {
        let m = stream.len();
        let mut prev = vec![0i32; m + 1];
        let mut cur = vec![0i32; m + 1];
        for &q in needle {
            cur[0] = 0;
            let mut left = 0;
            for j in 1..=m {
                let mut v = prev[j - 1] + if q == stream[j - 1] { 2 } else { -1 };
                v = v.max(prev[j] - 1).max(left - 1);
                cur[j] = v;
                left = v;
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        let (mut best, mut best_j) = (i32::MIN, 0);
        for j in 0..m {
            if prev[j + 1] > best {
                best = prev[j + 1];
                best_j = j;
            }
        }
        let mut runner = 0;
        for j in 0..m {
            if prev[j + 1] > runner && words[j].abs_diff(words[best_j]) > near {
                runner = prev[j + 1];
            }
        }
        (best, best_j, runner)
    }

    #[test]
    fn the_simd_scan_gives_the_scalar_numbers() {
        let mut rng = Lcg(7);
        // A stream of 20000 characters from 30 distinct ones, with 6 characters to a word.
        let stream: Vec<u16> = (0..20000).map(|_| 0x0620 + (rng.next() % 30) as u16).collect();
        let words: Vec<usize> = (0..stream.len()).map(|j| j / 6).collect();
        let sg = SgScan::new(&stream, &words).expect("the stream fits the lanes");
        for n in [1, 2, 5, 17, 40, 62, 63, 64, 65, 100, 200] {
            for _ in 0..6 {
                // Half the needles are a stretch of the stream with a few characters changed, so the best score is high and the scan has
                // something to find; the rest are random.
                let needle: Vec<u16> = if rng.next() % 2 == 0 && n < stream.len() {
                    let from = (rng.next() as usize) % (stream.len() - n);
                    let mut s = stream[from..from + n].to_vec();
                    for _ in 0..n / 8 {
                        let i = (rng.next() as usize) % n;
                        s[i] = 0x0620 + (rng.next() % 30) as u16;
                    }
                    s
                } else {
                    (0..n).map(|_| 0x0620 + (rng.next() % 30) as u16).collect()
                };
                let want = scalar(&stream, &words, &needle, 15);
                let got = sg.best(&needle, 15).expect("a needle the lanes take");
                assert_eq!(got, want, "needle of {n} characters");
            }
        }
    }

    #[test]
    fn a_stream_shorter_than_the_lanes_can_be_exact_on_is_left_to_the_scalar_loops() {
        let stream: Vec<u16> = (0..MIN_STREAM as u16 - 1).map(|j| 0x0620 + j % 30).collect();
        let words: Vec<usize> = (0..stream.len()).map(|j| j / 6).collect();
        assert!(SgScan::new(&stream, &words).is_none());
        let long: Vec<u16> = (0..MIN_STREAM as u16).map(|j| 0x0620 + j % 30).collect();
        let long_words: Vec<usize> = (0..long.len()).map(|j| j / 6).collect();
        assert!(SgScan::new(&long, &long_words).is_some());
    }
}
