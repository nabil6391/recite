//! An output head on one of the encoder's taps (tz_head_*): our P8x2 phoneme heads trained on the frozen ternary Tilawa v2 Lite (asr-training
//! tajweed/tilawa_v2 export_heads_v2.py -> scripts/export-tz-head.py), run after tz_step on that step's tap. Row-local (no state across
//! windows): every window gives its own rows, so the head streams with the encoder's window and needs no reset.
//!
//! Per window: the tap's rows x [R][d] (tap 2 = stack 1's output, 16 rows at 50 Hz; tap ns + 1 = the encoder output, 8 rows at 40 ms), then
//!  1. (optional, 'down') v2's inter1_downsample: row j = w0 x[2j] + w1 x[2j + 1] (2 weights, softmax applied by the export): 50 -> 25 Hz;
//!  2. pairing: two consecutive 40 ms rows concatenated -> one 80 ms row of 2d;
//!  3. LayerNorm(2d, eps 1e-5) -> Linear 2d -> hid -> GELU (exact, erf) -> Linear hid -> slots * K;
//!  4. log_softmax over each slot's K classes. The output [rows][slots][K] read flat is [rows * slots][K]: 40 ms rows in time order (slot-major).
//! A window always starts on an even 40 ms row (8 per window), so the pairs line up with the whole-utterance view the heads were exported on.
//!
//! File (export-tz-head.py): the encoder's TZC1 format (lib.rs parse), tensors 'head_config' (f32 [version 1, tap, d, down 0 / 1, hid,
//! slots, K]), 'down' [2] (when down = 1), 'norm.weight' / 'norm.bias' [2d], 'l1.weight' [2d][hid], 'l1.bias' [hid], 'l2.weight'
//! [hid][slots K], 'l2.bias' [slots K]; the matrices f32 (kind 0) or int8 + per-column scales (kind 3), decoded to f32 at load.
use crate::mathf::Mathf;
use super::kern::dense;
use super::{parse, CHUNK, ERR, OUT, ST};

pub(crate) struct Head {
    tap: usize,
    /// the tap's rows per window and width
    rin: usize,
    d: usize,
    down: Option<[f32; 2]>,
    ln_w: *const f32,
    ln_b: *const f32,
    w1: *const f32,
    b1: *const f32,
    w2: *const f32,
    b2: *const f32,
    hid: usize,
    slots: usize,
    k: usize,
    /// 80 ms rows per window
    rows: usize,
    x: Vec<f32>,
    h: Vec<f32>,
    lp: Vec<f32>,
    _owned: Vec<Vec<f32>>,
}

pub(crate) static mut HD: Option<Head> = None;

fn fail(name: &str) -> i32 {
    let b = name.as_bytes();
    let n = b.len().min(255);
    unsafe {
        ERR[..n].copy_from_slice(&b[..n]);
        ERR[n] = 0;
    }
    3
}

/// Load a head file (after tz_init: the head is checked against the encoder's shape). 0 = ok, 1 / 2 = not a TZC1 file, 3 = a missing or
/// misshapen tensor (tz_err names it), 4 = a config this encoder cannot feed, 5 = no encoder loaded.
#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_head_init(base: *const u8, len: usize) -> i32 {
    let st = match ST.as_ref() {
        Some(s) => s,
        None => return 5,
    };
    let (m, owned) = match parse(base, len) {
        Ok(x) => x,
        Err(e) => return e,
    };
    let f32s = |name: &str, n: usize| -> Option<*const f32> {
        match m.get(name) {
            Some(t) if t.kind == 0 && t.dims.iter().product::<usize>() == n => Some(t.ptr as *const f32),
            _ => None,
        }
    };
    let cfg = match m.get("head_config") {
        Some(t) if t.kind == 0 && t.dims.iter().product::<usize>() == 7 => core::slice::from_raw_parts(t.ptr as *const f32, 7).iter().map(|&v| v as usize).collect::<Vec<usize>>(),
        _ => return fail("head_config"),
    };
    let ns = st.cfg.dims.len();
    let (tap, d, down, hid, slots, k) = (cfg[1], cfg[2], cfg[3], cfg[4], cfg[5], cfg[6]);
    if cfg[0] != 1 || tap > ns + 1 || down > 1 || hid == 0 || hid % 4 != 0 || slots == 0 || k < 2 {
        return 4;
    }
    let (rin, width) = if tap == ns + 1 { (OUT, st.cfg.out_dim) } else if tap == 0 { (CHUNK, st.cfg.dims[0]) } else { (CHUNK, st.cfg.dims[tap - 1]) };
    let r40 = rin >> down; // 40 ms rows after the optional downsampling
    if d != width || r40 % 2 != 0 || (r40 / 2) * slots != OUT {
        return 4; // the head's 40 ms slots must line up with the CTC's 8 rows per window
    }
    let rows = r40 / 2;
    let nout = slots * k;
    let dn = if down == 1 {
        match f32s("down", 2) {
            Some(p) => Some([*p, *p.add(1)]),
            None => return fail("down"),
        }
    } else {
        None
    };
    let get = |name: &str, n: usize| f32s(name, n).ok_or(name.to_string());
    let r = (|| -> Result<[*const f32; 6], String> {
        Ok([get("norm.weight", 2 * d)?, get("norm.bias", 2 * d)?, get("l1.weight", 2 * d * hid)?, get("l1.bias", hid)?, get("l2.weight", hid * nout)?, get("l2.bias", nout)?])
    })();
    let [ln_w, ln_b, w1, b1, w2, b2] = match r {
        Ok(p) => p,
        Err(name) => return fail(&name),
    };
    HD = Some(Head { tap, rin, d, down: dn, ln_w, ln_b, w1, b1, w2, b2, hid, slots, k, rows, x: vec![0.0; rows * 2 * d], h: vec![0.0; rows * hid], lp: vec![0.0; rows * nout], _owned: owned });
    0
}

/// The tap the loaded head reads (tz_tap index; -1 = no head): with the encoder on the GPU, that tap is read back into tz_tap(i) before tz_head().
#[cfg_attr(feature = "module-zipformer", no_mangle)]
#[cfg_attr(not(any(feature = "gpu", feature = "module-zipformer")), allow(dead_code))]
pub unsafe extern "C" fn tz_head_tap() -> i32 {
    HD.as_ref().map_or(-1, |h| h.tap as i32)
}

/// Classes per 40 ms row of the head (its K; 0 = no head loaded).
#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_head_k() -> usize {
    HD.as_ref().map_or(0, |h| h.k)
}

/// 40 ms rows the head gives per window (rows * slots = 8, the CTC's).
#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_head_rows() -> usize {
    HD.as_ref().map_or(0, |h| h.rows * h.slots)
}

/// erf (Abramowitz & Stegun 7.1.26, |error| < 1.5e-7), in f64
fn erf(x: f64) -> f64 {
    let s = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp_();
    s * y
}

/// The head on the last tz_step's tap: log-probs [tz_head_rows()][tz_head_k()] (null without a head).
#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_head() -> *const f32 {
    let (st, hd) = match (ST.as_ref(), HD.as_mut()) {
        (Some(s), Some(h)) => (s, h),
        _ => return core::ptr::null(),
    };
    let (d, rows, hid, k) = (hd.d, hd.rows, hd.hid, hd.k);
    let t = &st.taps[hd.tap][..hd.rin * d];
    let d2 = 2 * d;
    // 1 + 2: (inter1_downsample) and pairing into x [rows][2d]
    for j in 0..2 * rows {
        let o = &mut hd.x[j * d..(j + 1) * d]; // row j / 2, half j % 2 = x[(j / 2) * 2d + (j % 2) * d ..]
        match hd.down {
            Some([w0, w1]) => {
                for c in 0..d {
                    o[c] = t[2 * j * d + c] * w0 + t[(2 * j + 1) * d + c] * w1;
                }
            }
            None => o.copy_from_slice(&t[j * d..(j + 1) * d]),
        }
    }
    // 3: LayerNorm (biased variance, eps 1e-5)
    for r in 0..rows {
        let x = &mut hd.x[r * d2..(r + 1) * d2];
        let mean = x.iter().map(|&v| v as f64).sum::<f64>() / d2 as f64;
        let var = x.iter().map(|&v| (v as f64 - mean) * (v as f64 - mean)).sum::<f64>() / d2 as f64;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for c in 0..d2 {
            x[c] = ((x[c] as f64 - mean) * inv) as f32 * *hd.ln_w.add(c) + *hd.ln_b.add(c);
        }
    }
    dense(hd.x.as_ptr(), rows, d2, hd.w1, hd.b1, hid, hd.h.as_mut_ptr());
    for v in hd.h.iter_mut() {
        let x = *v as f64;
        *v = (0.5 * x * (1.0 + erf(x * core::f64::consts::FRAC_1_SQRT_2))) as f32;
    }
    dense(hd.h.as_ptr(), rows, hid, hd.w2, hd.b2, hd.slots * k, hd.lp.as_mut_ptr());
    // 4: log_softmax per slot
    for r in hd.lp.chunks_mut(k) {
        let mx = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lse = mx + r.iter().map(|v| (v - mx).exp_()).sum::<f32>().ln_();
        for v in r.iter_mut() {
            *v -= lse;
        }
    }
    hd.lp.as_ptr()
}
