//! The S8-L10 P8 cached step core on CPU: 8 FastConformer blocks + the P8 phoneme head, for one streaming step of 6 frames
//! (C = 4 new + R = 2 look-ahead), with the k/v/conv caches (70 frames of left context) kept in this module's memory.
//! Same computation as s8l10_P8_core_C4R2_L70_nb8.onnx (see simd/tools/export.py for the weight file and its order):
//!   x += 0.5 FFN1(LN x); x += MHSA_relpos(LN x | k/v cache); x += Conv(LN x | conv cache); x += 0.5 FFN2(LN x); x = LN x
//!   head: rows 0..4 -> LN -> 512x768 -> GELU(erf) -> 768xNOUT -> [8, NOUT/2] log-softmax (P8 phonemes: 156; L8 letters: 76).
//! Ternary matrices go through the kernels in lib.rs (mode 0 = r8 relaxed int8, 4 = r16 relaxed int8 with int16 accumulators,
//! 1 = i16 int8, 2 = fp32; natively on aarch64 also 6 = r8mm, the i8mm smmla kernel: all the same numbers), with the bias, the SiLU of the FFN hidden layer and the residual add fused into their last-block flush;
//! the rest is fp32 SIMD here.
use super::{mm_f32_g, mm_i16_g, quant, tick, Epi, MR, QB};
use crate::simd::*; use super::Mathf;

const D: usize = 512;
const H: usize = 8;
const DH: usize = 64;
const LC: usize = 70;
const NK: usize = LC + MR; // 76 keys
const PADC: usize = 4;
const NP: usize = 81; // relative positions
const FF: usize = 2048;
const HID: usize = 768;
const G: usize = 2; // tile groups the weight file was packed with
const PER_LAYER: usize = 39;

#[derive(Clone, Copy)]
struct Tern {
    codes: *const u8,
    #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
    tmac: *const u8,
    scales: *const f32,
    bias: *const f32,
    k: usize,
    n: usize,
}

#[derive(Clone, Copy)]
struct Layer {
    ln_ff1: (*const f32, *const f32),
    ff1a: Tern,
    ff1b: Tern,
    ln_att: (*const f32, *const f32),
    qkv: Tern,
    pos_u: *const f32,
    pos_v: *const f32,
    p: *const f32,
    out: Tern,
    ln_conv: (*const f32, *const f32),
    pw1: Tern,
    dw_w: *const f32,
    dw_b: *const f32,
    pw2: Tern,
    ln_ff2: (*const f32, *const f32),
    ff2a: Tern,
    ff2b: Tern,
    ln_out: (*const f32, *const f32),
}

/// Self-conditioning (interCTC) after block `after`: x += alpha * (softmax(x W^T + b) Wp + bp), over SC_N (1025 padded to 1032) classes.
#[derive(Clone, Copy)]
struct Sc {
    after: usize,
    alpha: f32,
    w: *const f32,  // [512][1032]
    b: *const f32,  // [1032] (padding: -1e30)
    pw: *const f32, // [1032][512] (padding: zeros)
    pb: *const f32, // [512]
}
const SC_N: usize = 1032;

struct State {
    sc: Option<Sc>,
    scp: Vec<f32>,
    layers: Vec<Layer>,
    head_ln: (*const f32, *const f32),
    head_w1: *const f32,
    head_b1: *const f32,
    head_w2: *const f32,
    head_b2: *const f32,
    kc: Vec<f32>,
    vc: Vec<f32>,
    cc: Vec<f32>,
    x: Vec<f32>,
    xn: Vec<f32>,
    h: Vec<f32>,
    y: Vec<f32>,
    qkv: Vec<f32>,
    att: Vec<f32>,
    seq: Vec<f32>,
    xq: Vec<i8>,
    xq16: Vec<i16>,
    /// mode 7's float accumulators [MR][n] / 4 (mm_sme)
    #[cfg(target_arch = "aarch64")]
    yf: Vec<v128>,
    #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
    luts: Vec<v128>,
    #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
    _tmac_buf: Vec<u8>,
    xs: Vec<f32>,
    rs: Vec<i32>,
    hh: Vec<f32>,
    ho: Vec<f32>,
    pub lp: Vec<f32>,
    nout: usize,
}

static mut ST: Option<State> = None;

fn st() -> &'static mut State {
    unsafe { (*core::ptr::addr_of_mut!(ST)).as_mut().unwrap() }
}

/// `base`: the weight file (simd/tools/export.py) copied into this module's memory. Returns 0 or an error code.
#[cfg_attr(feature = "module-fastconformer", no_mangle)]
pub unsafe extern "C" fn core_init(base: *const u8, layers: usize, nout: usize) -> i32 {
    if nout == 0 || nout % 4 != 0 {
        return 3;
    }
    if &*(base as *const [u8; 4]) != b"S8T1" {
        return 1;
    }
    let cnt = *(base.add(4) as *const u32) as usize;
    // + 5 tensors when the core has a self-conditioning block (Naml Letters Plus, L10): meta [after-layer, alpha], head W^T, bias, proj W^T, bias
    let has_sc = cnt == layers * PER_LAYER + 6 + 5;
    if cnt != layers * PER_LAYER + 6 && !has_sc {
        return 2;
    }
    let offs = base.add(8) as *const u32;
    let mut i = 0usize;
    let mut next = || {
        let p = base.add(*offs.add(i) as usize);
        i += 1;
        p
    };
    let mut ls = Vec::new();
    for _ in 0..layers {
        let mut f = || next() as *const f32;
        macro_rules! ln {
            () => {
                (f(), f())
            };
        }
        macro_rules! mat {
            ($k:expr, $n:expr) => {{
                let codes = f() as *const u8;
                Tern {
                    codes,
                    #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
                    tmac: core::ptr::null(),
                    scales: f(),
                    bias: f(),
                    k: $k,
                    n: $n,
                }
            }};
        }
        let ln_ff1 = ln!();
        let ff1a = mat!(D, FF);
        let ff1b = mat!(FF, D);
        let ln_att = ln!();
        let qkv = mat!(D, 3 * D);
        let pos_u = f();
        let pos_v = f();
        let p = f();
        let out = mat!(D, D);
        let ln_conv = ln!();
        let pw1 = mat!(D, 2 * D);
        let dw_w = f();
        let dw_b = f();
        let pw2 = mat!(D, D);
        let ln_ff2 = ln!();
        let ff2a = mat!(D, FF);
        let ff2b = mat!(FF, D);
        let ln_out = ln!();
        ls.push(Layer { ln_ff1, ff1a, ff1b, ln_att, qkv, pos_u, pos_v, p, out, ln_conv, pw1, dw_w, dw_b, pw2, ln_ff2, ff2a, ff2b, ln_out });
    }
    let mut f = || next() as *const f32;
    let head_ln = (f(), f());
    let (head_w1, head_b1, head_w2, head_b2) = (f(), f(), f(), f());
    let sc = if has_sc {
        let meta = f();
        Some(Sc { after: *meta as usize, alpha: *meta.add(1), w: f(), b: f(), pw: f(), pb: f() })
    } else {
        None
    };
    let nl = layers;
    *core::ptr::addr_of_mut!(ST) = Some(State {
        sc,
        scp: if has_sc { vec![0.0; MR * SC_N] } else { Vec::new() },
        layers: ls,
        head_ln,
        head_w1,
        head_b1,
        head_w2,
        head_b2,
        kc: vec![0.0; nl * H * LC * DH],
        vc: vec![0.0; nl * H * LC * DH],
        cc: vec![0.0; nl * PADC * D],
        x: vec![0.0; MR * D],
        xn: vec![0.0; MR * FF],
        h: vec![0.0; MR * FF],
        y: vec![0.0; MR * FF],
        qkv: vec![0.0; MR * 3 * D],
        att: vec![0.0; MR * D],
        seq: vec![0.0; (PADC + MR + 4) * D],
        xq: vec![0; MR * FF],
        xq16: vec![0; MR * FF],
        #[cfg(target_arch = "aarch64")]
        yf: Vec::new(),
        #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
        luts: vec![i8x16_splat(0); MR * FF / 2],
        #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
        _tmac_buf: Vec::new(),
        xs: vec![0.0; MR * FF / QB],
        rs: vec![0; MR * FF / QB],
        hh: vec![0.0; 4 * HID],
        ho: vec![0.0; 4 * nout],
        lp: vec![0.0; 4 * nout],
        nout,
    });
    0
}

#[cfg_attr(feature = "module-fastconformer", no_mangle)] #[allow(dead_code)]
pub extern "C" fn core_has_tmac() -> i32 {
    if cfg!(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))) { 1 } else { 0 }
}

#[cfg_attr(feature = "module-fastconformer", no_mangle)]
pub extern "C" fn core_reset() {
    let s = st();
    s.kc.fill(0.0);
    s.vc.fill(0.0);
    s.cc.fill(0.0);
    super::fe::fe_reset();
}
#[cfg_attr(feature = "module-fastconformer", no_mangle)]
pub extern "C" fn core_frames() -> *mut f32 {
    st().x.as_mut_ptr()
}
#[cfg_attr(feature = "module-fastconformer", no_mangle)]
pub extern "C" fn core_logprobs() -> *const f32 {
    st().lp.as_ptr()
}

#[inline(always)]
unsafe fn hsum(v: v128) -> f32 {
    f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v) + f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v)
}

/// LayerNorm over the last dim (eps 1e-5), rows x d.
unsafe fn layernorm(x: *const f32, rows: usize, d: usize, w: *const f32, b: *const f32, out: *mut f32) {
    for r in 0..rows {
        let xr = x.add(r * d);
        let mut s = f32x4_splat(0.0);
        let mut i = 0;
        while i < d {
            s = f32x4_add(s, v128_load(xr.add(i) as *const v128));
            i += 4;
        }
        let mean = hsum(s) / d as f32;
        let mv = f32x4_splat(mean);
        let mut q = f32x4_splat(0.0);
        i = 0;
        while i < d {
            let t = f32x4_sub(v128_load(xr.add(i) as *const v128), mv);
            q = f32x4_add(q, f32x4_mul(t, t));
            i += 4;
        }
        let inv = f32x4_splat(1.0 / (hsum(q) / d as f32 + 1e-5).sqrt());
        i = 0;
        while i < d {
            let t = f32x4_mul(f32x4_sub(v128_load(xr.add(i) as *const v128), mv), inv);
            let o = f32x4_add(f32x4_mul(t, v128_load(w.add(i) as *const v128)), v128_load(b.add(i) as *const v128));
            v128_store(out.add(r * d + i) as *mut v128, o);
            i += 4;
        }
    }
}

/// exp on f32x4 (Cephes expf: x = n ln2 + r, degree-6 polynomial; ~1 ulp on [-87, 88]).
#[inline(always)]
unsafe fn exp4(x: v128) -> v128 {
    let x = f32x4_min(f32x4_max(x, f32x4_splat(-87.3)), f32x4_splat(88.7));
    let n = f32x4_nearest(f32x4_mul(x, f32x4_splat(core::f32::consts::LOG2_E)));
    let r = f32x4_sub(f32x4_sub(x, f32x4_mul(n, f32x4_splat(0.693359375))), f32x4_mul(n, f32x4_splat(-2.12194440e-4)));
    let mut p = f32x4_splat(1.9875691500e-4);
    for c in [1.3981999507e-3f32, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1] {
        p = f32x4_add(f32x4_mul(p, r), f32x4_splat(c));
    }
    let p = f32x4_add(f32x4_add(f32x4_mul(f32x4_mul(p, r), r), r), f32x4_splat(1.0));
    let e = i32x4_shl(i32x4_add(i32x4_trunc_sat_f32x4(n), i32x4_splat(127)), 23);
    f32x4_mul(p, e)
}

/// Zero the lanes below 1e-30: the softmax probabilities of masked keys (-1e9) and of the self-conditioning padding (-1e30) come out
/// as denormals (e^-87.3 / sum), which x86 multiplies with microcode assists (the attention P.V and the 1032 x 512 projection cost
/// ~20 ms per L10 step on a Xeon); their contribution (< 1e-30 |v|) is below the fp32 rounding of the sums.
#[inline(always)]
unsafe fn flush_tiny(v: v128) -> v128 {
    v128_and(v, f32x4_ge(v, f32x4_splat(1e-30)))
}

#[inline(always)]
pub(crate) unsafe fn sigmoid4(x: v128) -> v128 {
    f32x4_div(f32x4_splat(1.0), f32x4_add(f32x4_splat(1.0), exp4(f32x4_neg(x))))
}

/// erf, Numerical Recipes erfc (Chebyshev, |rel err| < 1.2e-7), in f64.
fn erf(x: f32) -> f32 {
    let z = (x as f64).abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t * (-z * z - 1.26551223
        + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
        .exp_();
    (if x >= 0.0 { 1.0 - r } else { r - 1.0 }) as f32
}

const NO_EPI: Epi = Epi { bias: core::ptr::null(), act: 0, resid: core::ptr::null_mut(), res_scale: 0.0 };
/// Epilogues: y = x W^T + b; y = silu(x W^T + b); resid += scale * (x W^T + b).
#[inline(always)]
fn epi_bias(b: *const f32) -> Epi {
    Epi { bias: b, ..NO_EPI }
}
#[inline(always)]
fn epi_silu(b: *const f32) -> Epi {
    Epi { bias: b, act: 1, ..NO_EPI }
}
#[inline(always)]
fn epi_resid(b: *const f32, x: *mut f32, sc: f32) -> Epi {
    Epi { bias: b, act: 2, resid: x, res_scale: sc }
}

/// y = y * sigmoid(y) over n floats (n % 16 == 0), four vectors per iteration (interleaved: the exp chain runs at throughput, not latency).
pub(crate) unsafe fn silu_inplace(y: *mut f32, n: usize) {
    let mut i = 0;
    while i < n {
        let p = y.add(i) as *mut v128;
        let (a, b, c, d) = (v128_load(p), v128_load(p.add(1)), v128_load(p.add(2)), v128_load(p.add(3)));
        v128_store(p, f32x4_mul(a, sigmoid4(a)));
        v128_store(p.add(1), f32x4_mul(b, sigmoid4(b)));
        v128_store(p.add(2), f32x4_mul(c, sigmoid4(c)));
        v128_store(p.add(3), f32x4_mul(d, sigmoid4(d)));
        i += 16;
    }
}

/// x[6][k] W^T with the epilogue `epi` (into y, or into epi.resid), W ternary. Act 1 (SiLU) runs after the kernel (silu_inplace).
unsafe fn tlin(s: &mut State, mode: i32, x: *const f32, m: &Tern, y: *mut f32, epi: Epi) {
    let (k, n) = (m.k, m.n); #[cfg(feature = "wq")] if mode >= 8 { return wq_lin(s, mode, x, m, y, epi); } // wq (one line: panic locations, so shipped bytes stay)
    let act = epi.act;
    let epi = if act == 1 { Epi { act: 0, ..epi } } else { epi };
    match mode {
        2 => mm_f32_g::<G>(x, m.codes, m.scales, y, k, n, &epi),
        3 => {
            // profiling only: everything but the ternary matmuls (the epilogue on zeros)
            for r in 0..MR {
                for c in 0..n {
                    let v = if epi.bias.is_null() { 0.0 } else { *epi.bias.add(c) };
                    match act {
                        2 => *epi.resid.add(r * n + c) += epi.res_scale * v,
                        1 => *y.add(r * n + c) = v / (1.0 + (-v).exp_()),
                        _ => *y.add(r * n + c) = v,
                    }
                }
            }
        }
        _ => {
            #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
            if mode == 5 && !m.tmac.is_null() {
                super::quant_tmac(x, MR, k, s.luts.as_mut_ptr(), s.xs.as_mut_ptr());
                super::mm_tmac_16(s.luts.as_ptr(), s.xs.as_ptr(), m.tmac, m.scales, y, k, n, &epi);
            } else {
                quant(x, MR, k, s.xq.as_mut_ptr(), s.xq16.as_mut_ptr(), s.xs.as_mut_ptr(), s.rs.as_mut_ptr());
                mm_i16_g::<G, true>(s.xq16.as_ptr(), s.rs.as_ptr(), s.xs.as_ptr(), m.codes, m.scales, y, k, n, &epi);
            }
            #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
            {
                quant(x, MR, k, s.xq.as_mut_ptr(), s.xq16.as_mut_ptr(), s.xs.as_mut_ptr(), s.rs.as_mut_ptr());
                #[cfg(target_arch = "aarch64")]
                let r8mm = mode == 6;
                #[cfg(not(target_arch = "aarch64"))]
                let r8mm = false;
                #[cfg(target_arch = "aarch64")]
                let sme = mode == 7;
                #[cfg(not(target_arch = "aarch64"))]
                let sme = false;
                if sme {
                    #[cfg(target_arch = "aarch64")]
                    mm_sme(s, m, y, &epi);
                } else if r8mm {
                    #[cfg(target_arch = "aarch64")]
                    super::mm_r8mm_g::<G>(s.xq.as_ptr(), s.rs.as_ptr(), s.xs.as_ptr(), m.codes, m.scales, y, k, n, &epi);
                } else if mode == 0 {
                    super::mm_r8_g::<G>(s.xq.as_ptr(), s.rs.as_ptr(), s.xs.as_ptr(), m.codes, m.scales, y, k, n, &epi);
                } else if mode == 4 {
                    super::mm_r16_g::<G>(s.xq.as_ptr(), s.rs.as_ptr(), s.xs.as_ptr(), m.codes, m.scales, y, k, n, &epi);
                } else {
                    mm_i16_g::<G, true>(s.xq16.as_ptr(), s.rs.as_ptr(), s.xs.as_ptr(), m.codes, m.scales, y, k, n, &epi);
                }
            }
        }
    }
    if act == 1 && mode != 3 {
        silu_inplace(y, MR * n);
    }
}

/// Mode 7 (crate::sme): r8's integer sums per QB block from the SME kernel, then mm_r8_g's float steps in its order: per block,
/// (sum - rowsum) x (weight scale x activation scale), added up over the blocks; flush4 at the end. Bit-identical to r8.
#[cfg(target_arch = "aarch64")]
unsafe fn mm_sme(s: &mut State, m: &Tern, y: *mut f32, epi: &Epi) {
    use super::{flush4, BS, NQ};
    let (k, n) = (m.k, m.n);
    let (kb, kq) = (k / BS, k / QB);
    let w = crate::sme::weights(m.codes, n, k, G);
    let (rs, xs, sp) = (s.rs.as_ptr(), s.xs.as_ptr(), m.scales);
    let yf = &mut s.yf;
    yf.resize(MR * n, f32x4_splat(0.0));
    crate::sme::sums(s.xq.as_ptr(), MR, &w, QB, n, |r, col, bi, acc| {
        let (b, t) = (bi / NQ, col / (4 * G));
        let sc = f32x4_mul(v128_load(sp.add((t * kb + b) * 4 * G + col % (4 * G)) as *const v128), f32x4_splat(*xs.add(r * kq + bi)));
        let v = f32x4_mul(f32x4_convert_i32x4(i32x4_sub(v128_load(acc.as_ptr() as *const v128), i32x4_splat(*rs.add(r * kq + bi)))), sc);
        let p = &mut yf[(r * n + col) / 4];
        *p = if bi == 0 { v } else { f32x4_add(*p, v) };
    });
    for r in 0..MR {
        for c in (0..n).step_by(4) {
            flush4(yf[(r * n + c) / 4], y.add(r * n + c), true, true, epi, c, r, n);
        }
    }
}

/// Second matmul of a sub-module: x += scale * (a W + b), fused.
unsafe fn tlin_resid(s: &mut State, mode: i32, a: *const f32, m: &Tern, scale: f32) {
    let (x, y) = (s.x.as_mut_ptr(), s.y.as_mut_ptr());
    tlin(s, mode, a, m, y, epi_resid(m.bias, x, scale));
}

/// fp32 dense: y[rows][n] = x[rows][k] wt[k][n] + b (wt row-major [k][n]), n % 4 == 0, rows <= 4.
unsafe fn dense(x: *const f32, rows: usize, k: usize, wt: *const f32, b: *const f32, n: usize, y: *mut f32) {
    let mut c = 0;
    while c < n {
        let w8 = c + 8 <= n;
        let mut a = [[f32x4_splat(0.0); 2]; 4];
        for kk in 0..k {
            let w0 = v128_load(wt.add(kk * n + c) as *const v128);
            let w1 = if w8 { v128_load(wt.add(kk * n + c + 4) as *const v128) } else { w0 };
            for r in 0..rows {
                let xv = f32x4_splat(*x.add(r * k + kk));
                a[r][0] = f32x4_add(a[r][0], f32x4_mul(xv, w0));
                a[r][1] = f32x4_add(a[r][1], f32x4_mul(xv, w1));
            }
        }
        for r in 0..rows {
            v128_store(y.add(r * n + c) as *mut v128, f32x4_add(a[r][0], v128_load(b.add(c) as *const v128)));
            if w8 {
                v128_store(y.add(r * n + c + 4) as *mut v128, f32x4_add(a[r][1], v128_load(b.add(c + 4) as *const v128)));
            }
        }
        c += if w8 { 8 } else { 4 };
    }
}

/// x += scale * y (6 x 512)
unsafe fn residual(x: *mut f32, y: *const f32, scale: f32) {
    let sv = f32x4_splat(scale);
    let mut i = 0;
    while i < MR * D {
        let p = x.add(i) as *mut v128;
        v128_store(p, f32x4_add(v128_load(p), f32x4_mul(v128_load(y.add(i) as *const v128), sv)));
        i += 4;
    }
}

unsafe fn ffn(s: &mut State, mode: i32, ln: (*const f32, *const f32), a: &Tern, b: &Tern) {
    let (x, xn, h, y) = (s.x.as_mut_ptr(), s.xn.as_mut_ptr(), s.h.as_mut_ptr(), s.y.as_mut_ptr());
    let _ = y;
    tick(14);
    layernorm(x, MR, D, ln.0, ln.1, xn);
    tick(1);
    tlin(s, mode, xn, a, h, epi_silu(a.bias));
    tlin_resid(s, mode, h, b, 0.5);
    tick(2);
}

/// Relative-position multi-head self-attention over 70 cached + 6 new frames; then the k/v cache moves on by C = 4 frames.
unsafe fn attention(s: &mut State, mode: i32, l: usize, ly: &Layer, filled: usize) {
    let (x, xn, qkv, att, y) = (s.x.as_mut_ptr(), s.xn.as_mut_ptr(), s.qkv.as_mut_ptr(), s.att.as_mut_ptr(), s.y.as_mut_ptr());
    let _ = y;
    layernorm(x, MR, D, ly.ln_att.0, ly.ln_att.1, xn);
    tick(1);
    tlin(s, mode, xn, &ly.qkv, qkv, epi_bias(ly.qkv.bias));
    tick(3);
    let kc = s.kc.as_mut_ptr().add(l * H * LC * DH);
    let vc = s.vc.as_mut_ptr().add(l * H * LC * DH);
    let first = LC - filled.min(LC); // keys j < first are masked (-1e9)
    // all 6 query rows of a head together, so each key / value / position vector is loaded once per head
    let mut qu = [[0f32; DH]; MR];
    let mut qv = [[0f32; DH]; MR];
    let mut bd = [[0f32; 84]; MR];
    let mut sc = [[0f32; NK]; MR];
    for h in 0..H {
        let kh = kc.add(h * LC * DH);
        let vh = vc.add(h * LC * DH);
        let ph = ly.p.add(h * DH * NP);
        for i in 0..MR {
            let q = qkv.add(i * 3 * D + h * DH);
            for d4 in 0..DH / 4 {
                let qq = v128_load(q.add(4 * d4) as *const v128);
                v128_store(qu[i].as_mut_ptr().add(4 * d4) as *mut v128, f32x4_add(qq, v128_load(ly.pos_u.add(h * DH + 4 * d4) as *const v128)));
                v128_store(qv[i].as_mut_ptr().add(4 * d4) as *mut v128, f32x4_add(qq, v128_load(ly.pos_v.add(h * DH + 4 * d4) as *const v128)));
            }
        }
        // bd[i][c] = sum_d qv[i][d] P[h][d][c], c < 81 (c = 0..80 in SIMD, c = 80 scalar to avoid reading past P)
        for c4 in 0..20 {
            let mut acc = [f32x4_splat(0.0); MR];
            for d in 0..DH {
                let pv = v128_load(ph.add(d * NP + 4 * c4) as *const v128);
                for i in 0..MR {
                    acc[i] = f32x4_add(acc[i], f32x4_mul(f32x4_splat(qv[i][d]), pv));
                }
            }
            for i in 0..MR {
                v128_store(bd[i].as_mut_ptr().add(4 * c4) as *mut v128, acc[i]);
            }
        }
        let mut last = [0f32; MR];
        for d in 0..DH {
            let p80 = *ph.add(d * NP + 80);
            for i in 0..MR {
                last[i] += qv[i][d] * p80;
            }
        }
        for i in 0..MR {
            bd[i][80] = last[i];
        }
        // scores: ((q + u) k_j + bd[i][j + 5 - i]) / 8 + mask
        for j in 0..NK {
            let kr = if j < LC { kh.add(j * DH) as *const f32 } else { qkv.add((j - LC) * 3 * D + D + h * DH) as *const f32 };
            let mut acc = [f32x4_splat(0.0); MR];
            for d4 in 0..DH / 4 {
                let kv = v128_load(kr.add(4 * d4) as *const v128);
                for i in 0..MR {
                    acc[i] = f32x4_add(acc[i], f32x4_mul(v128_load(qu[i].as_ptr().add(4 * d4) as *const v128), kv));
                }
            }
            for i in 0..MR {
                let mut v = (hsum(acc[i]) + bd[i][j + 5 - i]) / 8.0;
                if j < first {
                    v += -1e9;
                }
                sc[i][j] = v;
            }
        }
        tick(4);
        for i in 0..MR {
            let mut mx = f32::NEG_INFINITY;
            for j in 0..NK {
                mx = mx.max(sc[i][j]);
            }
            let mv = f32x4_splat(mx);
            let mut sv = f32x4_splat(0.0);
            for j4 in 0..NK / 4 {
                let e = exp4(f32x4_sub(v128_load(sc[i].as_ptr().add(4 * j4) as *const v128), mv));
                v128_store(sc[i].as_mut_ptr().add(4 * j4) as *mut v128, e);
                sv = f32x4_add(sv, e);
            }
            let inv = f32x4_splat(1.0 / hsum(sv));
            for j4 in 0..NK / 4 {
                let p = sc[i].as_mut_ptr().add(4 * j4) as *mut v128;
                v128_store(p, flush_tiny(f32x4_mul(v128_load(p), inv)));
            }
        }
        tick(5);
        // out[i] = sum_j p[i][j] v_j
        for d4 in 0..DH / 4 {
            let mut o = [f32x4_splat(0.0); MR];
            for j in 0..NK {
                let vr = if j < LC { vh.add(j * DH) as *const f32 } else { qkv.add((j - LC) * 3 * D + 2 * D + h * DH) as *const f32 };
                let vv = v128_load(vr.add(4 * d4) as *const v128);
                for i in 0..MR {
                    o[i] = f32x4_add(o[i], f32x4_mul(f32x4_splat(sc[i][j]), vv));
                }
            }
            for i in 0..MR {
                v128_store(att.add(i * D + h * DH + 4 * d4) as *mut v128, o[i]);
            }
        }
        // cache: drop the oldest 4 frames, append the 4 new (non-look-ahead) frames. (A sliding window over doubled buffers instead
        // of this memmove measured no gain and made the step bimodal across processes, +30 % in a third of them: not used.)
        core::ptr::copy(kh.add(4 * DH), kh, (LC - 4) * DH);
        core::ptr::copy(vh.add(4 * DH), vh, (LC - 4) * DH);
        for i in 0..4 {
            core::ptr::copy_nonoverlapping(qkv.add(i * 3 * D + D + h * DH), kh.add((LC - 4 + i) * DH), DH);
            core::ptr::copy_nonoverlapping(qkv.add(i * 3 * D + 2 * D + h * DH), vh.add((LC - 4 + i) * DH), DH);
        }
        tick(6);
    }
    tlin_resid(s, mode, att, &ly.out, 1.0);
    tick(7);
}

/// Conv module: pw1 -> GLU -> depthwise 9 over [4 cached, 6 new, 4 zeros] -> swish -> pw2 (BatchNorm folded into the depthwise conv).
unsafe fn conv(s: &mut State, mode: i32, l: usize, ly: &Layer) {
    let (x, xn, h, y, seq) = (s.x.as_mut_ptr(), s.xn.as_mut_ptr(), s.h.as_mut_ptr(), s.y.as_mut_ptr(), s.seq.as_mut_ptr());
    let _ = y;
    layernorm(x, MR, D, ly.ln_conv.0, ly.ln_conv.1, xn);
    tick(1);
    tlin(s, mode, xn, &ly.pw1, h, epi_bias(ly.pw1.bias));
    tick(8);
    let cc = s.cc.as_mut_ptr().add(l * PADC * D);
    core::ptr::copy_nonoverlapping(cc, seq, PADC * D);
    for t in 0..MR {
        let mut c = 0;
        while c < D {
            let a = v128_load(h.add(t * 2 * D + c) as *const v128);
            let g = v128_load(h.add(t * 2 * D + D + c) as *const v128);
            v128_store(seq.add((PADC + t) * D + c) as *mut v128, f32x4_mul(a, sigmoid4(g)));
            c += 4;
        }
    }
    core::ptr::write_bytes(seq.add((PADC + MR) * D), 0, 4 * D);
    core::ptr::copy_nonoverlapping(seq.add(PADC * D), cc, PADC * D); // new conv cache = GLU rows 0..4
    tick(9);
    for t in 0..MR {
        let mut c = 0;
        while c < D {
            let mut a = v128_load(ly.dw_b.add(c) as *const v128);
            for j in 0..9 {
                a = f32x4_add(a, f32x4_mul(v128_load(ly.dw_w.add(j * D + c) as *const v128), v128_load(seq.add((t + j) * D + c) as *const v128)));
            }
            v128_store(xn.add(t * D + c) as *mut v128, f32x4_mul(a, sigmoid4(a)));
            c += 4;
        }
    }
    tick(10);
    tlin_resid(s, mode, xn, &ly.pw2, 1.0);
    tick(11);
}

/// One step: frames [6][512] already written at core_frames(); `filled` = min(frames decoded so far, 70). Log-probs [8][nout / 2] at
/// core_logprobs(). mode 0 = r8, 4 = r16 (both relaxed build only; i16 otherwise), 1 = i16, 2 = fp32 activations (exact ternary);
/// TernaryCore.create (ternaryCore.ts, `auto`) picks r16 over r8 from relaxed_dot_probe() (lib.rs).
#[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
unsafe fn ensure_tmac(s: &mut State) {
    if !s._tmac_buf.is_empty() {
        return;
    }
    let mut total = 0usize;
    let count_tern = |t: &Tern, total: &mut usize| {
        if t.n % 16 == 0 && t.k % 16 == 0 {
            *total += (t.n / 16) * (t.k / 4) * 16;
        }
    };
    for ly in &s.layers {
        count_tern(&ly.ff1a, &mut total);
        count_tern(&ly.ff1b, &mut total);
        count_tern(&ly.qkv, &mut total);
        count_tern(&ly.out, &mut total);
        count_tern(&ly.pw1, &mut total);
        count_tern(&ly.pw2, &mut total);
        count_tern(&ly.ff2a, &mut total);
        count_tern(&ly.ff2b, &mut total);
    }
    if total == 0 {
        return;
    }
    s._tmac_buf.resize(total, 0);
    let mut off = 0usize;
    let base = s._tmac_buf.as_mut_ptr();
    let repack = |t: &mut Tern, off: &mut usize| {
        if t.n % 16 != 0 || t.k % 16 != 0 {
            return;
        }
        let dst = base.add(*off);
        *off += (t.n / 16) * (t.k / 4) * 16;
        for t16 in 0..t.n / 16 {
            for k16 in 0..t.k / 16 {
                for col in 0..16 {
                    let t8 = t16 * 2 + col / 8;
                    let g = (col % 8) / 4;
                    let c = col % 4;
                    let src_base = ((t8 * (t.k / 16) + k16) * 2 + g) * 16 + 4 * c;
                    for b in 0..4 {
                        let mut v = 0u8;
                        for j in 0..4 {
                            v |= ((*t.codes.add(src_base + j) >> (2 * b)) & 3) << (2 * j);
                        }
                        *dst.add((t16 * (t.k / 4) + k16 * 4 + b) * 16 + col) = v;
                    }
                }
            }
        }
        t.tmac = dst;
    };
    for ly in &mut s.layers {
        repack(&mut ly.ff1a, &mut off);
        repack(&mut ly.ff1b, &mut off);
        repack(&mut ly.qkv, &mut off);
        repack(&mut ly.out, &mut off);
        repack(&mut ly.pw1, &mut off);
        repack(&mut ly.pw2, &mut off);
        repack(&mut ly.ff2a, &mut off);
        repack(&mut ly.ff2b, &mut off);
    }
}

#[cfg_attr(feature = "module-fastconformer", no_mangle)]
pub unsafe extern "C" fn core_step(filled: usize, mode: i32) {
    let s = st();
    #[cfg(target_arch = "aarch64")]
    super::fe::SME_F32.store(mode == 7, core::sync::atomic::Ordering::Relaxed);
    #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
    if mode == 5 {
        ensure_tmac(s);
    }
    let nl = s.layers.len();
    for l in 0..nl {
        let ly = s.layers[l];
        ffn(s, mode, ly.ln_ff1, &ly.ff1a, &ly.ff1b);
        attention(s, mode, l, &ly, filled);
        conv(s, mode, l, &ly);
        ffn(s, mode, ly.ln_ff2, &ly.ff2a, &ly.ff2b);
        let x = s.x.as_mut_ptr();
        layernorm(x, MR, D, ly.ln_out.0, ly.ln_out.1, x);
        tick(1);
        if let Some(c) = s.sc {
            if c.after == l {
                let (p, y) = (s.scp.as_mut_ptr(), s.y.as_mut_ptr());
                super::fe::matmul(x, MR, D, c.w, c.b, SC_N, p, false, 1.0);
                for r in 0..MR {
                    let row = p.add(r * SC_N);
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..SC_N {
                        mx = mx.max(*row.add(j));
                    }
                    let mv = f32x4_splat(mx);
                    let mut sv = f32x4_splat(0.0);
                    for j4 in 0..SC_N / 4 {
                        let e = exp4(f32x4_sub(v128_load(row.add(4 * j4) as *const v128), mv));
                        v128_store(row.add(4 * j4) as *mut v128, e);
                        sv = f32x4_add(sv, e);
                    }
                    let inv = f32x4_splat(1.0 / hsum(sv));
                    for j4 in 0..SC_N / 4 {
                        let q = row.add(4 * j4) as *mut v128;
                        v128_store(q, flush_tiny(f32x4_mul(v128_load(q), inv)));
                    }
                }
                super::fe::matmul(p, MR, SC_N, c.pw, c.pb, D, y, false, 1.0);
                residual(x, y, c.alpha);
                tick(12);
            }
        }
    }
    // head on the C = 4 new frames
    tick(14);
    let (x, xn, hh, ho) = (s.x.as_ptr(), s.xn.as_mut_ptr(), s.hh.as_mut_ptr(), s.ho.as_mut_ptr());
    layernorm(x, 4, D, s.head_ln.0, s.head_ln.1, xn);
    dense(xn, 4, D, s.head_w1, s.head_b1, HID, hh);
    for i in 0..4 * HID {
        let v = *hh.add(i);
        *hh.add(i) = v * (erf(v / core::f32::consts::SQRT_2) + 1.0) * 0.5;
    }
    let nout = s.nout;
    let kk = nout / 2;
    dense(hh, 4, HID, s.head_w2, s.head_b2, nout, ho);
    let lp = s.lp.as_mut_ptr();
    for r in 0..8 {
        let row = ho.add(r * kk);
        let mut mx = f32::NEG_INFINITY;
        for j in 0..kk {
            mx = mx.max(*row.add(j));
        }
        let mut sum = 0.0f32;
        for j in 0..kk {
            sum += (*row.add(j) - mx).exp_();
        }
        let ls = sum.ln_() + mx;
        for j in 0..kk {
            *lp.add(r * kk + j) = *row.add(j) - ls;
        }
    }
    tick(13);
}

/// `--features wq` (paper bench, not shipped): int8 and int4 copies of every ternary matrix (synthetic values for `seed`, scales from
/// the ternary ones; src/wq.rs) for core_step modes 8-13. After core_init. Returns the int8 + int4 weight bytes made.
#[cfg(feature = "wq")]
#[cfg_attr(feature = "module-fastconformer", no_mangle)]
pub unsafe extern "C" fn core_wq_init(seed: u32) -> usize {
    let s = st();
    (*core::ptr::addr_of_mut!(super::wq::WQ_BUF)).clear();
    (*core::ptr::addr_of_mut!(super::wq::WQ_SC)).clear();
    (*core::ptr::addr_of_mut!(super::wq::WQ_MATS)).clear();
    let mut bytes = 0;
    let mut i = 0u32;
    for l in 0..s.layers.len() {
        let ly = &s.layers[l];
        for m in [&ly.ff1a, &ly.ff1b, &ly.qkv, &ly.out, &ly.pw1, &ly.pw2, &ly.ff2a, &ly.ff2b] {
            let q = super::wq::make(m.k, m.n, m.scales, seed.wrapping_add(i));
            (*core::ptr::addr_of_mut!(super::wq::WQ_MATS)).push((m.codes, q));
            bytes += m.k * m.n + m.k * m.n / 2;
            i += 1;
        }
    }
    bytes
}

/// tlin for the int8 / int4 modes (8-13): the matrix's copies found by its ternary codes pointer.
#[cfg(feature = "wq")]
unsafe fn wq_lin(s: &mut State, mode: i32, x: *const f32, m: &Tern, y: *mut f32, epi: Epi) {
    quant(x, MR, m.k, s.xq.as_mut_ptr(), s.xq16.as_mut_ptr(), s.xs.as_mut_ptr(), s.rs.as_mut_ptr());
    let q = (*core::ptr::addr_of!(super::wq::WQ_MATS)).iter().find(|e| e.0 == m.codes).map(|e| e.1).unwrap_or(super::wq::WQ0);
    if q.w8.is_null() {
        return; // core_wq_init not called
    }
    super::wq::mm(mode, s.xq.as_ptr(), s.xq16.as_ptr(), s.rs.as_ptr(), s.xs.as_ptr(), &q, y, m.k, m.n, &epi);
}

/// Native Listener's Drop: forget the core (its weights are about to be freed).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) unsafe fn clear() {
    *core::ptr::addr_of_mut!(ST) = None;
}
