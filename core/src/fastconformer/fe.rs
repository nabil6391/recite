//! The S8-L10 front end (s8l10_fe_C4R2.onnx) on the CPU: one call = a 12800-sample window (10 frames of 80 ms: M = 2 margin, C = 4 new,
//! R = 2 look-ahead, M = 2 margin) -> the core's 6 input frames [6][512].
//!   pre-emphasis 0.97 -> STFT (n_fft 512, hop 160, window from the graph's DFT matrix, zero pad 256 each side) -> power -> 80 mel
//!   -> log(x + 2^-24) -> (x - mean) / std -> conv 3x3 s2 (1 -> 256) -> ReLU -> dw 3x3 s2 -> pw -> ReLU -> dw 3x3 s2 -> pw -> ReLU
//!   -> [11][256 x 10] -> linear 2560 -> 512 -> x sqrt(512) -> rows 2..8.
//! The graph computes the STFT as a 514 x 512 DFT matrix in fp32; here a radix-2 FFT (the matrix's own cos/sin values are off by up to
//! 8e-5, the FFT is closer to the true transform). Only the rows that reach output rows 2..7 are computed: STFT frames 9..63 of 81,
//! conv rows 5..31 of 41, 3..15 of 21, 2..7 of 11 (the edges' zero padding is never touched). Feature maps are channel-last [t][f][c];
//! the linear's rows are permuted to match at export (scripts/export-fastconformer.py).
//!
//! Incremental: consecutive windows of a stream overlap by 6 of 10 frames, and every row the step uses lies inside its window's
//! receptive field, so a row of any stage is bit-identical between the step that computes it as look-ahead and the next one. After a
//! step, the rows that reappear in the next window are shifted down (STFT 32 frames, conv0 16 rows, conv3 8, conv6 4, output 2) and
//! only the new ones are computed: 32 of 55 STFT frames, 16 of 27 conv0 rows, 8 of 13 conv3 rows, 4 of 6 conv6 / output rows.
//! fe_reset() (also called by core_reset) forgets the cache: the next call computes everything.
use crate::simd::*; use super::Mathf;

const WIN: usize = 12800;
const NFFT: usize = 512;
const HOP: usize = 160;
const NBIN: usize = 257;
const NMEL: usize = 80;
const CH: usize = 256;
const T0: usize = 9; // first STFT frame needed
const NT0: usize = 55; // STFT frames 9..63
const R1: (usize, usize) = (5, 27); // conv0 rows 5..31
const R2: (usize, usize) = (3, 13); // conv2/conv3 rows 3..15
const R3: (usize, usize) = (2, 6); // conv5/conv6 rows 2..7 = the output
const F1: usize = 40;
const F2: usize = 20;
const F3: usize = 10;
const D: usize = 512;
const NT: usize = 16; // tensors in the file
/// Rows that come from the previous step (window shift = 4 frames of 80 ms): STFT frames, conv0, conv3, conv6 / output rows.
const SH: (usize, usize, usize, usize) = (32, 16, 8, 4);

struct Fe {
    window: *const f32,
    mel_t: *const f32, // [257][80]
    mean: *const f32,
    std: *const f32,
    c0w: *const f32, // [9][256]
    c0b: *const f32,
    c2w: *const f32,
    c2b: *const f32,
    c3w: *const f32, // [256 in][256 out]
    c3b: *const f32,
    c5w: *const f32,
    c5b: *const f32,
    c6w: *const f32,
    c6b: *const f32,
    ow: *const f32, // [2560 (f*256 + c)][512]
    ob: *const f32,
    wav: Vec<f32>,
    pad: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    rev: Vec<u16>,
    lm: Vec<f32>,
    a0: Vec<f32>,
    a2: Vec<f32>,
    a3: Vec<f32>,
    a5: Vec<f32>,
    a6: Vec<f32>,
    /// output rows 4, 5 of the previous step (= rows 0, 1 of this one)
    prev: Vec<f32>,
    valid: bool,
}

static mut FE: Option<Fe> = None;

fn fe() -> &'static mut Fe {
    unsafe { (*core::ptr::addr_of_mut!(FE)).as_mut().unwrap() }
}

/// `base`: the front-end weight file (magic 'S8F1', count, offsets; order as in Fe minus the buffers; the window first). 0 = ok.
#[cfg_attr(feature = "module-fastconformer", no_mangle)]
pub unsafe extern "C" fn fe_init(base: *const u8) -> i32 {
    if &*(base as *const [u8; 4]) != b"S8F1" {
        return 1;
    }
    if *(base.add(4) as *const u32) as usize != NT {
        return 2;
    }
    let offs = base.add(8) as *const u32;
    let t = |i: usize| base.add(*offs.add(i) as usize) as *const f32;
    let n = NFFT;
    let mut rev = vec![0u16; n];
    for i in 0..n {
        rev[i] = ((i as u32).reverse_bits() >> (32 - 9)) as u16;
    }
    let (mut cos, mut sin) = (Vec::new(), Vec::new());
    let mut len = 8;
    while len <= n {
        let step = n / len;
        for k in 0..len / 2 {
            let a = -2.0 * core::f64::consts::PI * (k * step) as f64 / n as f64;
            cos.push(a.cos_() as f32);
            sin.push(a.sin_() as f32);
        }
        len <<= 1;
    }
    *core::ptr::addr_of_mut!(FE) = Some(Fe {
        window: t(0),
        mel_t: t(1),
        mean: t(2),
        std: t(3),
        c0w: t(4),
        c0b: t(5),
        c2w: t(6),
        c2b: t(7),
        c3w: t(8),
        c3b: t(9),
        c5w: t(10),
        c5b: t(11),
        c6w: t(12),
        c6b: t(13),
        ow: t(14),
        ob: t(15),
        wav: vec![0.0; WIN],
        pad: vec![0.0; WIN + NFFT],
        cos,
        sin,
        rev,
        lm: vec![0.0; NT0 * NMEL],
        a0: vec![0.0; R1.1 * F1 * CH],
        a2: vec![0.0; R2.1 * F2 * CH],
        a3: vec![0.0; R2.1 * F2 * CH],
        a5: vec![0.0; R3.1 * F3 * CH],
        a6: vec![0.0; R3.1 * F3 * CH],
        prev: vec![0.0; 2 * D],
        valid: false,
    });
    0
}

/// Where the 12800 samples go before fe_run.
#[cfg_attr(feature = "module-fastconformer", no_mangle)]
pub extern "C" fn fe_wav() -> *mut f32 {
    fe().wav.as_mut_ptr()
}

/// Forget the rows cached from the previous window (new stream, or a window that is not the previous one shifted by 4 frames).
#[cfg_attr(feature = "module-fastconformer", no_mangle)]
pub extern "C" fn fe_reset() {
    if let Some(f) = unsafe { (*core::ptr::addr_of_mut!(FE)).as_mut() } {
        f.valid = false;
    }
}

/// In-place radix-2 FFT of 512 complex values (f32x4 butterflies for len >= 8).
unsafe fn fft(re: &mut [f32; NFFT], im: &mut [f32; NFFT], cos: &[f32], sin: &[f32], rev: &[u16]) {
    for i in 0..NFFT {
        let j = rev[i] as usize;
        if j > i {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let (rp, ip) = (re.as_mut_ptr(), im.as_mut_ptr());
    // len = 2: twiddle = (1, 0)
    let mut s = 0;
    while s < NFFT {
        let (ra, rb, ia, ib) = (*rp.add(s), *rp.add(s + 1), *ip.add(s), *ip.add(s + 1));
        *rp.add(s) = ra + rb;
        *ip.add(s) = ia + ib;
        *rp.add(s + 1) = ra - rb;
        *ip.add(s + 1) = ia - ib;
        s += 2;
    }
    // len = 4: twiddles = (1, 0), (0, -1)
    let mut s = 0;
    while s < NFFT {
        let (ra0, rb0, ia0, ib0) = (*rp.add(s), *rp.add(s + 2), *ip.add(s), *ip.add(s + 2));
        *rp.add(s) = ra0 + rb0;
        *ip.add(s) = ia0 + ib0;
        *rp.add(s + 2) = ra0 - rb0;
        *ip.add(s + 2) = ia0 - ib0;
        // k = 1: wr = 0, wi = -1 -> xr = ib, xi = -rb
        let (ra1, rb1, ia1, ib1) = (*rp.add(s + 1), *rp.add(s + 3), *ip.add(s + 1), *ip.add(s + 3));
        *rp.add(s + 1) = ra1 + ib1;
        *ip.add(s + 1) = ia1 - rb1;
        *rp.add(s + 3) = ra1 - ib1;
        *ip.add(s + 3) = ia1 + rb1;
        s += 4;
    }
    // len = 8 ..= 512: 4 butterflies at a time in f32x4
    let mut len = 8;
    let mut tw = 0usize;
    while len <= NFFT {
        let half = len / 2;
        let (tc, ts) = (cos.as_ptr().add(tw), sin.as_ptr().add(tw));
        let mut s = 0;
        while s < NFFT {
            let mut k = 0;
            while k < half {
                let (wr, wi) = (v128_load(tc.add(k) as *const v128), v128_load(ts.add(k) as *const v128));
                let (a, b) = (s + k, s + k + half);
                let (ra, ia) = (v128_load(rp.add(a) as *const v128), v128_load(ip.add(a) as *const v128));
                let (rb, ib) = (v128_load(rp.add(b) as *const v128), v128_load(ip.add(b) as *const v128));
                let xr = f32x4_sub(f32x4_mul(rb, wr), f32x4_mul(ib, wi));
                let xi = f32x4_add(f32x4_mul(rb, wi), f32x4_mul(ib, wr));
                v128_store(rp.add(b) as *mut v128, f32x4_sub(ra, xr));
                v128_store(ip.add(b) as *mut v128, f32x4_sub(ia, xi));
                v128_store(rp.add(a) as *mut v128, f32x4_add(ra, xr));
                v128_store(ip.add(a) as *mut v128, f32x4_add(ia, xi));
                k += 4;
            }
            s += len;
        }
        tw += half;
        len <<= 1;
    }
}

/// 3x3 stride-2 depthwise conv (pad 1), channel-last: input rows [r_in0, r_in0 + n_in) of a grid with `fin` columns, output rows
/// [r0, r0 + n) with `fin / 2` columns, written from y (row-major, row 0 = r0).
unsafe fn dw3s2(x: *const f32, r_in0: usize, fin: usize, w: *const f32, b: *const f32, y: *mut f32, r0: usize, n: usize) {
    let fo = fin / 2;
    for t in 0..n {
        for f in 0..fo {
            let mut c = 0;
            while c < CH {
                let mut a = v128_load(b.add(c) as *const v128);
                for dt in 0..3 {
                    let ti = 2 * (r0 + t) + dt - 1 - r_in0; // always inside (rows chosen so)
                    for df in 0..3 {
                        let fi = 2 * f + df;
                        if fi == 0 || fi > fin {
                            continue;
                        }
                        let xv = v128_load(x.add((ti * fin + fi - 1) * CH + c) as *const v128);
                        a = madd(xv, v128_load(w.add((dt * 3 + df) * CH + c) as *const v128), a);
                    }
                }
                v128_store(y.add((t * fo + f) * CH + c) as *mut v128, a);
                c += 4;
            }
        }
    }
}

/// y[rows][n] = (x[rows][k] wt[k][n] + b) (optionally ReLU) x scale; tiles of 4 rows x 8 columns (each weight vector loaded once per
/// tile; 6 x 8 made V8 spill: 12 accumulators + 2 weights + 6 broadcasts; conv3 1.13 -> 0.71 ms). (7-bit weights x int8 activations for
/// these three GEMMs, as zipformer's front end, ran them in 1.8 instead of 3.0 ms but moved the frames 5e-2 from ORT's and the step's argmax
/// agreement down on 4 of 6 recordings: not used.)
/// Mode 7 (SME) for the fp32 GEMMs too (matmul; set by core_step and by the native step before fe_run). One core per process.
#[cfg(target_arch = "aarch64")]
pub(crate) static SME_F32: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

pub(crate) unsafe fn matmul(x: *const f32, rows: usize, k: usize, wt: *const f32, b: *const f32, n: usize, y: *mut f32, relu: bool, scale: f32) {
    // SME: one fused multiply-add per input from zero, in input order, as tile's madd: bit for bit; then its epilogue in its order
    #[cfg(target_arch = "aarch64")]
    if SME_F32.load(core::sync::atomic::Ordering::Relaxed) {
        crate::sme::gemm_f32(x, rows, k, wt, n, n, y, n);
        let sc = f32x4_splat(scale);
        for r in 0..rows {
            let mut c = 0;
            while c < n {
                let p = y.add(r * n + c) as *mut v128;
                let mut v = f32x4_add(v128_load(p), v128_load(b.add(c) as *const v128));
                if relu {
                    v = f32x4_max(v, f32x4_splat(0.0));
                }
                v128_store(p, f32x4_mul(v, sc));
                c += 4;
            }
        }
        return;
    }
    let (c0, c1) = (0, n);
    let sc = f32x4_splat(scale);
    let mut r0 = 0;
    while r0 < rows {
        let nr = (rows - r0).min(4);
        let (xr, yr) = (x.add(r0 * k), y.add(r0 * n));
        match nr {
            4 => tile::<4>(xr, k, wt, b, n, yr, relu, sc, c0, c1),
            _ => {
                for r in 0..nr {
                    tile::<1>(xr.add(r * k), k, wt, b, n, yr.add(r * n), relu, sc, c0, c1);
                }
            }
        }
        r0 += nr;
    }
}

/// a * b + c: fused with relaxed SIMD (rounding may differ in the last bit), else mul + add.
#[inline(always)]
unsafe fn madd(a: v128, b: v128, c: v128) -> v128 {
    #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
    return f32x4_relaxed_madd(a, b, c);
    #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
    return f32x4_add(c, f32x4_mul(a, b));
}

#[inline(always)]
unsafe fn tile<const R: usize>(x: *const f32, k: usize, wt: *const f32, b: *const f32, n: usize, y: *mut f32, relu: bool, sc: v128, c0: usize, c1: usize) {
    let mut c = c0;
    while c < c1 {
        let mut a = [[f32x4_splat(0.0); 2]; R];
        for kk in 0..k {
            let w0 = v128_load(wt.add(kk * n + c) as *const v128);
            let w1 = v128_load(wt.add(kk * n + c + 4) as *const v128);
            for r in 0..R {
                let xv = v128_load32_splat(x.add(r * k + kk) as *const u32);
                a[r][0] = madd(xv, w0, a[r][0]);
                a[r][1] = madd(xv, w1, a[r][1]);
            }
        }
        for r in 0..R {
            for h in 0..2 {
                let mut v = f32x4_add(a[r][h], v128_load(b.add(c + 4 * h) as *const v128));
                if relu {
                    v = f32x4_max(v, f32x4_splat(0.0));
                }
                v128_store(y.add(r * n + c + 4 * h) as *mut v128, f32x4_mul(v, sc));
            }
        }
        c += 8;
    }
}

/// STFT frames [t0, t1) (local, = global T0 + t) -> power -> mel -> log -> normalise into lm.
unsafe fn stft_mel(s: &mut Fe, t0: usize, t1: usize) {
    let p = s.pad.as_ptr();
    let mut re = [0f32; NFFT];
    let mut im = [0f32; NFFT];
    let mut pw = [0f32; NBIN + 3];
    for t in t0..t1 {
        let f0 = (T0 + t) * HOP;
        let mut i = 0;
        while i < NFFT {
            let pv = v128_load(p.add(f0 + i) as *const v128);
            let wv = v128_load(s.window.add(i) as *const v128);
            v128_store(re.as_mut_ptr().add(i) as *mut v128, f32x4_mul(pv, wv));
            v128_store(im.as_mut_ptr().add(i) as *mut v128, f32x4_splat(0.0));
            i += 4;
        }
        fft(&mut re, &mut im, &s.cos, &s.sin, &s.rev);
        let mut k = 0;
        while k < NBIN {
            let rv = v128_load(re.as_ptr().add(k) as *const v128);
            let iv = v128_load(im.as_ptr().add(k) as *const v128);
            v128_store(pw.as_mut_ptr().add(k) as *mut v128, madd(rv, rv, f32x4_mul(iv, iv)));
            k += 4;
        }
        let mut acc = [f32x4_splat(0.0); NMEL / 4];
        for k in 0..NBIN {
            let pk = f32x4_splat(pw[k]);
            let m = s.mel_t.add(k * NMEL);
            for j in 0..NMEL / 4 {
                acc[j] = madd(pk, v128_load(m.add(4 * j) as *const v128), acc[j]);
            }
        }
        let mut mel = [0f32; NMEL];
        for j in 0..NMEL / 4 {
            v128_store(mel.as_mut_ptr().add(4 * j) as *mut v128, acc[j]);
        }
        for b in 0..NMEL {
            *s.lm.as_mut_ptr().add(t * NMEL + b) = ((mel[b] + 5.960464477539063e-08).ln_() - *s.mean.add(b)) / *s.std.add(b);
        }
    }
}

/// conv0 (1 -> 256, 3x3 s2 p1, ReLU) local rows [r0, r1) (global R1.0 + r) from the mel frames.
unsafe fn conv0_rows(s: &mut Fe, r0: usize, r1: usize) {
    let a0 = s.a0.as_mut_ptr();
    let lm = s.lm.as_ptr();
    for t in r0..r1 {
        for f in 0..F1 {
            let mut xs = [0f32; 9];
            for dt in 0..3 {
                let ti = 2 * (R1.0 + t) + dt - 1 - T0;
                for df in 0..3 {
                    let fi = 2 * f + df;
                    xs[dt * 3 + df] = if fi == 0 || fi > NMEL { 0.0 } else { *lm.add(ti * NMEL + fi - 1) };
                }
            }
            let mut c = 0;
            while c < CH {
                let mut a = v128_load(s.c0b.add(c) as *const v128);
                for j in 0..9 {
                    a = madd(f32x4_splat(xs[j]), v128_load(s.c0w.add(j * CH + c) as *const v128), a);
                }
                v128_store(a0.add((t * F1 + f) * CH + c) as *mut v128, f32x4_max(a, f32x4_splat(0.0)));
                c += 4;
            }
        }
    }
}

/// dw conv2 + pointwise conv3 (ReLU), local rows [r0, r1) (global R2.0 + r).
unsafe fn conv3_rows(s: &mut Fe, r0: usize, r1: usize) {
    dw3s2(s.a0.as_ptr(), R1.0, F1, s.c2w, s.c2b, s.a2.as_mut_ptr().add(r0 * F2 * CH), R2.0 + r0, r1 - r0);
    let (x, m, y) = (s.a2.as_ptr().add(r0 * F2 * CH), (r1 - r0) * F2, s.a3.as_mut_ptr().add(r0 * F2 * CH));
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(e) = int8() {
        return e.lin(0, x, m, s.c3b, y, true, 1.0);
    }
    matmul(x, m, CH, s.c3w, s.c3b, CH, y, true, 1.0);
}

/// dw conv5 + pointwise conv6 (ReLU), local rows [r0, r1) (global R3.0 + r).
unsafe fn conv6_rows(s: &mut Fe, r0: usize, r1: usize) {
    dw3s2(s.a3.as_ptr(), R2.0, F2, s.c5w, s.c5b, s.a5.as_mut_ptr().add(r0 * F3 * CH), R3.0 + r0, r1 - r0);
    let (x, m, y) = (s.a5.as_ptr().add(r0 * F3 * CH), (r1 - r0) * F3, s.a6.as_mut_ptr().add(r0 * F3 * CH));
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(e) = int8() {
        return e.lin(1, x, m, s.c6b, y, true, 1.0);
    }
    matmul(x, m, CH, s.c6w, s.c6b, CH, y, true, 1.0);
}

/// [rows r0..r1][10 x 256] -> linear -> x sqrt(512) into out rows r0..r1.
unsafe fn linear_rows(s: &mut Fe, out: *mut f32, r0: usize, r1: usize) {
    let (x, m, y) = (s.a6.as_ptr().add(r0 * F3 * CH), r1 - r0, out.add(r0 * D));
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(e) = int8() {
        return e.lin(2, x, m, s.ob, y, false, 22.627416610717773);
    }
    matmul(x, m, F3 * CH, s.ow, s.ob, D, y, false, 22.627416610717773);
}

/// Front end on fe_wav() -> out [6][512] (e.g. core_frames()).
#[cfg_attr(feature = "module-fastconformer", no_mangle)]
pub unsafe extern "C" fn fe_run(out: *mut f32) {
    let s = fe();
    super::tick(14);
    // pre-emphasis into the zero-padded signal
    let p = s.pad.as_mut_ptr();
    *p.add(NFFT / 2) = s.wav[0];
    for i in 1..WIN {
        *p.add(NFFT / 2 + i) = s.wav[i] - 0.97 * s.wav[i - 1];
    }
    if s.valid {
        // rows kept from the previous window, shifted down
        let lm = s.lm.as_mut_ptr();
        core::ptr::copy(lm.add(SH.0 * NMEL), lm, (NT0 - SH.0) * NMEL);
        let a0 = s.a0.as_mut_ptr();
        core::ptr::copy(a0.add(SH.1 * F1 * CH), a0, (R1.1 - SH.1) * F1 * CH);
        let a3 = s.a3.as_mut_ptr();
        core::ptr::copy(a3.add(SH.2 * F2 * CH), a3, (R2.1 - SH.2) * F2 * CH);
        let a6 = s.a6.as_mut_ptr();
        core::ptr::copy(a6.add(SH.3 * F3 * CH), a6, (R3.1 - SH.3) * F3 * CH);
        core::ptr::copy_nonoverlapping(s.prev.as_ptr(), out, 2 * D);
        stft_mel(s, NT0 - SH.0, NT0);
        super::tick(16);
        conv0_rows(s, R1.1 - SH.1, R1.1);
        super::tick(17);
        conv3_rows(s, R2.1 - SH.2, R2.1);
        super::tick(18);
        conv6_rows(s, R3.1 - SH.3, R3.1);
        super::tick(19);
        linear_rows(s, out, R3.1 - SH.3, R3.1);
        super::tick(20);
    } else {
        stft_mel(s, 0, NT0);
        conv0_rows(s, 0, R1.1);
        conv3_rows(s, 0, R2.1);
        conv6_rows(s, 0, R3.1);
        linear_rows(s, out, 0, R3.1);
        s.valid = true;
    }
    core::ptr::copy_nonoverlapping(out.add(4 * D), s.prev.as_mut_ptr(), 2 * D);
    super::tick(0);
}

/// Native Listener's Drop: forget the front end (its weights are about to be freed).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) unsafe fn clear() {
    *core::ptr::addr_of_mut!(FE) = None;
    *core::ptr::addr_of_mut!(FE8) = None;
}

/// Native only, opt-out (owner 2026-12-10: "retry int8 + i8mm anyway"): the three front-end GEMMs (pointwise conv3, conv6: 256 -> 256;
/// the linear 2560 -> 512) as zipformer's front end runs its own: 7-bit weights (per-column absmax / 63, kern::pack_w7) x int8 activations
/// (per-row absmax / 127) through kern::w7lin, i.e. sdot, smmla (i8mm) or the int16 forms, all with the same integer sums. Measured
/// before on the web build: the three GEMMs 3.0 -> 1.8 ms, but the frames move ~5e-2 from the fp32 ones and the step's argmax
/// agreement dropped on 4 of 6 recordings, so the web keeps fp32 (and this is off for the native conformance test against it).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct Int8Fe {
    q: crate::zipformer::kern::QBuf,
    w: [crate::zipformer::kern::W7; 3],
    mode: i32,
    /// the linear's input and output padded to a multiple of 4 rows (w7lin's tile; the first window has 6)
    xpad: Vec<f32>,
    ypad: Vec<f32>,
}

#[cfg(not(target_arch = "wasm32"))]
static mut FE8: Option<Int8Fe> = None;

#[cfg(not(target_arch = "wasm32"))]
fn int8() -> Option<&'static mut Int8Fe> {
    unsafe { (*core::ptr::addr_of_mut!(FE8)).as_mut() }
}

/// Int8 front-end GEMMs on kernel `mode` (0 r8, 6 r8mm, 4 r16; others the int16 reference, same numbers), or None for fp32. Call after
/// fe_init; the 7-bit copies are packed from the loaded weights once (1.4 MB). Forgets the incremental rows (fe_reset).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) unsafe fn set_int8(mode: Option<i32>) {
    use crate::zipformer::kern::{pack_w7, QBuf};
    fe_reset();
    let slot = &mut *core::ptr::addr_of_mut!(FE8);
    match (mode, slot.as_mut()) {
        (None, _) => *slot = None,
        (Some(m), Some(e)) => e.mode = m,
        (Some(m), None) => {
            let s = fe();
            let w = [pack_w7(s.c3w, CH, CH), pack_w7(s.c6w, CH, CH), pack_w7(s.ow, F3 * CH, D)];
            // largest M x K: conv3's first window, 13 x 20 rows of 256
            *slot = Some(Int8Fe { q: QBuf::new(R2.1 * F2 * CH, R2.1 * F2), w, mode: m, xpad: vec![0.0; 8 * F3 * CH], ypad: vec![0.0; 8 * D] });
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Int8Fe {
    /// y[m][n] = (x W_i + b) (ReLU) x scale, as matmul.
    unsafe fn lin(&mut self, i: usize, x: *const f32, m: usize, b: *const f32, y: *mut f32, relu: bool, scale: f32) {
        use crate::zipformer::kern::{w7lin, Epi, NO_EPI};
        let (k, n) = (self.w[i].k, self.w[i].n);
        let epi = Epi { bias: b, ..NO_EPI };
        let mp = m.div_ceil(4) * 4;
        if mp == m {
            w7lin(&mut self.q, self.mode, x, m, &self.w[i], y, epi);
        } else {
            let (xp, yp) = (self.xpad.as_mut_ptr(), self.ypad.as_mut_ptr());
            core::ptr::copy_nonoverlapping(x, xp, m * k);
            core::ptr::write_bytes(xp.add(m * k), 0, (mp - m) * k);
            w7lin(&mut self.q, self.mode, xp, mp, &self.w[i], yp, epi);
            core::ptr::copy_nonoverlapping(yp, y, m * n);
        }
        if relu || scale != 1.0 {
            let (z, sc) = (f32x4_splat(0.0), f32x4_splat(scale));
            let mut j = 0;
            while j < m * n {
                let p = y.add(j) as *mut v128;
                let mut v = v128_load(p);
                if relu {
                    v = f32x4_max(v, z);
                }
                v128_store(p, f32x4_mul(v, sc));
                j += 4;
            }
        }
    }
}
