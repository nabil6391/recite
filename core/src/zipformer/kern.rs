//! Ternary matmul kernels (WebAssembly SIMD128 / relaxed SIMD) for the Zipformer core: Y[M, N] = X[M, K] . W^T, W[N, K] in {-1, 0, +1}
//! with one fp32 scale per output column (the per-row absmean scale of training). The kernels of fastconformer (native/recite-core/src/fastconformer/mod.rs, see its notes)
//! generalised to any M (rows in tiles of MR = 4 or 2) and one activation scale per row:
//!  - activations: int8 per row (absmax / 127, round to nearest even), the row sum of the int8 values removes the codes' +1
//!  - weights: 2-bit codes c = w + 1, [tile of 4G columns][k / 16][group][16 bytes], "dot4" order (scripts/export-zipformer.py)
//!  - `r8`  i32x4.relaxed_dot_i8x16_i7x16_add_s (Chrome 114+; ARM sdot / x86 VNNI)
//!  - `r8mm` native aarch64 with i8mm only (mode 6): r8's sums through smmla, [2 rows x 8 k] x [8 k x 2 columns] per instruction
//!  - `r16` i16x8.relaxed_dot_i8x16_i7x16_s + int16 accumulators widened every 256 inputs (exact = r8; x86 without AVX-VNNI)
//!  - `i16` SIMD128 only: codes and activations widened to int16, i32x4.dot_i16x8_s (exact = r8)
//!  - `f32` fp32 activations, codes decoded in-register (exact ternary; the reference for the integer kernels' activation rounding)
//! The whole K is one integer sum (|acc| <= 2 * 127 * K < 2^31), so each output is (acc - rowsum) * xs[row] * ws[col], then the epilogue.
//! Tiles: MR = 4 rows x one column tile of 8 columns, or (M = 2) 2 rows x two column tiles. `W7`: the front end's 7-bit dense layers.
use crate::simd::*;

pub const G: usize = 2;

/// Epilogue of y = x W^T: + bias (may be null), then act 0: store; 1: store, then SwooshL in place (act_inplace, after the matmul);
/// 2: resid[r][cols] += y (y not stored); 3: store, then SwooshR.
#[derive(Clone, Copy)]
pub struct Epi {
    pub bias: *const f32,
    pub act: u32,
    pub resid: *mut f32,
}
pub const NO_EPI: Epi = Epi { bias: core::ptr::null(), act: 0, resid: core::ptr::null_mut() };

#[inline(always)]
pub unsafe fn hsum(v: v128) -> f32 {
    f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v) + f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v)
}

/// exp on f32x4 (Cephes expf; ~1 ulp on [-87, 88]). The polynomial of exp4 runs on `madd` (the relaxed FMA where available): the
/// SwooshL / SwooshR activations are ~490k values per step.
#[inline(always)]
pub unsafe fn exp4(x: v128) -> v128 {
    let x = f32x4_min(f32x4_max(x, f32x4_splat(-87.3)), f32x4_splat(88.7));
    let n = f32x4_nearest(f32x4_mul(x, f32x4_splat(core::f32::consts::LOG2_E)));
    let r = madd(n, f32x4_splat(2.12194440e-4), madd(n, f32x4_splat(-0.693359375), x));
    let mut p = f32x4_splat(1.9875691500e-4);
    for c in [1.3981999507e-3f32, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1] {
        p = madd(p, r, f32x4_splat(c));
    }
    let p = madd(f32x4_mul(p, r), r, f32x4_add(r, f32x4_splat(1.0)));
    let e = i32x4_shl(i32x4_add(i32x4_trunc_sat_f32x4(n), i32x4_splat(127)), 23);
    f32x4_mul(p, e)
}

/// log(1 + e^z), stable: max(z, 0) + ln(1 + e^-|z|).
/// Since u = e^-|z| is in [0, 1], ln(1 + u) = ln(1.5 + t) for t = u - 0.5 in [-0.5, 0.5] is evaluated directly by a
/// degree-6 Chebyshev polynomial (max error 1.7e-6, 6 FMAs, zero branches or bit-ops vs a full Cephes logf's ~22 ops).
#[inline(always)]
pub unsafe fn softplus4(z: v128) -> v128 {
    let u = exp4(f32x4_neg(f32x4_abs(z)));
    let t = f32x4_sub(u, f32x4_splat(0.5));
    let mut p = f32x4_splat(-1.7029610589e-2);
    for c in [3.0434345850e-2f32, -4.9072643888e-2, 9.8236101034e-2, -2.2223202160e-1, 6.6668339040e-1, 4.0546510811e-1] {
        p = madd(p, t, f32x4_splat(c));
    }
    f32x4_add(f32x4_max(z, f32x4_splat(0.0)), p)
}
/// icefall SwooshL(x) = log(1 + e^(x - 4)) - 0.08 x - 0.035
#[inline(always)]
pub unsafe fn swooshl4(x: v128) -> v128 {
    f32x4_sub(f32x4_sub(softplus4(f32x4_sub(x, f32x4_splat(4.0))), f32x4_mul(x, f32x4_splat(0.08))), f32x4_splat(0.035))
}
/// icefall SwooshR(x) = log(1 + e^(x - 1)) - 0.08 x - 0.313261687
#[inline(always)]
pub unsafe fn swooshr4(x: v128) -> v128 {
    f32x4_sub(f32x4_sub(softplus4(f32x4_sub(x, f32x4_splat(1.0))), f32x4_mul(x, f32x4_splat(0.08))), f32x4_splat(0.313261687))
}
#[inline(always)]
pub unsafe fn sigmoid4(x: v128) -> v128 {
    f32x4_div(f32x4_splat(1.0), f32x4_add(f32x4_splat(1.0), exp4(f32x4_neg(x))))
}
/// tanh(x) = 2 sigmoid(2x) - 1
#[inline(always)]
pub unsafe fn tanh4(x: v128) -> v128 {
    f32x4_sub(f32x4_mul(f32x4_splat(2.0), sigmoid4(f32x4_mul(x, f32x4_splat(2.0)))), f32x4_splat(1.0))
}

/// Epi act 1 (SwooshL) / 3 (SwooshR) in place over n floats (n % 4 == 0), four vectors per iteration: exp4 + softplus4 are a chain of ~15
/// dependent FMAs, so one vector at a time (as a fused epilogue would run them) is latency-bound; interleaved they run at throughput.
pub unsafe fn act_inplace(x: *mut f32, n: usize, act: u32) {
    #[inline(always)]
    unsafe fn run(x: *mut f32, n: usize, f: impl Fn(v128) -> v128) {
        let mut i = 0;
        while i + 16 <= n {
            let p = x.add(i) as *mut v128;
            let (a, b, c, d) = (v128_load(p), v128_load(p.add(1)), v128_load(p.add(2)), v128_load(p.add(3)));
            let (a, b, c, d) = (f(a), f(b), f(c), f(d));
            v128_store(p, a);
            v128_store(p.add(1), b);
            v128_store(p.add(2), c);
            v128_store(p.add(3), d);
            i += 16;
        }
        while i < n {
            let p = x.add(i) as *mut v128;
            v128_store(p, f(v128_load(p)));
            i += 4;
        }
    }
    match act {
        1 => run(x, n, |v| swooshl4(v)),
        3 => run(x, n, |v| swooshr4(v)),
        _ => {}
    }
}

/// int8 quantisation of x[m][k] per row (absmax / 127, round to nearest even, |q| <= 127): xq i8, optional xq16 i16 (only when
/// NEED_I16 is true, i.e. i16 kernel), xs[m] scales, rs[m] sums of xq.
pub unsafe fn quant<const NEED_I16: bool>(x: *const f32, m: usize, k: usize, xq: *mut i8, xq16: *mut i16, xs: *mut f32, rs: *mut i32) {
    for r in 0..m {
        let row = x.add(r * k);
        let mut mx = f32x4_splat(0.0);
        let mut i = 0;
        while i < k {
            mx = f32x4_max(mx, f32x4_abs(v128_load(row.add(i) as *const v128)));
            i += 4;
        }
        let a = f32x4_extract_lane::<0>(mx).max(f32x4_extract_lane::<1>(mx)).max(f32x4_extract_lane::<2>(mx)).max(f32x4_extract_lane::<3>(mx));
        let sc = if a > 0.0 { a / 127.0 } else { 1.0 };
        *xs.add(r) = sc;
        let inv = f32x4_splat(1.0 / sc);
        let mut sum = i32x4_splat(0);
        let mut i = 0;
        while i < k {
            let q0 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(row.add(i) as *const v128), inv)));
            let q1 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(row.add(i + 4) as *const v128), inv)));
            let q2 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(row.add(i + 8) as *const v128), inv)));
            let q3 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(row.add(i + 12) as *const v128), inv)));
            // |q| <= 127 (the saturated i32 of a degenerate row scale would narrow to -128): the kernels' int16 bounds, and the row sum is
            // the sum of the stored values
            let h0 = i16x8_max(i16x8_narrow_i32x4(q0, q1), i16x8_splat(-127));
            let h1 = i16x8_max(i16x8_narrow_i32x4(q2, q3), i16x8_splat(-127));
            sum = i32x4_add(sum, i32x4_add(i32x4_extadd_pairwise_i16x8(h0), i32x4_extadd_pairwise_i16x8(h1)));
            if NEED_I16 {
                v128_store(xq16.add(r * k + i) as *mut v128, h0);
                v128_store(xq16.add(r * k + i + 8) as *mut v128, h1);
            } else {
                let _ = xq16;
            }
            v128_store(xq.add(r * k + i) as *mut v128, i8x16_narrow_i16x8(h0, h1));
            i += 16;
        }
        *rs.add(r) = i32x4_extract_lane::<0>(sum) + i32x4_extract_lane::<1>(sum) + i32x4_extract_lane::<2>(sum) + i32x4_extract_lane::<3>(sum);
    }
}

#[inline(always)]
unsafe fn unpack(p: v128, s: u32) -> v128 {
    v128_and(u16x8_shr(p, 2 * s), u8x16_splat(3))
}

#[inline(always)]
unsafe fn store4(v: v128, y: *mut f32, epi: &Epi, r: usize, col: usize, n: usize) {
    let mut v = v;
    if !epi.bias.is_null() {
        v = f32x4_add(v, v128_load(epi.bias.add(col) as *const v128));
    }
    if epi.act == 2 {
        let p = epi.resid.add(r * n + col) as *mut v128;
        v128_store(p, f32x4_add(v128_load(p), v));
    } else {
        v128_store(y.add(r * n + col) as *mut v128, v);
    }
}

/// kc (16-input steps) between the r16 tile's widenings: its int16 accumulators take 4 * KB dots of at most 2 * 127 * 2 = 508 each
/// (|acc16| <= 32512 < 32767).
const KB: usize = 16;
const _: () = assert!(4 * KB * 508 <= i16::MAX as usize);

/// 6-bit int8 quantisation (|x| <= 63) for T-MAC i8x16.swizzle LUTs: builds 16-byte LUTs [m][k/2] per row.
#[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
pub unsafe fn quant_tmac(x: *const f32, m: usize, k: usize, luts: *mut v128, xs: *mut f32) {
    for r in 0..m {
        let row = x.add(r * k);
        let lr = luts.add(r * (k / 2));
        let mut mx = f32x4_splat(0.0);
        let mut i = 0;
        while i < k {
            mx = f32x4_max(mx, f32x4_abs(v128_load(row.add(i) as *const v128)));
            i += 4;
        }
        let a = f32x4_extract_lane::<0>(mx).max(f32x4_extract_lane::<1>(mx)).max(f32x4_extract_lane::<2>(mx)).max(f32x4_extract_lane::<3>(mx));
        let sc = if a > 0.0 { a / 63.0 } else { 1.0 };
        *xs.add(r) = sc;
        let inv = f32x4_splat(1.0 / sc);
        let mut i = 0;
        while i < k {
            let q = i16x8_narrow_i32x4(
                i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(row.add(i) as *const v128), inv))),
                i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(row.add(i + 4) as *const v128), inv))),
            );
            let mut pairs = [0i8; 16];
            v128_store(pairs.as_mut_ptr() as *mut v128, i8x16_narrow_i16x8(q, q));
            for p in 0..4 {
                let x0 = pairs[2 * p];
                let x1 = pairs[2 * p + 1];
                let mx0 = x0.wrapping_neg();
                let mx1 = x1.wrapping_neg();
                *lr.add(i / 2 + p) = i8x16(
                    mx0.wrapping_add(mx1), mx1, x0.wrapping_add(mx1), 0,
                    mx0, 0, x0, 0,
                    mx0.wrapping_add(x1), x1, x0.wrapping_add(x1), 0,
                    0, 0, 0, 0,
                );
            }
            i += 8;
        }
    }
}

/// 6-bit T-MAC i8x16.swizzle matmul (16-output x MR-row tiles, [N/16][K/4][16]): plain SIMD128 (Safari / iOS).
#[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
unsafe fn mm_tmac_16(luts: *const v128, xs: *const f32, wt_tmac: *const u8, ws: *const f32, y: *mut f32, m: usize, k: usize, n: usize, epi: &Epi) {
    let mask_lo = u8x16_splat(0x0F);
    let mut wp = wt_tmac;
    for t in 0..n / 16 {
        let col0 = t * 16;
        let ws0 = v128_load(ws.add(col0) as *const v128);
        let ws1 = v128_load(ws.add(col0 + 4) as *const v128);
        let ws2 = v128_load(ws.add(col0 + 8) as *const v128);
        let ws3 = v128_load(ws.add(col0 + 12) as *const v128);
        let mut r0 = 0;
        while r0 < m {
            let mr = (m - r0).min(2);
            let mut acc = [[i32x4_splat(0); 4]; 2];
            let mut kc = 0;
            while kc < k / 4 {
                let mut p16 = [[i16x8_splat(0); 2]; 2];
                for sub in 0..4 {
                    let wb = v128_load(wp.add((kc + sub) * 16) as *const v128);
                    let i0 = v128_and(wb, mask_lo);
                    let i1 = u8x16_shr(wb, 4);
                    for r in 0..mr {
                        let lp = luts.add((r0 + r) * (k / 2) + 2 * (kc + sub));
                        let g0 = i8x16_swizzle(*lp, i0);
                        let g1 = i8x16_swizzle(*lp.add(1), i1);
                        p16[r][0] = i16x8_add(p16[r][0], i16x8_add(i16x8_extend_low_i8x16(g0), i16x8_extend_low_i8x16(g1)));
                        p16[r][1] = i16x8_add(p16[r][1], i16x8_add(i16x8_extend_high_i8x16(g0), i16x8_extend_high_i8x16(g1)));
                    }
                }
                for r in 0..mr {
                    acc[r][0] = i32x4_add(acc[r][0], i32x4_extend_low_i16x8(p16[r][0]));
                    acc[r][1] = i32x4_add(acc[r][1], i32x4_extend_high_i16x8(p16[r][0]));
                    acc[r][2] = i32x4_add(acc[r][2], i32x4_extend_low_i16x8(p16[r][1]));
                    acc[r][3] = i32x4_add(acc[r][3], i32x4_extend_high_i16x8(p16[r][1]));
                }
                kc += 4;
            }
            for r in 0..mr {
                let xr = f32x4_splat(*xs.add(r0 + r));
                let wv = [ws0, ws1, ws2, ws3];
                for g in 0..4 {
                    let v = f32x4_mul(f32x4_convert_i32x4(acc[r][g]), f32x4_mul(xr, wv[g]));
                    store4(v, y, epi, r0 + r, col0 + 4 * g, n);
                }
            }
            r0 += mr;
        }
        wp = wp.add((k / 4) * 16);
    }
}

/// Integer tiles: MR rows (r0..) x NT column tiles of 4G columns (tile t's codes at w + t * ts), the sums over K into `acc`
/// (NT * MR * G i32x4, index (t * MR + r) * G + g). Per kc: the NT * G packed vectors, their 4 shifts unpacked, MR * 4 activation
/// broadcasts, 4 * MR * NT * G dots. (LLVM hoists a body's broadcasts to its top and V8 spills them and the accumulators, ~1.4 stack
/// moves per dot on x64, yet on Zen 3 this order measured 5-10% faster than the shift outside kc with 0.1 moves per dot: the loop
/// runs near pmaddubsw throughput either way, and the short loops cost ~35 scalar instructions per entry.)
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
#[inline(always)]
unsafe fn tile_r8<const MR: usize, const NT: usize>(xq: *const i8, r0: usize, k: usize, w: *const u8, ts: usize, acc: *mut v128) {
    let kc_n = k / 16;
    let mut a32 = [[[i32x4_splat(0); G]; MR]; NT];
    for kc in 0..kc_n {
        let wp = w.add(kc * 16 * G);
        let mut p = [[i32x4_splat(0); G]; NT];
        for t in 0..NT {
            for g in 0..G {
                p[t][g] = v128_load(wp.add(t * ts + 16 * g) as *const v128);
            }
        }
        for s in 0..4u32 {
            let mut u = [[i32x4_splat(0); G]; NT];
            for t in 0..NT {
                for g in 0..G {
                    u[t][g] = unpack(p[t][g], s);
                }
            }
            for r in 0..MR {
                let a = v128_load32_splat(xq.add((r0 + r) * k + kc * 16 + 4 * s as usize) as *const u32);
                for t in 0..NT {
                    for g in 0..G {
                        a32[t][r][g] = i32x4_relaxed_dot_i8x16_i7x16_add(a, u[t][g], a32[t][r][g]);
                    }
                }
            }
        }
    }
    for t in 0..NT {
        for r in 0..MR {
            for g in 0..G {
                *acc.add((t * MR + r) * G + g) = a32[t][r][g];
            }
        }
    }
}

/// r16: i16x8.relaxed_dot_i8x16_i7x16_s into int16 accumulators, widened (i32x4.extadd_pairwise_i16x8_s) every KB kc into `acc`.
/// Exact (see fastconformer's notes): one dot adds at most 2 * 127 * 2 = 508 to a lane (quant clamps to |q| <= 127), 4 * KB = 64 dots between
/// widenings, and the widened sums are exactly r8's column sums.
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
#[inline(always)]
unsafe fn tile_r16<const MR: usize, const NT: usize>(xq: *const i8, r0: usize, k: usize, w: *const u8, ts: usize, acc: *mut v128) {
    let kc_n = k / 16;
    let mut a32 = [[[i32x4_splat(0); G]; MR]; NT];
    let mut a16 = [[[i16x8_splat(0); G]; MR]; NT];
    for kc in 0..kc_n {
        let wp = w.add(kc * 16 * G);
        let mut p = [[i32x4_splat(0); G]; NT];
        for t in 0..NT {
            for g in 0..G {
                p[t][g] = v128_load(wp.add(t * ts + 16 * g) as *const v128);
            }
        }
        for s in 0..4u32 {
            let mut u = [[i32x4_splat(0); G]; NT];
            for t in 0..NT {
                for g in 0..G {
                    u[t][g] = unpack(p[t][g], s);
                }
            }
            for r in 0..MR {
                let a = v128_load32_splat(xq.add((r0 + r) * k + kc * 16 + 4 * s as usize) as *const u32);
                for t in 0..NT {
                    for g in 0..G {
                        a16[t][r][g] = i16x8_add(a16[t][r][g], i16x8_relaxed_dot_i8x16_i7x16(a, u[t][g]));
                    }
                }
            }
        }
        if (kc + 1) % KB == 0 || kc + 1 == kc_n {
            for t in 0..NT {
                for r in 0..MR {
                    for g in 0..G {
                        a32[t][r][g] = i32x4_add(a32[t][r][g], i32x4_extadd_pairwise_i16x8(a16[t][r][g]));
                        a16[t][r][g] = i16x8_splat(0);
                    }
                }
            }
        }
    }
    for t in 0..NT {
        for r in 0..MR {
            for g in 0..G {
                *acc.add((t * MR + r) * G + g) = a32[t][r][g];
            }
        }
    }
}

/// i16 (SIMD128): codes and activations widened to int16, i16x8.mul + i16x8.add into int16 accumulators widened every KB kc
/// (i32x4.extadd_pairwise_i16x8_s). Exact: 8 * KB = 128 products/lane, |a16| <= 128 * 254 = 32512 < 32767 (quant clamps |q| <= 127).
/// Compiles to mla.8h on ARM64 (Safari / iOS / Android without relaxed SIMD) instead of 3-inst dot_i16x8.
#[inline(always)]
unsafe fn tile_i16<const MR: usize, const NT: usize>(xq16: *const i16, r0: usize, k: usize, w: *const u8, ts: usize, acc: *mut v128) {
    let kc_n = k / 16;
    let mut a32 = [[[i32x4_splat(0); G]; MR]; NT];
    let mut a16 = [[[i16x8_splat(0); G]; MR]; NT];
    for kc in 0..kc_n {
        let wp = w.add(kc * 16 * G);
        let mut p = [[i32x4_splat(0); G]; NT];
        for t in 0..NT {
            for g in 0..G {
                let v = v128_load(wp.add(t * ts + 16 * g) as *const v128);
                p[t][g] = i8x16_shuffle::<0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15>(v, v);
            }
        }
        for s in 0..4u32 {
            let mut lo = [[i32x4_splat(0); G]; NT];
            let mut hi = [[i32x4_splat(0); G]; NT];
            for t in 0..NT {
                for g in 0..G {
                    let u = unpack(p[t][g], s);
                    lo[t][g] = u16x8_extend_low_u8x16(u);
                    hi[t][g] = u16x8_extend_high_u8x16(u);
                }
            }
            for r in 0..MR {
                let xa = xq16.add((r0 + r) * k + kc * 16 + 4 * s as usize);
                let a0 = v128_load32_splat(xa as *const u32);
                let a1 = v128_load32_splat(xa.add(2) as *const u32);
                for t in 0..NT {
                    for g in 0..G {
                        a16[t][r][g] = i16x8_add(a16[t][r][g], i16x8_mul(lo[t][g], a0));
                        a16[t][r][g] = i16x8_add(a16[t][r][g], i16x8_mul(hi[t][g], a1));
                    }
                }
            }
        }
        if (kc + 1) % KB == 0 || kc + 1 == kc_n {
            for t in 0..NT {
                for r in 0..MR {
                    for g in 0..G {
                        a32[t][r][g] = i32x4_add(a32[t][r][g], i32x4_extadd_pairwise_i16x8(a16[t][r][g]));
                        a16[t][r][g] = i16x8_splat(0);
                    }
                }
            }
        }
    }
    for t in 0..NT {
        for r in 0..MR {
            for g in 0..G {
                *acc.add((t * MR + r) * G + g) = a32[t][r][g];
            }
        }
    }
}

/// (acc - rowsum) * xs[row] * ws[col], then the epilogue, for a finished tile.
#[inline(always)]
unsafe fn flush_acc<const MR: usize, const NT: usize>(acc: *const v128, t0: usize, r0: usize, rs: *const i32, xs: *const f32, ws: *const f32, y: *mut f32, n: usize, epi: &Epi) {
    for t in 0..NT {
        for r in 0..MR {
            let c = i32x4_splat(*rs.add(r0 + r));
            let xr = f32x4_splat(*xs.add(r0 + r));
            for g in 0..G {
                let col = (t0 + t) * 4 * G + 4 * g;
                let sc = f32x4_mul(v128_load(ws.add(col) as *const v128), xr);
                store4(f32x4_mul(f32x4_convert_i32x4(i32x4_sub(*acc.add((t * MR + r) * G + g), c)), sc), y, epi, r0 + r, col, n);
            }
        }
    }
}

/// Column tiles t_begin..t_end (a multiple of NT of them) x all row tiles, with `tile(r0, tile codes, acc)` doing the integer sums.
#[inline(always)]
unsafe fn mm_tiles<const MR: usize, const NT: usize>(tile: impl Fn(usize, *const u8, *mut v128), t_begin: usize, t_end: usize, m: usize, k: usize, n: usize, w: *const u8, ws: *const f32, rs: *const i32, xs: *const f32, y: *mut f32, epi: &Epi) {
    let ts = k * G; // bytes per column tile
    let mut acc = [i32x4_splat(0); 16];
    let mut t0 = t_begin;
    while t0 < t_end {
        let wt = w.add(t0 * ts);
        let mut r0 = 0;
        while r0 < m {
            tile(r0, wt, acc.as_mut_ptr());
            flush_acc::<MR, NT>(acc.as_ptr(), t0, r0, rs, xs, ws, y, n, epi);
            r0 += MR;
        }
        t0 += NT;
    }
}

/// Tile shapes: m % 4 == 0 -> MR = 4, one column tile (8 accumulators); else (m = 2) MR = 2 x two column tiles (8 accumulators: the
/// activation broadcasts serve 4 groups), the odd last tile alone.
macro_rules! mm_int {
    ($name:ident, $tile:ident, $xt:ty) => {
        #[inline(always)]
        unsafe fn $name(xq: *const $xt, rs: *const i32, xs: *const f32, w: *const u8, ws: *const f32, y: *mut f32, m: usize, k: usize, n: usize, epi: &Epi) {
            let tiles = n / (4 * G);
            if m % 4 == 0 {
                mm_tiles::<4, 1>(|r0, wt, acc| $tile::<4, 1>(xq, r0, k, wt, 0, acc), 0, tiles, m, k, n, w, ws, rs, xs, y, epi);
            } else {
                let full = tiles - tiles % 2;
                mm_tiles::<2, 2>(|r0, wt, acc| $tile::<2, 2>(xq, r0, k, wt, k * G, acc), 0, full, m, k, n, w, ws, rs, xs, y, epi);
                if full < tiles {
                    mm_tiles::<2, 1>(|r0, wt, acc| $tile::<2, 1>(xq, r0, k, wt, 0, acc), full, tiles, m, k, n, w, ws, rs, xs, y, epi);
                }
            }
        }
    };
}
/// r8: ARM64 (32 NEON regs) & AVX-VNNI:
///  - large M (m >= 32, m % 8 == 0, e.g. front-end conv7 / pw1 / pw2 with M=304): MR = 8 x NT = 1 (16 accs, halves weight loads & unpacks)
///  - encoder M = 16 / 8 / 4: MR = 4 x NT = 2 (16 accs, 2x activation reuse per load)
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
#[inline(always)]
unsafe fn mm_r8(xq: *const i8, rs: *const i32, xs: *const f32, w: *const u8, ws: *const f32, y: *mut f32, m: usize, k: usize, n: usize, epi: &Epi) {
    let tiles = n / (4 * G);
    if m >= 32 && m % 8 == 0 {
        mm_tiles::<8, 1>(|r0, wt, acc| tile_r8::<8, 1>(xq, r0, k, wt, 0, acc), 0, tiles, m, k, n, w, ws, rs, xs, y, epi);
    } else if m % 4 == 0 {
        let full = tiles - tiles % 2;
        mm_tiles::<4, 2>(|r0, wt, acc| tile_r8::<4, 2>(xq, r0, k, wt, k * G, acc), 0, full, m, k, n, w, ws, rs, xs, y, epi);
        if full < tiles {
            mm_tiles::<4, 1>(|r0, wt, acc| tile_r8::<4, 1>(xq, r0, k, wt, 0, acc), full, tiles, m, k, n, w, ws, rs, xs, y, epi);
        }
    } else {
        let full = tiles - tiles % 2;
        mm_tiles::<2, 2>(|r0, wt, acc| tile_r8::<2, 2>(xq, r0, k, wt, k * G, acc), 0, full, m, k, n, w, ws, rs, xs, y, epi);
        if full < tiles {
            mm_tiles::<2, 1>(|r0, wt, acc| tile_r8::<2, 1>(xq, r0, k, wt, 0, acc), full, tiles, m, k, n, w, ws, rs, xs, y, epi);
        }
    }
}
/// r8mm (mode 6; native aarch64 with i8mm, ARMv8.6: Apple M2+, recent phones): r8's tile through smmla, the 8-bit matrix multiply, as
/// fastconformer's mm_r8mm_g: one instruction is [2 rows x 8 k] x [8 k x 2 columns] (32 products) where sdot is [1 row x 4 k] x [4 columns] (16).
/// A = rows (r, r + 1), k0..k0 + 8 of xq; B = two columns' k0..k0 + 8 of codes, made from r8's unpacked slots (lane j = column j, 4 k each)
/// by zipping slots 2h and 2h + 1 lane-wise (zip1: columns 0, 1; zip2: 2, 3). The int32 column sums are r8's exactly (signed x signed,
/// codes 0..2 or 7-bit 1..127), regrouped per row at the end (zip of 64-bit halves), so the flush and the results are bit-identical to
/// r8 / i16. Called only where the CPU has i8mm (native::best_mode; Listener::new refuses mode 6 elsewhere).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn zip_cols(lo: v128, hi: v128) -> [v128; 2] {
    use core::arch::aarch64::*;
    let (lo, hi) = (vreinterpretq_u32_u8(lo), vreinterpretq_u32_u8(hi));
    [vreinterpretq_u8_u32(vzip1q_u32(lo, hi)), vreinterpretq_u8_u32(vzip2q_u32(lo, hi))]
}
/// Rows (r, r + 1), k0..k0 + 8 of an int8 row-major [m][k] (the smmla A operand).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn rows2(x0: *const i8, k: usize) -> v128 {
    use core::arch::aarch64::*;
    vreinterpretq_u8_s8(vcombine_s8(vld1_s8(x0), vld1_s8(x0.add(k))))
}
/// smmla's [row 2rp, 2rp + 1] x [columns 4g + 2h, + 1] pairs back to one i32x4 of 4 columns per row.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn rows_of(c01: v128, c23: v128) -> [v128; 2] {
    use core::arch::aarch64::*;
    let (a, b) = (vreinterpretq_u64_u8(c01), vreinterpretq_u64_u8(c23));
    [vreinterpretq_u8_u64(vzip1q_u64(a, b)), vreinterpretq_u8_u64(vzip2q_u64(a, b))]
}
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn tile_r8mm<const MR: usize, const NT: usize>(xq: *const i8, r0: usize, k: usize, w: *const u8, ts: usize, acc: *mut v128) {
    use crate::fastconformer::smmla;
    let kc_n = k / 16;
    // a[t][rp][g][h]: rows (r0 + 2rp, + 1) x columns (4g + 2h, + 1) of tile t (rp < MR / 2 <= 4)
    let mut a = [[[[i32x4_splat(0); 2]; G]; 4]; NT];
    for kc in 0..kc_n {
        let wp = w.add(kc * 16 * G);
        let mut p = [[i32x4_splat(0); G]; NT];
        for t in 0..NT {
            for g in 0..G {
                p[t][g] = v128_load(wp.add(t * ts + 16 * g) as *const v128);
            }
        }
        for half in 0..2u32 {
            let mut bm = [[[i32x4_splat(0); 2]; G]; NT];
            for t in 0..NT {
                for g in 0..G {
                    bm[t][g] = zip_cols(unpack(p[t][g], 2 * half), unpack(p[t][g], 2 * half + 1));
                }
            }
            for rp in 0..MR / 2 {
                let av = rows2(xq.add((r0 + 2 * rp) * k + kc * 16 + 8 * half as usize), k);
                for t in 0..NT {
                    for g in 0..G {
                        a[t][rp][g][0] = smmla(a[t][rp][g][0], av, bm[t][g][0]);
                        a[t][rp][g][1] = smmla(a[t][rp][g][1], av, bm[t][g][1]);
                    }
                }
            }
        }
    }
    for t in 0..NT {
        for rp in 0..MR / 2 {
            for g in 0..G {
                let rows = rows_of(a[t][rp][g][0], a[t][rp][g][1]);
                for h in 0..2 {
                    *acc.add((t * MR + 2 * rp + h) * G + g) = rows[h];
                }
            }
        }
    }
}
/// r8mm: r8's tile shapes (mm_r8) through tile_r8mm.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mm_r8mm(xq: *const i8, rs: *const i32, xs: *const f32, w: *const u8, ws: *const f32, y: *mut f32, m: usize, k: usize, n: usize, epi: &Epi) {
    let tiles = n / (4 * G);
    if m >= 32 && m % 8 == 0 {
        mm_tiles::<8, 1>(|r0, wt, acc| tile_r8mm::<8, 1>(xq, r0, k, wt, 0, acc), 0, tiles, m, k, n, w, ws, rs, xs, y, epi);
    } else if m % 4 == 0 {
        let full = tiles - tiles % 2;
        mm_tiles::<4, 2>(|r0, wt, acc| tile_r8mm::<4, 2>(xq, r0, k, wt, k * G, acc), 0, full, m, k, n, w, ws, rs, xs, y, epi);
        if full < tiles {
            mm_tiles::<4, 1>(|r0, wt, acc| tile_r8mm::<4, 1>(xq, r0, k, wt, 0, acc), full, tiles, m, k, n, w, ws, rs, xs, y, epi);
        }
    } else {
        let full = tiles - tiles % 2;
        mm_tiles::<2, 2>(|r0, wt, acc| tile_r8mm::<2, 2>(xq, r0, k, wt, k * G, acc), 0, full, m, k, n, w, ws, rs, xs, y, epi);
        if full < tiles {
            mm_tiles::<2, 1>(|r0, wt, acc| tile_r8mm::<2, 1>(xq, r0, k, wt, 0, acc), full, tiles, m, k, n, w, ws, rs, xs, y, epi);
        }
    }
}
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
mm_int!(mm_r16, tile_r16, i8);
mm_int!(mm_i16, tile_i16, i16);

#[inline(always)]
unsafe fn mm_f32<const MR: usize>(x: *const f32, w: *const u8, ws: *const f32, y: *mut f32, m: usize, k: usize, n: usize, epi: &Epi) {
    let kc_n = k / 16;
    for t in 0..n / (4 * G) {
        let wt = w.add(t * kc_n * 16 * G);
        let mut r0 = 0;
        while r0 < m {
            let mut acc = [[f32x4_splat(0.0); G]; MR];
            let mut wp = wt;
            for kc in 0..kc_n {
                let mut p = [i32x4_splat(0); G];
                for g in 0..G {
                    p[g] = v128_load(wp.add(16 * g) as *const v128);
                }
                wp = wp.add(16 * G);
                for s in 0..4u32 {
                    let mut u = [i32x4_splat(0); G];
                    for g in 0..G {
                        u[g] = i8x16_sub(unpack(p[g], s), i8x16_splat(1));
                    }
                    macro_rules! sub {
                        ($j:expr, $sh:expr) => {{
                            let mut wf = [f32x4_splat(0.0); G];
                            for g in 0..G {
                                wf[g] = f32x4_convert_i32x4(i32x4_shr(i32x4_shl(u[g], $sh), 24));
                            }
                            for r in 0..MR {
                                let a = f32x4_splat(*x.add((r0 + r) * k + kc * 16 + 4 * s as usize + $j));
                                for g in 0..G {
                                    acc[r][g] = f32x4_add(acc[r][g], f32x4_mul(a, wf[g]));
                                }
                            }
                        }};
                    }
                    sub!(0, 24);
                    sub!(1, 16);
                    sub!(2, 8);
                    sub!(3, 0);
                }
            }
            for r in 0..MR {
                for g in 0..G {
                    let col = t * 4 * G + 4 * g;
                    store4(f32x4_mul(acc[r][g], v128_load(ws.add(col) as *const v128)), y, epi, r0 + r, col, n);
                }
            }
            r0 += MR;
        }
    }
}

/// A ternary matrix in the weight file: codes (tile layout) and per-column scales.
#[derive(Clone, Copy)]
pub struct Tern {
    pub codes: *const u8,
    #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
    pub tmac: *const u8,
    pub ws: *const f32,
    pub n: usize,
    pub k: usize,
}

/// Scratch for the activation quantisation (sized for the largest M x K).
pub struct QBuf {
    pub xq: Vec<i8>,
    pub xq16: Vec<i16>,
    #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
    pub luts: Vec<v128>,
    pub xs: Vec<f32>,
    pub rs: Vec<i32>,
}

#[cfg(any(not(target_arch = "wasm32"), feature = "module-wav2vec2"))]
impl QBuf {
    /// Room for `big` = the largest M x K and `rows` = the largest M.
    pub fn new(big: usize, rows: usize) -> QBuf {
        QBuf { xq: vec![0; big], xq16: vec![0; big], #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))] luts: vec![i8x16_splat(0); big / 2], xs: vec![0.0; rows], rs: vec![0; rows] }
    }
}

/// kernel ids (as fastconformer): 0 r8, 1 i16, 2 f32, 4 r16, 5 tmac, 6 r8mm (aarch64 i8mm), 7 sme (aarch64 SME, crate::sme)
pub unsafe fn tlin(q: &mut QBuf, mode: i32, x: *const f32, m: usize, t: &Tern, y: *mut f32, epi: Epi) {
    let (k, n) = (t.k, t.n);
    if mode == 2 {
        if m % 4 == 0 { mm_f32::<4>(x, t.codes, t.ws, y, m, k, n, &epi) } else { mm_f32::<2>(x, t.codes, t.ws, y, m, k, n, &epi) }
        act_inplace(y, m * n, epi.act);
        return;
    }
    let (xq, xq16, xs, rs) = (q.xq.as_mut_ptr(), q.xq16.as_mut_ptr(), q.xs.as_mut_ptr(), q.rs.as_mut_ptr());
    match mode {
        #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
        0 => {
            quant::<false>(x, m, k, xq, xq16, xs, rs);
            mm_r8(xq, rs, xs, t.codes, t.ws, y, m, k, n, &epi);
        }
        #[cfg(target_arch = "aarch64")]
        6 => {
            quant::<false>(x, m, k, xq, xq16, xs, rs);
            mm_r8mm(xq, rs, xs, t.codes, t.ws, y, m, k, n, &epi);
        }
        #[cfg(target_arch = "aarch64")]
        7 => {
            quant::<false>(x, m, k, xq, xq16, xs, rs);
            let w = crate::sme::weights(t.codes, n, k, G);
            crate::sme::sums(xq, m, &w, k, n, |r, col, _, acc| {
                let c = i32x4_splat(*rs.add(r));
                let xr = f32x4_splat(*xs.add(r));
                let sc = f32x4_mul(v128_load(t.ws.add(col) as *const v128), xr);
                store4(f32x4_mul(f32x4_convert_i32x4(i32x4_sub(v128_load(acc.as_ptr() as *const v128), c)), sc), y, &epi, r, col, n);
            });
        }
        #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
        4 => {
            quant::<false>(x, m, k, xq, xq16, xs, rs);
            mm_r16(xq, rs, xs, t.codes, t.ws, y, m, k, n, &epi);
        }
        #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
        5 if !t.tmac.is_null() => {
            quant_tmac(x, m, k, q.luts.as_mut_ptr(), xs);
            mm_tmac_16(q.luts.as_ptr(), xs, t.tmac, t.ws, y, m, k, n, &epi);
        }
        _ => {
            quant::<true>(x, m, k, xq, xq16, xs, rs);
            mm_i16(xq16, rs, xs, t.codes, t.ws, y, m, k, n, &epi);
        }
    }
    act_inplace(y, m * n, epi.act);
}

#[inline(always)]
pub unsafe fn madd(a: v128, b: v128, c: v128) -> v128 {
    #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
    {
        f32x4_relaxed_madd(a, b, c)
    }
    #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
    {
        f32x4_add(c, f32x4_mul(a, b))
    }
}

/// Dense fp32: y[m][n] = x[m][k] . W[k][n] + b (b may be null). Tiles of 4 rows x 8 columns (8 independent accumulators), then 4-column
/// and scalar tails; rows in fours, then singly.
/// Mode 7 (SME) for the fp32 GEMMs too (dense; set by tz_step for its step and the head after it). One core per process: plain flag.
#[cfg(target_arch = "aarch64")]
pub static SME_F32: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

pub unsafe fn dense(x: *const f32, m: usize, k: usize, w: *const f32, b: *const f32, n: usize, y: *mut f32) {
    let n8 = n & !7;
    let n4 = n & !3;
    // SME: the columns the vector loops take (fused, from zero, in input order: bit for bit), + bias as they do; the tail below as is
    #[cfg(target_arch = "aarch64")]
    if n4 > 0 && SME_F32.load(core::sync::atomic::Ordering::Relaxed) {
        crate::sme::gemm_f32(x, m, k, w, n, n4, y, n);
        if !b.is_null() {
            for r in 0..m {
                let mut c = 0;
                while c < n4 {
                    let p = y.add(r * n + c) as *mut v128;
                    v128_store(p, f32x4_add(v128_load(p), v128_load(b.add(c) as *const v128)));
                    c += 4;
                }
            }
        }
        for c in n4..n {
            for i in 0..m {
                let mut s = if b.is_null() { 0.0 } else { *b.add(c) };
                for kk in 0..k {
                    s += *x.add(i * k + kk) * *w.add(kk * n + c);
                }
                *y.add(i * n + c) = s;
            }
        }
        return;
    }
    let mut r = 0;
    while r < m {
        let rows = if m - r >= 4 { 4 } else { 1 };
        let mut c = 0;
        while c < n8 {
            let mut acc = [[f32x4_splat(0.0); 2]; 4];
            for kk in 0..k {
                let w0 = v128_load(w.add(kk * n + c) as *const v128);
                let w1 = v128_load(w.add(kk * n + c + 4) as *const v128);
                for i in 0..rows {
                    let a = f32x4_splat(*x.add((r + i) * k + kk));
                    acc[i][0] = madd(a, w0, acc[i][0]);
                    acc[i][1] = madd(a, w1, acc[i][1]);
                }
            }
            for i in 0..rows {
                for h in 0..2 {
                    let mut v = acc[i][h];
                    if !b.is_null() {
                        v = f32x4_add(v, v128_load(b.add(c + 4 * h) as *const v128));
                    }
                    v128_store(y.add((r + i) * n + c + 4 * h) as *mut v128, v);
                }
            }
            c += 8;
        }
        while c < n4 {
            let mut acc = [f32x4_splat(0.0); 4];
            for kk in 0..k {
                let wv = v128_load(w.add(kk * n + c) as *const v128);
                for i in 0..rows {
                    acc[i] = madd(f32x4_splat(*x.add((r + i) * k + kk)), wv, acc[i]);
                }
            }
            for i in 0..rows {
                let mut v = acc[i];
                if !b.is_null() {
                    v = f32x4_add(v, v128_load(b.add(c) as *const v128));
                }
                v128_store(y.add((r + i) * n + c) as *mut v128, v);
            }
            c += 4;
        }
        for c in n4..n {
            for i in 0..rows {
                let mut s = if b.is_null() { 0.0 } else { *b.add(c) };
                for kk in 0..k {
                    s += *x.add((r + i) * k + kk) * *w.add(kk * n + c);
                }
                *y.add((r + i) * n + c) = s;
            }
        }
        r += rows;
    }
}

/// A dense matrix with 7-bit weights x int8 activations (the front end's big layers): q = round(w / s) in [-63, 63] per output
/// column (s = max |w| / 63), stored as the unsigned 7-bit operand c = q + 64 in the ternary layout's "dot4" order, one byte per weight:
/// [tile of 4G columns][k / 16][group][s = 0..3][16 bytes], byte j = column j / 4, k = 16 kc + 4 s + j % 4. The +64 is removed with
/// 64 x the activation row sum. Activations int8 per row, as the ternary kernels.
pub struct W7 {
    pub codes: Vec<u8>,
    pub ws: Vec<f32>,
    pub n: usize,
    pub k: usize,
}

/// from W [k][n] fp32 (n % 8 == 0, k % 16 == 0)
pub unsafe fn pack_w7(w: *const f32, k: usize, n: usize) -> W7 {
    let mut ws = vec![0.0f32; n];
    for c in 0..n {
        let mut m = 0.0f32;
        for kk in 0..k {
            m = m.max((*w.add(kk * n + c)).abs());
        }
        ws[c] = if m > 0.0 { m / 63.0 } else { 1.0 };
    }
    let mut codes = vec![0u8; k * n];
    let kc_n = k / 16;
    for t in 0..n / (4 * G) {
        for kc in 0..kc_n {
            for g in 0..G {
                for s in 0..4 {
                    for j in 0..16 {
                        let col = t * 4 * G + 4 * g + j / 4;
                        let kk = 16 * kc + 4 * s + j % 4;
                        let q = (*w.add(kk * n + col) / ws[col]).round().clamp(-63.0, 63.0) as i32;
                        codes[(((t * kc_n + kc) * G + g) * 4 + s) * 16 + j] = (q + 64) as u8;
                    }
                }
            }
        }
    }
    W7 { codes, ws, n, k }
}

/// Y[m][n] = X . W (7-bit weights) + epilogue; m % 4 == 0. Modes 0 / 4: the relaxed 8-bit dot (6: smmla, w7lin_mm); mode 4 (r16: x86 without VNNI, where the
/// fused i32 dot is 5 instructions) takes the i16 dot widened per dot (3); a 7-bit x int8 pair sum reaches 32512, so int16 accumulation is
/// impossible. Other modes (i16, SIMD128 only): codes and activations widened to int16, i32x4.dot_i16x8_s in the dot2 order.
pub unsafe fn w7lin(q: &mut QBuf, mode: i32, x: *const f32, m: usize, w: &W7, y: *mut f32, epi: Epi) {
    w7lin_ref(q, mode, x, m, &w.view(), y, epi)
}

/// A 7-bit matrix in place (W7's layout): owned by a W7 (W7::view) or read straight from a weight file (wav2vec2's kind 6 tensors).
#[derive(Clone, Copy)]
pub struct W7Ref {
    pub codes: *const u8,
    pub ws: *const f32,
    pub n: usize,
    pub k: usize,
}
// read-only views of weights that outlive every kernel call (shared by the row-split threads of wav2vec2)
unsafe impl Send for W7Ref {}
unsafe impl Sync for W7Ref {}

impl W7 {
    pub fn view(&self) -> W7Ref {
        W7Ref { codes: self.codes.as_ptr(), ws: self.ws.as_ptr(), n: self.n, k: self.k }
    }
}

/// w7lin on a W7Ref (same kernels, same results).
pub unsafe fn w7lin_ref(q: &mut QBuf, mode: i32, x: *const f32, m: usize, w: &W7Ref, y: *mut f32, epi: Epi) {
    match mode {
        #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
        0 => w7lin_t::<false>(q, x, m, w, y, epi),
        #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
        4 => w7lin_t::<true>(q, x, m, w, y, epi),
        #[cfg(target_arch = "aarch64")]
        6 => w7lin_mm(q, x, m, w, y, epi),
        _ => w7lin_i16(q, x, m, w, y, epi),
    }
    act_inplace(y, m * w.n, epi.act);
}

#[inline(always)]
unsafe fn w7_flush(acc: &[[v128; G]; 4], r0: usize, t: usize, rs: *const i32, xs: *const f32, w: &W7Ref, y: *mut f32, epi: &Epi) {
    for r in 0..4 {
        let c = i32x4_splat(64 * *rs.add(r0 + r));
        let xr = f32x4_splat(*xs.add(r0 + r));
        for g in 0..G {
            let col = t * 4 * G + 4 * g;
            let sc = f32x4_mul(v128_load(w.ws.add(col) as *const v128), xr);
            store4(f32x4_mul(f32x4_convert_i32x4(i32x4_sub(acc[r][g], c)), sc), y, epi, r0 + r, col, w.n);
        }
    }
}

#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
#[inline(always)]
unsafe fn w7lin_t<const WIDE: bool>(q: &mut QBuf, x: *const f32, m: usize, w: &W7Ref, y: *mut f32, epi: Epi) {
    let k = w.k;
    let (xq, xq16, xs, rs) = (q.xq.as_mut_ptr(), q.xq16.as_mut_ptr(), q.xs.as_mut_ptr(), q.rs.as_mut_ptr());
    quant::<false>(x, m, k, xq, xq16, xs, rs);
    const MR: usize = 4;
    let kc_n = k / 16;
    for t in 0..w.n / (4 * G) {
        let wt = w.codes.add(t * kc_n * 64 * G);
        let mut r0 = 0;
        while r0 < m {
            let mut acc = [[i32x4_splat(0); G]; MR];
            // the widening as a dot by ones in a register: V8 lowers extadd_pairwise with a constant-pool load per use (2 instructions)
            let ones = i16x8_splat(1);
            for s in 0..4usize {
                for kc in 0..kc_n {
                    let wp = wt.add(kc * 64 * G + s * 16);
                    let mut u = [i32x4_splat(0); G];
                    for g in 0..G {
                        u[g] = v128_load(wp.add(g * 64) as *const v128);
                    }
                    for r in 0..MR {
                        let a = v128_load32_splat(xq.add((r0 + r) * k + kc * 16 + 4 * s) as *const u32);
                        for g in 0..G {
                            acc[r][g] = if WIDE {
                                i32x4_add(acc[r][g], i32x4_dot_i16x8(i16x8_relaxed_dot_i8x16_i7x16(a, u[g]), ones))
                            } else {
                                i32x4_relaxed_dot_i8x16_i7x16_add(a, u[g], acc[r][g])
                            };
                        }
                    }
                }
            }
            w7_flush(&acc, r0, t, rs, xs, w, y, &epi);
            r0 += MR;
        }
    }
}

/// w7lin through smmla (mode 6, aarch64 i8mm; see tile_r8mm): the same integer sums as w7lin_t, 4 rows (2 smmla row pairs) x 4G columns.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn w7lin_mm(q: &mut QBuf, x: *const f32, m: usize, w: &W7Ref, y: *mut f32, epi: Epi) {
    use crate::fastconformer::smmla;
    let k = w.k;
    let (xq, xq16, xs, rs) = (q.xq.as_mut_ptr(), q.xq16.as_mut_ptr(), q.xs.as_mut_ptr(), q.rs.as_mut_ptr());
    quant::<false>(x, m, k, xq, xq16, xs, rs);
    let kc_n = k / 16;
    for t in 0..w.n / (4 * G) {
        let wt = w.codes.add(t * kc_n * 64 * G);
        let mut r0 = 0;
        while r0 < m {
            let mut a = [[[i32x4_splat(0); 2]; G]; 2];
            for kc in 0..kc_n {
                let wp = wt.add(kc * 64 * G);
                for half in 0..2usize {
                    let mut bm = [[i32x4_splat(0); 2]; G];
                    for g in 0..G {
                        let lo = v128_load(wp.add(g * 64 + 2 * half * 16) as *const v128);
                        let hi = v128_load(wp.add(g * 64 + (2 * half + 1) * 16) as *const v128);
                        bm[g] = zip_cols(lo, hi);
                    }
                    for rp in 0..2 {
                        let av = rows2(xq.add((r0 + 2 * rp) * k + kc * 16 + 8 * half), k);
                        for g in 0..G {
                            a[rp][g][0] = smmla(a[rp][g][0], av, bm[g][0]);
                            a[rp][g][1] = smmla(a[rp][g][1], av, bm[g][1]);
                        }
                    }
                }
            }
            let mut acc = [[i32x4_splat(0); G]; 4];
            for rp in 0..2 {
                for g in 0..G {
                    let rows = rows_of(a[rp][g][0], a[rp][g][1]);
                    acc[2 * rp][g] = rows[0];
                    acc[2 * rp + 1][g] = rows[1];
                }
            }
            w7_flush(&acc, r0, t, rs, xs, w, y, &epi);
            r0 += 4;
        }
    }
}

#[inline(always)]
unsafe fn w7lin_i16(q: &mut QBuf, x: *const f32, m: usize, w: &W7Ref, y: *mut f32, epi: Epi) {
    let k = w.k;
    let (xq, xq16, xs, rs) = (q.xq.as_mut_ptr(), q.xq16.as_mut_ptr(), q.xs.as_mut_ptr(), q.rs.as_mut_ptr());
    quant::<true>(x, m, k, xq, xq16, xs, rs);
    const MR: usize = 4;
    let kc_n = k / 16;
    for t in 0..w.n / (4 * G) {
        let wt = w.codes.add(t * kc_n * 64 * G);
        let mut r0 = 0;
        while r0 < m {
            let mut acc = [[i32x4_splat(0); G]; MR];
            for kc in 0..kc_n {
                for s in 0..4usize {
                    let wp = wt.add(kc * 64 * G + s * 16);
                    let mut lo = [i32x4_splat(0); G];
                    let mut hi = [i32x4_splat(0); G];
                    for g in 0..G {
                        let v = v128_load(wp.add(g * 64) as *const v128);
                        let v = i8x16_shuffle::<0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15>(v, v);
                        lo[g] = u16x8_extend_low_u8x16(v);
                        hi[g] = u16x8_extend_high_u8x16(v);
                    }
                    for r in 0..MR {
                        let xa = xq16.add((r0 + r) * k + kc * 16 + 4 * s);
                        let a0 = v128_load32_splat(xa as *const u32);
                        let a1 = v128_load32_splat(xa.add(2) as *const u32);
                        for g in 0..G {
                            // |lo * a0 + hi * a1| <= 2 * 127 * 127 = 32258 < 32767: exact in i16, compiles to mul+mla+saddlp on ARM64
                            let p = i16x8_add(i16x8_mul(lo[g], a0), i16x8_mul(hi[g], a1));
                            acc[r][g] = i32x4_add(acc[r][g], i32x4_extadd_pairwise_i16x8(p));
                        }
                    }
                }
            }
            w7_flush(&acc, r0, t, rs, xs, w, y, &epi);
            r0 += MR;
        }
    }
}
