//! The 7-bit x int8 GEMM with block-scaled activations: zipformer's W7 weights and integer dots (kern::w7lin's r8 / r16 / i16 forms; AVX2
//! natively on x86), but the int8 activation scale per (row, QB inputs) instead of per row: each block's integer sum is scaled on its own
//! and the blocks are added in fp32 (in block order), then x the column scale. wav2vec2's GELU / attention outputs have rows whose absmax
//! is 10-16x their RMS; a per-row scale quantises most of the row coarsely. All forms give the same integer sums per block and the same
//! fp32 flush, so the same rows (mode 6 runs the r8 form here). With group weight scales (store q8g: one per (QB inputs, column)) each
//! block's sum is scaled by activation x weight scale. Activations: kern::quant on the [m * k / QB][QB] view (one "row" per block).
use crate::simd::*;
use crate::zipformer::kern::{quant, Epi, QBuf, W7Ref, G};

pub const QB: usize = 128;

/// Group weight scales (store q8g): per (QB inputs, column), [k / QB][n]; null = one scale per column (w.ws).
#[derive(Clone, Copy)]
pub struct Gs(pub *const f32);
unsafe impl Send for Gs {}
unsafe impl Sync for Gs {}

#[inline(always)]
unsafe fn flush(accf: &[[v128; G]; 4], r0: usize, t: usize, w: &W7Ref, gs: Gs, y: *mut f32, epi: &Epi) {
    for r in 0..4 {
        let row = r0 + r;
        for g in 0..G {
            let col = t * 4 * G + 4 * g;
            let mut v = if gs.0.is_null() { f32x4_mul(accf[r][g], v128_load(w.ws.add(col) as *const v128)) } else { accf[r][g] };
            if !epi.bias.is_null() {
                v = f32x4_add(v, v128_load(epi.bias.add(col) as *const v128));
            }
            if epi.act == 2 {
                let p = epi.resid.add(row * w.n + col) as *mut v128;
                v128_store(p, f32x4_add(v128_load(p), v));
            } else {
                v128_store(y.add(row * w.n + col) as *mut v128, v);
            }
        }
    }
}

/// accf[r][g] += (acc - 64 * rowsum of the block) * block scale (one block's integer sums)
#[inline(always)]
unsafe fn add_block(accf: &mut [[v128; G]; 4], acc: &[[v128; G]; 4], r0: usize, b: usize, nb: usize, rs: *const i32, xs: *const f32, first: bool, gs: Gs, t: usize, n: usize) {
    for r in 0..4 {
        let c = i32x4_splat(64 * *rs.add((r0 + r) * nb + b));
        let xr = f32x4_splat(*xs.add((r0 + r) * nb + b));
        for g in 0..G {
            let sc = if gs.0.is_null() { xr } else { f32x4_mul(xr, v128_load(gs.0.add(b * n + t * 4 * G + 4 * g) as *const v128)) };
            let v = f32x4_mul(f32x4_convert_i32x4(i32x4_sub(acc[r][g], c)), sc);
            accf[r][g] = if first { v } else { f32x4_add(accf[r][g], v) };
        }
    }
}

/// Y[m][n] = X . W + epilogue (act 0 / 2), m % 4 == 0, k % QB == 0. Modes as w7lin: 0 r8, 4 r16, 6 (= r8 here), else i16.
pub unsafe fn wlin(q: &mut QBuf, mode: i32, x: *const f32, m: usize, w: &W7Ref, gs: Gs, y: *mut f32, epi: Epi) {
    let nb = w.k / QB;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if mode == 0 || mode == 4 {
        quant::<false>(x, m * nb, QB, q.xq.as_mut_ptr(), q.xq16.as_mut_ptr(), q.xs.as_mut_ptr(), q.rs.as_mut_ptr());
        return avx2(q, m, w, gs, y, &epi);
    }
    match mode {
        #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
        0 | 6 => {
            quant::<false>(x, m * nb, QB, q.xq.as_mut_ptr(), q.xq16.as_mut_ptr(), q.xs.as_mut_ptr(), q.rs.as_mut_ptr());
            dot8::<false>(q, m, w, gs, y, &epi)
        }
        #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
        4 => {
            quant::<false>(x, m * nb, QB, q.xq.as_mut_ptr(), q.xq16.as_mut_ptr(), q.xs.as_mut_ptr(), q.rs.as_mut_ptr());
            dot8::<true>(q, m, w, gs, y, &epi)
        }
        _ => {
            quant::<true>(x, m * nb, QB, q.xq.as_mut_ptr(), q.xq16.as_mut_ptr(), q.xs.as_mut_ptr(), q.rs.as_mut_ptr());
            dot16(q, m, w, gs, y, &epi)
        }
    }
}

#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
#[inline(always)]
unsafe fn dot8<const WIDE: bool>(q: &QBuf, m: usize, w: &W7Ref, gs: Gs, y: *mut f32, epi: &Epi) {
    let k = w.k;
    let (xq, xs, rs) = (q.xq.as_ptr(), q.xs.as_ptr(), q.rs.as_ptr());
    let (kc_n, nb, kcb) = (k / 16, k / QB, QB / 16);
    let ones = i16x8_splat(1);
    for t in 0..w.n / (4 * G) {
        let wt = w.codes.add(t * kc_n * 64 * G);
        let mut r0 = 0;
        while r0 < m {
            let mut accf = [[f32x4_splat(0.0); G]; 4];
            for b in 0..nb {
                let mut acc = [[i32x4_splat(0); G]; 4];
                for s in 0..4usize {
                    for kc in b * kcb..(b + 1) * kcb {
                        let wp = wt.add(kc * 64 * G + s * 16);
                        let mut u = [i32x4_splat(0); G];
                        for g in 0..G {
                            u[g] = v128_load(wp.add(g * 64) as *const v128);
                        }
                        for r in 0..4 {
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
                add_block(&mut accf, &acc, r0, b, nb, rs, xs, b == 0, gs, t, w.n);
            }
            flush(&accf, r0, t, w, gs, y, epi);
            r0 += 4;
        }
    }
}

/// SIMD128 only: codes and activations widened to int16, i32x4.dot_i16x8_s (kern::w7lin_i16's dots).
#[inline(always)]
unsafe fn dot16(q: &QBuf, m: usize, w: &W7Ref, gs: Gs, y: *mut f32, epi: &Epi) {
    let k = w.k;
    let (xq16, xs, rs) = (q.xq16.as_ptr(), q.xs.as_ptr(), q.rs.as_ptr());
    let (kc_n, nb, kcb) = (k / 16, k / QB, QB / 16);
    for t in 0..w.n / (4 * G) {
        let wt = w.codes.add(t * kc_n * 64 * G);
        let mut r0 = 0;
        while r0 < m {
            let mut accf = [[f32x4_splat(0.0); G]; 4];
            for b in 0..nb {
                let mut acc = [[i32x4_splat(0); G]; 4];
                for kc in b * kcb..(b + 1) * kcb {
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
                        for r in 0..4 {
                            let xa = xq16.add((r0 + r) * k + kc * 16 + 4 * s);
                            let a0 = v128_load32_splat(xa as *const u32);
                            let a1 = v128_load32_splat(xa.add(2) as *const u32);
                            for g in 0..G {
                                let p = i16x8_add(i16x8_mul(lo[g], a0), i16x8_mul(hi[g], a1));
                                acc[r][g] = i32x4_add(acc[r][g], i32x4_extadd_pairwise_i16x8(p));
                            }
                        }
                    }
                }
                add_block(&mut accf, &acc, r0, b, nb, rs, xs, b == 0, gs, t, w.n);
            }
            flush(&accf, r0, t, w, gs, y, epi);
            r0 += 4;
        }
    }
}

/// x86-64-v3: 256-bit pmaddubsw + pmaddwd (as ./avx2.rs), the same block sums and flush.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn avx2(q: &QBuf, m: usize, w: &W7Ref, gs: Gs, y: *mut f32, epi: &Epi) {
    use core::arch::x86_64::*;
    let k = w.k;
    let (xq, xs, rs) = (q.xq.as_ptr(), q.xs.as_ptr(), q.rs.as_ptr());
    let (kc_n, nb, kcb) = (k / 16, k / QB, QB / 16);
    let ones = _mm256_set1_epi16(1);
    let sh = _mm256_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7);
    for t in 0..w.n / (4 * G) {
        let wt = w.codes.add(t * kc_n * 64 * G);
        let mut r0 = 0;
        while r0 < m {
            let mut accf = [[f32x4_splat(0.0); G]; 4];
            for b in 0..nb {
                let mut acc8 = [[_mm256_setzero_si256(); G]; 4];
                for kc in b * kcb..(b + 1) * kcb {
                    for sp in 0..2 {
                        let mut c = [_mm256_setzero_si256(); G];
                        for g in 0..G {
                            c[g] = _mm256_loadu_si256(wt.add(kc * 64 * G + g * 64 + sp * 32) as *const __m256i);
                        }
                        for r in 0..4 {
                            let a8 = (xq.add((r0 + r) * k + kc * 16 + 8 * sp) as *const i64).read_unaligned();
                            let a = _mm256_shuffle_epi8(_mm256_set1_epi64x(a8), sh);
                            for g in 0..G {
                                acc8[r][g] = _mm256_add_epi32(acc8[r][g], _mm256_madd_epi16(_mm256_maddubs_epi16(c[g], a), ones));
                            }
                        }
                    }
                }
                let mut acc = [[i32x4_splat(0); G]; 4];
                for r in 0..4 {
                    for g in 0..G {
                        acc[r][g] = _mm_add_epi32(_mm256_castsi256_si128(acc8[r][g]), _mm256_extracti128_si256::<1>(acc8[r][g]));
                    }
                }
                add_block(&mut accf, &acc, r0, b, nb, rs, xs, b == 0, gs, t, w.n);
            }
            flush(&accf, r0, t, w, gs, y, epi);
            r0 += 4;
        }
    }
}
