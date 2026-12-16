//! x86_64 native only (x86-64-v3: AVX2): zipformer's 7-bit x int8 GEMM (kern::w7lin) on 256-bit registers, for wav2vec2's modes 0 / 4
//! on desktop / server x86. The same integer sums as r8 / r16 / i16 (pmaddubsw of the unsigned 7-bit codes by the int8 activations:
//! pairs <= 2 * 127 * 127, no saturation; pmaddwd by ones to int32) and the same flush (kern::w7_flush's operations in its order), so
//! the same rows bit for bit; twice the lanes per instruction of the shared 128-bit kernels. W7 layout: per tile of 8 columns and 16
//! inputs, [group][s][16 bytes]: one 32-byte load = one group's 4 columns x the k quads s and s + 1.
use crate::simd::*;
use crate::zipformer::kern::{quant, Epi, QBuf, W7Ref, G};
use core::arch::x86_64::*;

/// Y[m][n] = X . W (+ epilogue), m % 4 == 0 (as w7lin; act 0 / 2 only).
#[target_feature(enable = "avx2")]
pub unsafe fn w7lin(q: &mut QBuf, x: *const f32, m: usize, w: &W7Ref, y: *mut f32, epi: Epi) {
    let k = w.k;
    let (xq, xs, rs) = (q.xq.as_mut_ptr(), q.xs.as_mut_ptr(), q.rs.as_mut_ptr());
    quant::<false>(x, m, k, xq, q.xq16.as_mut_ptr(), xs, rs);
    let kc_n = k / 16;
    let ones = _mm256_set1_epi16(1);
    // bytes 0..3 of the broadcast quad in the low lane, 4..7 in the high lane, each repeated 4 times
    let sh = _mm256_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7);
    for t in 0..w.n / (4 * G) {
        let wt = w.codes.add(t * kc_n * 64 * G);
        let mut r0 = 0;
        while r0 < m {
            let mut acc = [[_mm256_setzero_si256(); G]; 4];
            for kc in 0..kc_n {
                for sp in 0..2 {
                    let mut c = [_mm256_setzero_si256(); G];
                    for g in 0..G {
                        c[g] = _mm256_loadu_si256(wt.add(kc * 64 * G + g * 64 + sp * 32) as *const __m256i);
                    }
                    for r in 0..4 {
                        let a8 = (xq.add((r0 + r) * k + kc * 16 + 8 * sp) as *const i64).read_unaligned();
                        let a = _mm256_shuffle_epi8(_mm256_set1_epi64x(a8), sh);
                        for g in 0..G {
                            acc[r][g] = _mm256_add_epi32(acc[r][g], _mm256_madd_epi16(_mm256_maddubs_epi16(c[g], a), ones));
                        }
                    }
                }
            }
            for r in 0..4 {
                let row = r0 + r;
                let cc = i32x4_splat(64 * *rs.add(row));
                let xr = f32x4_splat(*xs.add(row));
                for g in 0..G {
                    let s = _mm_add_epi32(_mm256_castsi256_si128(acc[r][g]), _mm256_extracti128_si256::<1>(acc[r][g]));
                    let col = t * 4 * G + 4 * g;
                    let sc = f32x4_mul(v128_load(w.ws.add(col) as *const v128), xr);
                    let mut v = f32x4_mul(f32x4_convert_i32x4(i32x4_sub(s, cc)), sc);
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
            r0 += 4;
        }
    }
}

#[inline(always)]
unsafe fn gtile<const R: usize>(a: *const f32, lda: usize, b: *const f32, ldb: usize, c: *mut f32, ldc: usize, k: usize) {
    let mut acc = [[_mm256_setzero_ps(); 2]; R];
    for kk in 0..k {
        let b0 = _mm256_loadu_ps(b.add(kk * ldb));
        let b1 = _mm256_loadu_ps(b.add(kk * ldb + 8));
        for i in 0..R {
            let av = _mm256_set1_ps(*a.add(i * lda + kk));
            acc[i][0] = _mm256_fmadd_ps(av, b0, acc[i][0]);
            acc[i][1] = _mm256_fmadd_ps(av, b1, acc[i][1]);
        }
    }
    for i in 0..R {
        _mm256_storeu_ps(c.add(i * ldc), acc[i][0]);
        _mm256_storeu_ps(c.add(i * ldc + 8), acc[i][1]);
    }
}

/// The fp32 GEMM (super::gemm) on the columns in sixteens: 6 x 16 register tiles of fused multiply-adds, each output one fma per input
/// in input order (the 128-bit loops' result bit for bit); returns the columns done (the caller runs the rest).
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemm16(a: *const f32, lda: usize, b: *const f32, ldb: usize, c: *mut f32, ldc: usize, m: usize, k: usize, n: usize) -> usize {
    let n16 = n & !15;
    let mut r = 0;
    while r < m {
        let rows = if m - r >= 6 { 6 } else { 1 };
        let mut col = 0;
        while col < n16 {
            if rows == 6 {
                gtile::<6>(a.add(r * lda), lda, b.add(col), ldb, c.add(r * ldc + col), ldc, k);
            } else {
                gtile::<1>(a.add(r * lda), lda, b.add(col), ldb, c.add(r * ldc + col), ldc, k);
            }
            col += 16;
        }
        r += rows;
    }
    n16
}
