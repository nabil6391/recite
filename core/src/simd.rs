//! The WebAssembly SIMD128 / relaxed-SIMD operations the core uses, for every target: on wasm32 the real ones (core::arch::wasm32); on
//! aarch64 (phones, Apple Silicon) the same operations on NEON; on x86_64 built with SSE4.1 + FMA (`-C target-cpu=x86-64-v3`, build.rs's
//! `recite_x86simd`: desktop PCs, Intel Macs) the same on SSE; elsewhere (other targets, x86_64 below v3) a portable lane-by-lane version.
//! Same results as wasm, lane for lane: integer ops exactly; float ops are IEEE in all three (min / max NaN-propagating with -0 < +0,
//! nearest = ties to even, trunc_sat saturating with NaN -> 0). The relaxed ops take the ARM reading (as Chrome on ARM): relaxed_madd
//! is fused, the 8-bit dots are signed x signed (the core's second operands are 7-bit: 0..2 codes or small weights, so x86 agrees).
//! `i32x4_relaxed_dot_i8x16_i7x16_add` on aarch64 is `sdot` (ARMv8.2 dotprod): only the r8 kernel (mode 0) calls it, and the native
//! callers pick mode 0 only where the CPU has dotprod (native::best_mode), else r16 (mode 4), whose dots are plain NEON. On x86 the 8-bit
//! dots are V8's (Chrome on x86): pmaddubsw with the second operand as unsigned, which is the signed result for the 7-bit operands.
#![allow(non_camel_case_types, clippy::missing_safety_doc)]

#[cfg(target_arch = "wasm32")]
pub use core::arch::wasm32::*;

#[cfg(target_arch = "aarch64")]
pub use neon::*;

#[cfg(recite_x86simd)]
pub use x86::*;

#[cfg(not(any(target_arch = "wasm32", target_arch = "aarch64", recite_x86simd)))]
pub use portable::*;

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;
    use core::arch::asm;

    pub type v128 = uint8x16_t;

    macro_rules! r {
        (f32, $v:expr) => { vreinterpretq_f32_u8($v) };
        (f64, $v:expr) => { vreinterpretq_f64_u8($v) };
        (i32, $v:expr) => { vreinterpretq_s32_u8($v) };
        (u32, $v:expr) => { vreinterpretq_u32_u8($v) };
        (i16, $v:expr) => { vreinterpretq_s16_u8($v) };
        (u16, $v:expr) => { vreinterpretq_u16_u8($v) };
        (i8, $v:expr) => { vreinterpretq_s8_u8($v) };
    }
    macro_rules! w {
        (f32, $v:expr) => { vreinterpretq_u8_f32($v) };
        (f64, $v:expr) => { vreinterpretq_u8_f64($v) };
        (i32, $v:expr) => { vreinterpretq_u8_s32($v) };
        (u32, $v:expr) => { vreinterpretq_u8_u32($v) };
        (i16, $v:expr) => { vreinterpretq_u8_s16($v) };
        (u16, $v:expr) => { vreinterpretq_u8_u16($v) };
        (i8, $v:expr) => { vreinterpretq_u8_s8($v) };
    }

    #[inline(always)] pub unsafe fn v128_load(p: *const v128) -> v128 { vld1q_u8(p as *const u8) }
    #[inline(always)] pub unsafe fn v128_store(p: *mut v128, a: v128) { vst1q_u8(p as *mut u8, a) }
    #[inline(always)] pub unsafe fn v128_load32_splat(p: *const u32) -> v128 { w!(u32, vld1q_dup_u32(p)) }
    #[inline(always)] pub fn v128_and(a: v128, b: v128) -> v128 { unsafe { vandq_u8(a, b) } }

    #[inline(always)] pub fn f32x4_splat(x: f32) -> v128 { unsafe { w!(f32, vdupq_n_f32(x)) } }
    #[inline(always)] pub fn i32x4_splat(x: i32) -> v128 { unsafe { w!(i32, vdupq_n_s32(x)) } }
    #[inline(always)] pub fn i16x8_splat(x: i16) -> v128 { unsafe { w!(i16, vdupq_n_s16(x)) } }
    #[inline(always)] pub fn i8x16_splat(x: i8) -> v128 { unsafe { w!(i8, vdupq_n_s8(x)) } }
    #[inline(always)] pub fn u8x16_splat(x: u8) -> v128 { unsafe { vdupq_n_u8(x) } }

    #[inline(always)] pub fn f32x4_add(a: v128, b: v128) -> v128 { unsafe { w!(f32, vaddq_f32(r!(f32, a), r!(f32, b))) } }
    #[inline(always)] pub fn f32x4_sub(a: v128, b: v128) -> v128 { unsafe { w!(f32, vsubq_f32(r!(f32, a), r!(f32, b))) } }
    #[inline(always)] pub fn f32x4_mul(a: v128, b: v128) -> v128 { unsafe { w!(f32, vmulq_f32(r!(f32, a), r!(f32, b))) } }
    #[inline(always)] pub fn f32x4_div(a: v128, b: v128) -> v128 { unsafe { w!(f32, vdivq_f32(r!(f32, a), r!(f32, b))) } }
    #[inline(always)] pub fn f32x4_max(a: v128, b: v128) -> v128 { unsafe { w!(f32, vmaxq_f32(r!(f32, a), r!(f32, b))) } }
    #[inline(always)] pub fn f32x4_min(a: v128, b: v128) -> v128 { unsafe { w!(f32, vminq_f32(r!(f32, a), r!(f32, b))) } }
    #[inline(always)] pub fn f32x4_abs(a: v128) -> v128 { unsafe { w!(f32, vabsq_f32(r!(f32, a))) } }
    #[inline(always)] pub fn f32x4_neg(a: v128) -> v128 { unsafe { w!(f32, vnegq_f32(r!(f32, a))) } }
    #[inline(always)] pub fn f32x4_nearest(a: v128) -> v128 { unsafe { w!(f32, vrndnq_f32(r!(f32, a))) } }
    #[inline(always)] pub fn f32x4_ge(a: v128, b: v128) -> v128 { unsafe { w!(u32, vcgeq_f32(r!(f32, a), r!(f32, b))) } }
    #[inline(always)] pub fn f32x4_convert_i32x4(a: v128) -> v128 { unsafe { w!(f32, vcvtq_f32_s32(r!(i32, a))) } }
    #[inline(always)] pub fn f32x4_relaxed_madd(a: v128, b: v128, c: v128) -> v128 { unsafe { w!(f32, vfmaq_f32(r!(f32, c), r!(f32, a), r!(f32, b))) } }
    #[inline(always)] pub fn f32x4_extract_lane<const N: usize>(a: v128) -> f32 { unsafe { core::mem::transmute::<v128, [f32; 4]>(a)[N] } }

    #[inline(always)] pub fn f64x2_add(a: v128, b: v128) -> v128 { unsafe { w!(f64, vaddq_f64(r!(f64, a), r!(f64, b))) } }
    #[inline(always)] pub fn f64x2_sub(a: v128, b: v128) -> v128 { unsafe { w!(f64, vsubq_f64(r!(f64, a), r!(f64, b))) } }
    #[inline(always)] pub fn f64x2_mul(a: v128, b: v128) -> v128 { unsafe { w!(f64, vmulq_f64(r!(f64, a), r!(f64, b))) } }

    #[inline(always)] pub fn i32x4_add(a: v128, b: v128) -> v128 { unsafe { w!(i32, vaddq_s32(r!(i32, a), r!(i32, b))) } }
    #[inline(always)] pub fn i32x4_sub(a: v128, b: v128) -> v128 { unsafe { w!(i32, vsubq_s32(r!(i32, a), r!(i32, b))) } }
    #[inline(always)] pub fn i32x4_shl(a: v128, n: u32) -> v128 { unsafe { w!(i32, vshlq_s32(r!(i32, a), vdupq_n_s32((n & 31) as i32))) } }
    #[inline(always)] pub fn i32x4_shr(a: v128, n: u32) -> v128 { unsafe { w!(i32, vshlq_s32(r!(i32, a), vdupq_n_s32(-((n & 31) as i32)))) } }
    #[inline(always)] pub fn i32x4_extract_lane<const N: usize>(a: v128) -> i32 { unsafe { core::mem::transmute::<v128, [i32; 4]>(a)[N] } }
    #[inline(always)] pub fn i32x4_trunc_sat_f32x4(a: v128) -> v128 { unsafe { w!(i32, vcvtq_s32_f32(r!(f32, a))) } }
    #[inline(always)] pub fn i32x4_extadd_pairwise_i16x8(a: v128) -> v128 { unsafe { w!(i32, vpaddlq_s16(r!(i16, a))) } }
    #[inline(always)] pub fn i32x4_extend_low_i16x8(a: v128) -> v128 { unsafe { w!(i32, vmovl_s16(vget_low_s16(r!(i16, a)))) } }
    #[inline(always)] pub fn i32x4_extend_high_i16x8(a: v128) -> v128 { unsafe { w!(i32, vmovl_high_s16(r!(i16, a))) } }
    #[inline(always)]
    pub fn i32x4_dot_i16x8(a: v128, b: v128) -> v128 {
        unsafe {
            let (a, b) = (r!(i16, a), r!(i16, b));
            w!(i32, vpaddq_s32(vmull_s16(vget_low_s16(a), vget_low_s16(b)), vmull_high_s16(a, b)))
        }
    }
    /// sdot (ARMv8.2 dotprod): only the r8 kernel calls it, chosen only where the CPU has it (native::best_mode).
    #[inline(always)]
    pub fn i32x4_relaxed_dot_i8x16_i7x16_add(a: v128, b: v128, c: v128) -> v128 {
        let mut acc = c;
        unsafe {
            asm!(".arch_extension dotprod", "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b", acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack));
        }
        acc
    }

    #[inline(always)] pub fn i16x8_add(a: v128, b: v128) -> v128 { unsafe { w!(i16, vaddq_s16(r!(i16, a), r!(i16, b))) } }
    #[inline(always)] pub fn i16x8_mul(a: v128, b: v128) -> v128 { unsafe { w!(i16, vmulq_s16(r!(i16, a), r!(i16, b))) } }
    #[inline(always)] pub fn i16x8_max(a: v128, b: v128) -> v128 { unsafe { w!(i16, vmaxq_s16(r!(i16, a), r!(i16, b))) } }
    #[inline(always)] pub fn i16x8_narrow_i32x4(a: v128, b: v128) -> v128 { unsafe { w!(i16, vqmovn_high_s32(vqmovn_s32(r!(i32, a)), r!(i32, b))) } }
    #[inline(always)] pub fn i16x8_extend_low_i8x16(a: v128) -> v128 { unsafe { w!(i16, vmovl_s8(vget_low_s8(r!(i8, a)))) } }
    #[inline(always)] pub fn i16x8_extend_high_i8x16(a: v128) -> v128 { unsafe { w!(i16, vmovl_high_s8(r!(i8, a))) } }
    #[inline(always)]
    pub fn i16x8_relaxed_dot_i8x16_i7x16(a: v128, b: v128) -> v128 {
        unsafe {
            let (a, b) = (r!(i8, a), r!(i8, b));
            w!(i16, vpaddq_s16(vmull_s8(vget_low_s8(a), vget_low_s8(b)), vmull_high_s8(a, b)))
        }
    }

    #[inline(always)] pub fn i8x16_sub(a: v128, b: v128) -> v128 { unsafe { vsubq_u8(a, b) } }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn u8x16(a0: u8, a1: u8, a2: u8, a3: u8, a4: u8, a5: u8, a6: u8, a7: u8, a8: u8, a9: u8, a10: u8, a11: u8, a12: u8, a13: u8, a14: u8, a15: u8) -> v128 {
        let a = [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15];
        unsafe { vld1q_u8(a.as_ptr()) }
    }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn u16x8(a0: u16, a1: u16, a2: u16, a3: u16, a4: u16, a5: u16, a6: u16, a7: u16) -> v128 {
        let a = [a0, a1, a2, a3, a4, a5, a6, a7];
        unsafe { w!(u16, vld1q_u16(a.as_ptr())) }
    }
    #[inline(always)] pub fn i8x16_add(a: v128, b: v128) -> v128 { unsafe { vaddq_u8(a, b) } }
    #[inline(always)] pub fn i8x16_max(a: v128, b: v128) -> v128 { unsafe { w!(i8, vmaxq_s8(r!(i8, a), r!(i8, b))) } }
    #[inline(always)] pub fn i8x16_eq(a: v128, b: v128) -> v128 { unsafe { vceqq_u8(a, b) } }
    #[inline(always)] pub fn i16x8_sub(a: v128, b: v128) -> v128 { unsafe { w!(i16, vsubq_s16(r!(i16, a), r!(i16, b))) } }
    #[inline(always)] pub fn i16x8_eq(a: v128, b: v128) -> v128 { unsafe { w!(u16, vceqq_s16(r!(i16, a), r!(i16, b))) } }
    /// Bits of `a` where `mask` is set, bits of `b` elsewhere.
    #[inline(always)] pub fn v128_bitselect(a: v128, b: v128, mask: v128) -> v128 { unsafe { vbslq_u8(mask, a, b) } }
    /// 64 bits from `p` in the low half, the high half zero.
    #[inline(always)] pub unsafe fn v128_load64_zero(p: *const u64) -> v128 { vcombine_u8(vld1_u8(p as *const u8), vdup_n_u8(0)) }
    #[inline(always)] pub fn i8x16_narrow_i16x8(a: v128, b: v128) -> v128 { unsafe { w!(i8, vqmovn_high_s16(vqmovn_s16(r!(i16, a)), r!(i16, b))) } }
    /// out[i] = a[s[i]], 0 where s[i] >= 16 (tbl does exactly that)
    #[inline(always)] pub fn i8x16_swizzle(a: v128, s: v128) -> v128 { unsafe { vqtbl1q_u8(a, s) } }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn i8x16_shuffle<
        const I0: usize, const I1: usize, const I2: usize, const I3: usize, const I4: usize, const I5: usize, const I6: usize, const I7: usize,
        const I8: usize, const I9: usize, const I10: usize, const I11: usize, const I12: usize, const I13: usize, const I14: usize, const I15: usize,
    >(a: v128, b: v128) -> v128 {
        let idx: [u8; 16] = [I0 as u8, I1 as u8, I2 as u8, I3 as u8, I4 as u8, I5 as u8, I6 as u8, I7 as u8, I8 as u8, I9 as u8, I10 as u8, I11 as u8, I12 as u8, I13 as u8, I14 as u8, I15 as u8];
        unsafe { vqtbl2q_u8(uint8x16x2_t(a, b), vld1q_u8(idx.as_ptr())) }
    }

    #[inline(always)] pub fn u8x16_shr(a: v128, n: u32) -> v128 { unsafe { vshlq_u8(a, vdupq_n_s8(-((n & 7) as i8))) } }
    #[inline(always)] pub fn u16x8_shr(a: v128, n: u32) -> v128 { unsafe { w!(u16, vshlq_u16(r!(u16, a), vdupq_n_s16(-((n & 15) as i16)))) } }
    #[inline(always)] pub fn u16x8_extend_low_u8x16(a: v128) -> v128 { unsafe { w!(u16, vmovl_u8(vget_low_u8(a))) } }
    #[inline(always)] pub fn u16x8_extend_high_u8x16(a: v128) -> v128 { unsafe { w!(u16, vmovl_high_u8(a)) } }

    // FireRed VAD's ops (src/firered).
    /// wasm's f32x4.pmax / pmin: `a < b ? b : a` / `b < a ? b : a` (not NaN-propagating, as x86's maxps / minps).
    #[inline(always)] pub fn f32x4_pmax(a: v128, b: v128) -> v128 { unsafe { vbslq_u8(w!(u32, vcltq_f32(r!(f32, a), r!(f32, b))), b, a) } }
    #[inline(always)] pub fn f32x4_pmin(a: v128, b: v128) -> v128 { unsafe { vbslq_u8(w!(u32, vcltq_f32(r!(f32, b), r!(f32, a))), b, a) } }
    #[inline(always)] pub fn f32x4_lt(a: v128, b: v128) -> v128 { unsafe { w!(u32, vcltq_f32(r!(f32, a), r!(f32, b))) } }
    #[inline(always)] pub fn u32x4_splat(x: u32) -> v128 { unsafe { w!(u32, vdupq_n_u32(x)) } }
    #[inline(always)] pub fn u32x4_shr(a: v128, n: u32) -> v128 { unsafe { w!(u32, vshlq_u32(r!(u32, a), vdupq_n_s32(-((n & 31) as i32)))) } }
    #[inline(always)] pub fn i32x4_mul(a: v128, b: v128) -> v128 { unsafe { w!(i32, vmulq_s32(r!(i32, a), r!(i32, b))) } }
    #[inline(always)] pub fn v128_or(a: v128, b: v128) -> v128 { unsafe { vorrq_u8(a, b) } }
    #[inline(always)] pub fn v128_not(a: v128) -> v128 { unsafe { vmvnq_u8(a) } }
    #[inline(always)] pub fn i8x16_extract_lane<const N: usize>(a: v128) -> i8 { unsafe { core::mem::transmute::<v128, [i8; 16]>(a)[N] } }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn i16x8(a0: i16, a1: i16, a2: i16, a3: i16, a4: i16, a5: i16, a6: i16, a7: i16) -> v128 {
        let a = [a0, a1, a2, a3, a4, a5, a6, a7];
        unsafe { w!(i16, vld1q_s16(a.as_ptr())) }
    }
    #[inline(always)] pub fn i16x8_extadd_pairwise_i8x16(a: v128) -> v128 { unsafe { w!(i16, vpaddlq_s8(r!(i8, a))) } }
    /// Bit i = the sign of 16-bit lane i.
    #[inline(always)]
    pub fn i16x8_bitmask(a: v128) -> u16 {
        unsafe {
            let bits = vld1q_u16([1u16, 2, 4, 8, 16, 32, 64, 128].as_ptr());
            vaddvq_u16(vmulq_u16(vshrq_n_u16::<15>(r!(u16, a)), bits))
        }
    }
    /// 32-bit lanes I0..I3 of `a` (0..4) and `b` (4..8).
    #[inline(always)]
    pub fn i32x4_shuffle<const I0: usize, const I1: usize, const I2: usize, const I3: usize>(a: v128, b: v128) -> v128 {
        const fn lane(i: usize, k: usize) -> u8 { (4 * i + k) as u8 }
        let idx: [u8; 16] = [
            lane(I0, 0), lane(I0, 1), lane(I0, 2), lane(I0, 3), lane(I1, 0), lane(I1, 1), lane(I1, 2), lane(I1, 3),
            lane(I2, 0), lane(I2, 1), lane(I2, 2), lane(I2, 3), lane(I3, 0), lane(I3, 1), lane(I3, 2), lane(I3, 3),
        ];
        unsafe { vqtbl2q_u8(uint8x16x2_t(a, b), vld1q_u8(idx.as_ptr())) }
    }
    /// 16-bit lanes I0..I7 of `a` (0..8) and `b` (8..16).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn i16x8_shuffle<const I0: usize, const I1: usize, const I2: usize, const I3: usize, const I4: usize, const I5: usize, const I6: usize, const I7: usize>(a: v128, b: v128) -> v128 {
        const fn lane(i: usize, k: usize) -> u8 { (2 * i + k) as u8 }
        let idx: [u8; 16] = [
            lane(I0, 0), lane(I0, 1), lane(I1, 0), lane(I1, 1), lane(I2, 0), lane(I2, 1), lane(I3, 0), lane(I3, 1),
            lane(I4, 0), lane(I4, 1), lane(I5, 0), lane(I5, 1), lane(I6, 0), lane(I6, 1), lane(I7, 0), lane(I7, 1),
        ];
        unsafe { vqtbl2q_u8(uint8x16x2_t(a, b), vld1q_u8(idx.as_ptr())) }
    }
}

/// The wasm ops on SSE (SSE4.1, SSSE3) + FMA, lane for lane as wasm / NEON; the non-obvious mappings follow V8's x64 code generator.
#[cfg(recite_x86simd)]
mod x86 {
    use core::arch::x86_64::*;

    pub type v128 = __m128i;

    #[inline(always)] fn ps(a: v128) -> __m128 { unsafe { _mm_castsi128_ps(a) } }
    #[inline(always)] fn si(a: __m128) -> v128 { unsafe { _mm_castps_si128(a) } }
    #[inline(always)] fn pd(a: v128) -> __m128d { unsafe { _mm_castsi128_pd(a) } }
    #[inline(always)] fn sd(a: __m128d) -> v128 { unsafe { _mm_castpd_si128(a) } }
    #[inline(always)] fn cnt(n: u32) -> v128 { unsafe { _mm_cvtsi32_si128(n as i32) } }

    #[inline(always)] pub unsafe fn v128_load(p: *const v128) -> v128 { _mm_loadu_si128(p) }
    #[inline(always)] pub unsafe fn v128_store(p: *mut v128, a: v128) { _mm_storeu_si128(p, a) }
    #[inline(always)] pub unsafe fn v128_load32_splat(p: *const u32) -> v128 { _mm_set1_epi32(core::ptr::read_unaligned(p) as i32) }
    #[inline(always)] pub fn v128_and(a: v128, b: v128) -> v128 { unsafe { _mm_and_si128(a, b) } }

    #[inline(always)] pub fn f32x4_splat(x: f32) -> v128 { unsafe { si(_mm_set1_ps(x)) } }
    #[inline(always)] pub fn i32x4_splat(x: i32) -> v128 { unsafe { _mm_set1_epi32(x) } }
    #[inline(always)] pub fn i16x8_splat(x: i16) -> v128 { unsafe { _mm_set1_epi16(x) } }
    #[inline(always)] pub fn i8x16_splat(x: i8) -> v128 { unsafe { _mm_set1_epi8(x) } }
    #[inline(always)] pub fn u8x16_splat(x: u8) -> v128 { unsafe { _mm_set1_epi8(x as i8) } }

    #[inline(always)] pub fn f32x4_add(a: v128, b: v128) -> v128 { unsafe { si(_mm_add_ps(ps(a), ps(b))) } }
    #[inline(always)] pub fn f32x4_sub(a: v128, b: v128) -> v128 { unsafe { si(_mm_sub_ps(ps(a), ps(b))) } }
    #[inline(always)] pub fn f32x4_mul(a: v128, b: v128) -> v128 { unsafe { si(_mm_mul_ps(ps(a), ps(b))) } }
    #[inline(always)] pub fn f32x4_div(a: v128, b: v128) -> v128 { unsafe { si(_mm_div_ps(ps(a), ps(b))) } }
    /// wasm's max: NaN if either is NaN, max(-0, +0) = +0 (maxps alone returns its second operand for NaNs and equal zeros).
    #[inline(always)]
    pub fn f32x4_max(a: v128, b: v128) -> v128 {
        unsafe {
            let (a, b) = (ps(a), ps(b));
            let m = _mm_blendv_ps(_mm_max_ps(a, b), _mm_and_ps(a, b), _mm_cmpeq_ps(a, b));
            si(_mm_blendv_ps(m, _mm_set1_ps(f32::NAN), _mm_cmpunord_ps(a, b)))
        }
    }
    /// wasm's min: NaN if either is NaN, min(-0, +0) = -0.
    #[inline(always)]
    pub fn f32x4_min(a: v128, b: v128) -> v128 {
        unsafe {
            let (a, b) = (ps(a), ps(b));
            let m = _mm_blendv_ps(_mm_min_ps(a, b), _mm_or_ps(a, b), _mm_cmpeq_ps(a, b));
            si(_mm_blendv_ps(m, _mm_set1_ps(f32::NAN), _mm_cmpunord_ps(a, b)))
        }
    }
    #[inline(always)] pub fn f32x4_abs(a: v128) -> v128 { unsafe { _mm_and_si128(a, _mm_set1_epi32(0x7fff_ffff)) } }
    #[inline(always)] pub fn f32x4_neg(a: v128) -> v128 { unsafe { _mm_xor_si128(a, _mm_set1_epi32(i32::MIN)) } }
    #[inline(always)] pub fn f32x4_nearest(a: v128) -> v128 { unsafe { si(_mm_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(ps(a))) } }
    #[inline(always)] pub fn f32x4_ge(a: v128, b: v128) -> v128 { unsafe { si(_mm_cmpge_ps(ps(a), ps(b))) } }
    #[inline(always)] pub fn f32x4_convert_i32x4(a: v128) -> v128 { unsafe { si(_mm_cvtepi32_ps(a)) } }
    #[inline(always)] pub fn f32x4_relaxed_madd(a: v128, b: v128, c: v128) -> v128 { unsafe { si(_mm_fmadd_ps(ps(a), ps(b), ps(c))) } }
    #[inline(always)] pub fn f32x4_extract_lane<const N: usize>(a: v128) -> f32 { unsafe { core::mem::transmute::<v128, [f32; 4]>(a)[N] } }

    #[inline(always)] pub fn f64x2_add(a: v128, b: v128) -> v128 { unsafe { sd(_mm_add_pd(pd(a), pd(b))) } }
    #[inline(always)] pub fn f64x2_sub(a: v128, b: v128) -> v128 { unsafe { sd(_mm_sub_pd(pd(a), pd(b))) } }
    #[inline(always)] pub fn f64x2_mul(a: v128, b: v128) -> v128 { unsafe { sd(_mm_mul_pd(pd(a), pd(b))) } }

    #[inline(always)] pub fn i32x4_add(a: v128, b: v128) -> v128 { unsafe { _mm_add_epi32(a, b) } }
    #[inline(always)] pub fn i32x4_sub(a: v128, b: v128) -> v128 { unsafe { _mm_sub_epi32(a, b) } }
    #[inline(always)] pub fn i32x4_shl(a: v128, n: u32) -> v128 { unsafe { _mm_sll_epi32(a, cnt(n & 31)) } }
    #[inline(always)] pub fn i32x4_shr(a: v128, n: u32) -> v128 { unsafe { _mm_sra_epi32(a, cnt(n & 31)) } }
    #[inline(always)] pub fn i32x4_extract_lane<const N: usize>(a: v128) -> i32 { unsafe { core::mem::transmute::<v128, [i32; 4]>(a)[N] } }
    /// Saturating: NaN -> 0, >= 2^31 -> i32::MAX (cvttps gives 0x80000000 for both), <= -2^31 -> i32::MIN.
    #[inline(always)]
    pub fn i32x4_trunc_sat_f32x4(a: v128) -> v128 {
        unsafe {
            let a = ps(a);
            let a = _mm_and_ps(a, _mm_cmpeq_ps(a, a));
            let ov = si(_mm_cmpge_ps(a, _mm_set1_ps(2147483648.0)));
            _mm_xor_si128(_mm_cvttps_epi32(a), ov)
        }
    }
    #[inline(always)] pub fn i32x4_extadd_pairwise_i16x8(a: v128) -> v128 { unsafe { _mm_madd_epi16(a, _mm_set1_epi16(1)) } }
    #[inline(always)] pub fn i32x4_extend_low_i16x8(a: v128) -> v128 { unsafe { _mm_cvtepi16_epi32(a) } }
    #[inline(always)] pub fn i32x4_extend_high_i16x8(a: v128) -> v128 { unsafe { _mm_cvtepi16_epi32(_mm_unpackhi_epi64(a, a)) } }
    #[inline(always)] pub fn i32x4_dot_i16x8(a: v128, b: v128) -> v128 { unsafe { _mm_madd_epi16(a, b) } }
    /// As V8 on x86: pmaddubsw(b as u8, a) then the pairs summed; exact for the 7-bit (0..127) second operands the kernels pass.
    #[inline(always)]
    pub fn i32x4_relaxed_dot_i8x16_i7x16_add(a: v128, b: v128, c: v128) -> v128 {
        unsafe { _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(b, a), _mm_set1_epi16(1)), c) }
    }

    #[inline(always)] pub fn i16x8_add(a: v128, b: v128) -> v128 { unsafe { _mm_add_epi16(a, b) } }
    #[inline(always)] pub fn i16x8_mul(a: v128, b: v128) -> v128 { unsafe { _mm_mullo_epi16(a, b) } }
    #[inline(always)] pub fn i16x8_max(a: v128, b: v128) -> v128 { unsafe { _mm_max_epi16(a, b) } }
    #[inline(always)] pub fn i16x8_narrow_i32x4(a: v128, b: v128) -> v128 { unsafe { _mm_packs_epi32(a, b) } }
    #[inline(always)] pub fn i16x8_extend_low_i8x16(a: v128) -> v128 { unsafe { _mm_cvtepi8_epi16(a) } }
    #[inline(always)] pub fn i16x8_extend_high_i8x16(a: v128) -> v128 { unsafe { _mm_cvtepi8_epi16(_mm_unpackhi_epi64(a, a)) } }
    /// As V8 on x86: pmaddubsw(b as u8, a); exact for 7-bit second operands.
    #[inline(always)] pub fn i16x8_relaxed_dot_i8x16_i7x16(a: v128, b: v128) -> v128 { unsafe { _mm_maddubs_epi16(b, a) } }

    #[inline(always)] pub fn i8x16_sub(a: v128, b: v128) -> v128 { unsafe { _mm_sub_epi8(a, b) } }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn u8x16(a0: u8, a1: u8, a2: u8, a3: u8, a4: u8, a5: u8, a6: u8, a7: u8, a8: u8, a9: u8, a10: u8, a11: u8, a12: u8, a13: u8, a14: u8, a15: u8) -> v128 {
        unsafe { core::mem::transmute([a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15]) }
    }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn u16x8(a0: u16, a1: u16, a2: u16, a3: u16, a4: u16, a5: u16, a6: u16, a7: u16) -> v128 {
        unsafe { core::mem::transmute([a0, a1, a2, a3, a4, a5, a6, a7]) }
    }
    #[inline(always)] pub fn i8x16_add(a: v128, b: v128) -> v128 { unsafe { _mm_add_epi8(a, b) } }
    #[inline(always)] pub fn i8x16_max(a: v128, b: v128) -> v128 { unsafe { _mm_max_epi8(a, b) } }
    #[inline(always)] pub fn i8x16_eq(a: v128, b: v128) -> v128 { unsafe { _mm_cmpeq_epi8(a, b) } }
    #[inline(always)] pub fn i16x8_sub(a: v128, b: v128) -> v128 { unsafe { _mm_sub_epi16(a, b) } }
    #[inline(always)] pub fn i16x8_eq(a: v128, b: v128) -> v128 { unsafe { _mm_cmpeq_epi16(a, b) } }
    /// Bits of `a` where `mask` is set, bits of `b` elsewhere.
    #[inline(always)] pub fn v128_bitselect(a: v128, b: v128, mask: v128) -> v128 { unsafe { _mm_or_si128(_mm_and_si128(a, mask), _mm_andnot_si128(mask, b)) } }
    /// 64 bits from `p` in the low half, the high half zero.
    #[inline(always)] pub unsafe fn v128_load64_zero(p: *const u64) -> v128 { _mm_loadl_epi64(p as *const v128) }
    #[inline(always)] pub fn i8x16_narrow_i16x8(a: v128, b: v128) -> v128 { unsafe { _mm_packs_epi16(a, b) } }
    /// out[i] = a[s[i]], 0 where s[i] >= 16: pshufb zeroes only on the top bit, so 16..127 are pushed up to it first (as V8).
    #[inline(always)] pub fn i8x16_swizzle(a: v128, s: v128) -> v128 { unsafe { _mm_shuffle_epi8(a, _mm_adds_epu8(s, _mm_set1_epi8(0x70))) } }

    /// pshufb masks for a two-source byte shuffle: the bytes taken from source `src` (0 = a, 1 = b), 0x80 (zero) elsewhere.
    const fn masks(idx: [usize; 16]) -> ([u8; 16], [u8; 16]) {
        let (mut a, mut b) = ([0x80u8; 16], [0x80u8; 16]);
        let mut i = 0;
        while i < 16 {
            if idx[i] < 16 { a[i] = idx[i] as u8 } else { b[i] = (idx[i] - 16) as u8 }
            i += 1;
        }
        (a, b)
    }
    #[inline(always)]
    fn shuffle2(a: v128, b: v128, m: &([u8; 16], [u8; 16])) -> v128 {
        unsafe {
            let ma: v128 = core::mem::transmute(m.0);
            let mb: v128 = core::mem::transmute(m.1);
            _mm_or_si128(_mm_shuffle_epi8(a, ma), _mm_shuffle_epi8(b, mb))
        }
    }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn i8x16_shuffle<
        const I0: usize, const I1: usize, const I2: usize, const I3: usize, const I4: usize, const I5: usize, const I6: usize, const I7: usize,
        const I8: usize, const I9: usize, const I10: usize, const I11: usize, const I12: usize, const I13: usize, const I14: usize, const I15: usize,
    >(a: v128, b: v128) -> v128 {
        shuffle2(a, b, &const { masks([I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10, I11, I12, I13, I14, I15]) })
    }

    #[inline(always)]
    pub fn u8x16_shr(a: v128, n: u32) -> v128 {
        let n = n & 7;
        unsafe { _mm_and_si128(_mm_srl_epi16(a, cnt(n)), _mm_set1_epi8((0xffu8 >> n) as i8)) }
    }
    #[inline(always)] pub fn u16x8_shr(a: v128, n: u32) -> v128 { unsafe { _mm_srl_epi16(a, cnt(n & 15)) } }
    #[inline(always)] pub fn u16x8_extend_low_u8x16(a: v128) -> v128 { unsafe { _mm_cvtepu8_epi16(a) } }
    #[inline(always)] pub fn u16x8_extend_high_u8x16(a: v128) -> v128 { unsafe { _mm_cvtepu8_epi16(_mm_unpackhi_epi64(a, a)) } }

    // FireRed VAD's ops (src/firered).
    /// wasm's pmax `a < b ? b : a` is maxps(b, a) (`b > a ? b : a`); pmin `b < a ? b : a` is minps(b, a).
    #[inline(always)] pub fn f32x4_pmax(a: v128, b: v128) -> v128 { unsafe { si(_mm_max_ps(ps(b), ps(a))) } }
    #[inline(always)] pub fn f32x4_pmin(a: v128, b: v128) -> v128 { unsafe { si(_mm_min_ps(ps(b), ps(a))) } }
    #[inline(always)] pub fn f32x4_lt(a: v128, b: v128) -> v128 { unsafe { si(_mm_cmplt_ps(ps(a), ps(b))) } }
    #[inline(always)] pub fn u32x4_splat(x: u32) -> v128 { unsafe { _mm_set1_epi32(x as i32) } }
    #[inline(always)] pub fn u32x4_shr(a: v128, n: u32) -> v128 { unsafe { _mm_srl_epi32(a, cnt(n & 31)) } }
    #[inline(always)] pub fn i32x4_mul(a: v128, b: v128) -> v128 { unsafe { _mm_mullo_epi32(a, b) } }
    #[inline(always)] pub fn v128_or(a: v128, b: v128) -> v128 { unsafe { _mm_or_si128(a, b) } }
    #[inline(always)] pub fn v128_not(a: v128) -> v128 { unsafe { _mm_xor_si128(a, _mm_set1_epi32(-1)) } }
    #[inline(always)] pub fn i8x16_extract_lane<const N: usize>(a: v128) -> i8 { unsafe { core::mem::transmute::<v128, [i8; 16]>(a)[N] } }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn i16x8(a0: i16, a1: i16, a2: i16, a3: i16, a4: i16, a5: i16, a6: i16, a7: i16) -> v128 {
        unsafe { core::mem::transmute([a0, a1, a2, a3, a4, a5, a6, a7]) }
    }
    #[inline(always)] pub fn i16x8_extadd_pairwise_i8x16(a: v128) -> v128 { unsafe { _mm_maddubs_epi16(_mm_set1_epi8(1), a) } }
    /// Bit i = the sign of 16-bit lane i (packsswb keeps the sign).
    #[inline(always)] pub fn i16x8_bitmask(a: v128) -> u16 { unsafe { (_mm_movemask_epi8(_mm_packs_epi16(a, _mm_setzero_si128())) & 0xff) as u16 } }
    const fn lanes32(i: [usize; 4]) -> [usize; 16] {
        let mut o = [0usize; 16];
        let mut k = 0;
        while k < 16 { o[k] = 4 * i[k / 4] + k % 4; k += 1; }
        o
    }
    const fn lanes16(i: [usize; 8]) -> [usize; 16] {
        let mut o = [0usize; 16];
        let mut k = 0;
        while k < 16 { o[k] = 2 * i[k / 2] + k % 2; k += 1; }
        o
    }
    /// 32-bit lanes I0..I3 of `a` (0..4) and `b` (4..8).
    #[inline(always)]
    pub fn i32x4_shuffle<const I0: usize, const I1: usize, const I2: usize, const I3: usize>(a: v128, b: v128) -> v128 {
        shuffle2(a, b, &const { masks(lanes32([I0, I1, I2, I3])) })
    }
    /// 16-bit lanes I0..I7 of `a` (0..8) and `b` (8..16).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn i16x8_shuffle<const I0: usize, const I1: usize, const I2: usize, const I3: usize, const I4: usize, const I5: usize, const I6: usize, const I7: usize>(a: v128, b: v128) -> v128 {
        shuffle2(a, b, &const { masks(lanes16([I0, I1, I2, I3, I4, I5, I6, I7])) })
    }
}

#[cfg(not(any(target_arch = "wasm32", target_arch = "aarch64", recite_x86simd)))]
mod portable {
    use core::mem::transmute;

    #[derive(Clone, Copy)]
    #[repr(C, align(16))]
    pub struct v128([u8; 16]);

    macro_rules! lanes {
        ($t:ty, $n:expr) => {
            impl Lanes for [$t; $n] {}
        };
    }
    trait Lanes {}
    lanes!(f32, 4); lanes!(f64, 2); lanes!(i32, 4); lanes!(u32, 4); lanes!(i16, 8); lanes!(u16, 8); lanes!(i8, 16); lanes!(u8, 16);
    #[inline(always)] fn get<T: Lanes + Copy>(v: v128) -> T { unsafe { core::mem::transmute_copy(&v) } }
    #[inline(always)] fn put<T: Lanes + Copy>(x: T) -> v128 { unsafe { core::mem::transmute_copy(&x) } }
    macro_rules! map2 {
        ($t:ty, $n:expr, $a:expr, $b:expr, |$x:ident, $y:ident| $e:expr) => {{
            let (p, q): ([$t; $n], [$t; $n]) = (get($a), get($b));
            let mut o = [<$t>::default(); $n];
            for i in 0..$n { let ($x, $y) = (p[i], q[i]); o[i] = $e; }
            put(o)
        }};
    }
    macro_rules! map1 {
        ($t:ty, $n:expr, $a:expr, |$x:ident| $e:expr) => {{
            let p: [$t; $n] = get($a);
            let mut o = [<$t>::default(); $n];
            for i in 0..$n { let $x = p[i]; o[i] = $e; }
            put(o)
        }};
    }

    #[inline(always)] pub unsafe fn v128_load(p: *const v128) -> v128 { core::ptr::read_unaligned(p) }
    #[inline(always)] pub unsafe fn v128_store(p: *mut v128, a: v128) { core::ptr::write_unaligned(p, a) }
    #[inline(always)] pub unsafe fn v128_load32_splat(p: *const u32) -> v128 { put([core::ptr::read_unaligned(p); 4]) }
    #[inline(always)] pub fn v128_and(a: v128, b: v128) -> v128 { map2!(u8, 16, a, b, |x, y| x & y) }

    #[inline(always)] pub fn f32x4_splat(x: f32) -> v128 { put([x; 4]) }
    #[inline(always)] pub fn i32x4_splat(x: i32) -> v128 { put([x; 4]) }
    #[inline(always)] pub fn i16x8_splat(x: i16) -> v128 { put([x; 8]) }
    #[inline(always)] pub fn i8x16_splat(x: i8) -> v128 { put([x; 16]) }
    #[inline(always)] pub fn u8x16_splat(x: u8) -> v128 { put([x; 16]) }

    #[inline(always)]
    fn fmin(a: f32, b: f32) -> f32 {
        if a.is_nan() || b.is_nan() { f32::NAN } else if a == b { f32::from_bits(a.to_bits() | b.to_bits()) } else if a < b { a } else { b }
    }
    #[inline(always)]
    fn fmax(a: f32, b: f32) -> f32 {
        if a.is_nan() || b.is_nan() { f32::NAN } else if a == b { f32::from_bits(a.to_bits() & b.to_bits()) } else if a > b { a } else { b }
    }
    #[inline(always)] pub fn f32x4_add(a: v128, b: v128) -> v128 { map2!(f32, 4, a, b, |x, y| x + y) }
    #[inline(always)] pub fn f32x4_sub(a: v128, b: v128) -> v128 { map2!(f32, 4, a, b, |x, y| x - y) }
    #[inline(always)] pub fn f32x4_mul(a: v128, b: v128) -> v128 { map2!(f32, 4, a, b, |x, y| x * y) }
    #[inline(always)] pub fn f32x4_div(a: v128, b: v128) -> v128 { map2!(f32, 4, a, b, |x, y| x / y) }
    #[inline(always)] pub fn f32x4_max(a: v128, b: v128) -> v128 { map2!(f32, 4, a, b, |x, y| fmax(x, y)) }
    #[inline(always)] pub fn f32x4_min(a: v128, b: v128) -> v128 { map2!(f32, 4, a, b, |x, y| fmin(x, y)) }
    #[inline(always)] pub fn f32x4_abs(a: v128) -> v128 { map1!(f32, 4, a, |x| f32::from_bits(x.to_bits() & 0x7fff_ffff)) }
    #[inline(always)] pub fn f32x4_neg(a: v128) -> v128 { map1!(f32, 4, a, |x| f32::from_bits(x.to_bits() ^ 0x8000_0000)) }
    #[inline(always)] pub fn f32x4_nearest(a: v128) -> v128 { map1!(f32, 4, a, |x| x.round_ties_even()) }
    #[inline(always)]
    pub fn f32x4_ge(a: v128, b: v128) -> v128 {
        let (p, q): ([f32; 4], [f32; 4]) = (get(a), get(b));
        put(core::array::from_fn::<u32, 4, _>(|i| if p[i] >= q[i] { u32::MAX } else { 0 }))
    }
    #[inline(always)]
    pub fn f32x4_convert_i32x4(a: v128) -> v128 {
        let p: [i32; 4] = get(a);
        put(p.map(|x| x as f32))
    }
    #[inline(always)]
    pub fn f32x4_relaxed_madd(a: v128, b: v128, c: v128) -> v128 {
        let (p, q, r): ([f32; 4], [f32; 4], [f32; 4]) = (get(a), get(b), get(c));
        put(core::array::from_fn::<f32, 4, _>(|i| p[i].mul_add(q[i], r[i])))
    }
    #[inline(always)] pub fn f32x4_extract_lane<const N: usize>(a: v128) -> f32 { get::<[f32; 4]>(a)[N] }

    #[inline(always)] pub fn f64x2_add(a: v128, b: v128) -> v128 { map2!(f64, 2, a, b, |x, y| x + y) }
    #[inline(always)] pub fn f64x2_sub(a: v128, b: v128) -> v128 { map2!(f64, 2, a, b, |x, y| x - y) }
    #[inline(always)] pub fn f64x2_mul(a: v128, b: v128) -> v128 { map2!(f64, 2, a, b, |x, y| x * y) }

    #[inline(always)] pub fn i32x4_add(a: v128, b: v128) -> v128 { map2!(i32, 4, a, b, |x, y| x.wrapping_add(y)) }
    #[inline(always)] pub fn i32x4_sub(a: v128, b: v128) -> v128 { map2!(i32, 4, a, b, |x, y| x.wrapping_sub(y)) }
    #[inline(always)] pub fn i32x4_shl(a: v128, n: u32) -> v128 { map1!(i32, 4, a, |x| x.wrapping_shl(n & 31)) }
    #[inline(always)] pub fn i32x4_shr(a: v128, n: u32) -> v128 { map1!(i32, 4, a, |x| x >> (n & 31)) }
    #[inline(always)] pub fn i32x4_extract_lane<const N: usize>(a: v128) -> i32 { get::<[i32; 4]>(a)[N] }
    #[inline(always)]
    pub fn i32x4_trunc_sat_f32x4(a: v128) -> v128 {
        let p: [f32; 4] = get(a);
        put(p.map(|x| x as i32))
    }
    #[inline(always)]
    pub fn i32x4_extadd_pairwise_i16x8(a: v128) -> v128 {
        let p: [i16; 8] = get(a);
        put(core::array::from_fn::<i32, 4, _>(|i| p[2 * i] as i32 + p[2 * i + 1] as i32))
    }
    #[inline(always)]
    pub fn i32x4_extend_low_i16x8(a: v128) -> v128 {
        let p: [i16; 8] = get(a);
        put(core::array::from_fn::<i32, 4, _>(|i| p[i] as i32))
    }
    #[inline(always)]
    pub fn i32x4_extend_high_i16x8(a: v128) -> v128 {
        let p: [i16; 8] = get(a);
        put(core::array::from_fn::<i32, 4, _>(|i| p[i + 4] as i32))
    }
    #[inline(always)]
    pub fn i32x4_dot_i16x8(a: v128, b: v128) -> v128 {
        let (p, q): ([i16; 8], [i16; 8]) = (get(a), get(b));
        put(core::array::from_fn::<i32, 4, _>(|i| (p[2 * i] as i32 * q[2 * i] as i32).wrapping_add(p[2 * i + 1] as i32 * q[2 * i + 1] as i32)))
    }
    #[inline(always)]
    pub fn i32x4_relaxed_dot_i8x16_i7x16_add(a: v128, b: v128, c: v128) -> v128 {
        let (p, q, r): ([i8; 16], [i8; 16], [i32; 4]) = (get(a), get(b), get(c));
        put(core::array::from_fn::<i32, 4, _>(|i| {
            let mut s = r[i];
            for j in 0..4 {
                s = s.wrapping_add(p[4 * i + j] as i32 * q[4 * i + j] as i32);
            }
            s
        }))
    }

    #[inline(always)] pub fn i16x8_add(a: v128, b: v128) -> v128 { map2!(i16, 8, a, b, |x, y| x.wrapping_add(y)) }
    #[inline(always)] pub fn i16x8_mul(a: v128, b: v128) -> v128 { map2!(i16, 8, a, b, |x, y| x.wrapping_mul(y)) }
    #[inline(always)] pub fn i16x8_max(a: v128, b: v128) -> v128 { map2!(i16, 8, a, b, |x, y| x.max(y)) }
    #[inline(always)]
    pub fn i16x8_narrow_i32x4(a: v128, b: v128) -> v128 {
        let (p, q): ([i32; 4], [i32; 4]) = (get(a), get(b));
        let s = |x: i32| x.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        put(core::array::from_fn::<i16, 8, _>(|i| if i < 4 { s(p[i]) } else { s(q[i - 4]) }))
    }
    #[inline(always)]
    pub fn i16x8_extend_low_i8x16(a: v128) -> v128 {
        let p: [i8; 16] = get(a);
        put(core::array::from_fn::<i16, 8, _>(|i| p[i] as i16))
    }
    #[inline(always)]
    pub fn i16x8_extend_high_i8x16(a: v128) -> v128 {
        let p: [i8; 16] = get(a);
        put(core::array::from_fn::<i16, 8, _>(|i| p[i + 8] as i16))
    }
    #[inline(always)]
    pub fn i16x8_relaxed_dot_i8x16_i7x16(a: v128, b: v128) -> v128 {
        let (p, q): ([i8; 16], [i8; 16]) = (get(a), get(b));
        put(core::array::from_fn::<i16, 8, _>(|i| (p[2 * i] as i16 * q[2 * i] as i16).wrapping_add(p[2 * i + 1] as i16 * q[2 * i + 1] as i16)))
    }

    #[inline(always)] pub fn i8x16_sub(a: v128, b: v128) -> v128 { map2!(i8, 16, a, b, |x, y| x.wrapping_sub(y)) }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn u8x16(a0: u8, a1: u8, a2: u8, a3: u8, a4: u8, a5: u8, a6: u8, a7: u8, a8: u8, a9: u8, a10: u8, a11: u8, a12: u8, a13: u8, a14: u8, a15: u8) -> v128 { put([a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15]) }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn u16x8(a0: u16, a1: u16, a2: u16, a3: u16, a4: u16, a5: u16, a6: u16, a7: u16) -> v128 { put([a0, a1, a2, a3, a4, a5, a6, a7]) }
    #[inline(always)] pub fn i8x16_add(a: v128, b: v128) -> v128 { map2!(i8, 16, a, b, |x, y| x.wrapping_add(y)) }
    #[inline(always)] pub fn i8x16_max(a: v128, b: v128) -> v128 { map2!(i8, 16, a, b, |x, y| x.max(y)) }
    #[inline(always)] pub fn i8x16_eq(a: v128, b: v128) -> v128 { map2!(i8, 16, a, b, |x, y| if x == y { -1 } else { 0 }) }
    #[inline(always)] pub fn i16x8_sub(a: v128, b: v128) -> v128 { map2!(i16, 8, a, b, |x, y| x.wrapping_sub(y)) }
    #[inline(always)] pub fn i16x8_eq(a: v128, b: v128) -> v128 { map2!(i16, 8, a, b, |x, y| if x == y { -1 } else { 0 }) }
    /// Bits of `a` where `mask` is set, bits of `b` elsewhere.
    #[inline(always)]
    pub fn v128_bitselect(a: v128, b: v128, mask: v128) -> v128 {
        let (p, q, m): ([u8; 16], [u8; 16], [u8; 16]) = (get(a), get(b), get(mask));
        put(core::array::from_fn::<u8, 16, _>(|i| (p[i] & m[i]) | (q[i] & !m[i])))
    }
    /// 64 bits from `p` in the low half, the high half zero.
    #[inline(always)]
    pub unsafe fn v128_load64_zero(p: *const u64) -> v128 {
        let mut o = [0u8; 16];
        o[..8].copy_from_slice(&core::ptr::read_unaligned(p).to_le_bytes());
        put(o)
    }
    #[inline(always)]
    pub fn i8x16_narrow_i16x8(a: v128, b: v128) -> v128 {
        let (p, q): ([i16; 8], [i16; 8]) = (get(a), get(b));
        let s = |x: i16| x.clamp(i8::MIN as i16, i8::MAX as i16) as i8;
        put(core::array::from_fn::<i8, 16, _>(|i| if i < 8 { s(p[i]) } else { s(q[i - 8]) }))
    }
    #[inline(always)]
    pub fn i8x16_swizzle(a: v128, s: v128) -> v128 {
        let (p, q): ([u8; 16], [u8; 16]) = (get(a), get(s));
        put(core::array::from_fn::<u8, 16, _>(|i| if (q[i] as usize) < 16 { p[q[i] as usize] } else { 0 }))
    }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn i8x16_shuffle<
        const I0: usize, const I1: usize, const I2: usize, const I3: usize, const I4: usize, const I5: usize, const I6: usize, const I7: usize,
        const I8: usize, const I9: usize, const I10: usize, const I11: usize, const I12: usize, const I13: usize, const I14: usize, const I15: usize,
    >(a: v128, b: v128) -> v128 {
        let idx = [I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10, I11, I12, I13, I14, I15];
        let (p, q): ([u8; 16], [u8; 16]) = (get(a), get(b));
        put(core::array::from_fn::<u8, 16, _>(|i| if idx[i] < 16 { p[idx[i]] } else { q[idx[i] - 16] }))
    }

    #[inline(always)] pub fn u8x16_shr(a: v128, n: u32) -> v128 { map1!(u8, 16, a, |x| x >> (n & 7)) }
    #[inline(always)] pub fn u16x8_shr(a: v128, n: u32) -> v128 { map1!(u16, 8, a, |x| x >> (n & 15)) }
    #[inline(always)]
    pub fn u16x8_extend_low_u8x16(a: v128) -> v128 {
        let p: [u8; 16] = get(a);
        put(core::array::from_fn::<u16, 8, _>(|i| p[i] as u16))
    }
    #[inline(always)]
    pub fn u16x8_extend_high_u8x16(a: v128) -> v128 {
        let p: [u8; 16] = get(a);
        put(core::array::from_fn::<u16, 8, _>(|i| p[i + 8] as u16))
    }
    // FireRed VAD's ops (src/firered).
    #[inline(always)] pub fn f32x4_pmax(a: v128, b: v128) -> v128 { map2!(f32, 4, a, b, |x, y| if x < y { y } else { x }) }
    #[inline(always)] pub fn f32x4_pmin(a: v128, b: v128) -> v128 { map2!(f32, 4, a, b, |x, y| if y < x { y } else { x }) }
    #[inline(always)]
    pub fn f32x4_lt(a: v128, b: v128) -> v128 {
        let (p, q): ([f32; 4], [f32; 4]) = (get(a), get(b));
        put(core::array::from_fn::<u32, 4, _>(|i| if p[i] < q[i] { u32::MAX } else { 0 }))
    }
    #[inline(always)] pub fn u32x4_splat(x: u32) -> v128 { put([x; 4]) }
    #[inline(always)] pub fn u32x4_shr(a: v128, n: u32) -> v128 { map1!(u32, 4, a, |x| x >> (n & 31)) }
    #[inline(always)] pub fn i32x4_mul(a: v128, b: v128) -> v128 { map2!(i32, 4, a, b, |x, y| x.wrapping_mul(y)) }
    #[inline(always)] pub fn v128_or(a: v128, b: v128) -> v128 { map2!(u8, 16, a, b, |x, y| x | y) }
    #[inline(always)] pub fn v128_not(a: v128) -> v128 { map1!(u8, 16, a, |x| !x) }
    #[inline(always)] pub fn i8x16_extract_lane<const N: usize>(a: v128) -> i8 { get::<[i8; 16]>(a)[N] }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn i16x8(a0: i16, a1: i16, a2: i16, a3: i16, a4: i16, a5: i16, a6: i16, a7: i16) -> v128 { put([a0, a1, a2, a3, a4, a5, a6, a7]) }
    #[inline(always)]
    pub fn i16x8_extadd_pairwise_i8x16(a: v128) -> v128 {
        let p: [i8; 16] = get(a);
        put(core::array::from_fn::<i16, 8, _>(|i| p[2 * i] as i16 + p[2 * i + 1] as i16))
    }
    /// Bit i = the sign of 16-bit lane i.
    #[inline(always)]
    pub fn i16x8_bitmask(a: v128) -> u16 {
        let p: [i16; 8] = get(a);
        (0..8).fold(0u16, |m, i| m | (((p[i] as u16) >> 15) << i))
    }
    /// 32-bit lanes I0..I3 of `a` (0..4) and `b` (4..8).
    #[inline(always)]
    pub fn i32x4_shuffle<const I0: usize, const I1: usize, const I2: usize, const I3: usize>(a: v128, b: v128) -> v128 {
        let (p, q): ([i32; 4], [i32; 4]) = (get(a), get(b));
        let pick = |i: usize| if i < 4 { p[i] } else { q[i - 4] };
        put([pick(I0), pick(I1), pick(I2), pick(I3)])
    }
    /// 16-bit lanes I0..I7 of `a` (0..8) and `b` (8..16).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn i16x8_shuffle<const I0: usize, const I1: usize, const I2: usize, const I3: usize, const I4: usize, const I5: usize, const I6: usize, const I7: usize>(a: v128, b: v128) -> v128 {
        let (p, q): ([i16; 8], [i16; 8]) = (get(a), get(b));
        let pick = |i: usize| if i < 8 { p[i] } else { q[i - 8] };
        put([pick(I0), pick(I1), pick(I2), pick(I3), pick(I4), pick(I5), pick(I6), pick(I7)])
    }

    #[allow(dead_code)]
    fn _assert_size() { let _ = unsafe { transmute::<v128, [u8; 16]>(v128([0; 16])) }; }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(v: v128) -> [u8; 16] {
        unsafe { core::mem::transmute_copy(&v) }
    }

    #[test]
    fn lane_constructors_put_the_first_argument_in_lane_zero() {
        assert_eq!(bytes(u8x16(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)), core::array::from_fn(|i| i as u8 + 1));
        let h: [u16; 8] = unsafe { core::mem::transmute_copy(&u16x8(10, 20, 30, 40, 50, 60, 70, 65535)) };
        assert_eq!(h, [10, 20, 30, 40, 50, 60, 70, 65535]);
    }

    #[test]
    fn compares_give_all_ones_lanes_and_selects_follow_them() {
        let a = u8x16(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
        let b = u8x16(1, 0, 3, 0, 5, 0, 7, 0, 9, 0, 11, 0, 13, 0, 15, 0);
        let eq = bytes(i8x16_eq(a, b));
        assert_eq!(eq, core::array::from_fn(|i| if i % 2 == 0 { 255 } else { 0 }));
        let picked = bytes(v128_bitselect(i8x16_splat(2), i8x16_splat(-1), i8x16_eq(a, b)));
        assert_eq!(picked, core::array::from_fn(|i| if i % 2 == 0 { 2 } else { 255 }));
        let h: [u16; 8] = unsafe { core::mem::transmute_copy(&i16x8_eq(i16x8_splat(7), u16x8(7, 0, 7, 1, 7, 2, 7, 3))) };
        assert_eq!(h, [65535, 0, 65535, 0, 65535, 0, 65535, 0]);
    }

    #[test]
    fn integer_ops_wrap_and_saturate_like_wasm() {
        let s: [i8; 16] = unsafe { core::mem::transmute_copy(&i8x16_add(i8x16_splat(127), i8x16_splat(1))) };
        assert_eq!(s, [-128; 16], "8-bit add wraps");
        let m: [i8; 16] = unsafe { core::mem::transmute_copy(&i8x16_max(i8x16_splat(-5), i8x16_splat(3))) };
        assert_eq!(m, [3; 16], "8-bit max is signed");
        let d: [i16; 8] = unsafe { core::mem::transmute_copy(&i16x8_sub(i16x8_splat(-32768), i16x8_splat(1))) };
        assert_eq!(d, [32767; 8], "16-bit sub wraps");
    }

    fn f(v: v128) -> [f32; 4] { unsafe { core::mem::transmute_copy(&v) } }
    fn fv(a: [f32; 4]) -> v128 { unsafe { core::mem::transmute_copy(&a) } }

    #[test]
    fn float_min_max_propagate_nan_and_order_zeros_like_wasm() {
        let a = fv([f32::NAN, 0.0, -0.0, 1.0]);
        let b = fv([1.0, -0.0, 0.0, f32::NAN]);
        let mx = f(f32x4_max(a, b));
        let mn = f(f32x4_min(a, b));
        assert!(mx[0].is_nan() && mx[3].is_nan() && mn[0].is_nan() && mn[3].is_nan());
        assert_eq!([mx[1].to_bits(), mx[2].to_bits()], [0, 0], "max(+0, -0) = +0");
        assert_eq!([mn[1].to_bits(), mn[2].to_bits()], [0x8000_0000; 2], "min(+0, -0) = -0");
        assert_eq!(f(f32x4_max(fv([1.0, -2.0, 3.0, -4.0]), fv([2.0, -3.0, 3.0, 5.0]))), [2.0, -2.0, 3.0, 5.0]);
        assert_eq!(f(f32x4_pmax(fv([1.0, 0.0, 2.0, 5.0]), fv([2.0, -0.0, 2.0, 1.0]))).map(f32::to_bits), [2.0f32, 0.0, 2.0, 5.0].map(f32::to_bits));
        assert_eq!(f(f32x4_pmin(fv([1.0, 0.0, 2.0, 5.0]), fv([2.0, -0.0, 2.0, 1.0]))).map(f32::to_bits), [1.0f32, 0.0, 2.0, 1.0].map(f32::to_bits));
    }

    #[test]
    fn float_to_int_saturates_and_rounding_is_ties_to_even() {
        let t: [i32; 4] = unsafe { core::mem::transmute_copy(&i32x4_trunc_sat_f32x4(fv([f32::NAN, 3e9, -3e9, -2.7]))) };
        assert_eq!(t, [0, i32::MAX, i32::MIN, -2]);
        assert_eq!(f(f32x4_nearest(fv([0.5, 1.5, -2.5, 2.6]))), [0.0, 2.0, -2.0, 3.0]);
        assert_eq!(f(f32x4_relaxed_madd(fv([0.1; 4]), fv([10.0; 4]), fv([-1.0; 4])))[0], 0.1f32.mul_add(10.0, -1.0), "fused");
    }

    #[test]
    fn byte_ops_match_wasm_at_the_edges() {
        let a = u8x16(10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25);
        let sw = bytes(i8x16_swizzle(a, u8x16(0, 15, 16, 17, 100, 127, 128, 255, 1, 2, 3, 4, 5, 6, 7, 8)));
        assert_eq!(sw, [10, 25, 0, 0, 0, 0, 0, 0, 11, 12, 13, 14, 15, 16, 17, 18], "indices >= 16 give 0");
        assert_eq!(bytes(u8x16_shr(u8x16_splat(0xff), 3)), [0x1f; 16]);
        let b = u8x16(30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45);
        let sh = bytes(i8x16_shuffle::<0, 16, 1, 17, 15, 31, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22>(a, b));
        assert_eq!(sh, [10, 30, 11, 31, 25, 45, 12, 32, 13, 33, 14, 34, 15, 35, 16, 36]);
        let w: [i32; 4] = unsafe { core::mem::transmute_copy(&i32x4_shuffle::<3, 4, 0, 7>(i32x4_splat(1), i32x4_splat(2))) };
        assert_eq!(w, [1, 2, 1, 2]);
        assert_eq!(i16x8_bitmask(i16x8(-1, 0, -32768, 5, 32767, -2, 0, -9)), 0b1010_0101);
        let n: [i8; 16] = unsafe { core::mem::transmute_copy(&i8x16_narrow_i16x8(i16x8(300, -300, 5, -5, 127, -128, 128, -129), i16x8_splat(0))) };
        assert_eq!(&n[..8], &[127, -128, 5, -5, 127, -128, 127, -128]);
    }

    #[test]
    fn eight_bit_dots_are_signed_by_seven_bit() {
        let a: v128 = unsafe { core::mem::transmute_copy(&core::array::from_fn::<i8, 16, _>(|i| [-128, 127, -1, 5][i % 4])) };
        let b: v128 = unsafe { core::mem::transmute_copy(&core::array::from_fn::<i8, 16, _>(|i| [127, 127, 0, 2][i % 4])) };
        let d: [i32; 4] = unsafe { core::mem::transmute_copy(&i32x4_relaxed_dot_i8x16_i7x16_add(a, b, i32x4_splat(7))) };
        assert_eq!(d, [-128 * 127 + 127 * 127 + 10 + 7; 4]);
        let h: [i16; 8] = unsafe { core::mem::transmute_copy(&i16x8_relaxed_dot_i8x16_i7x16(a, b)) };
        assert_eq!(h, core::array::from_fn(|i| if i % 2 == 0 { -128 * 127 + 127 * 127 } else { 10 }));
        let e: [i16; 8] = unsafe { core::mem::transmute_copy(&i16x8_extadd_pairwise_i8x16(a)) };
        assert_eq!(e, core::array::from_fn(|i| if i % 2 == 0 { -1 } else { 4 }));
    }

    #[test]
    fn load64_zero_fills_only_the_low_half() {
        let x: u64 = 0x0807060504030201;
        let v = unsafe { v128_load64_zero(&x) };
        assert_eq!(bytes(v), [1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0]);
    }
}
