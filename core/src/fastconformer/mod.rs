//! Ternary matmul kernels in WebAssembly SIMD (128-bit) for the S8-L10 core: Y[6, N] = X[6, K] . W^T, W[N, K] in {-1, 0, +1} with one
//! fp32 scale per (output column n, 256-input block). M = 6 rows (C + R = 4 + 2 frames per streaming step) is fixed in the tile.
//!
//! Weight storage (all variants): 2-bit codes c = w + 1 in {0, 1, 2}, 4 per byte; one 16-byte packed vector p holds 4 unpacked byte
//! vectors u_s = (p >> 2s) & 3, s = 0..3, each 16 weights = 4 output columns x 4 consecutive k (k0 + 4s ..). Columns are grouped by 4
//! ("group"), G groups form a tile that is computed together; memory order [tile][k/16][group][16 bytes], scales [tile][k/256][4G].
//!
//! Kernels (the shipped subset; the benchmark variants and the per-shape bench live in nabil6391/asr-bench simd/):
//!  - `r8` (relaxed SIMD): int8 activations (per row and 256-block) x codes, i32x4.relaxed_dot_i8x16_i7x16_add_s(activation i8,
//!     code 0..2 as the i7 operand, acc). The 7-bit operand is non-negative, so the result is the same on x86 (pmaddubsw) and ARM (sdot).
//!     The codes' +1 is removed with the per-(row, block) activation sum.
//!  - `r16` (relaxed SIMD, x86 without AVX-VNNI): r8's data and integer maths with i16x8.relaxed_dot_i8x16_i7x16_s and int16 accumulators
//!     per 128-block (exact, see mm_r16_g); ternaryCore.ts picks it where relaxed_dot_probe shows pmaddubsw's saturation.
//!  - `i16` (SIMD128 only): the same integer maths with i32x4.dot_i16x8_s, for browsers without relaxed SIMD.
//!  - `f32`: fp32 activations, weights decoded to -1/0/+1 in-register (exact ternary; slower).
//! The bias, the SiLU of the FFN hidden layer and the residual add are fused into the kernels' last-block flush (`Epi`): the same
//! operations in the same order as the separate passes they replace, so the results are bit-identical.
//! Byte order of u_s ("dot4"): byte j = column j/4, k = k0 + 4s + j%4. The i16 kernel permutes each packed vector to "dot2"
//! (byte j = column (j%8)/2, k = k0 + 4s + 2(j/8) + j%2) so the low/high i16 halves are 4 columns x 2 k for dot_i16x8.
#![allow(clippy::missing_safety_doc)]
use crate::simd::*;

pub const BS: usize = 256;
/// Activation quantisation block (one int8 scale + sum per row and QB inputs). 128: with 256, Naml Letters lost one case of the 53-case gate
/// (device-47 locked 1 word later, as ORT int8 did); 128 holds every gate (53 cases, whisper PER) at no measurable cost.
/// `--features qb64 / qb256` for experiments.
pub const QB: usize = if cfg!(feature = "qb64") { 64 } else if cfg!(feature = "qb256") { 256 } else { 128 };
pub(crate) const NQ: usize = BS / QB;
pub const MR: usize = 6;

#[path = "core.rs"]
mod fastconformer;
pub(crate) mod fe;

/// `--features prof`: time since the previous tick goes to category `c`; core_prof(c) reads and clears (scratch bench only).
#[cfg(feature = "prof")]
pub(crate) mod prof {
    #[link(wasm_import_module = "env")]
    extern "C" {
        pub fn now() -> f64;
    }
    pub static mut T: [f64; 32] = [0.0; 32];
    pub static mut LAST: f64 = 0.0;
}
#[inline(always)]
#[allow(unused_variables)]
pub(crate) unsafe fn tick(c: usize) {
    #[cfg(feature = "prof")]
    {
        let n = prof::now();
        prof::T[c] += n - prof::LAST;
        prof::LAST = n;
    }
}
#[cfg(feature = "prof")]
#[cfg_attr(feature = "module-fastconformer", no_mangle)]
pub unsafe extern "C" fn core_prof(c: usize) -> f64 {
    let v = prof::T[c];
    prof::T[c] = 0.0;
    v
}

#[cfg_attr(feature = "module-fastconformer", no_mangle)]
pub extern "C" fn alloc(n: usize) -> *mut u8 {
    unsafe { std::alloc::alloc_zeroed(std::alloc::Layout::from_size_align(n.max(16), 16).unwrap()) }
}
#[cfg_attr(feature = "module-fastconformer", no_mangle)]
pub unsafe extern "C" fn dealloc(p: *mut u8, n: usize) {
    std::alloc::dealloc(p, std::alloc::Layout::from_size_align(n.max(16), 16).unwrap())
}


/// int8 quantisation of x[m][k] per (row, QB-block) (absmax / 127, round to nearest even): xq i8 [m][k], xq16 i16 [m][k] (same
/// values, for the i16 kernel), xs f32 [m][k/QB] the scales, rs i32 [m][k/QB] the per-block sums of xq (removes the codes' +1).
/// The block scale costs nothing extra: the kernels rescale per (row, block) anyway for the weight scales.
pub(crate) unsafe fn quant(x: *const f32, m: usize, k: usize, xq: *mut i8, xq16: *mut i16, xs: *mut f32, rs: *mut i32) {
    for r in 0..m {
        let row = x.add(r * k);
        for b in 0..k / QB {
            let mut mx = f32x4_splat(0.0);
            let mut i = b * QB;
            while i < (b + 1) * QB {
                mx = f32x4_max(mx, f32x4_abs(v128_load(row.add(i) as *const v128)));
                i += 4;
            }
            let a = f32x4_extract_lane::<0>(mx).max(f32x4_extract_lane::<1>(mx)).max(f32x4_extract_lane::<2>(mx)).max(f32x4_extract_lane::<3>(mx));
            let sc = if a > 0.0 { a / 127.0 } else { 1.0 };
            *xs.add(r * (k / QB) + b) = sc;
            let inv = f32x4_splat(1.0 / sc);
            let mut sum = i32x4_splat(0);
            let mut i = b * QB;
            while i < (b + 1) * QB {
                // 16 values: 4 x f32x4 -> i32x4 -> i16x8 -> i8x16
                let q0 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(row.add(i) as *const v128), inv)));
                let q1 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(row.add(i + 4) as *const v128), inv)));
                let q2 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(row.add(i + 8) as *const v128), inv)));
                let q3 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(row.add(i + 12) as *const v128), inv)));
                sum = i32x4_add(sum, i32x4_add(i32x4_add(q0, q1), i32x4_add(q2, q3)));
                let h0 = i16x8_narrow_i32x4(q0, q1);
                let h1 = i16x8_narrow_i32x4(q2, q3);
                v128_store(xq16.add(r * k + i) as *mut v128, h0);
                v128_store(xq16.add(r * k + i + 8) as *mut v128, h1);
                v128_store(xq.add(r * k + i) as *mut v128, i8x16_narrow_i16x8(h0, h1));
                i += 16;
            }
            *rs.add(r * (k / QB) + b) = i32x4_extract_lane::<0>(sum) + i32x4_extract_lane::<1>(sum) + i32x4_extract_lane::<2>(sum) + i32x4_extract_lane::<3>(sum);
        }
    }
}

#[inline(always)]
unsafe fn unpack(p: v128, s: u32) -> v128 {
    v128_and(u16x8_shr(p, 2 * s), u8x16_splat(3))
}

/// What the flush does with a finished (row, 4 columns) result v (the matmul over all of K): y = v + bias (bias may be null), then
/// act 0: store y; 1: store silu(y); 2: resid[r][cols] += res_scale * y (y is not stored).
#[derive(Clone, Copy)]
pub(crate) struct Epi {
    pub bias: *const f32,
    pub act: u32,
    pub resid: *mut f32,
    pub res_scale: f32,
}

/// One row x 4 columns of a block result: y (+)= v; at the last block the epilogue (act 1's SiLU runs afterwards over the whole y,
/// fastconformer::silu_inplace: one vector at a time inside the flush, the exp's ~15 dependent operations were latency-bound).
#[inline(always)]
pub(crate) unsafe fn flush4(v: v128, yp: *mut f32, first: bool, last: bool, epi: &Epi, col: usize, r: usize, n: usize) {
    let mut y = if first { v } else { f32x4_add(v128_load(yp as *const v128), v) };
    if last {
        if !epi.bias.is_null() {
            y = f32x4_add(y, v128_load(epi.bias.add(col) as *const v128));
        }
        if epi.act == 2 {
            let xp = epi.resid.add(r * n + col) as *mut v128;
            v128_store(xp, f32x4_add(v128_load(xp), f32x4_mul(y, f32x4_splat(epi.res_scale))));
            return;
        }
    }
    v128_store(yp as *mut v128, y);
}

#[inline(always)]
unsafe fn flush_f<const G: usize>(acc: &[[v128; G]; MR], sp: *const f32, y: *mut f32, n: usize, first: bool, last: bool, epi: &Epi, col0: usize) {
    for r in 0..MR {
        for g in 0..G {
            let v = f32x4_mul(acc[r][g], v128_load(sp.add(4 * g) as *const v128));
            flush4(v, y.add(r * n + 4 * g), first, last, epi, col0 + 4 * g, r, n);
        }
    }
}

/// (b) relaxed: int8 activations x 2-bit codes, i32x4.relaxed_dot_i8x16_i7x16_add_s.
/// Keeps float tile accumulators `yf` across K-blocks so `y` is written once per tile (bit-identical addition order).
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
#[inline(always)]
pub(crate) unsafe fn mm_r8_g<const G: usize>(xq: *const i8, rs: *const i32, xs: *const f32, w: *const u8, sp: *const f32, y: *mut f32, k: usize, n: usize, epi: &Epi) {
    let kb = k / BS;
    let kq = k / QB;
    let mut wp = w;
    let mut spp = sp;
    for t in 0..n / (4 * G) {
        let yt = y.add(t * 4 * G);
        let mut yf = [[f32x4_splat(0.0); G]; MR];
        for b in 0..kb {
          for qb in 0..NQ {
            let mut acc = [[i32x4_splat(0); G]; MR];
            for kc in 0..QB / 16 {
                let k0 = b * BS + qb * QB + kc * 16;
                let mut p = [i32x4_splat(0); G];
                for g in 0..G {
                    p[g] = v128_load(wp.add(16 * g) as *const v128);
                }
                wp = wp.add(16 * G);
                for s in 0..4u32 {
                    let mut u = [i32x4_splat(0); G];
                    for g in 0..G {
                        u[g] = unpack(p[g], s);
                    }
                    for r in 0..MR {
                        let a = v128_load32_splat(xq.add(r * k + k0 + 4 * s as usize) as *const u32);
                        for g in 0..G {
                            acc[r][g] = i32x4_relaxed_dot_i8x16_i7x16_add(a, u[g], acc[r][g]);
                        }
                    }
                }
            }
            let bi = b * NQ + qb;
            let first = b == 0 && qb == 0;
            for r in 0..MR {
                let c = i32x4_splat(*rs.add(r * kq + bi));
                let xr = f32x4_splat(*xs.add(r * kq + bi));
                for g in 0..G {
                    let sc = f32x4_mul(v128_load(spp.add(4 * g) as *const v128), xr);
                    let v = f32x4_mul(f32x4_convert_i32x4(i32x4_sub(acc[r][g], c)), sc);
                    yf[r][g] = if first { v } else { f32x4_add(yf[r][g], v) };
                }
            }
          }
            spp = spp.add(4 * G);
        }
        let col0 = t * 4 * G;
        for r in 0..MR {
            for g in 0..G {
                flush4(yf[r][g], yt.add(r * n + 4 * g), true, true, epi, col0 + 4 * g, r, n);
            }
        }
    }
}



/// (b') native aarch64 with i8mm ("r8mm", mode 6; ARMv8.6: Apple M2+, recent phones): the same int8 activations x 2-bit codes as r8,
/// but through smmla, the 8-bit matrix multiply: one instruction is a [2 rows x 8 k] x [8 k x 2 columns] block (32 products) where sdot
/// is [1 row x 4 k] x [4 columns] (16). A = rows (2p, 2p + 1), k0..k0 + 8 of xq; B = two columns' k0..k0 + 8 of codes, made from r8's
/// unpacked vectors (lane j = column j, 4 k each) by zipping slots s and s + 1 lane-wise (zip1: columns 0, 1; zip2: 2, 3). The int32
/// column sums are r8's exactly (signed x signed, codes 0..2), regrouped per row at each QB block (zip of 64-bit halves), so the
/// epilogue and the results are bit-identical to r8 / i16. Called only where the CPU has i8mm (native::best_mode).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn smmla(acc: v128, a: v128, b: v128) -> v128 {
    let mut acc = acc;
    core::arch::asm!(".arch_extension i8mm", "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b", acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack));
    acc
}
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn mm_r8mm_g<const G: usize>(xq: *const i8, rs: *const i32, xs: *const f32, w: *const u8, sp: *const f32, y: *mut f32, k: usize, n: usize, epi: &Epi) {
    use core::arch::aarch64::*;
    const RP: usize = MR / 2;
    let kb = k / BS;
    let kq = k / QB;
    let mut wp = w;
    let mut spp = sp;
    for t in 0..n / (4 * G) {
        let yt = y.add(t * 4 * G);
        let mut yf = [[f32x4_splat(0.0); G]; MR];
        for b in 0..kb {
          for qb in 0..NQ {
            // acc[rp][g][h]: rows (2rp, 2rp + 1) x columns (4g + 2h, 4g + 2h + 1)
            let mut acc = [[[i32x4_splat(0); 2]; G]; RP];
            for kc in 0..QB / 16 {
                let k0 = b * BS + qb * QB + kc * 16;
                let mut u = [[i32x4_splat(0); 4]; G];
                for g in 0..G {
                    let p = v128_load(wp.add(16 * g) as *const v128);
                    for s in 0..4u32 {
                        u[g][s as usize] = unpack(p, s);
                    }
                }
                wp = wp.add(16 * G);
                for half in 0..2 {
                    let mut bm = [[i32x4_splat(0); 2]; G];
                    for g in 0..G {
                        let (lo, hi) = (vreinterpretq_u32_u8(u[g][2 * half]), vreinterpretq_u32_u8(u[g][2 * half + 1]));
                        bm[g][0] = vreinterpretq_u8_u32(vzip1q_u32(lo, hi));
                        bm[g][1] = vreinterpretq_u8_u32(vzip2q_u32(lo, hi));
                    }
                    for rp in 0..RP {
                        let x0 = xq.add(2 * rp * k + k0 + 8 * half);
                        let a = vreinterpretq_u8_s8(vcombine_s8(vld1_s8(x0), vld1_s8(x0.add(k))));
                        for g in 0..G {
                            acc[rp][g][0] = smmla(acc[rp][g][0], a, bm[g][0]);
                            acc[rp][g][1] = smmla(acc[rp][g][1], a, bm[g][1]);
                        }
                    }
                }
            }
            let bi = b * NQ + qb;
            let first = b == 0 && qb == 0;
            for rp in 0..RP {
                for g in 0..G {
                    let (c01, c23) = (vreinterpretq_u64_u8(acc[rp][g][0]), vreinterpretq_u64_u8(acc[rp][g][1]));
                    let rows = [vreinterpretq_u8_u64(vzip1q_u64(c01, c23)), vreinterpretq_u8_u64(vzip2q_u64(c01, c23))];
                    for (h, &sum) in rows.iter().enumerate() {
                        let r = 2 * rp + h;
                        let c = i32x4_splat(*rs.add(r * kq + bi));
                        let xr = f32x4_splat(*xs.add(r * kq + bi));
                        let sc = f32x4_mul(v128_load(spp.add(4 * g) as *const v128), xr);
                        let v = f32x4_mul(f32x4_convert_i32x4(i32x4_sub(sum, c)), sc);
                        yf[r][g] = if first { v } else { f32x4_add(yf[r][g], v) };
                    }
                }
            }
          }
            spp = spp.add(4 * G);
        }
        let col0 = t * 4 * G;
        for r in 0..MR {
            for g in 0..G {
                flush4(yf[r][g], yt.add(r * n + 4 * g), true, true, epi, col0 + 4 * g, r, n);
            }
        }
    }
}

/// (b) relaxed, int16 accumulation ("r16", for x86 without AVX-VNNI): the same data and integer maths as r8, but the inner op is
/// i16x8.relaxed_dot_i8x16_i7x16_s (V8 x64: one pmaddubsw) + i16x8.add (paddw), 2 instructions per (row, 16 weights) instead of r8's 5-6
/// there (pcmpeqd + psrlw + pmaddubsw + pmaddwd + paddd). i16 lane l of acc16[r][g] = column l/2 of the group, k pair (k0 + 4s + 2(l%2) ..).
/// Exact: activations are int8 (quant: |q| <= 127, or -128 at worst through i8x16.narrow's saturation on a degenerate block scale), codes
/// are in {0, 1, 2}, so one dot adds at most 2 * 128 * 2 = 512 to a lane (pmaddubsw's int16 saturation is never reached), and the lanes are
/// widened (i32x4.extadd_pairwise_i16x8_s, x64 pmaddwd by ones) every R16_FOLD = 128 inputs, i.e. after 32 dots: |acc16| <= 32 * 512 =
/// 16384 < 32767, never wrapping. The widened sums are exactly r8's i32 column sums, so the results are bit-identical to r8 (and to i16,
/// except on such a degenerate block, where i16's int16 copy saturates to -32768 instead). Measured (Zen 3, Chromium 147, loaded host):
/// 1.25-1.35x r8 per shape, 1.3x per S8 step (18.9 -> 14.5 ms); less than the instruction count says, as V8 spills the 6 x 2 tiles' operands either way.
const R16_FOLD: usize = if QB < 128 { QB } else { 128 };
const _: () = assert!((R16_FOLD / 4) * 512 <= i16::MAX as usize && QB % R16_FOLD == 0);
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
#[inline(always)]
pub(crate) unsafe fn mm_r16_g<const G: usize>(xq: *const i8, rs: *const i32, xs: *const f32, w: *const u8, sp: *const f32, y: *mut f32, k: usize, n: usize, epi: &Epi) {
    let kb = k / BS;
    let kq = k / QB;
    let mut wp = w;
    let mut spp = sp;
    for t in 0..n / (4 * G) {
        let yt = y.add(t * 4 * G);
        let mut yf = [[f32x4_splat(0.0); G]; MR];
        for b in 0..kb {
          for qb in 0..NQ {
            let mut acc = [[i32x4_splat(0); G]; MR];
            let mut acc16 = [[i16x8_splat(0); G]; MR];
            for kc in 0..QB / 16 {
                let k0 = b * BS + qb * QB + kc * 16;
                let mut p = [i32x4_splat(0); G];
                for g in 0..G {
                    p[g] = v128_load(wp.add(16 * g) as *const v128);
                }
                wp = wp.add(16 * G);
                for s in 0..4u32 {
                    let mut u = [i32x4_splat(0); G];
                    for g in 0..G {
                        u[g] = unpack(p[g], s);
                    }
                    for r in 0..MR {
                        let a = v128_load32_splat(xq.add(r * k + k0 + 4 * s as usize) as *const u32);
                        for g in 0..G {
                            acc16[r][g] = i16x8_add(acc16[r][g], i16x8_relaxed_dot_i8x16_i7x16(a, u[g]));
                        }
                    }
                }
                if (kc + 1) % (R16_FOLD / 16) == 0 {
                    for r in 0..MR {
                        for g in 0..G {
                            acc[r][g] = i32x4_add(acc[r][g], i32x4_extadd_pairwise_i16x8(acc16[r][g]));
                            acc16[r][g] = i16x8_splat(0);
                        }
                    }
                }
            }
            let bi = b * NQ + qb;
            let first = b == 0 && qb == 0;
            for r in 0..MR {
                let c = i32x4_splat(*rs.add(r * kq + bi));
                let xr = f32x4_splat(*xs.add(r * kq + bi));
                for g in 0..G {
                    let sc = f32x4_mul(v128_load(spp.add(4 * g) as *const v128), xr);
                    let v = f32x4_mul(f32x4_convert_i32x4(i32x4_sub(acc[r][g], c)), sc);
                    yf[r][g] = if first { v } else { f32x4_add(yf[r][g], v) };
                }
            }
          }
            spp = spp.add(4 * G);
        }
        let col0 = t * 4 * G;
        for r in 0..MR {
            for g in 0..G {
                flush4(yf[r][g], yt.add(r * n + 4 * g), true, true, epi, col0 + 4 * g, r, n);
            }
        }
    }
}

/// The relaxed 8-bit dot product's behaviour here, for the automatic kernel choice: lane 0 of i32x4.relaxed_dot_i8x16_i7x16_add_s(127s,
/// 0xFFs, 0) (inputs through memory, so neither LLVM nor the engine can fold it). The 7-bit operand's top bit is outside its range, so
/// the lowering shows: -508 = signed (ARM sdot, x86 AVX-VNNI-INT8 vpdpbssd), 129540 = unsigned without saturation (x86 AVX-VNNI
/// vpdpbusd), 65534 = unsigned with pmaddubsw's int16 saturation (x86 without VNNI: the 5-6 instruction sequence). 0 without relaxed SIMD.
#[cfg_attr(feature = "module-fastconformer", no_mangle)]
pub extern "C" fn relaxed_dot_probe() -> i32 {
    #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
    unsafe {
        let buf = core::hint::black_box([127i8; 16]);
        let ones = core::hint::black_box([-1i8; 16]);
        let a = v128_load(core::ptr::read_volatile(&buf.as_ptr()) as *const v128);
        let b = v128_load(core::ptr::read_volatile(&ones.as_ptr()) as *const v128);
        i32x4_extract_lane::<0>(i32x4_relaxed_dot_i8x16_i7x16_add(a, b, i32x4_splat(0)))
    }
    #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
    0
}

/// (b) SIMD128: int8 activations widened to i16, codes widened to i16, i16x8.mul + i16x8.add ("dot2" order) into i16 accumulators,
/// widened once per QB-block (i32x4.extadd_pairwise_i16x8_s). Exact: QB <= 128 -> <= 64 products/lane, |acc16| <= 64 * 2 * 128 = 16384 < 32767.
/// 6-bit int8 quantisation (|x| <= 63) for T-MAC i8x16.swizzle LUTs: builds 16-byte LUTs [m][k/2] directly from f32 rows.
#[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
pub(crate) unsafe fn quant_tmac(x: *const f32, m: usize, k: usize, luts: *mut v128, xs: *mut f32) {
    let kq = k / QB;
    for r in 0..m {
        let row = x.add(r * k);
        let lr = luts.add(r * (k / 2));
        for b in 0..kq {
            let mut mx = f32x4_splat(0.0);
            let mut i = b * QB;
            while i < (b + 1) * QB {
                mx = f32x4_max(mx, f32x4_abs(v128_load(row.add(i) as *const v128)));
                i += 4;
            }
            let a = f32x4_extract_lane::<0>(mx).max(f32x4_extract_lane::<1>(mx)).max(f32x4_extract_lane::<2>(mx)).max(f32x4_extract_lane::<3>(mx));
            let sc = if a > 0.0 { a / 63.0 } else { 1.0 };
            *xs.add(r * kq + b) = sc;
            let inv = f32x4_splat(1.0 / sc);
            let mut i = b * QB;
            while i < (b + 1) * QB {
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
}

/// 6-bit T-MAC i8x16.swizzle matmul (16-output x 6-row tiles, 2 pairs per byte in [N/16][K/4][16]): plain SIMD128 (Safari / iOS).
#[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
pub(crate) unsafe fn mm_tmac_16(luts: *const v128, xs: *const f32, wt_tmac: *const u8, sp: *const f32, y: *mut f32, k: usize, n: usize, epi: &Epi) {
    let kb = k / BS;
    let kq = k / QB;
    let mask_lo = u8x16_splat(0x0F);
    let mut wp = wt_tmac;
    for t in 0..n / 16 {
        let yt = y.add(t * 16);
        let sp0_base = sp.add((2 * t) * kb * 8);
        let sp1_base = sp.add((2 * t + 1) * kb * 8);
        let mut yf = [[f32x4_splat(0.0); 4]; MR];
        for b in 0..kb {
            let sp0 = sp0_base.add(b * 8);
            let sp1 = sp1_base.add(b * 8);
            let s0 = v128_load(sp0 as *const v128);
            let s1 = v128_load(sp0.add(4) as *const v128);
            let s2 = v128_load(sp1 as *const v128);
            let s3 = v128_load(sp1.add(4) as *const v128);
            for qb in 0..NQ {
                let mut acc = [[i32x4_splat(0); 4]; MR];
                let k0 = b * BS + qb * QB;
                let mut kc = 0;
                while kc < QB / 4 {
                    for r0 in (0..MR).step_by(3) {
                        let mut p16 = [[i16x8_splat(0); 2]; 3];
                        for sub in 0..4 {
                            let wb = v128_load(wp.add((kc + sub) * 16) as *const v128);
                            let i0 = v128_and(wb, mask_lo);
                            let i1 = u8x16_shr(wb, 4);
                            for r in 0..3 {
                                let lp = luts.add((r0 + r) * (k / 2) + k0 / 2 + 2 * (kc + sub));
                                let g0 = i8x16_swizzle(*lp, i0);
                                let g1 = i8x16_swizzle(*lp.add(1), i1);
                                p16[r][0] = i16x8_add(p16[r][0], i16x8_add(i16x8_extend_low_i8x16(g0), i16x8_extend_low_i8x16(g1)));
                                p16[r][1] = i16x8_add(p16[r][1], i16x8_add(i16x8_extend_high_i8x16(g0), i16x8_extend_high_i8x16(g1)));
                            }
                        }
                        for r in 0..3 {
                            acc[r0 + r][0] = i32x4_add(acc[r0 + r][0], i32x4_extend_low_i16x8(p16[r][0]));
                            acc[r0 + r][1] = i32x4_add(acc[r0 + r][1], i32x4_extend_high_i16x8(p16[r][0]));
                            acc[r0 + r][2] = i32x4_add(acc[r0 + r][2], i32x4_extend_low_i16x8(p16[r][1]));
                            acc[r0 + r][3] = i32x4_add(acc[r0 + r][3], i32x4_extend_high_i16x8(p16[r][1]));
                        }
                    }
                    kc += 4;
                }
                wp = wp.add((QB / 4) * 16);
                let bi = b * NQ + qb;
                let first = b == 0 && qb == 0;
                for r in 0..MR {
                    let xr = f32x4_splat(*xs.add(r * kq + bi));
                    let sv = [f32x4_mul(s0, xr), f32x4_mul(s1, xr), f32x4_mul(s2, xr), f32x4_mul(s3, xr)];
                    for g in 0..4 {
                        let v = f32x4_mul(f32x4_convert_i32x4(acc[r][g]), sv[g]);
                        yf[r][g] = if first { v } else { f32x4_add(yf[r][g], v) };
                    }
                }
            }
        }
        let col0 = t * 16;
        for r in 0..MR {
            for g in 0..4 {
                flush4(yf[r][g], yt.add(r * n + 4 * g), true, true, epi, col0 + 4 * g, r, n);
            }
        }
    }
}

/// On ARM64 (Safari / iOS / Android without relaxed SIMD), compiles to mla.8h instead of 3-inst smull+smull2+addp for dot_i16x8.
const _: () = assert!((QB / 2) * 256 <= i16::MAX as usize);
#[inline(always)]
pub(crate) unsafe fn mm_i16_g<const G: usize, const SW: bool>(xq16: *const i16, rs: *const i32, xs: *const f32, w: *const u8, sp: *const f32, y: *mut f32, k: usize, n: usize, epi: &Epi) {
    let kb = k / BS;
    let kq = k / QB;
    let mut wp = w;
    let mut spp = sp;
    for t in 0..n / (4 * G) {
        let yt = y.add(t * 4 * G);
        let mut yf = [[f32x4_splat(0.0); G]; MR];
        for b in 0..kb {
          for qb in 0..NQ {
            let mut acc16 = [[i16x8_splat(0); G]; MR];
            for kc in 0..QB / 16 {
                let k0 = b * BS + qb * QB + kc * 16;
                let mut p = [i32x4_splat(0); G];
                for g in 0..G {
                    p[g] = v128_load(wp.add(16 * g) as *const v128);
                    if SW {
                        // dot4-packed data: permute the 16 bytes to the dot2 order (same bit pairs, other byte order)
                        p[g] = i8x16_shuffle::<0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15>(p[g], p[g]);
                    }
                }
                wp = wp.add(16 * G);
                for s in 0..4u32 {
                    let mut lo = [i32x4_splat(0); G];
                    let mut hi = [i32x4_splat(0); G];
                    for g in 0..G {
                        let u = unpack(p[g], s);
                        lo[g] = u16x8_extend_low_u8x16(u);
                        hi[g] = u16x8_extend_high_u8x16(u);
                    }
                    for r in 0..MR {
                        let xa = xq16.add(r * k + k0 + 4 * s as usize);
                        let a0 = v128_load32_splat(xa as *const u32);
                        let a1 = v128_load32_splat(xa.add(2) as *const u32);
                        for g in 0..G {
                            acc16[r][g] = i16x8_add(acc16[r][g], i16x8_mul(lo[g], a0));
                            acc16[r][g] = i16x8_add(acc16[r][g], i16x8_mul(hi[g], a1));
                        }
                    }
                }
            }
            let bi = b * NQ + qb;
            let first = b == 0 && qb == 0;
            for r in 0..MR {
                let c = i32x4_splat(*rs.add(r * kq + bi));
                let xr = f32x4_splat(*xs.add(r * kq + bi));
                for g in 0..G {
                    let acc = i32x4_extadd_pairwise_i16x8(acc16[r][g]);
                    let sc = f32x4_mul(v128_load(spp.add(4 * g) as *const v128), xr);
                    let v = f32x4_mul(f32x4_convert_i32x4(i32x4_sub(acc, c)), sc);
                    yf[r][g] = if first { v } else { f32x4_add(yf[r][g], v) };
                }
            }
          }
            spp = spp.add(4 * G);
        }
        let col0 = t * 4 * G;
        for r in 0..MR {
            for g in 0..G {
                flush4(yf[r][g], yt.add(r * n + 4 * g), true, true, epi, col0 + 4 * g, r, n);
            }
        }
    }
}

/// (b) SIMD128 on the "dot4" order (same packed data as r8/f32): codes widened to i16 (low half = columns 0-1, high = 2-3, 4 k each),


/// (a) fp32 activations, weights decoded to f32 in-register. FMA = relaxed madd when built with relaxed SIMD.
#[inline(always)]
pub(crate) unsafe fn mm_f32_g<const G: usize>(x: *const f32, w: *const u8, sp: *const f32, y: *mut f32, k: usize, n: usize, epi: &Epi) {
    let kb = k / BS;
    let mut wp = w;
    let mut spp = sp;
    for t in 0..n / (4 * G) {
        let yt = y.add(t * 4 * G);
        for b in 0..kb {
            let mut acc = [[f32x4_splat(0.0); G]; MR];
            for kc in 0..BS / 16 {
                let k0 = b * BS + kc * 16;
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
                                let a = v128_load32_splat(x.add(r * k + k0 + 4 * s as usize + $j) as *const u32);
                                for g in 0..G {
                                    #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
                                    {
                                        acc[r][g] = f32x4_relaxed_madd(a, wf[g], acc[r][g]);
                                    }
                                    #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
                                    {
                                        acc[r][g] = f32x4_add(acc[r][g], f32x4_mul(a, wf[g]));
                                    }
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
            flush_f::<G>(&acc, spp, yt, n, b == 0, b == kb - 1, epi, t * 4 * G);
            spp = spp.add(4 * G);
        }
    }
}


/// Kernel test + per-shape benchmark entry points (`--features kbench`; not in the shipped modules): test/fastconformerKernels.test.ts,
/// scripts/bench-fastconformer-kernels.ts. kb_quant quantises x [6][k] into the module's buffers; kb_mm runs one kernel on them (mode as
/// core_step; G = 2, no epilogue); kb_ref is the scalar reference (codes decoded by index from the packed layout, integer dot, the same
/// fp32 flush), so every integer kernel must match it bit for bit.
#[cfg(feature = "kbench")]
mod kbench {
    use super::*;
    const G: usize = 2;
    const KMAX: usize = 2048;
    static mut XQ: [i8; MR * KMAX] = [0; MR * KMAX];
    static mut XQ16: [i16; MR * KMAX] = [0; MR * KMAX];
    static mut XS: [f32; MR * KMAX / QB] = [0.0; MR * KMAX / QB];
    static mut RS: [i32; MR * KMAX / QB] = [0; MR * KMAX / QB];
    const NO: Epi = Epi { bias: core::ptr::null(), act: 0, resid: core::ptr::null_mut(), res_scale: 0.0 };

    #[cfg_attr(feature = "module-fastconformer", no_mangle)]
    pub unsafe extern "C" fn kb_quant(x: *const f32, k: usize) {
        quant(x, MR, k, &raw mut XQ as *mut i8, &raw mut XQ16 as *mut i16, &raw mut XS as *mut f32, &raw mut RS as *mut i32);
    }
    #[cfg_attr(feature = "module-fastconformer", no_mangle)]
    pub unsafe extern "C" fn kb_mm(mode: i32, x: *const f32, w: *const u8, sp: *const f32, y: *mut f32, k: usize, n: usize) {
        #[allow(unused_variables)]
        let (xq, xq16, xs, rs) = (&raw const XQ as *const i8, &raw const XQ16 as *const i16, &raw const XS as *const f32, &raw const RS as *const i32);
        match mode {
            #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
            0 => mm_r8_g::<G>(xq, rs, xs, w, sp, y, k, n, &NO),
            #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
            4 => mm_r16_g::<G>(xq, rs, xs, w, sp, y, k, n, &NO),
            2 => mm_f32_g::<G>(x, w, sp, y, k, n, &NO),
            _ => mm_i16_g::<G, true>(xq16, rs, xs, w, sp, y, k, n, &NO),
        }
    }
    #[cfg_attr(feature = "module-fastconformer", no_mangle)]
    pub unsafe extern "C" fn kb_ref(w: *const u8, sp: *const f32, y: *mut f32, k: usize, n: usize) {
        let (xq, xs, rs) = (&raw const XQ as *const i8, &raw const XS as *const f32, &raw const RS as *const i32);
        let kq = k / QB;
        for r in 0..MR {
            for col in 0..n {
                let (t, cg) = (col / (4 * G), col % (4 * G));
                let (g, c) = (cg / 4, cg % 4);
                let mut yv = 0.0f32;
                for q in 0..kq {
                    let mut acc: i32 = 0;
                    for kk in q * QB..(q + 1) * QB {
                        let (k16, s, j) = (kk / 16, (kk % 16) / 4, 4 * c + kk % 4);
                        let byte = *w.add(t * (k / 16) * 16 * G + k16 * 16 * G + 16 * g + j);
                        let code = ((byte >> (2 * s)) & 3) as i32;
                        acc += code * *xq.add(r * k + kk) as i32;
                    }
                    let sc = *sp.add(t * (k / BS) * 4 * G + (q * QB / BS) * 4 * G + cg) * *xs.add(r * kq + q);
                    let v = (acc - *rs.add(r * kq + q)) as f32 * sc;
                    yv = if q == 0 { v } else { yv + v };
                }
                *y.add(r * n + col) = yv;
            }
        }
    }
}

/// Weight-format control (int8 / int4 weights in the same kernels) for the paper bench, not shipped: src/wq.rs.
#[cfg(feature = "wq")]
mod wq;

// The SIMD shim (crate::simd) and the libm maths (crate::mathf) are the crate's, one copy: wasm32 intrinsics on the web, NEON / portable
// lanes natively.
#[cfg(not(target_arch = "wasm32"))]
use crate::mathf;
/// wasm32: std's own calls, as before.
#[cfg(target_arch = "wasm32")]
mod mathf {
    pub(crate) trait Mathf {
        fn exp_(self) -> Self;
        fn ln_(self) -> Self;
        fn cos_(self) -> Self;
        fn sin_(self) -> Self;
    }
    impl Mathf for f32 {
        fn exp_(self) -> f32 { self.exp() }
        fn ln_(self) -> f32 { self.ln() }
        fn cos_(self) -> f32 { self.cos() }
        fn sin_(self) -> f32 { self.sin() }
    }
    impl Mathf for f64 {
        fn exp_(self) -> f64 { self.exp() }
        fn ln_(self) -> f64 { self.ln() }
        fn cos_(self) -> f64 { self.cos() }
        fn sin_(self) -> f64 { self.sin() }
    }
}
pub(crate) use mathf::Mathf;
#[cfg(not(target_arch = "wasm32"))]
pub mod native;
