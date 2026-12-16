//! Weight-format control for the paper's speed comparison (`--features wq`; never in the shipped modules): the same block-linear matvec
//! as the ternary kernels in lib.rs (6-row tile, G column groups of 4, the same int8 activation quantisation per (row, QB-block), the same
//! relaxed / SIMD128 dot instructions, the same fp32 flush and fused epilogue), with int8 or int4 weights instead of 2-bit codes, and
//! one fp32 scale per (column, 256-block) as the ternary kappa. Only the weight bytes and their unpack differ.
//!
//! Storage (per tile [k/16][group][...], scales [tile][k/256][4G] as the ternary layout):
//!  - int8: 4 vectors of 16 bytes per (16 k, group), one per s = 0..3, raw signed w in [-127, 127].
//!  - int4: 2 vectors per (16 k, group); vector h holds s = 2h in the low nibbles and s = 2h + 1 in the high nibbles, u = w + 8 in 0..15
//!    (w in [-8, 7]); the +8 is removed with the per-(row, block) activation sum, as the ternary codes' +1.
//! Byte order of a 16-byte sub-vector: "dot4" (byte j = column j/4, k = k0 + 4s + j%4) in the relaxed build, "dot2" (byte j = column
//! (j%8)/2, k = k0 + 4s + 2(j/8) + j%2) in the SIMD128 build, so the i16 kernels need no shuffle (the ternary i16 kernel shuffles).
//!
//! Kernels / core_step modes:
//!  - 8  `w8`  relaxed, exact on every engine: i32x4.relaxed_dot_i8x16_i7x16_add_s wants the second operand in 0..127, so w = l - 128 h
//!             (l = w & 127, h = w >> 7 unsigned): two dots per 16 weights.
//!  - 9  `w8n` relaxed, one dot per 16 weights with the raw signed w as the 7-bit operand: correct only where the engine lowers it as a
//!             signed dot (relaxed_dot_probe() == -508: ARM sdot, x86 AVX-VNNI-INT8); wrong (unsigned) on other x86. A speed bound.
//!  - 10 `w4`  relaxed, one dot per 16 weights (u in 0..15 is a valid 7-bit operand), i32 accumulators (as r8).
//!  - 11 `w4r16` relaxed, int16 accumulators (as r16); folded to i32 every 32 inputs (8 dots x 2 x 128 x 15 = 30720 < 32767).
//!  - 12 `w8i16`, 13 `w4i16`: SIMD128 i32x4.dot_i16x8_s on widened weights (as i16), SIMD128 build only (dot2 storage).
use super::{flush4, Epi, BS, MR, NQ, QB};
use crate::simd::*;

pub const G: usize = 2;
const DOT2: bool = !cfg!(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")));

/// One matrix's int8 / int4 copies (pointers into WQ_BUF).
#[derive(Clone, Copy)]
pub struct WqMat {
    pub w8: *const u8,
    pub s8: *const f32,
    pub w4: *const u8,
    pub s4: *const f32,
}
pub const WQ0: WqMat = WqMat { w8: core::ptr::null(), s8: core::ptr::null(), w4: core::ptr::null(), s4: core::ptr::null() };

// ---------- synthetic weights ----------
#[inline]
fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^ (x >> 33)
}
/// Deterministic weight value of (column, k) for a seed: bits 8 -> round(32 z) in [-127, 127], 4 -> round(2.5 z) in [-8, 7] (z about
/// N(0, 1): sum of 4 uniforms), 2 -> a trit with the shipped mix (-1 34.46 %, 0 31.29 %, +1 34.25 %).
pub fn wval(bits: u32, seed: u32, col: usize, kk: usize) -> i32 {
    let h = mix(((seed as u64) << 40) ^ ((col as u64) << 20) ^ kk as u64 ^ (bits as u64).wrapping_mul(0x9E3779B97F4A7C15));
    if bits == 2 {
        let u = (h >> 11) as f64 / (1u64 << 53) as f64;
        return if u < 0.3446 { -1 } else if u < 0.3446 + 0.3129 { 0 } else { 1 };
    }
    let s = ((h & 0xffff) + ((h >> 16) & 0xffff) + ((h >> 32) & 0xffff) + (h >> 48)) as f64;
    let z = (s - 2.0 * 65535.0) / (65536.0 * (1.0f64 / 3.0).sqrt());
    if bits == 8 { (z * 32.0).round().clamp(-127.0, 127.0) as i32 } else { (z * 2.5).round().clamp(-8.0, 7.0) as i32 }
}

#[inline]
fn pos(j: usize, s: usize, dot2: bool) -> (usize, usize) {
    // (column within the group, k offset within the 16-block) of byte j of sub-vector s
    if dot2 { ((j % 8) / 2, 4 * s + 2 * (j / 8) + j % 2) } else { (j / 4, 4 * s + j % 4) }
}

/// Packs w(col, k) (k x n matrix, columns n) as `bits` (8, 4 or 2 = ternary codes, always dot4); returns the bytes and sum |w|.
pub fn pack(bits: u32, k: usize, n: usize, dot2: bool, w: &dyn Fn(usize, usize) -> i32) -> (Vec<u8>, f64) {
    let per = match bits { 8 => 64, 4 => 32, _ => 16 }; // bytes per (16 k, group)
    let mut out = vec![0u8; n / (4 * G) * (k / 16) * G * per];
    let mut sa = 0f64;
    let mut o = 0;
    for t in 0..n / (4 * G) {
        for kc in 0..k / 16 {
            for g in 0..G {
                let base = t * 4 * G + 4 * g;
                match bits {
                    8 => {
                        for s in 0..4 {
                            for j in 0..16 {
                                let (c, dk) = pos(j, s, dot2);
                                let v = w(base + c, 16 * kc + dk);
                                sa += v.abs() as f64;
                                out[o + 16 * s + j] = v as i8 as u8;
                            }
                        }
                    }
                    4 => {
                        for h in 0..2 {
                            for j in 0..16 {
                                let mut b = 0u8;
                                for q in 0..2 {
                                    let (c, dk) = pos(j, 2 * h + q, dot2);
                                    let v = w(base + c, 16 * kc + dk);
                                    sa += v.abs() as f64;
                                    b |= ((v + 8) as u8) << (4 * q);
                                }
                                out[o + 16 * h + j] = b;
                            }
                        }
                    }
                    _ => {
                        for j in 0..16 {
                            let mut b = 0u8;
                            for s in 0..4 {
                                let (c, dk) = pos(j, s, false);
                                let v = w(base + c, 16 * kc + dk);
                                sa += v.abs() as f64;
                                b |= ((v + 1) as u8) << (2 * s);
                            }
                            out[o + j] = b;
                        }
                    }
                }
                o += per;
            }
        }
    }
    (out, sa)
}

/// Owner of the int8 / int4 copies made by core_wq_init, and each ternary matrix's (codes pointer) copies.
pub static mut WQ_BUF: Vec<Vec<u8>> = Vec::new();
pub static mut WQ_SC: Vec<Vec<f32>> = Vec::new();
pub static mut WQ_MATS: Vec<(*const u8, WqMat)> = Vec::new();

/// int8 and int4 copies of a ternary matrix (k x n, ternary scales `ts` [tile][k/256][4G]): synthetic values for `seed`, and scales
/// ts * (mean |t| / mean |w|), so every format gives outputs of the same size (E|t| = 0.6871 for the shipped trit mix).
pub unsafe fn make(k: usize, n: usize, ts: *const f32, seed: u32) -> WqMat {
    let ns = n / (4 * G) * (k / BS) * 4 * G;
    let mut m = WQ0;
    for bits in [8u32, 4] {
        let (w, sa) = pack(bits, k, n, DOT2, &|c, kk| wval(bits, seed, c, kk));
        let f = (0.6871 * (k * n) as f64 / sa) as f32;
        let mut sc = vec![0.0f32; ns];
        for i in 0..ns {
            sc[i] = *ts.add(i) * f;
        }
        let buf = &mut *core::ptr::addr_of_mut!(WQ_BUF);
        buf.push(w);
        let wp = buf.last().unwrap().as_ptr();
        let scs = &mut *core::ptr::addr_of_mut!(WQ_SC);
        scs.push(sc);
        let spp = scs.last().unwrap().as_ptr();
        if bits == 8 {
            m.w8 = wp;
            m.s8 = spp;
        } else {
            m.w4 = wp;
            m.s4 = spp;
        }
    }
    m
}

// ---------- kernels ----------
/// flush_i (lib.rs) with the weight offset: y (+)= (acc - off * rowsum) * scale * xs.
#[inline(always)]
unsafe fn flush_q<const G: usize>(acc: &[[v128; G]; MR], off: i32, rs: *const i32, kb: usize, b: usize, xs: *const f32, sp: *const f32, y: *mut f32, n: usize, first: bool, last: bool, epi: &Epi, col0: usize) {
    for r in 0..MR {
        let c = i32x4_splat(off * *rs.add(r * kb + b));
        let xr = f32x4_splat(*xs.add(r * kb + b));
        for g in 0..G {
            let sc = f32x4_mul(v128_load(sp.add(4 * g) as *const v128), xr);
            let v = f32x4_mul(f32x4_convert_i32x4(i32x4_sub(acc[r][g], c)), sc);
            flush4(v, y.add(r * n + 4 * g), first, last, epi, col0 + 4 * g, r, n);
        }
    }
}

/// int8 weights, relaxed dot. NATIVE: raw w as the 7-bit operand (one dot; exact only on signed-dot engines); else w = l - 128 h.
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
#[inline(always)]
pub unsafe fn mm_w8_g<const G: usize, const NATIVE: bool>(xq: *const i8, rs: *const i32, xs: *const f32, w: *const u8, sp: *const f32, y: *mut f32, k: usize, n: usize, epi: &Epi) {
    let kb = k / BS;
    let kq = k / QB;
    let mut wp = w;
    let mut spp = sp;
    for t in 0..n / (4 * G) {
        let yt = y.add(t * 4 * G);
        for b in 0..kb {
            for qb in 0..NQ {
                let mut acc = [[i32x4_splat(0); G]; MR];
                for kc in 0..QB / 16 {
                    let k0 = b * BS + qb * QB + kc * 16;
                    for s in 0..4usize {
                        let mut l = [i32x4_splat(0); G];
                        let mut h = [i32x4_splat(0); G];
                        for g in 0..G {
                            let u = v128_load(wp.add(64 * g + 16 * s) as *const v128);
                            if NATIVE {
                                l[g] = u;
                            } else {
                                l[g] = v128_and(u, u8x16_splat(127));
                                h[g] = u8x16_shr(u, 7);
                            }
                        }
                        for r in 0..MR {
                            let a = v128_load32_splat(xq.add(r * k + k0 + 4 * s) as *const u32);
                            for g in 0..G {
                                acc[r][g] = i32x4_relaxed_dot_i8x16_i7x16_add(a, l[g], acc[r][g]);
                                if !NATIVE {
                                    let hi = i32x4_relaxed_dot_i8x16_i7x16_add(a, h[g], i32x4_splat(0));
                                    acc[r][g] = i32x4_sub(acc[r][g], i32x4_shl(hi, 7));
                                }
                            }
                        }
                    }
                    wp = wp.add(64 * G);
                }
                flush_q::<G>(&acc, 0, rs, kq, b * NQ + qb, xs, spp, yt, n, b == 0 && qb == 0, b == kb - 1 && qb == NQ - 1, epi, t * 4 * G);
            }
            spp = spp.add(4 * G);
        }
    }
}

/// int4 weights (u = w + 8), relaxed dot; R16: int16 accumulators folded every 32 inputs (as r16), else i32 (as r8).
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
#[inline(always)]
pub unsafe fn mm_w4_g<const G: usize, const R16: bool>(xq: *const i8, rs: *const i32, xs: *const f32, w: *const u8, sp: *const f32, y: *mut f32, k: usize, n: usize, epi: &Epi) {
    let kb = k / BS;
    let kq = k / QB;
    let mut wp = w;
    let mut spp = sp;
    for t in 0..n / (4 * G) {
        let yt = y.add(t * 4 * G);
        for b in 0..kb {
            for qb in 0..NQ {
                let mut acc = [[i32x4_splat(0); G]; MR];
                let mut acc16 = [[i16x8_splat(0); G]; MR];
                for kc in 0..QB / 16 {
                    let k0 = b * BS + qb * QB + kc * 16;
                    for hv in 0..2usize {
                        let mut p = [i32x4_splat(0); G];
                        for g in 0..G {
                            p[g] = v128_load(wp.add(32 * g + 16 * hv) as *const v128);
                        }
                        for q in 0..2usize {
                            let s = 2 * hv + q;
                            let mut u = [i32x4_splat(0); G];
                            for g in 0..G {
                                u[g] = v128_and(u16x8_shr(p[g], 4 * q as u32), u8x16_splat(15));
                            }
                            for r in 0..MR {
                                let a = v128_load32_splat(xq.add(r * k + k0 + 4 * s) as *const u32);
                                for g in 0..G {
                                    if R16 {
                                        acc16[r][g] = i16x8_add(acc16[r][g], i16x8_relaxed_dot_i8x16_i7x16(a, u[g]));
                                    } else {
                                        acc[r][g] = i32x4_relaxed_dot_i8x16_i7x16_add(a, u[g], acc[r][g]);
                                    }
                                }
                            }
                        }
                    }
                    wp = wp.add(32 * G);
                    if R16 && kc % 2 == 1 {
                        for r in 0..MR {
                            for g in 0..G {
                                acc[r][g] = i32x4_add(acc[r][g], i32x4_extadd_pairwise_i16x8(acc16[r][g]));
                                acc16[r][g] = i16x8_splat(0);
                            }
                        }
                    }
                }
                flush_q::<G>(&acc, 8, rs, kq, b * NQ + qb, xs, spp, yt, n, b == 0 && qb == 0, b == kb - 1 && qb == NQ - 1, epi, t * 4 * G);
            }
            spp = spp.add(4 * G);
        }
    }
}

/// SIMD128 (dot2 storage): weights widened to i16 (int8 signed; int4 unsigned u = w + 8), i32x4.dot_i16x8_s, as mm_i16_g.
#[cfg_attr(target_feature = "relaxed-simd", allow(dead_code))]
#[inline(always)]
pub unsafe fn mm_qi16_g<const G: usize, const BITS: u32>(xq16: *const i16, rs: *const i32, xs: *const f32, w: *const u8, sp: *const f32, y: *mut f32, k: usize, n: usize, epi: &Epi) {
    let kb = k / BS;
    let kq = k / QB;
    let per = if BITS == 8 { 64 } else { 32 };
    let mut wp = w;
    let mut spp = sp;
    for t in 0..n / (4 * G) {
        let yt = y.add(t * 4 * G);
        for b in 0..kb {
            for qb in 0..NQ {
                let mut acc = [[i32x4_splat(0); G]; MR];
                for kc in 0..QB / 16 {
                    let k0 = b * BS + qb * QB + kc * 16;
                    for s in 0..4usize {
                        let mut lo = [i32x4_splat(0); G];
                        let mut hi = [i32x4_splat(0); G];
                        for g in 0..G {
                            if BITS == 8 {
                                let u = v128_load(wp.add(64 * g + 16 * s) as *const v128);
                                lo[g] = i16x8_extend_low_i8x16(u);
                                hi[g] = i16x8_extend_high_i8x16(u);
                            } else {
                                let p = v128_load(wp.add(32 * g + 16 * (s / 2)) as *const v128);
                                let u = v128_and(u16x8_shr(p, 4 * (s % 2) as u32), u8x16_splat(15));
                                lo[g] = u16x8_extend_low_u8x16(u);
                                hi[g] = u16x8_extend_high_u8x16(u);
                            }
                        }
                        for r in 0..MR {
                            let xa = xq16.add(r * k + k0 + 4 * s);
                            let a0 = v128_load32_splat(xa as *const u32);
                            let a1 = v128_load32_splat(xa.add(2) as *const u32);
                            for g in 0..G {
                                acc[r][g] = i32x4_add(acc[r][g], i32x4_add(i32x4_dot_i16x8(lo[g], a0), i32x4_dot_i16x8(hi[g], a1)));
                            }
                        }
                    }
                    wp = wp.add(per * G);
                }
                flush_q::<G>(&acc, if BITS == 8 { 0 } else { 8 }, rs, kq, b * NQ + qb, xs, spp, yt, n, b == 0 && qb == 0, b == kb - 1 && qb == NQ - 1, epi, t * 4 * G);
            }
            spp = spp.add(4 * G);
        }
    }
}

/// One weight-format matmul of the step (activations already quantised by tlin). See the module doc for the modes.
pub unsafe fn mm(mode: i32, xq: *const i8, _xq16: *const i16, rs: *const i32, xs: *const f32, m: &WqMat, y: *mut f32, k: usize, n: usize, epi: &Epi) {
    let _ = xq;
    #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
    match mode {
        8 => return mm_w8_g::<G, false>(xq, rs, xs, m.w8, m.s8, y, k, n, epi),
        9 => return mm_w8_g::<G, true>(xq, rs, xs, m.w8, m.s8, y, k, n, epi),
        10 => return mm_w4_g::<G, false>(xq, rs, xs, m.w4, m.s4, y, k, n, epi),
        11 => return mm_w4_g::<G, true>(xq, rs, xs, m.w4, m.s4, y, k, n, epi),
        _ => return, // 12 / 13 need the SIMD128 build's storage order
    }
    #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
    match mode {
        8 | 9 | 12 => mm_qi16_g::<G, 8>(_xq16, rs, xs, m.w8, m.s8, y, k, n, epi),
        _ => mm_qi16_g::<G, 4>(_xq16, rs, xs, m.w4, m.s4, y, k, n, epi),
    }
}

// ---------- correctness check (one matrix) ----------
/// One k x n matrix of `mode`'s format (ternary 0 / 1 / 4, int8 8 / 9 / 12, int4 10 / 11 / 13) from `seed`, scales s(col, block) in
/// [0.5, 1.5) / mean|w|; x [6][k] fp32 in. Writes y [6][n] (the kernel), yint [6][n] (scalar integer reference on the same quantised
/// activations, same fp32 flush: must equal y bit for bit), yf [6][n] f64 (x . (w * s) in f64, no quantisation) and bound [6][n] f64
/// (sum_k |w s| xs / 2: the worst case of the activations' int8 rounding, so |y - yf| <= bound up to fp32 rounding). Returns 0, or 1 when
/// the mode is not in this build.
#[cfg_attr(feature = "module-fastconformer", no_mangle)]
pub unsafe extern "C" fn wq_check(mode: i32, k: usize, n: usize, seed: u32, x: *const f32, y: *mut f32, yint: *mut f32, yf: *mut f64, bound: *mut f64) -> i32 {
    let bits: u32 = match mode { 0 | 1 | 4 => 2, 8 | 9 | 12 => 8, 10 | 11 | 13 => 4, _ => return 1 };
    let relaxed = cfg!(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")));
    let ok = match mode { 0 | 4 | 8 | 9 | 10 | 11 => relaxed, 12 | 13 => !relaxed, _ => true };
    if !ok {
        return 1;
    }
    let off = match bits { 2 => 1, 4 => 8, _ => 0 };
    let wf = |c: usize, kk: usize| wval(bits, seed, c, kk);
    let dot2 = bits != 2 && DOT2;
    let (wb, sa) = pack(bits, k, n, dot2, &wf);
    let mabs = sa / (k * n) as f64;
    let kb = k / BS;
    let ns = n / (4 * G) * kb * 4 * G;
    let mut sc = vec![0f32; ns];
    let sidx = |c: usize, b: usize| (c / (4 * G)) * kb * 4 * G + b * 4 * G + c % (4 * G);
    for c in 0..n {
        for b in 0..kb {
            sc[sidx(c, b)] = ((0.5 + (mix(((seed as u64) << 32) ^ ((c as u64) << 12) ^ b as u64 ^ 0xabc) >> 11) as f64 / (1u64 << 53) as f64) / mabs) as f32;
        }
    }
    let kq = k / QB;
    let (mut xq, mut xq16, mut xs, mut rs) = (vec![0i8; MR * k], vec![0i16; MR * k], vec![0f32; MR * kq], vec![0i32; MR * kq]);
    super::quant(x, MR, k, xq.as_mut_ptr(), xq16.as_mut_ptr(), xs.as_mut_ptr(), rs.as_mut_ptr());
    let no = Epi { bias: core::ptr::null(), act: 0, resid: core::ptr::null_mut(), res_scale: 0.0 };
    let (q, q16, s_, r_) = (xq.as_ptr(), xq16.as_ptr(), xs.as_ptr(), rs.as_ptr());
    let (wp, sp) = (wb.as_ptr(), sc.as_ptr());
    let _ = (q, q16);
    match mode {
        #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
        0 => super::mm_r8_g::<G>(q, r_, s_, wp, sp, y, k, n, &no),
        #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
        4 => super::mm_r16_g::<G>(q, r_, s_, wp, sp, y, k, n, &no),
        1 => super::mm_i16_g::<G, true>(q16, r_, s_, wp, sp, y, k, n, &no),
        _ => {
            let m = WqMat { w8: wp, s8: sp, w4: wp, s4: sp };
            mm(mode, q, q16, r_, s_, &m, y, k, n, &no);
        }
    }
    for r in 0..MR {
        for c in 0..n {
            let mut yv = 0f32;
            let (mut f, mut bd) = (0f64, 0f64);
            for qi in 0..kq {
                let mut acc: i32 = 0;
                for kk in qi * QB..(qi + 1) * QB {
                    let wv = wf(c, kk);
                    acc += (wv + off) * xq[r * k + kk] as i32;
                    let ws = wv as f64 * sc[sidx(c, kk / BS)] as f64;
                    f += *x.add(r * k + kk) as f64 * ws;
                    bd += ws.abs() * xs[r * kq + qi] as f64 * 0.5;
                }
                let v = (acc - off * rs[r * kq + qi]) as f32 * (sc[sidx(c, qi * QB / BS)] * xs[r * kq + qi]);
                yv = if qi == 0 { v } else { yv + v };
            }
            *yint.add(r * n + c) = yv;
            *yf.add(r * n + c) = f;
            *bound.add(r * n + c) = bd;
        }
    }
    0
}
