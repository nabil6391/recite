//! Arm SME (Scalable Matrix Extension) kernels for the ternary matmuls of fastconformer (Naml) and zipformer (Tilawa), native aarch64 only:
//! kernel mode 7 of both cores, where the CPU has SME (Apple M4 / A18 and newer, Arm C1 cores: MediaTek Dimensity 9500, Google Pixel 11).
//!
//! The int8 outer product SMOPA (FEAT_SME, so SME2 is not needed) adds, for every row i and column j of a ZA tile, the dot product of
//! 4 int8 values of row i (from one Z register) with 4 int8 values of column j (from another): with a 512-bit streaming vector (VL = 64
//! bytes, Apple and Arm C1) one instruction is [16 rows x 4 k] x [4 k x 16 columns] = 1024 products (smmla: 32; sdot: 16). Four ZA
//! tiles (za0.s .. za3.s, 16 x 16 int32 each at VL 64) take four 16-column panels at once, the activations loaded once for all four.
//!
//! Ternary ("2-bit"): the weights stay 2-bit (codes c = w + 1 in {0, 1, 2}, as every other kernel), repacked for SMOPA (`Layout`):
//!  - SME2 (`Lut`, the default where the CPU has it): KleidiAI's 2-bit order (its qsu2cxp4vlx4 RHS packing, Apache-2.0): per 4 k, one
//!    VL-byte vector holds one byte per column of the 4 panels, and one LUTI2 through an identity table in ZT0 gives the 4 SMOPA operands.
//!  - SME only (`Shift`): per 16 k one VL-byte vector per panel, byte 4 * col + kk, bits 2s = k 4s + kk; (v >> 2s) & 3 is SMOPA's
//!    operand for k quad s (7 vector ops per 4 SMOPAs).
//!  - `Int8` (bench only): the codes as int8, no unpacking, as KleidiAI's int8 kernels (4x the weight bytes): the unpack's price.
//!
//! Activations (int8, quantised by the core as for r8) are transposed per call into SMOPA's row operand: [k / 4][R][4] bytes for a
//! block of R = VL / 4 rows (missing rows zero). The integer sums are r8's exactly (signed x signed; zero rows and padding columns,
//! code 1, never reach the output), so the cores' flush gives bit-identical results to r8 / r8mm / i16.
//!
//! fp32 (`gemm_f32`, owner 2026-12-11 "build anyway"): in mode 7 the fp32 GEMMs that accumulate with fused multiply-adds (fastconformer's
//! fe::matmul: L10's self-conditioning block, the fp32 front end; zipformer's dense: the CTC and P8x2 heads) run on FMOPA (base SME),
//! weights read in place with predicated loads. FMOPA is one fused multiply-add per input from zero in input order, so the results
//! are bit for bit the NEON loops' (checked under qemu 8.2, whose FMOPA is right, at 128 / 256 / 512-bit vectors). fastconformer's head
//! (separate multiply and add, the web's order) stays on NEON. Expected gain small: these GEMMs are ~1-3% of a step's work.
//!
//! Streaming mode is entered once per row block and left before returning (smstart / smstop in one asm block: no compiler code runs in
//! streaming mode, where NEON is not allowed). Without stable SME support in Rust (target feature and intrinsics are nightly), the
//! kernels are inline asm with `.arch_extension sme`, and SME is detected from the OS (Linux / Android: AT_HWCAP2; Apple: sysctl).
//!
//! Packed weights are built on the first mode-7 call for a matrix and kept (keyed by its code pointer) until a listener is dropped.
#![allow(clippy::missing_safety_doc)]

use core::arch::asm;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Whether this CPU and OS run SME (the streaming SVE / ZA state enabled for user space).
pub fn available() -> bool {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        extern "C" {
            fn getauxval(t: core::ffi::c_ulong) -> core::ffi::c_ulong;
        }
        const AT_HWCAP2: core::ffi::c_ulong = 26;
        const HWCAP2_SME: core::ffi::c_ulong = 1 << 23;
        unsafe { getauxval(AT_HWCAP2) & HWCAP2_SME != 0 }
    }
    #[cfg(target_vendor = "apple")]
    {
        extern "C" {
            fn sysctlbyname(name: *const core::ffi::c_char, oldp: *mut core::ffi::c_void, oldlenp: *mut usize, newp: *mut core::ffi::c_void, newlen: usize) -> core::ffi::c_int;
        }
        let mut v: i32 = 0;
        let mut len = core::mem::size_of::<i32>();
        let rc = unsafe { sysctlbyname(c"hw.optional.arm.FEAT_SME".as_ptr(), &mut v as *mut i32 as *mut _, &mut len, core::ptr::null_mut(), 0) };
        rc == 0 && v != 0
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
    {
        false
    }
}

/// Whether the CPU has SME2 (LUTI2 and ZT0: the 2-bit kernel's one-instruction unpack). Apple M4 / A18, Arm C1.
pub fn has_sme2() -> bool {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        extern "C" {
            fn getauxval(t: core::ffi::c_ulong) -> core::ffi::c_ulong;
        }
        const AT_HWCAP2: core::ffi::c_ulong = 26;
        const HWCAP2_SME2: u64 = 1 << 37;
        available() && unsafe { getauxval(AT_HWCAP2) as u64 & HWCAP2_SME2 != 0 }
    }
    #[cfg(target_vendor = "apple")]
    {
        extern "C" {
            fn sysctlbyname(name: *const core::ffi::c_char, oldp: *mut core::ffi::c_void, oldlenp: *mut usize, newp: *mut core::ffi::c_void, newlen: usize) -> core::ffi::c_int;
        }
        let mut v: i32 = 0;
        let mut len = core::mem::size_of::<i32>();
        let rc = unsafe { sysctlbyname(c"hw.optional.arm.FEAT_SME2".as_ptr(), &mut v as *mut i32 as *mut _, &mut len, core::ptr::null_mut(), 0) };
        rc == 0 && v != 0
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
    {
        false
    }
}

/// The streaming vector length in bytes (64 on Apple M4 and Arm C1). Only where `available()`.
pub fn vl() -> usize {
    let v: usize;
    unsafe { asm!(".arch_extension sme", "rdsvl {0}, #1", out(reg) v, options(pure, nomem, nostack)) };
    v
}

/// How the weights are packed and unpacked (the same integer sums in every case).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layout {
    /// SME2: [group][k / 4][VL bytes], byte t * P + col = 4 k of panel t's column col (KleidiAI's qsu2cxp4vlx4 order); one LUTI2
    /// (identity table in ZT0) gives the 4 panels' SMOPA operands.
    Lut,
    /// SME (no SME2): [group][k / 16][panel][VL bytes], 16 k of one panel per vector, unpacked by shifts and masks (7 ops / 4 SMOPAs).
    Shift,
    /// Bench: int8 codes, [group][k / 16][panel][slot][VL], no unpacking (4x the bytes; KleidiAI's int8 kernels' cost).
    Int8,
}

static LAYOUT: Mutex<Option<Layout>> = Mutex::new(None);

/// The layout new copies are packed in: the one set (bench), else Lut with SME2, Shift without.
pub fn layout() -> Layout {
    LAYOUT.lock().unwrap_or_else(|e| e.into_inner()).unwrap_or(if has_sme2() { Layout::Lut } else { Layout::Shift })
}

/// Bench: force a layout (None: the default); forgets the copies packed so far.
pub fn set_layout(l: Option<Layout>) {
    *LAYOUT.lock().unwrap_or_else(|e| e.into_inner()) = l;
    forget_all();
}

/// A ternary matrix in the SME layout (`Layout`).
pub struct SmeW {
    data: Vec<u8>,
    k: usize,
    groups: usize,
    vl: usize,
    layout: Layout,
}

impl SmeW {
    /// Columns per panel.
    fn p(&self) -> usize {
        self.vl / 4
    }
}

/// `code(col, kk)` -> 0..2 for col < n, kk < k (k % 16 == 0).
unsafe fn pack(n: usize, k: usize, code: impl Fn(usize, usize) -> u8) -> SmeW {
    let vl = vl();
    let p = vl / 4;
    let groups = n.div_ceil(4 * p);
    let chunks = k / 16;
    let layout = layout();
    let get = |g: usize, t: usize, col: usize, kx: usize| {
        let gc = (g * 4 + t) * p + col;
        if gc < n { code(gc, kx) } else { 1 }
    };
    let mut data;
    match layout {
        Layout::Lut => {
            data = vec![0u8; groups * (k / 4) * vl];
            for g in 0..groups {
                for q in 0..k / 4 {
                    let base = (g * (k / 4) + q) * vl;
                    for t in 0..4 {
                        for col in 0..p {
                            for kk in 0..4 {
                                data[base + t * p + col] |= get(g, t, col, 4 * q + kk) << (2 * kk);
                            }
                        }
                    }
                }
            }
        }
        Layout::Shift | Layout::Int8 => {
            let unpacked = layout == Layout::Int8;
            let per_panel = if unpacked { 4 * vl } else { vl };
            data = vec![0u8; groups * chunks * 4 * per_panel];
            for g in 0..groups {
                for c in 0..chunks {
                    for t in 0..4 {
                        let base = ((g * chunks + c) * 4 + t) * per_panel;
                        for col in 0..p {
                            for kk in 0..4 {
                                for sl in 0..4 {
                                    let v = get(g, t, col, 16 * c + 4 * sl + kk);
                                    if unpacked {
                                        data[base + sl * vl + 4 * col + kk] = v;
                                    } else {
                                        data[base + 4 * col + kk] |= v << (2 * sl);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    SmeW { data, k, groups, vl, layout }
}

/// The 2-bit codes of the cores' r8 layout (tiles of 4G columns, [tile][k / 16][group][16 bytes], "dot4": byte 4 * (col % 4) + kk % 4,
/// bits 2 * ((kk % 16) / 4)): code of column `col`, input `kk`.
#[inline(always)]
unsafe fn r8_code(codes: *const u8, k: usize, g: usize, col: usize, kk: usize) -> u8 {
    let (t, cg) = (col / (4 * g), col % (4 * g));
    let byte = codes.add(t * k * g + (kk / 16) * 16 * g + (cg / 4) * 16 + 4 * (cg % 4) + kk % 4);
    (*byte >> (2 * ((kk % 16) / 4))) & 3
}

static PACKED: Mutex<Option<HashMap<(usize, usize, usize), Arc<SmeW>>>> = Mutex::new(None);

/// The SME copy of the r8-layout matrix at `codes` ([n][k], tiles of 4G columns), packed on first use. An Arc: a listener on another
/// thread may forget the copies (forget_all) while this one runs.
pub unsafe fn weights(codes: *const u8, n: usize, k: usize, g: usize) -> Arc<SmeW> {
    let mut m = PACKED.lock().unwrap_or_else(|e| e.into_inner());
    let map = m.get_or_insert_with(HashMap::new);
    map.entry((codes as usize, n, k)).or_insert_with(|| Arc::new(pack(n, k, |col, kk| r8_code(codes, k, g, col, kk)))).clone()
}

/// Drop every SME copy: a listener's weights are about to be freed (their addresses may come back with other bytes). Copies of a
/// listener still alive are packed again on its next mode-7 call.
pub fn forget_all() {
    *PACKED.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

thread_local! {
    static SCRATCH: RefCell<(Vec<u8>, Vec<i32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

/// Integer sums of int8 activations `xq` [m][k] (row-major) x the matrix: for each row block of R = VL / 4 rows, each group of 4
/// panels, each block of `blk` inputs (k % blk == 0, blk % 16 == 0): the sums over that block. `f(r, col, blk_index, sums)` gets 4
/// consecutive columns' sums (col % 4 == 0; columns >= n included up to the padded width: skip them) for row r, blocks in k order.
pub unsafe fn sums(xq: *const i8, m: usize, w: &SmeW, blk: usize, n: usize, mut f: impl FnMut(usize, usize, usize, &[i32; 4])) {
    let (k, vl, p) = (w.k, w.vl, w.p());
    let rb = vl / 4; // rows per block
    let (chunks, nblocks) = (blk / 16, k / blk);
    SCRATCH.with(|sc| {
        let mut sc = sc.borrow_mut();
        let (xt, out) = &mut *sc;
        xt.resize(k * rb, 0);
        out.resize(w.groups * nblocks * rb * 4 * p, 0);
        let mut r0 = 0;
        while r0 < m {
            let rows = (m - r0).min(rb);
            // [k / 4][R][4]
            for q in 0..k / 4 {
                for i in 0..rb {
                    let d = xt.as_mut_ptr().add((q * rb + i) * 4) as *mut u32;
                    *d = if i < rows { (xq.add((r0 + i) * k + 4 * q) as *const u32).read_unaligned() } else { 0 };
                }
            }
            run(xt.as_ptr(), w, chunks, nblocks, rows, out.as_mut_ptr());
            // out: [group][block][row][tile][P]
            for g in 0..w.groups {
                for b in 0..nblocks {
                    for i in 0..rows {
                        let o = out.as_ptr().add(((g * nblocks + b) * rb + i) * 4 * p);
                        for t in 0..4 {
                            for c in (0..p).step_by(4) {
                                let col = (g * 4 + t) * p + c;
                                if col < n {
                                    f(r0 + i, col, b, &*(o.add(t * p + c) as *const [i32; 4]));
                                }
                            }
                        }
                    }
                }
            }
            r0 += rows;
        }
    });
}

/// One row block through every group: streaming mode on, per group and block: zero ZA, the chunks' SMOPAs, the rows' sums out
/// ([group][block][row][tile][P] int32), streaming mode off.
unsafe fn run(xt: *const u8, w: &SmeW, chunks: usize, nblocks: usize, rows: usize, out: *mut i32) {
    let wp = w.data.as_ptr();
    match w.layout {
        Layout::Lut => run_lut(xt, wp, w.groups, nblocks, chunks, rows, out),
        Layout::Shift => run_2bit(xt, wp, w.groups, nblocks, chunks, rows, out),
        Layout::Int8 => run_i8(xt, wp, w.groups, nblocks, chunks, rows, out),
    }
}

/// ZT0's table for LUTI2: the identity on 0..3 (the codes stay r8's c = w + 1; the cores remove the +1 by the row sums). LUTI2's
/// table entries are 32-bit (an 8-bit lookup takes entry i's low byte, i.e. byte 4i of ZT0): the first table here had the entries at
/// bytes 1..3 and gave zeros on Apple M4 (the mode-7 known-answer check fell back). Bytes 1..3 are kept as well, so the table is the
/// identity under either reading.
static LUT: [u8; 64] = {
    let mut t = [0u8; 64];
    t[1] = 1;
    t[2] = 2;
    t[3] = 3;
    t[4] = 1;
    t[8] = 2;
    t[12] = 3;
    t
};

macro_rules! sme_loop {
    ($name:ident, $ext:literal, [$($pre:literal),* $(,)?], [$($body:literal),* $(,)?]) => {
        #[inline(never)]
        unsafe fn $name(xt: *const u8, w: *const u8, groups: usize, nblocks: usize, chunks: usize, rows: usize, out: *mut i32) {
            asm!(
                $ext,
                "smstart",
                $($pre,)*
                "ptrue p0.b",
                "ptrue p1.s",
                "mov x9, {groups}",
                "2:",
                "mov x10, {xt}",
                "mov x11, {nblocks}",
                "3:",
                "zero {{za}}",
                "mov x13, {chunks}",
                "4:",
                "ld1b z4.b, p0/z, [x10]",
                "ld1b z5.b, p0/z, [x10, #1, mul vl]",
                "ld1b z6.b, p0/z, [x10, #2, mul vl]",
                "ld1b z7.b, p0/z, [x10, #3, mul vl]",
                "addvl x10, x10, #4",
                $($body,)*
                "subs x13, x13, #1",
                "b.ne 4b",
                // the block's sums: rows x 4 tiles
                "mov w12, #0",
                "5:",
                "st1w {{za0h.s[w12, 0]}}, p1, [{out}]",
                "addvl {out}, {out}, #1",
                "st1w {{za1h.s[w12, 0]}}, p1, [{out}]",
                "addvl {out}, {out}, #1",
                "st1w {{za2h.s[w12, 0]}}, p1, [{out}]",
                "addvl {out}, {out}, #1",
                "st1w {{za3h.s[w12, 0]}}, p1, [{out}]",
                "addvl {out}, {out}, #1",
                "add w12, w12, #1",
                "cmp x12, {rows}",
                "b.lo 5b",
                // skip the unstored rows of the block's [R][4][P] slab
                "6:",
                "cmp x12, {rb}",
                "b.hs 7f",
                "addvl {out}, {out}, #4",
                "add w12, w12, #1",
                "b 6b",
                "7:",
                "subs x11, x11, #1",
                "b.ne 3b",
                "subs x9, x9, #1",
                "b.ne 2b",
                "smstop",
                xt = in(reg) xt,
                groups = in(reg) groups,
                nblocks = in(reg) nblocks,
                chunks = in(reg) chunks,
                rows = in(reg) rows,
                rb = in(reg) vl() / 4,
                lut = in(reg) LUT.as_ptr(),
                w = inout(reg) w => _,
                out = inout(reg) out => _,
                out("x9") _, out("x10") _, out("x11") _, out("x12") _, out("x13") _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(nostack),
            );
        }
    };
}

// 2-bit: 4 panel vectors per chunk (z0..z3), each unpacked into its 4 slots (7 ops) and 4 SMOPAs into its tile.
sme_loop!(run_2bit, ".arch_extension sme", ["// {lut}"], [
    "ld1b z0.b, p0/z, [{w}]",
    "ld1b z1.b, p0/z, [{w}, #1, mul vl]",
    "ld1b z2.b, p0/z, [{w}, #2, mul vl]",
    "ld1b z3.b, p0/z, [{w}, #3, mul vl]",
    "addvl {w}, {w}, #4",
    "movprfx z8, z0", "and z8.b, z8.b, #3", "lsr z9.b, z0.b, #2", "and z9.b, z9.b, #3",
    "lsr z10.b, z0.b, #4", "and z10.b, z10.b, #3", "lsr z11.b, z0.b, #6",
    "movprfx z12, z1", "and z12.b, z12.b, #3", "lsr z13.b, z1.b, #2", "and z13.b, z13.b, #3",
    "lsr z14.b, z1.b, #4", "and z14.b, z14.b, #3", "lsr z15.b, z1.b, #6",
    "movprfx z16, z2", "and z16.b, z16.b, #3", "lsr z17.b, z2.b, #2", "and z17.b, z17.b, #3",
    "lsr z18.b, z2.b, #4", "and z18.b, z18.b, #3", "lsr z19.b, z2.b, #6",
    "movprfx z20, z3", "and z20.b, z20.b, #3", "lsr z21.b, z3.b, #2", "and z21.b, z21.b, #3",
    "lsr z22.b, z3.b, #4", "and z22.b, z22.b, #3", "lsr z23.b, z3.b, #6",
    "smopa za0.s, p0/m, p0/m, z4.b, z8.b",
    "smopa za1.s, p0/m, p0/m, z4.b, z12.b",
    "smopa za2.s, p0/m, p0/m, z4.b, z16.b",
    "smopa za3.s, p0/m, p0/m, z4.b, z20.b",
    "smopa za0.s, p0/m, p0/m, z5.b, z9.b",
    "smopa za1.s, p0/m, p0/m, z5.b, z13.b",
    "smopa za2.s, p0/m, p0/m, z5.b, z17.b",
    "smopa za3.s, p0/m, p0/m, z5.b, z21.b",
    "smopa za0.s, p0/m, p0/m, z6.b, z10.b",
    "smopa za1.s, p0/m, p0/m, z6.b, z14.b",
    "smopa za2.s, p0/m, p0/m, z6.b, z18.b",
    "smopa za3.s, p0/m, p0/m, z6.b, z22.b",
    "smopa za0.s, p0/m, p0/m, z7.b, z11.b",
    "smopa za1.s, p0/m, p0/m, z7.b, z15.b",
    "smopa za2.s, p0/m, p0/m, z7.b, z19.b",
    "smopa za3.s, p0/m, p0/m, z7.b, z23.b",
]);

// int8 (bench): 16 vectors per chunk, panel t slot s at 4t + s.
sme_loop!(run_i8, ".arch_extension sme", ["// {lut}"], [
    "ld1b z8.b, p0/z, [{w}]",
    "ld1b z9.b, p0/z, [{w}, #1, mul vl]",
    "ld1b z10.b, p0/z, [{w}, #2, mul vl]",
    "ld1b z11.b, p0/z, [{w}, #3, mul vl]",
    "ld1b z12.b, p0/z, [{w}, #4, mul vl]",
    "ld1b z13.b, p0/z, [{w}, #5, mul vl]",
    "ld1b z14.b, p0/z, [{w}, #6, mul vl]",
    "ld1b z15.b, p0/z, [{w}, #7, mul vl]",
    "addvl {w}, {w}, #8",
    "ld1b z16.b, p0/z, [{w}]",
    "ld1b z17.b, p0/z, [{w}, #1, mul vl]",
    "ld1b z18.b, p0/z, [{w}, #2, mul vl]",
    "ld1b z19.b, p0/z, [{w}, #3, mul vl]",
    "ld1b z20.b, p0/z, [{w}, #4, mul vl]",
    "ld1b z21.b, p0/z, [{w}, #5, mul vl]",
    "ld1b z22.b, p0/z, [{w}, #6, mul vl]",
    "ld1b z23.b, p0/z, [{w}, #7, mul vl]",
    "addvl {w}, {w}, #8",
    "smopa za0.s, p0/m, p0/m, z4.b, z8.b",
    "smopa za1.s, p0/m, p0/m, z4.b, z12.b",
    "smopa za2.s, p0/m, p0/m, z4.b, z16.b",
    "smopa za3.s, p0/m, p0/m, z4.b, z20.b",
    "smopa za0.s, p0/m, p0/m, z5.b, z9.b",
    "smopa za1.s, p0/m, p0/m, z5.b, z13.b",
    "smopa za2.s, p0/m, p0/m, z5.b, z17.b",
    "smopa za3.s, p0/m, p0/m, z5.b, z21.b",
    "smopa za0.s, p0/m, p0/m, z6.b, z10.b",
    "smopa za1.s, p0/m, p0/m, z6.b, z14.b",
    "smopa za2.s, p0/m, p0/m, z6.b, z18.b",
    "smopa za3.s, p0/m, p0/m, z6.b, z22.b",
    "smopa za0.s, p0/m, p0/m, z7.b, z11.b",
    "smopa za1.s, p0/m, p0/m, z7.b, z15.b",
    "smopa za2.s, p0/m, p0/m, z7.b, z19.b",
    "smopa za3.s, p0/m, p0/m, z7.b, z23.b",
]);

// SME2: per chunk, 4 vectors of 4 k x 4 panels (one per k quad s), LUTI2 into the panels' operands z(8 + 4s + t).
sme_loop!(run_lut, ".arch_extension sme2", ["ldr zt0, [{lut}]"], [
    "ld1b z0.b, p0/z, [{w}]",
    "ld1b z1.b, p0/z, [{w}, #1, mul vl]",
    "ld1b z2.b, p0/z, [{w}, #2, mul vl]",
    "ld1b z3.b, p0/z, [{w}, #3, mul vl]",
    "addvl {w}, {w}, #4",
    "luti2 {{z8.b - z11.b}}, zt0, z0[0]",
    "luti2 {{z12.b - z15.b}}, zt0, z1[0]",
    "luti2 {{z16.b - z19.b}}, zt0, z2[0]",
    "luti2 {{z20.b - z23.b}}, zt0, z3[0]",
    "smopa za0.s, p0/m, p0/m, z4.b, z8.b",
    "smopa za1.s, p0/m, p0/m, z4.b, z9.b",
    "smopa za2.s, p0/m, p0/m, z4.b, z10.b",
    "smopa za3.s, p0/m, p0/m, z4.b, z11.b",
    "smopa za0.s, p0/m, p0/m, z5.b, z12.b",
    "smopa za1.s, p0/m, p0/m, z5.b, z13.b",
    "smopa za2.s, p0/m, p0/m, z5.b, z14.b",
    "smopa za3.s, p0/m, p0/m, z5.b, z15.b",
    "smopa za0.s, p0/m, p0/m, z6.b, z16.b",
    "smopa za1.s, p0/m, p0/m, z6.b, z17.b",
    "smopa za2.s, p0/m, p0/m, z6.b, z18.b",
    "smopa za3.s, p0/m, p0/m, z6.b, z19.b",
    "smopa za0.s, p0/m, p0/m, z7.b, z20.b",
    "smopa za1.s, p0/m, p0/m, z7.b, z21.b",
    "smopa za2.s, p0/m, p0/m, z7.b, z22.b",
    "smopa za3.s, p0/m, p0/m, z7.b, z23.b",
]);

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernel's integer sums against a scalar loop, every layout this CPU runs, a few shapes (ragged n, several row blocks, blocks
    /// of k); codes in the cores' r8 layout (G = 2).
    #[test]
    fn sums_match_scalar() {
        if !available() {
            eprintln!("skipped: no SME");
            return;
        }
        let mut layouts = vec![Layout::Shift, Layout::Int8];
        if has_sme2() {
            layouts.push(Layout::Lut);
        }
        let g = 2;
        let mut s: u32 = 7;
        let mut rnd = || {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            s >> 16
        };
        for &(m, k, n, blk) in &[(1usize, 16usize, 8usize, 16usize), (6, 256, 72, 128), (5, 64, 24, 64), (37, 96, 136, 32)] {
            let codes: Vec<u8> = (0..n * k / 4).map(|_| {
                let mut b = 0u8;
                for sl in 0..4 {
                    b |= ((rnd() % 3) as u8) << (2 * sl);
                }
                b
            }).collect();
            let xq: Vec<i8> = (0..m * k).map(|_| (rnd() % 255) as i32 as i8).collect();
            for &l in &layouts {
                set_layout(Some(l));
                let w = unsafe { weights(codes.as_ptr(), n, k, g) };
                let mut got = vec![i32::MIN; m * n * (k / blk)];
                unsafe {
                    sums(xq.as_ptr(), m, &w, blk, n, |r, col, b, acc| {
                        for c in 0..4 {
                            got[(r * n + col + c) * (k / blk) + b] = acc[c];
                        }
                    })
                };
                for r in 0..m {
                    for col in 0..n {
                        for b in 0..k / blk {
                            let want: i32 = (b * blk..(b + 1) * blk).map(|kk| xq[r * k + kk] as i32 * unsafe { r8_code(codes.as_ptr(), k, g, col, kk) } as i32).sum();
                            assert_eq!(got[(r * n + col) * (k / blk) + b], want, "{l:?} vl {} m {m} k {k} n {n} blk {blk}: row {r} col {col} block {b}", vl());
                        }
                    }
                }
            }
        }
        set_layout(None);
    }

    /// gemm_f32 against a scalar loop of fused multiply-adds from zero in input order (what the NEON loops do): bit for bit, ragged
    /// shapes, separate strides.
    #[test]
    fn gemm_f32_matches_fused_loop() {
        if !available() {
            eprintln!("skipped: no SME");
            return;
        }
        let mut s: u32 = 3;
        let mut rnd = || {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            (s >> 8) as f32 / 16777216.0 - 0.5
        };
        for &(m, k, ldw, n) in &[(1usize, 1usize, 4usize, 4usize), (6, 512, 1032, 1032), (4, 768, 180, 180), (37, 33, 40, 38), (8, 256, 38, 36)] {
            let x: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
            let w: Vec<f32> = (0..k * ldw).map(|_| rnd()).collect();
            let mut y = vec![f32::NAN; m * ldw];
            unsafe { gemm_f32(x.as_ptr(), m, k, w.as_ptr(), ldw, n, y.as_mut_ptr(), ldw) };
            for r in 0..m {
                for c in 0..n {
                    let want = (0..k).fold(0f32, |a, kk| x[r * k + kk].mul_add(w[kk * ldw + c], a));
                    assert_eq!(y[r * ldw + c].to_bits(), want.to_bits(), "m {m} k {k} n {n}: row {r} col {c}");
                }
                for c in n..ldw {
                    assert!(y[r * ldw + c].is_nan(), "m {m} k {k} n {n}: col {c} written");
                }
            }
        }
    }

    /// The cores' fp32 GEMMs with SME on and off (their flags): bit for bit, epilogues (bias, ReLU, scale, the scalar tail) included.
    #[test]
    fn core_gemms_same_with_sme() {
        if !available() {
            eprintln!("skipped: no SME");
            return;
        }
        use core::sync::atomic::Ordering::Relaxed;
        let mut s: u32 = 9;
        let mut rnd = || {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            (s >> 8) as f32 / 16777216.0 - 0.5
        };
        for &(m, k, n) in &[(8usize, 256usize, 38usize), (4, 768, 180), (16, 64, 40), (5, 33, 7)] {
            let x: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
            let w: Vec<f32> = (0..k * n).map(|_| rnd()).collect();
            let b: Vec<f32> = (0..n + 4).map(|_| rnd()).collect();
            let run = |on: bool| {
                let mut y = vec![0f32; m * n];
                crate::zipformer::kern::SME_F32.store(on, Relaxed);
                unsafe { crate::zipformer::kern::dense(x.as_ptr(), m, k, w.as_ptr(), b.as_ptr(), n, y.as_mut_ptr()) };
                crate::zipformer::kern::SME_F32.store(false, Relaxed);
                y.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            assert!(run(true) == run(false), "zipformer dense m {m} k {k} n {n}");
        }
        for &(m, k, n, relu, scale) in &[(6usize, 512usize, 1032usize, false, 1.0f32), (40, 256, 256, true, 1.0), (6, 2560, 512, false, 22.627417)] {
            let x: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
            let w: Vec<f32> = (0..k * n).map(|_| rnd()).collect();
            let b: Vec<f32> = (0..n).map(|_| rnd()).collect();
            let run = |on: bool| {
                let mut y = vec![0f32; m * n];
                crate::fastconformer::fe::SME_F32.store(on, Relaxed);
                unsafe { crate::fastconformer::fe::matmul(x.as_ptr(), m, k, w.as_ptr(), b.as_ptr(), n, y.as_mut_ptr(), relu, scale) };
                crate::fastconformer::fe::SME_F32.store(false, Relaxed);
                y.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            assert!(run(true) == run(false), "fastconformer matmul m {m} k {k} n {n}");
        }
    }
}

thread_local! {
    static XT32: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// fp32 y[m][n] = x[m][k] . w[k][n] (row-major, no bias): FMOPA, rows in blocks of R = VL / 4, 4 tiles = 4 panels of R columns
/// read straight from w with predicated loads (any n; no repacking). Each output is one fused multiply-add per input from zero, in
/// input order: bit for bit the NEON / x86 FMA loops (fe::matmul, zipformer's dense) before their bias. Only where `available()`.
/// Columns [0, n) of w [k][ldw] into y [m][ldy].
pub unsafe fn gemm_f32(x: *const f32, m: usize, k: usize, w: *const f32, ldw: usize, n: usize, y: *mut f32, ldy: usize) {
    let r = vl() / 4;
    XT32.with(|xt| {
        let mut xt = xt.borrow_mut();
        xt.resize(k * r, 0.0);
        let mut r0 = 0;
        while r0 < m {
            let rows = (m - r0).min(r);
            // [k][R]
            for kk in 0..k {
                for i in 0..r {
                    xt[kk * r + i] = if i < rows { *x.add((r0 + i) * k + kk) } else { 0.0 };
                }
            }
            gemm_f32_block(xt.as_ptr(), k, w, ldw, n, rows, y.add(r0 * ldy), ldy);
            r0 += rows;
        }
    });
}

#[inline(never)]
unsafe fn gemm_f32_block(xt: *const f32, k: usize, w: *const f32, ldw: usize, n: usize, rows: usize, y: *mut f32, ldy: usize) {
    asm!(
        ".arch_extension sme",
        "smstart",
        "ptrue p0.s",
        "mov x9, #0", // first column of the group
        "2:",
        "whilelt p4.s, x9, {n}",
        "add x14, x9, {p}",
        "whilelt p5.s, x14, {n}",
        "add x14, x14, {p}",
        "whilelt p6.s, x14, {n}",
        "add x14, x14, {p}",
        "whilelt p7.s, x14, {n}",
        "zero {{za}}",
        "mov x10, {xt}",
        "add x11, {w}, x9, lsl #2",
        "mov x13, {k}",
        "3:",
        "ld1w z0.s, p0/z, [x10]",
        "addvl x10, x10, #1",
        "ld1w z4.s, p4/z, [x11]",
        "ld1w z5.s, p5/z, [x11, #1, mul vl]",
        "ld1w z6.s, p6/z, [x11, #2, mul vl]",
        "ld1w z7.s, p7/z, [x11, #3, mul vl]",
        "add x11, x11, {nbw}",
        "fmopa za0.s, p0/m, p4/m, z0.s, z4.s",
        "fmopa za1.s, p0/m, p5/m, z0.s, z5.s",
        "fmopa za2.s, p0/m, p6/m, z0.s, z6.s",
        "fmopa za3.s, p0/m, p7/m, z0.s, z7.s",
        "subs x13, x13, #1",
        "b.ne 3b",
        // rows out: y[row][group's columns], masked at n
        "mov w12, #0",
        "add x15, {y}, x9, lsl #2",
        "4:",
        "mov x16, x15",
        "st1w {{za0h.s[w12, 0]}}, p4, [x16]",
        "addvl x16, x16, #1",
        "st1w {{za1h.s[w12, 0]}}, p5, [x16]",
        "addvl x16, x16, #1",
        "st1w {{za2h.s[w12, 0]}}, p6, [x16]",
        "addvl x16, x16, #1",
        "st1w {{za3h.s[w12, 0]}}, p7, [x16]",
        "add x15, x15, {nby}",
        "add w12, w12, #1",
        "cmp x12, {rows}",
        "b.lo 4b",
        "add x9, x9, {p4}",
        "cmp x9, {n}",
        "b.lo 2b",
        "smstop",
        xt = in(reg) xt,
        w = in(reg) w,
        y = in(reg) y,
        n = in(reg) n,
        k = in(reg) k,
        rows = in(reg) rows,
        p = in(reg) vl() / 4,
        p4 = in(reg) vl(),
        nbw = in(reg) ldw * 4,
        nby = in(reg) ldy * 4,
        out("x9") _, out("x10") _, out("x11") _, out("x12") _, out("x13") _, out("x14") _, out("x15") _, out("x16") _,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
        out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
        options(nostack),
    );

}
