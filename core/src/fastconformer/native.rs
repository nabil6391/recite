//! The core as a native library (phones, desktop): Naml Tajweed's listener with the same window loop as the SDK's s8Window.ts
//! (packages/recite-sdk/src/core/models/s8Window.ts) over the ternary core and its front end (as TernaryCore.stepWav): windows of
//! 12800 samples (800 ms: M = 2 margin frames, C = 4 new, R = 2 look-ahead, M = 2 margin) advancing C = 4 encoder frames (320 ms), zeros
//! outside the audio, 8 rows of 40 ms per step; at the end, tail steps until every frame of the audio has its rows. The rows are the head's
//! log-probs [n][head_out / 2] (P8: 90 classes: 88 units, the blank, one dead pad class). Greedy CTC and the tracker are the caller's
//! (recite-core). The core keeps one model in static state (as one wasm instance does), so one Naml at a time per process.
use super::fastconformer::{core_frames, core_init, core_logprobs, core_reset, core_step};
use super::fe::{fe_init, fe_run, fe_wav};
use super::{alloc, dealloc};
use std::sync::atomic::{AtomicBool, Ordering};

static BUSY: AtomicBool = AtomicBool::new(false);
/// Whether the next Naml runs its front end's three GEMMs in int8 (fe::set_int8: faster, the frames ~5e-2 from the web's fp32 ones);
/// default on. Mode 2 (f32) always keeps fp32.
static FRONT_INT8: AtomicBool = AtomicBool::new(true);

/// Int8 front-end GEMMs for the Naml listeners created after this call (on by default); false = the web app's fp32 front end, bit for
/// bit the wasm module's rows.
pub fn set_front_int8(on: bool) {
    FRONT_INT8.store(on, Ordering::Release);
}

/// Samples per encoder frame (80 ms at 16 kHz), new frames per step, look-ahead and margin frames, left-context frames, window samples
/// (s8Window.ts S8_C, S8_R, S8_M, S8_L, S8_WINDOW).
const F: usize = 1280;
const C: usize = 4;
const R: usize = 2;
const M: usize = 2;
const L: usize = 70;
const WIN: usize = (C + R + 2 * M) * F;

/// The kernel the CPU runs fastest, all with the same numbers: on aarch64 r8mm (mode 6, smmla) where the CPU has the 8-bit matrix
/// multiply (ARMv8.6 i8mm: Apple M2+, recent phones), else r8 (mode 0, sdot) with the 8-bit dot product (ARMv8.2 dotprod: most phones
/// since 2018), else r16 (mode 4, plain NEON); on x86_64 SSE (x86-64-v3) r16, 10-15% faster than r8 there (pmaddubsw + pmaddwd vs one pmaddwd, as in
/// Chrome on x86); elsewhere r8 (the portable lanes).
pub fn best_mode() -> i32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            6
        } else if std::arch::is_aarch64_feature_detected!("dotprod") {
            0
        } else {
            4
        }
    }
    #[cfg(recite_x86simd)]
    {
        4
    }
    #[cfg(not(any(target_arch = "aarch64", recite_x86simd)))]
    {
        0
    }
}

/// `mode` if one fixed step through it gives bit for bit the i16 kernel's log-probs (mode 1, the integer reference), else 1: r8 and r16
/// compute the same integer sums as i16, so a difference means the CPU's 8-bit dot path is not what we tested (as the SDK's wasmUtil
/// verifyKernel on the web). Modes 1 and 2 are returned as they are. Leaves the core reset. Call with the weights loaded.
unsafe fn verify_mode(mode: i32, nout: usize) -> i32 {
    if mode != 0 && mode != 4 && mode != 6 && mode != 7 {
        return mode;
    }
    let run = |m: i32| -> Vec<u32> {
        core_reset();
        let x = core_frames();
        let mut s: u32 = 12345;
        for i in 0..6 * 512 {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            *x.add(i) = ((s as f32) / 4294967296.0 - 0.5) * 4.0;
        }
        core_step(0, m);
        core::slice::from_raw_parts(core_logprobs(), 4 * nout).iter().map(|v| v.to_bits()).collect()
    };
    let ok = run(mode) == run(1);
    core_reset();
    if ok { mode } else { 1 }
}

/// 16-byte aligned bytes the core may point into for as long as the model is loaded (as the wasm alloc).
struct Buf {
    p: *mut u8,
    n: usize,
}
impl Buf {
    fn copy(b: &[u8]) -> Buf {
        let p = alloc(b.len());
        assert!(!p.is_null(), "fastconformer: alloc failed");
        unsafe { core::ptr::copy_nonoverlapping(b.as_ptr(), p, b.len()) };
        Buf { p, n: b.len() }
    }
}
impl Drop for Buf {
    fn drop(&mut self) {
        unsafe { dealloc(self.p, self.n) }
    }
}

fn u32_at(b: &[u8], i: usize) -> Result<u32, String> {
    b.get(i..i + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).ok_or_else(|| "truncated file".to_string())
}

/// IEEE half -> f32, exactly (ternaryCore.ts f16ToF32).
fn f16_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let (e, f) = ((h >> 10) & 0x1f, (h & 0x3ff) as f32);
    match e {
        0 => s * (f / 1024.0) * 2f32.powi(-14),
        31 => if f == 0.0 { s * f32::INFINITY } else { f32::NAN },
        _ => s * (1.0 + f / 1024.0) * 2f32.powi(e as i32 - 15),
    }
}

/// Compact S8T2 / S8F2 containers (scripts/export-fastconformer.py --compact: int8 + fp16 scales) -> S8T1 / S8F1, as ternaryCore.ts
/// unpackS8Compact; S8T1 / S8F1 come back as they are.
pub fn unpack_compact(src: &[u8]) -> Result<Vec<u8>, String> {
    let (t2, f2) = (src.starts_with(b"S8T2"), src.starts_with(b"S8F2"));
    if !t2 && !f2 {
        return Ok(src.to_vec());
    }
    let count = u32_at(src, 4)? as usize;
    let mut decoded: Vec<Vec<u8>> = Vec::with_capacity(count);
    for i in 0..count {
        let e = 8 + i * 12;
        let (off, len, kind) = (u32_at(src, e)? as usize, u32_at(src, e + 4)? as usize, u32_at(src, e + 8)?);
        let sl = src.get(off..off + len).ok_or("truncated file")?;
        let f32s = |v: Vec<f32>| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let f32_at = |b: &[u8], i: usize| f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
        decoded.push(match kind {
            0 => sl.to_vec(),
            1 => f32s(sl.chunks_exact(2).map(|h| f16_to_f32(u16::from_le_bytes([h[0], h[1]]))).collect()),
            2 => {
                let (rows, cols) = (u32_at(sl, 0)? as usize, u32_at(sl, 4)? as usize);
                let q_len = (rows * cols + 3) & !3;
                let (q, sc) = (sl.get(8..8 + rows * cols).ok_or("truncated file")?, sl.get(8 + q_len..8 + q_len + cols * 4).ok_or("truncated file")?);
                f32s((0..rows * cols).map(|j| (q[j] as i8) as f32 * f32_at(sc, j % cols)).collect())
            }
            3 => {
                let (n, grp) = (u32_at(sl, 0)? as usize, u32_at(sl, 4)? as usize);
                let q_len = (n + 3) & !3;
                let ng = n.div_ceil(grp.max(1));
                let (q, sc) = (sl.get(8..8 + n).ok_or("truncated file")?, sl.get(8 + q_len..8 + q_len + ng * 4).ok_or("truncated file")?);
                f32s((0..n).map(|j| (q[j] as i8) as f32 * f32_at(sc, j / grp)).collect())
            }
            k => return Err(format!("unknown compact tensor kind {k}")),
        });
    }
    let mut o = (8 + count * 4 + 15) & !15;
    let offs: Vec<usize> = decoded.iter().map(|d| { let at = o; o += (d.len() + 15) & !15; at }).collect();
    let mut out = vec![0u8; o];
    out[..4].copy_from_slice(if t2 { b"S8T1" } else { b"S8F1" });
    out[4..8].copy_from_slice(&(count as u32).to_le_bytes());
    for (i, d) in decoded.iter().enumerate() {
        out[8 + i * 4..12 + i * 4].copy_from_slice(&(offs[i] as u32).to_le_bytes());
        out[offs[i]..offs[i] + d.len()].copy_from_slice(d);
    }
    Ok(out)
}

/// Export tooling only (examples/fastconformer_dump.rs, the Core ML export): while on, every CPU core call records (the front end's [6][512]
/// frames, `filled`, the [8][k] log-probs).
#[doc(hidden)]
pub static TRACE_ON: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
#[doc(hidden)]
#[allow(clippy::type_complexity)]
pub static TRACE: std::sync::Mutex<Vec<(Vec<f32>, usize, Vec<f32>)>> = std::sync::Mutex::new(Vec::new());

pub struct Naml {
    // dropped after the core state is cleared (Drop below): the core points into them
    _core: Buf,
    _front: Buf,
    mode: i32,
    k: usize,
    /// Audio not dropped yet (from sample `start`), samples received, encoder frames decoded, rows emitted.
    buf: Vec<f32>,
    start: usize,
    total: usize,
    done: usize,
    rows: i64,
    /// Feature `gpu`: the core on the GPU (Naml::new_gpu) and its frames buffer; the CPU core is then not loaded.
    #[cfg(feature = "gpu")]
    gpu: Option<(Box<crate::gpu::S8Gpu>, Vec<f32>)>,
}

/// `mode()` of a Naml whose core runs on the GPU (Naml::new_gpu).
pub const MODE_GPU: i32 = 10;

impl Naml {
    /// Feature `gpu`: Naml with its core on the GPU (wgpu: Vulkan on Android / Linux, Metal on Apple; crate::gpu), the front end on the
    /// CPU (int8 per set_front_int8, on the CPU's fastest kernel). `gpu_core`: s8l10_{P8,L8,L10}_core_gpu.bin; `front`: as `new`.
    /// mode() is MODE_GPU. Errors: another Naml is alive, a file was rejected, no Vulkan / Metal adapter.
    #[cfg(feature = "gpu")]
    pub fn new_gpu(gpu_core: &[u8], front: &[u8], opts: crate::gpu::GpuOptions) -> Result<Naml, String> {
        if BUSY.swap(true, Ordering::AcqRel) {
            return Err("fastconformer: one Naml at a time (the core's state is per process)".into());
        }
        let r = (|| {
            let f = Buf::copy(&unpack_compact(front).map_err(|e| format!("fastconformer: front-end file rejected ({e})"))?);
            let rf = unsafe { fe_init(f.p) };
            if rf != 0 {
                return Err(format!("fastconformer: front-end file rejected ({rf})"));
            }
            let g = crate::gpu::S8Gpu::new(gpu_core, opts)?;
            unsafe { super::fe::set_int8(if FRONT_INT8.load(Ordering::Acquire) { Some(best_mode()) } else { None }) };
            let k = g.classes;
            Ok(Naml { _core: Buf::copy(&[0u8; 16]), _front: f, mode: MODE_GPU, k, buf: Vec::new(), start: 0, total: 0, done: 0, rows: 0, gpu: Some((Box::new(g), vec![0.0; 6 * 512])) })
        })();
        if r.is_err() {
            unsafe { clear() };
            BUSY.store(false, Ordering::Release);
        }
        r
    }

    /// The GPU adapter in use ("name (backend, type)"), for a Naml made by new_gpu.
    #[cfg(feature = "gpu")]
    pub fn gpu_adapter(&self) -> Option<String> {
        self.gpu.as_ref().map(|(g, _)| format!("{}{}", g.adapter, if g.f16 { ", f16" } else { "" }))
    }

    /// `core`: a core weight file (s8l10_P8_core_tern.bin), `front`: the front end's (s8l10_fe_C4R2_cpu.bin), compact or not;
    /// `layers`, `head_out`: the core's (P8: 8, 180; TERNARY_CORES); `mode`: a kernel id (0 r8, 6 r8mm, 4 r16, 1 i16, 2 f32) or None for best_mode()
    /// after its known-answer check against i16 (verify_mode; i16 if it differs). Errors: another Naml is alive, or a file was rejected.
    pub fn new(core: &[u8], front: &[u8], layers: usize, head_out: usize, mode: Option<i32>) -> Result<Naml, String> {
        if BUSY.swap(true, Ordering::AcqRel) {
            return Err("fastconformer: one Naml at a time (the core's state is per process)".into());
        }
        let r = (|| {
            let c = Buf::copy(&unpack_compact(core).map_err(|e| format!("fastconformer: weight file rejected ({e})"))?);
            let f = Buf::copy(&unpack_compact(front).map_err(|e| format!("fastconformer: front-end file rejected ({e})"))?);
            let rc = unsafe { core_init(c.p, layers, head_out) };
            if rc != 0 {
                return Err(format!("fastconformer: weight file rejected ({rc})"));
            }
            let rf = unsafe { fe_init(f.p) };
            if rf != 0 {
                return Err(format!("fastconformer: front-end file rejected ({rf})"));
            }
            let mode = mode.unwrap_or_else(|| unsafe { verify_mode(best_mode(), head_out) });
            #[cfg(target_arch = "aarch64")]
            if mode == 6 && !std::arch::is_aarch64_feature_detected!("i8mm") {
                return Err("fastconformer: mode 6 (r8mm) needs i8mm".into());
            }
            #[cfg(target_arch = "aarch64")]
            if mode == 7 && !crate::sme::available() {
                return Err("fastconformer: mode 7 (sme) needs SME".into());
            }
            #[cfg(not(target_arch = "aarch64"))]
            if mode == 7 {
                return Err("fastconformer: mode 7 (sme) is aarch64 only".into());
            }
            // SME (newest kernel, its SME2 path checked on hardware only): an explicit mode 7 gets the known-answer check too (i16 if it differs)
            let mode = if mode == 7 { unsafe { verify_mode(7, head_out) } } else { mode };
            unsafe { super::fe::set_int8(if FRONT_INT8.load(Ordering::Acquire) && mode != 2 { Some(mode) } else { None }) };
            Ok(Naml { _core: c, _front: f, mode, k: head_out / 2, buf: Vec::new(), start: 0, total: 0, done: 0, rows: 0, #[cfg(feature = "gpu")] gpu: None })
        })();
        if r.is_err() {
            unsafe { clear() };
            BUSY.store(false, Ordering::Release);
        }
        r
    }

    /// Classes per row (the head's K: P8 90).
    pub fn k(&self) -> usize {
        self.k
    }
    /// The kernel in use (0 r8, 6 r8mm, 4 r16, 1 i16, 2 f32).
    pub fn mode(&self) -> i32 {
        self.mode
    }
    /// Rows emitted so far (40 ms each).
    pub fn frames(&self) -> i64 {
        self.rows
    }

    /// A new recitation: the audio window, the step cursor, every cache of the core and the front end.
    pub fn reset(&mut self) {
        self.buf.clear();
        self.start = 0;
        self.total = 0;
        self.done = 0;
        self.rows = 0;
        #[cfg(feature = "gpu")]
        if let Some((g, _)) = self.gpu.as_mut() {
            g.reset();
            super::fe::fe_reset();
            return;
        }
        core_reset();
    }

    /// 16 kHz samples in [-1, 1]; appends the rows of every step they complete to `out` ([n][k], 8 per step); returns n.
    pub fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) -> usize {
        self.buf.extend_from_slice(samples);
        self.total += samples.len();
        self.run(false, out)
    }

    /// End of the stream: tail steps (zeros past the end) until every frame of the audio, a partial one too, has its rows; appends
    /// them; returns how many.
    pub fn flush(&mut self, out: &mut Vec<f32>) -> usize {
        self.run(true, out)
    }

    fn run(&mut self, flush: bool, out: &mut Vec<f32>) -> usize {
        let before = self.rows;
        loop {
            let full = self.total >= (self.done + C + R + M) * F;
            let tail = self.total.div_ceil(F).saturating_sub(self.done);
            if !full && !(flush && tail >= 1) {
                break;
            }
            let keep = 2 * if full { C } else { C.min(tail) };
            self.step(keep, out);
            self.done += C;
            // keep M frames before the next window
            let from = self.done.saturating_sub(M) * F;
            if from > self.start {
                self.buf.drain(..(from - self.start).min(self.buf.len()));
                self.start = from;
            }
            if !full && tail <= C {
                break;
            }
        }
        (self.rows - before) as usize
    }

    /// One core call for frames [done, done + C + R): the window is M frames before and after (zeros outside the audio); appends its
    /// first `keep` rows.
    fn step(&mut self, keep: usize, out: &mut Vec<f32>) {
        unsafe {
            let win = core::slice::from_raw_parts_mut(fe_wav(), WIN);
            win.fill(0.0);
            let from = self.done as i64 * F as i64 - (M * F) as i64;
            let (lo, hi) = ((from.max(self.start as i64)) as usize, ((from + WIN as i64).min(self.total as i64)) as usize);
            if hi > lo {
                win[(lo as i64 - from) as usize..(hi as i64 - from) as usize].copy_from_slice(&self.buf[lo - self.start..hi - self.start]);
            }
            #[cfg(target_arch = "aarch64")]
            super::fe::SME_F32.store(self.mode == 7, core::sync::atomic::Ordering::Relaxed);
            #[cfg(feature = "gpu")]
            if let Some((g, frames)) = self.gpu.as_mut() {
                fe_run(frames.as_mut_ptr());
                let n = out.len();
                out.resize(n + 8 * self.k, 0.0);
                if let Err(e) = g.step(frames, self.done.min(L), &mut out[n..]) {
                    panic!("{e}"); // the C API catches it and poisons the handle
                }
                out.truncate(n + keep * self.k);
                self.rows += keep as i64;
                return;
            }
            fe_run(core_frames());
            let trace = TRACE_ON.load(core::sync::atomic::Ordering::Relaxed);
            let frames = if trace { core::slice::from_raw_parts(core_frames(), 6 * 512).to_vec() } else { Vec::new() };
            core_step(self.done.min(L), self.mode);
            if trace {
                let lp = core::slice::from_raw_parts(core_logprobs(), 8 * self.k).to_vec();
                TRACE.lock().unwrap_or_else(|e| e.into_inner()).push((frames, self.done.min(L), lp));
            }
            out.extend_from_slice(core::slice::from_raw_parts(core_logprobs(), keep * self.k));
        }
        self.rows += keep as i64;
    }
}

/// Drop the model (its state points into the weight bytes about to be freed).
unsafe fn clear() {
    super::fe::clear();
    super::fastconformer::clear();
}

impl Drop for Naml {
    fn drop(&mut self) {
        #[cfg(target_arch = "aarch64")]
        crate::sme::forget_all();
        unsafe { clear() };
        BUSY.store(false, Ordering::Release);
    }
}
