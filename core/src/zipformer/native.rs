//! The core as a native library (phones, desktop): the same window loop as the SDK's tzSource (packages/recite-sdk/src/core/models/tilawa/
//! tilawaRunner.ts): Kaldi fbank in the core, windows of 45 frames advancing 32 with the encoder states carried, every output row kept
//! (8 per window, 40 ms each); at the end, windows of `pad_value` frames until every frame of the audio has its rows. The rows are the CTC
//! log-probs [n][vocab] or, with a head, the head's [n][head_k] (our P8x2 phoneme heads). Greedy CTC and the tracker are the caller's
//! (recite-core). The core keeps one model in static state (as one wasm instance does), so one Listener at a time per process.
use super::*;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

static BUSY: AtomicBool = AtomicBool::new(false);
/// Cached result of `verify_mode(best_mode())` for this process (-1 = not yet verified).
static VERIFIED_MODE: AtomicI32 = AtomicI32::new(-1);

/// Nudge the worker thread's priority on Android/Linux so the scheduler prefers
/// big cores (e.g. Cortex-A75 over Cortex-A55) for real-time audio inference.
#[cfg(target_os = "android")]
fn boost_worker_thread_priority() {
    extern "C" {
        fn setpriority(which: i32, who: u32, prio: i32) -> i32;
    }
    const PRIO_PROCESS: i32 = 0;
    const THREAD_PRIORITY_AUDIO_BOOST: i32 = -10;
    unsafe {
        let _ = setpriority(PRIO_PROCESS, 0, THREAD_PRIORITY_AUDIO_BOOST);
    }
}

#[cfg(not(target_os = "android"))]
fn boost_worker_thread_priority() {}

/// The kernel the CPU runs fastest, all with the same numbers: on aarch64 r8mm (mode 6, smmla) where the CPU has the 8-bit matrix
/// multiply (ARMv8.6 i8mm: Apple M2+, recent phones), else r8 (mode 0, sdot) with the 8-bit dot product (ARMv8.2 dotprod: most phones
/// since 2018, all Apple Silicon), else r16 (mode 4, plain NEON); on x86_64 SSE (x86-64-v3) r16, 10-15% faster than r8 there (pmaddubsw + pmaddwd vs one pmaddwd, as in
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

/// `mode` if one fixed window through it gives bit for bit the i16 kernel's log-probs (mode 1, the integer reference), else 1: r8, r8mm
/// and r16 compute the same integer sums as i16, so a difference means the CPU's 8-bit dot path is not what we tested (as the SDK's wasmUtil
/// verifyKernel on the web). Modes 1 and 2 are returned as they are. Leaves the core reset. Call with the weights loaded.
unsafe fn verify_mode(mode: i32) -> i32 {
    if mode != 0 && mode != 4 && mode != 6 && mode != 7 {
        return mode;
    }
    let run = |m: i32| -> Vec<u32> {
        tz_reset();
        let x = tz_input();
        let mut s: u32 = 12345;
        for i in 0..45 * 80 {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            *x.add(i) = ((s as f32) / 4294967296.0 - 0.5) * 8.0;
        }
        tz_step(m);
        core::slice::from_raw_parts(tz_logprobs(), 8 * tz_vocab()).iter().map(|v| v.to_bits()).collect()
    };
    let ok = run(mode) == run(1);
    tz_reset();
    if ok { mode } else { 1 }
}

/// Output rows for `frames` fbank frames (the encoder's subsampling); negative below 7 frames, as tilawaRunner.ts outputsFor.
fn outputs_for(frames: i64) -> i64 {
    ((frames - 7).div_euclid(2) + 1).div_euclid(2)
}

/// 16-byte aligned bytes the core may point into for as long as the model is loaded (as the wasm alloc).
struct Buf {
    p: *mut u8,
    n: usize,
}
impl Buf {
    fn copy(b: &[u8]) -> Buf {
        let p = alloc(b.len());
        assert!(!p.is_null(), "zipformer: alloc failed");
        unsafe { core::ptr::copy_nonoverlapping(b.as_ptr(), p, b.len()) };
        Buf { p, n: b.len() }
    }
}
impl Drop for Buf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.p, std::alloc::Layout::from_size_align(self.n.max(16), 16).unwrap()) }
    }
}

fn err_text(rc: i32) -> String {
    let msg = unsafe {
        let e = &*core::ptr::addr_of!(ERR);
        let n = e.iter().position(|&c| c == 0).unwrap_or(e.len());
        String::from_utf8_lossy(&e[..n]).into_owned()
    };
    if rc == 3 && !msg.is_empty() { format!("{rc}: {msg}") } else { rc.to_string() }
}

pub struct Listener {
    // dropped after the core state is cleared (Drop below): the core points into them
    _weights: Buf,
    _head: Option<Buf>,
    mode: i32,
    head: bool,
    k: usize,
    pad_value: f32,
    fbank_frames: i64,
    out_frames: i64,
    /// the encoder on the GPU (new_gpu): the front end stays on the CPU in `mode`
    #[cfg(feature = "gpu")]
    gpu: Option<Box<crate::gpu::PlanGpu>>,
}

/// The mode Listener::mode() reports when the encoder runs on the GPU (new_gpu).
pub const MODE_GPU: i32 = 10;

impl Listener {
    /// `weights`: a tz weight file (tilawa_v2_lite_tern_tz.bin ...); `head`: a head file (tilawa_v2_lite_{i1,final}_P8x2_head.bin) whose rows
    /// replace the CTC log-probs; `mode`: a kernel id (0 r8, 6 r8mm, 4 r16, 1 i16, 2 f32) or None for best_mode() after its known-answer check
    /// against i16 (verify_mode; i16 if it differs); `pad_value`: the manifest's
    /// fbank.padValue. Errors: another Listener is alive, or the core rejected a file (its code and the tensor it names).
    pub fn new(weights: &[u8], head: Option<&[u8]>, mode: Option<i32>, pad_value: f32) -> Result<Listener, String> {
        if BUSY.swap(true, Ordering::AcqRel) {
            return Err("zipformer: one Listener at a time (the core's state is per process)".into());
        }
        boost_worker_thread_priority();
        let r = (|| {
            let w = Buf::copy(weights);
            let rc = unsafe { tz_init(w.p, w.n) };
            if rc != 0 {
                return Err(format!("zipformer: weight file rejected ({})", err_text(rc)));
            }
            let h = match head {
                Some(hb) => {
                    let h = Buf::copy(hb);
                    let rc = unsafe { head::tz_head_init(h.p, h.n) };
                    if rc != 0 {
                        return Err(format!("zipformer: head file rejected ({})", err_text(rc)));
                    }
                    Some(h)
                }
                None => None,
            };
            let k = unsafe { if h.is_some() { head::tz_head_k() } else { tz_vocab() } };
            let mode = mode.unwrap_or_else(|| {
                let cached = VERIFIED_MODE.load(Ordering::Acquire);
                if cached >= 0 {
                    return cached;
                }
                let verified = unsafe { verify_mode(best_mode()) };
                VERIFIED_MODE.store(verified, Ordering::Release);
                verified
            });
            #[cfg(target_arch = "aarch64")]
            if mode == 6 && !std::arch::is_aarch64_feature_detected!("i8mm") {
                return Err("zipformer: mode 6 (r8mm) needs i8mm".into());
            }
            #[cfg(target_arch = "aarch64")]
            if mode == 7 && !crate::sme::available() {
                return Err("zipformer: mode 7 (sme) needs SME".into());
            }
            #[cfg(not(target_arch = "aarch64"))]
            if mode == 7 {
                return Err("zipformer: mode 7 (sme) is aarch64 only".into());
            }
            // SME (newest kernel, its SME2 path checked on hardware only): an explicit mode 7 gets the known-answer check too (i16 if it differs)
            let mode = if mode == 7 { unsafe { verify_mode(7) } } else { mode };
            Ok(Listener { _weights: w, _head: h, mode, head: head.is_some(), k, pad_value, fbank_frames: 0, out_frames: 0, #[cfg(feature = "gpu")] gpu: None })
        })();
        if r.is_err() {
            unsafe { clear() };
            BUSY.store(false, Ordering::Release);
        }
        r
    }

    /// The encoder (the Zipformer stacks + the CTC head) on the GPU (wgpu: Vulkan / Metal; ./gpu_plan.rs), the front end and a head on the
    /// CPU (the front end in `front_mode`, as `new`'s mode: None = the best kernel). mode() reports MODE_GPU. Not bit for bit the CPU
    /// kernels: the GPU runs mode 2's fp32 maths (~1e-4 from it).
    #[cfg(feature = "gpu")]
    pub fn new_gpu(weights: &[u8], head: Option<&[u8]>, front_mode: Option<i32>, pad_value: f32) -> Result<Listener, String> {
        let mut l = Listener::new(weights, head, front_mode, pad_value)?;
        let plan = unsafe { gpu_plan::build(ST.as_ref().unwrap()) };
        l.gpu = Some(Box::new(crate::gpu::PlanGpu::new(&plan)?));
        Ok(l)
    }
    /// The GPU's adapter ("name (backend, device type)") when the encoder runs there.
    #[cfg(feature = "gpu")]
    pub fn gpu_adapter(&self) -> Option<String> {
        self.gpu.as_ref().map(|g| g.adapter.clone())
    }

    /// Classes per row: the CTC vocab (blank included) or the head's K.
    pub fn k(&self) -> usize {
        self.k
    }
    /// The kernel in use (0 r8, 6 r8mm, 4 r16, 1 i16, 2 f32).
    pub fn mode(&self) -> i32 {
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() {
            return MODE_GPU;
        }
        self.mode
    }
    /// Rows emitted so far (40 ms each).
    pub fn frames(&self) -> i64 {
        self.out_frames
    }

    /// A new recitation: the fbank, the window cursor and every encoder cache.
    pub fn reset(&mut self) {
        self.fbank_frames = 0;
        self.out_frames = 0;
        unsafe { tz_reset() };
        #[cfg(feature = "gpu")]
        if let Some(g) = self.gpu.as_mut() {
            g.reset();
        }
    }

    /// 16 kHz samples in [-1, 1]; appends the rows of every window they complete to `out` ([n][k]); returns n.
    pub fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) -> usize {
        let before = self.out_frames;
        unsafe {
            if !samples.is_empty() {
                let p = tz_samples(samples.len());
                core::ptr::copy_nonoverlapping(samples.as_ptr(), p, samples.len());
                self.fbank_frames = tz_feed(samples.len()) as i64;
            }
            while tz_window() == 1 {
                self.emit(i64::MAX, out);
            }
        }
        (self.out_frames - before) as usize
    }

    /// End of the stream: windows of pad_value frames until every frame of the audio has its rows; appends them; returns how many.
    pub fn flush(&mut self, out: &mut Vec<f32>) -> usize {
        let before = self.out_frames;
        let total = outputs_for(self.fbank_frames);
        unsafe {
            while self.out_frames < total {
                tz_pad(self.pad_value);
                tz_window();
                self.emit(total - self.out_frames, out);
            }
        }
        (self.out_frames - before) as usize
    }

    /// Runs the loaded window and appends its first `keep` rows.
    unsafe fn emit(&mut self, keep: i64, out: &mut Vec<f32>) {
        #[cfg(feature = "gpu")]
        if let Some(g) = self.gpu.as_mut() {
            let emb = tz_front(self.mode);
            let s = ST.as_mut().unwrap();
            let input = core::slice::from_raw_parts(emb, CHUNK * s.fe.d0);
            let ti = head::tz_head_tap();
            let tap = if ti >= 0 { Some((ti as usize, &mut s.taps[ti as usize][..])) } else { None };
            if let Err(e) = g.step(input, tz_gpu_pad(), &mut s.lp, tap) {
                panic!("zipformer: {e}");
            }
        } else {
            tz_step(self.mode);
        }
        #[cfg(not(feature = "gpu"))]
        tz_step(self.mode);
        let (p, len) = if self.head {
            (head::tz_head(), head::tz_head_rows() * self.k)
        } else {
            (tz_logprobs(), 8 * self.k)
        };
        let n = keep.min((len / self.k) as i64).max(0) as usize;
        out.extend_from_slice(core::slice::from_raw_parts(p, n * self.k));
        self.out_frames += n as i64;
    }
}

/// Drop the model (its state points into the weight bytes about to be freed).
unsafe fn clear() {
    head::HD = None;
    ST = None;
}

impl Drop for Listener {
    fn drop(&mut self) {
        #[cfg(target_arch = "aarch64")]
        crate::sme::forget_all();
        unsafe { clear() };
        BUSY.store(false, Ordering::Release);
    }
}
