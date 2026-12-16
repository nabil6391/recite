//! The VAD as a native library (phones, desktop): the same module as the web's firered_vad_*.wasm, its `fr_*` functions called as plain
//! Rust (they are `no_mangle` only in the standalone wasm build). The core keeps one model in static state (as one wasm instance does), so
//! one `Vad` at a time per process. Kernels as on the web: r8 (int8 activations x 2-bit codes, the CPU's 8-bit dot product: aarch64 with
//! dotprod, as in the tz / s8 listeners) or i16 (plain NEON / portable lanes); `None` = the automatic choice (r8 where the CPU has it).
//! A C ABI for it would wrap these four calls like recite_zipformer_* in ffi.rs (new / process / reset / free); the mobile engines (Tilawa,
//! Naml Tajweed) do not use the VAD, only the web's FastConformer letter engines, so none exists yet.
use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

static BUSY: AtomicBool = AtomicBool::new(false);

/// The ternary kernel of the loaded weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    R8,
    I16,
}

pub struct Vad {
    kernel: Kernel,
}

impl Vad {
    /// `weights`: an FRV1 (fp16 / f32) or FRV2 (ternary) file (fireredvad_stream_{fp16,tern}.bin). Errors: another Vad is alive, or the
    /// file is rejected.
    pub fn new(weights: &[u8], kernel: Option<Kernel>) -> Result<Vad, String> {
        if BUSY.swap(true, Ordering::AcqRel) {
            return Err("firered: one Vad at a time (the core's state is per process)".into());
        }
        let p = alloc(weights.len());
        let rc = unsafe {
            core::ptr::copy_nonoverlapping(weights.as_ptr(), p, weights.len());
            fr_set_kernel(match kernel { Some(Kernel::R8) => K_R8, Some(Kernel::I16) => K_I16, None => -1 });
            let rc = fr_init(p, weights.len());
            dealloc(p, weights.len());
            rc
        };
        if rc != 0 {
            BUSY.store(false, Ordering::Release);
            return Err("firered: weight file rejected".into());
        }
        let kernel = if unsafe { fr_kernel() } == K_R8 { Kernel::R8 } else { Kernel::I16 };
        Ok(Vad { kernel })
    }

    pub fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// A new stream: no pending samples, empty memories.
    pub fn reset(&mut self) {
        unsafe { fr_reset() }
    }

    /// The next samples (scaled by `scale`: 32768 for [-1, 1) audio): appends the raw speech probability of every frame they complete to
    /// `probs` and, when `feats` is given, the frames' CMVN'd features [frames][80]. Returns the frame count.
    pub fn process(&mut self, samples: &[f32], scale: f32, probs: &mut Vec<f32>, feats: Option<&mut Vec<f32>>) -> usize {
        let room = samples.len() / FS + 3;
        let (p0, f0) = (probs.len(), feats.as_ref().map_or(0, |f| f.len()));
        probs.resize(p0 + room, 0.0);
        let mut ft = feats;
        if let Some(f) = ft.as_mut() {
            f.resize(f0 + room * NB, 0.0);
        }
        let n = unsafe {
            let fp = ft.as_mut().map_or(core::ptr::null_mut(), |f| f.as_mut_ptr().add(f0));
            fr_process(samples.as_ptr(), samples.len(), scale, probs.as_mut_ptr().add(p0), fp)
        };
        let n = n.max(0) as usize;
        probs.truncate(p0 + n);
        if let Some(f) = ft {
            f.truncate(f0 + n * NB);
        }
        n
    }
}

impl Drop for Vad {
    fn drop(&mut self) {
        unsafe { S = None };
        BUSY.store(false, Ordering::Release);
    }
}
