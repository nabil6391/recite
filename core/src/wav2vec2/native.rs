//! The wav2vec2 core as a native library (desktop, server; phones only if they can hold it: ~320 MB of weights + ~150 MB of scratch for a
//! 20 s block). Production's blocking (Qalign's transcriber, qalign-lp-w2v): fixed 20 s blocks of the stream, each run on its own (the
//! model normalises each block), every row kept; at the end the remaining samples as one block, zero-padded to 1 s when shorter. Rows are
//! the log-softmax of the letters CTC [n][39] (20 ms each). Greedy CTC and the aligner are the caller's. Unlike the other cores the model
//! is an owned value (no static state): any number of listeners, each with its own threads.
use super::{frames_for, Model, BLOCK, MIN_BLOCK};

/// 16-byte aligned copy of the weight file the model points into.
struct Buf {
    p: *mut u8,
    n: usize,
}
impl Buf {
    fn copy(b: &[u8]) -> Buf {
        let p = super::alloc(b.len());
        assert!(!p.is_null(), "wav2vec2: alloc failed");
        unsafe { core::ptr::copy_nonoverlapping(b.as_ptr(), p, b.len()) };
        Buf { p, n: b.len() }
    }
}
impl Drop for Buf {
    fn drop(&mut self) {
        unsafe { super::dealloc(self.p, self.n) }
    }
}

/// The int8 kernel the CPU runs fastest (as zipformer / fastconformer: r8mm with i8mm, r8 with dotprod, r16 on x86 SSE).
pub fn best_mode() -> i32 {
    crate::zipformer::native::best_mode()
}

pub struct Listener {
    // dropped before the weights it points into (fields drop in order)
    model: Model,
    _weights: Buf,
    pending: Vec<f32>,
    frames: i64,
}

impl Listener {
    /// `weights`: a W2V1 file (export-wav2vec2.py; copied); `mode`: a kernel id (0 r8, 6 r8mm, 4 r16, 1 i16; 2 f32 with an f32 file) or
    /// None for best_mode() after its known-answer check against i16 (i16 if it differs); `threads`: 0 = min(cores, 4).
    pub fn new(weights: &[u8], mode: Option<i32>, threads: usize) -> Result<Listener, String> {
        let w = Buf::copy(weights);
        let want = mode.unwrap_or_else(best_mode);
        let mut model = unsafe { Model::new(w.p, w.n, want)? };
        if mode.is_none() && !unsafe { model.kernel_agrees(want) } {
            model.set_mode(1);
        }
        let n = if threads == 0 { std::thread::available_parallelism().map_or(1, |n| n.get()).min(4) } else { threads };
        model.set_threads(n);
        Ok(Listener { model, _weights: w, pending: Vec::new(), frames: 0 })
    }

    /// Activation scales per (row, 128 inputs) (the default) or per row (Model::set_act_block).
    pub fn set_act_block(&mut self, on: bool) {
        self.model.set_act_block(on);
    }

    pub fn set_threads(&mut self, n: usize) {
        self.model.set_threads(n);
    }

    /// Classes per row of the selected head (letters: 39).
    pub fn k(&self) -> usize {
        self.model.k()
    }

    /// Select the output head ("letters", "bpe", "fplus", "qps" as the file carries them); false if absent. Call between recordings.
    pub fn set_head(&mut self, name: &str) -> bool {
        self.model.set_head(name)
    }

    /// The heads the file carries.
    pub fn head_names(&self) -> Vec<String> {
        self.model.heads().iter().map(|h| h.name.clone()).collect()
    }

    pub fn mode(&self) -> i32 {
        self.model.mode()
    }

    /// Rows (20 ms each) emitted since the last reset.
    pub fn frames(&self) -> i64 {
        self.frames
    }

    pub fn reset(&mut self) {
        self.pending.clear();
        self.frames = 0;
    }

    /// One block on its own (no stream): log-probs [frames][k].
    pub fn run_block(&mut self, wav: &[f32]) -> &[f32] {
        let n = unsafe { self.model.run(wav) };
        &self.model.out[..n * self.model.k()]
    }

    /// Frames for a block of `n` samples.
    pub fn frames_for(&self, n: usize) -> usize {
        frames_for(&self.model.cfg, n)
    }

    /// Samples in: every full 20 s block they complete is run; its rows appended to `out`. Returns the rows added.
    pub fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) -> usize {
        self.pending.extend_from_slice(samples);
        let mut rows = 0;
        while self.pending.len() >= BLOCK {
            let n = unsafe { self.model.run(&self.pending[..BLOCK]) };
            out.extend_from_slice(&self.model.out[..n * self.model.k()]);
            self.pending.drain(..BLOCK);
            rows += n;
        }
        self.frames += rows as i64;
        rows
    }

    /// End of the stream: the remaining samples as one block (zero-padded to 1 s when shorter, as production).
    pub fn flush(&mut self, out: &mut Vec<f32>) -> usize {
        if self.pending.is_empty() {
            return 0;
        }
        if self.pending.len() < MIN_BLOCK {
            self.pending.resize(MIN_BLOCK, 0.0);
        }
        let n = unsafe { self.model.run(&self.pending) };
        out.extend_from_slice(&self.model.out[..n * self.model.k()]);
        self.pending.clear();
        self.frames += n as i64;
        n
    }
}
