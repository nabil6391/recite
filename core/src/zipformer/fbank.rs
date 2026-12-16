//! Kaldi-style fbank, as `torchaudio.compliance.kaldi.fbank(num_mel_bins=80, dither=0, energy_floor=1e-10, high_freq=-400)` on float
//! samples in [-1, 1] (the student's training features): 25 ms povey window, 10 ms shift, snip_edges, per-frame DC removal,
//! pre-emphasis 0.97, 512-point FFT, 80 triangular mels (20 Hz .. 7600 Hz), log of the power floored at f32 epsilon. A port of
//! Tilawa's src/runtime/fbank.ts (@tilawa/core 1.0.0-rc.0, MIT: packages/recite-sdk/src/core/models/tilawa/LICENSE; the SDK's JS copy was removed 2026-11-28) in f64 with the same operation order (radix-2 FFT, twiddles by k * stride), so a frame differs from it only
//! where cos / sin / pow / ln round differently in the last f64 bit (well below the f32 of the stored frame).
//!
//! The butterflies run two at a time in f64x2 (the same operations per lane, so the same bits as the scalar form).
//!
//! The module keeps the stream: pending samples, the frames (80 f32 each), and the window cursor of tilawaAsr.ts (windows of 45 frames
//! advancing 32; at the end, frames of the manifest's padValue until the last window is full).
use crate::simd::*;
use crate::mathf::Mathf;

const SR: f64 = 16000.0;
const WIN: usize = 400;
const HOP: usize = 160;
const NFFT: usize = 512;
pub const MELS: usize = 80;
const EPS: f64 = 1.1920928955078125e-7;
const HIGH_FREQ: f64 = SR / 2.0 - 400.0;
const WINDOW: usize = 45;
const SHIFT: usize = 32;

fn mel(hz: f64) -> f64 {
    1127.0 * (1.0 + hz / 700.0).ln_()
}

pub struct Fbank {
    povey: Vec<f64>,
    /// per stage (len = 2, 4, .. 512): the twiddles cos / sin(-2 pi k / len), k < len / 2, contiguous: [len / 2 - 1 ..][k]
    cos: Vec<f64>,
    sin: Vec<f64>,
    rev: Vec<u16>,
    bank: Vec<(usize, Vec<f64>)>, // first bin, weights
    re: Vec<f64>,
    im: Vec<f64>,
    pending: Vec<f32>,
    /// frames from index `base` on, [n][MELS]
    frames: Vec<f32>,
    base: usize,
    /// frames produced so far (pads included)
    pub count: usize,
    /// first frame of the next window
    pub cursor: usize,
}

impl Fbank {
    pub fn new() -> Fbank {
        let povey = (0..WIN).map(|i| (0.5 - 0.5 * (2.0 * core::f64::consts::PI * i as f64 / (WIN - 1) as f64).cos_()).powf_(0.85)).collect();
        // the same values fbank.ts indexes as cos[k * stride] of its 256-entry table (stride = NFFT / len)
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        let mut len = 2;
        while len <= NFFT {
            for k in 0..len / 2 {
                let kk = k * (NFFT / len);
                cos.push((-2.0 * core::f64::consts::PI * kk as f64 / NFFT as f64).cos_());
                sin.push((-2.0 * core::f64::consts::PI * kk as f64 / NFFT as f64).sin_());
            }
            len <<= 1;
        }
        let rev = (0..NFFT as u32).map(|i| (i.reverse_bits() >> (32 - 9)) as u16).collect();
        let (lo, hi) = (mel(20.0), mel(HIGH_FREQ));
        let step = (hi - lo) / (MELS + 1) as f64;
        let bank = (0..MELS)
            .map(|m| {
                let (l, c, r) = (lo + m as f64 * step, lo + (m + 1) as f64 * step, lo + (m + 2) as f64 * step);
                let mut start = 0;
                let mut weights = Vec::new();
                for k in 0..NFFT / 2 {
                    let f = mel(k as f64 * SR / NFFT as f64);
                    let v = ((f - l) / (c - l)).min((r - f) / (r - c));
                    if v > 0.0 {
                        if weights.is_empty() {
                            start = k;
                        }
                        weights.push(v);
                    }
                }
                (start, weights)
            })
            .collect();
        Fbank { povey, cos, sin, rev, bank, re: vec![0.0; NFFT], im: vec![0.0; NFFT], pending: Vec::new(), frames: Vec::new(), base: 0, count: 0, cursor: 0 }
    }

    pub fn reset(&mut self) {
        self.pending.clear();
        self.frames.clear();
        self.base = 0;
        self.count = 0;
        self.cursor = 0;
    }

    fn fft(&mut self) {
        let (re, im) = (self.re.as_mut_ptr(), self.im.as_mut_ptr());
        for i in 0..NFFT {
            let j = self.rev[i] as usize;
            if i < j {
                self.re.swap(i, j);
                self.im.swap(i, j);
            }
        }
        unsafe {
            // len = 2: the twiddle is 1, the butterfly a sum and a difference
            let mut i = 0;
            while i < NFFT {
                let (ra, rb, ia, ib) = (*re.add(i), *re.add(i + 1), *im.add(i), *im.add(i + 1));
                *re.add(i + 1) = ra - rb;
                *im.add(i + 1) = ia - ib;
                *re.add(i) = ra + rb;
                *im.add(i) = ia + ib;
                i += 2;
            }
            let mut len = 4;
            let mut tw = 1; // the stage's twiddles start at len / 2 - 1
            while len <= NFFT {
                let half = len / 2;
                let (tc, ts) = (self.cos.as_ptr().add(tw), self.sin.as_ptr().add(tw));
                let mut i = 0;
                while i < NFFT {
                    let mut k = 0;
                    while k < half {
                        let (wr, wi) = (v128_load(tc.add(k) as *const v128), v128_load(ts.add(k) as *const v128));
                        let (a, b) = (i + k, i + k + half);
                        let (ra, ia) = (v128_load(re.add(a) as *const v128), v128_load(im.add(a) as *const v128));
                        let (rb, ib) = (v128_load(re.add(b) as *const v128), v128_load(im.add(b) as *const v128));
                        let xr = f64x2_sub(f64x2_mul(rb, wr), f64x2_mul(ib, wi));
                        let xi = f64x2_add(f64x2_mul(rb, wi), f64x2_mul(ib, wr));
                        v128_store(re.add(b) as *mut v128, f64x2_sub(ra, xr));
                        v128_store(im.add(b) as *mut v128, f64x2_sub(ia, xi));
                        v128_store(re.add(a) as *mut v128, f64x2_add(ra, xr));
                        v128_store(im.add(a) as *mut v128, f64x2_add(ia, xi));
                        k += 2;
                    }
                    i += len;
                }
                tw += half;
                len <<= 1;
            }
        }
    }

    /// 16 kHz samples in; every newly complete frame is appended. Returns the frame count so far.
    pub fn push(&mut self, samples: &[f32]) -> usize {
        self.pending.extend_from_slice(samples);
        let mut off = 0;
        while off + WIN <= self.pending.len() {
            let buf = &self.pending[off..off + WIN];
            let mut mean = 0.0f64;
            for &v in buf {
                mean += v as f64;
            }
            mean /= WIN as f64;
            for i in (0..WIN).rev() {
                let x = buf[i] as f64 - mean;
                let prev = if i > 0 { buf[i - 1] as f64 - mean } else { x };
                self.re[i] = (x - 0.97 * prev) * self.povey[i];
            }
            for v in &mut self.re[WIN..] {
                *v = 0.0;
            }
            self.im.fill(0.0);
            self.fft();
            for m in 0..MELS {
                let (start, weights) = &self.bank[m];
                let mut e = 0.0f64;
                for (j, w) in weights.iter().enumerate() {
                    let k = start + j;
                    e += w * (self.re[k] * self.re[k] + self.im[k] * self.im[k]);
                }
                self.frames.push(e.max(EPS).ln_() as f32);
            }
            self.count += 1;
            off += HOP;
        }
        self.pending.drain(..off);
        self.compact();
        self.count
    }

    /// Frames of `value` until the next window is full (the end of a stream, as tilawaAsr.ts finish()). Returns how many were added.
    pub fn pad(&mut self, value: f32) -> usize {
        let have = self.count - self.cursor;
        let n = WINDOW.saturating_sub(have);
        self.frames.extend(core::iter::repeat_n(value, n * MELS));
        self.count += n;
        n
    }

    /// The next window of 45 frames into `out` and the cursor on by 32, if it is complete.
    pub fn window(&mut self, out: &mut [f32]) -> bool {
        if self.count < self.cursor + WINDOW {
            return false;
        }
        let o = (self.cursor - self.base) * MELS;
        out[..WINDOW * MELS].copy_from_slice(&self.frames[o..o + WINDOW * MELS]);
        self.cursor += SHIFT;
        self.compact();
        true
    }

    fn compact(&mut self) {
        let done = self.cursor - self.base;
        if done >= 4 * WINDOW {
            self.frames.drain(..done * MELS);
            self.base = self.cursor;
        }
    }
}
