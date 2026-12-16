//! wav2vec2: the Quranalign service's letters model (wav2vec2_combined.onnx: HF Wav2Vec2ForCTC, the "stable layer norm" XLS-R / large-lv60
//! layout, ~315 M parameters, letters CTC K = 39, blank 38, 20 ms frames) on our own kernels, without ONNX Runtime.
//!
//! One call = one block of raw 16 kHz audio (production: fixed 20 s blocks, a tail under 1 s zero-padded to 1 s; ./native.rs and the SDK's
//! wav2vec2Runner.ts do the blocking) -> log-softmax of the logits [T][39], T = the feature extractor's frames (49 per second + ...). The
//! same maths as the ONNX graph, in its order:
//!  - normalisation over the block: (x - mean) / (std (unbiased) + 1e-7)
//!  - feature extractor: 7 convs (512 ch; kernels 10,3,3,3,3,2,2, strides 5,2,2,2,2,2,2), each + LayerNorm over channels + GELU (erf).
//!    Run in tiles of FT output frames through all seven (each tile recomputes its receptive field, 80 samples of overlap): the full
//!    20 s conv-0 output would be 131 MB; a tile's is 8 MB. Exact (the convs are local, the norms per frame).
//!  - feature projection: LayerNorm(512) -> Linear 512 -> 1024
//!  - positional conv: 1024 -> 1024, kernel 128, 16 groups, pad 64 (the last output dropped), GELU, added to the hidden states
//!  - 24 pre-LN layers: x += out(attn(LN1 x)); x += ff2(GELU(ff1(LN2 x))); 16 heads of 64, softmax(q k^T / 8) v, full attention
//!  - encoder LayerNorm, lm_head (fp32), log-softmax
//!
//! Kernels: every matrix (convs 1..6 as im2col GEMMs, the projection, the 16 positional-conv groups, q / k / v / out, ff1 / ff2) runs on
//! zipformer's 7-bit x int8 kernels (kern::w7lin: per-column 7-bit weights; int8 activations per (row, 128 inputs) by default, ./kernb.rs,
//! or per row as w7lin: set_act_block) in the cores' modes: 0 r8
//! (relaxed / sdot), 6 r8mm (aarch64 i8mm smmla), 4 r16 (x86 without VNNI), 1 i16 (SIMD128 only); all give the same integer sums, so the
//! same rows. Mode 2 (f32) runs every matrix in fp32 (kern::dense; needs an f32 weight file): the parity reference. Attention, the norms,
//! GELU, the conv-0 and lm_head stay fp32 in every mode. Weights: scripts/export-wav2vec2.py (--store q8: the 7-bit codes in the kernels'
//! layout, read in place; --store f32: fp32, packed to the same codes at load for the int8 modes).
//!
//! On x86_64 natively (x86-64-v3) modes 0 / 4 run the same sums on AVX2 (./avx2.rs: 256-bit pmaddubsw), the same rows.
//! Threads (native only): every GEMM is split by rows (each thread quantises its own rows: the same results for any thread count), the
//! attention by heads, the norms and GELU by rows. The web module is single-threaded.
//! Exports (module-wav2vec2, the web's wav2vec2_{relaxed,simd}.wasm): alloc, dealloc, w2v_init(base, len) -> 0 | error, w2v_err, w2v_vocab,
//! w2v_input(n) -> *f32 (room for n samples), w2v_run(n, kernel) -> frames, w2v_logprobs -> *f32 [frames][vocab], relaxed_dot_probe,
//! w2v_head_count / w2v_head_name(i) / w2v_set_head(i) (the output heads: letters, and bpe / fplus / qps when the file carries them).
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments, static_mut_refs)]
use crate::mathf::Mathf;
use crate::simd::*;
use crate::zipformer::kern::{dense, exp4, hsum, madd, pack_w7, w7lin_ref, Epi, QBuf, W7Ref, NO_EPI, W7};
use std::collections::HashMap;

#[cfg(not(target_arch = "wasm32"))]
pub mod native;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2;
mod kernb;

pub const SR: usize = 16000;
/// Production's block: 20 s; a shorter tail under MIN_BLOCK samples is zero-padded to it (Qalign transcriber / qalign-lp-w2v).
pub const BLOCK: usize = 20 * SR;
pub const MIN_BLOCK: usize = SR;
/// Feature-extractor tile: final frames per tile (64 frames = 1.28 s: conv-0 output 4111 x 512).
const FT: usize = 64;
const LN_EPS: f32 = 1e-5;

/// The model's shape, from the weight file's `config` tensor (export-wav2vec2.py CONFIG_KEYS + kernels + strides).
#[derive(Clone, Debug)]
pub struct Cfg {
    pub layers: usize,
    pub dim: usize,
    pub heads: usize,
    pub ff: usize,
    pub conv_dim: usize,
    pub pos_kernel: usize,
    pub pos_groups: usize,
    pub vocab: usize,
    pub kernels: [usize; 7],
    pub strides: [usize; 7],
}

/// Frames the feature extractor gives for `n` samples (0 below 400).
pub fn frames_for(cfg: &Cfg, n: usize) -> usize {
    let mut t = n;
    for i in 0..7 {
        if t < cfg.kernels[i] {
            return 0;
        }
        t = (t - cfg.kernels[i]) / cfg.strides[i] + 1;
    }
    t
}

struct Ten {
    kind: u8,
    dims: Vec<usize>,
    ptr: *const u8,
}

/// The W2V1 container (export-wav2vec2.py; TZC1's layout): name -> tensor, pointing into `base`.
unsafe fn parse(base: *const u8, len: usize) -> Result<HashMap<String, Ten>, String> {
    let bad = |w: &str| format!("wav2vec2: weight file {w}");
    if base.is_null() || len < 8 || core::slice::from_raw_parts(base, 4) != b"W2V1" {
        return Err(bad("is not W2V1"));
    }
    let rd = |o: usize, n: usize| -> Result<usize, String> {
        if o.checked_add(n).map_or(true, |e| e > len) {
            return Err(bad("is truncated"));
        }
        let mut v = 0usize;
        for i in 0..n {
            v |= (*base.add(o + i) as usize) << (8 * i);
        }
        Ok(v)
    };
    let count = rd(4, 4)?;
    let mut o = 8;
    let mut m = HashMap::new();
    for _ in 0..count {
        let l = rd(o, 2)?;
        o += 2;
        rd(o, l)?;
        let name = String::from_utf8_lossy(core::slice::from_raw_parts(base.add(o), l)).into_owned();
        o += l;
        let kind = rd(o, 1)? as u8;
        let nd = rd(o + 1, 1)?;
        o += 2;
        let mut dims = Vec::with_capacity(nd);
        for i in 0..nd {
            dims.push(rd(o + 4 * i, 4)?);
        }
        o += 4 * nd;
        let (off, bytes) = (rd(o, 4)?, rd(o + 4, 4)?);
        o += 8;
        if off.checked_add(bytes).map_or(true, |e| e > len) || off % 16 != 0 {
            return Err(bad(&format!("has a bad offset for {name}")));
        }
        let cnt = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or_else(|| bad("has bad dims"))?;
        let need = match kind {
            0 => cnt * 4,
            6 if nd == 2 => cnt + dims[1] * 4,
            7 if nd == 2 && dims[0] % 128 == 0 => cnt + dims[0] / 128 * dims[1] * 4,
            _ => return Err(bad(&format!("has an unknown kind {kind} ({name})"))),
        };
        if bytes < need {
            return Err(bad(&format!("is short for {name}")));
        }
        m.insert(name, Ten { kind, dims, ptr: base.add(off) });
    }
    Ok(m)
}

/// Whether the file stores its matrices fp32 (export-wav2vec2.py --store f32) rather than as 7-bit codes (q8).
pub unsafe fn file_is_f32(base: *const u8, len: usize) -> Result<bool, String> {
    let t = parse(base, len)?;
    t.get("fp.w").map(|x| x.kind == 0).ok_or_else(|| "wav2vec2: weight file has no fp.w".to_string())
}

/// A matrix W [K][N]: fp32 in place (f32 files), and / or the 7-bit codes (in place from q8 files, packed at load from f32 ones).
#[derive(Clone, Copy)]
struct Mat {
    k: usize,
    n: usize,
    f: *const f32,
    q: Option<W7Ref>,
    /// group scales [k / 128][n] (kind 7, store q8g; the block kernel only), else null
    gs: *const f32,
    /// the codes are of H W / 128 (export --rotate: blockdiag of the 128-point Hadamard H = +-1): the input is rotated first (x H)
    rot: bool,
}

struct Layer {
    ln1: (*const f32, *const f32),
    q: (Mat, *const f32),
    k: (Mat, *const f32),
    v: (Mat, *const f32),
    o: (Mat, *const f32),
    ln2: (*const f32, *const f32),
    ff1: (Mat, *const f32),
    ff2: (Mat, *const f32),
}

/// Pointers shared with the worker threads (the buffers outlive every scope; each thread writes disjoint rows / columns).
#[derive(Clone, Copy)]
struct Sp<T>(*mut T);
unsafe impl<T> Send for Sp<T> {}
unsafe impl<T> Sync for Sp<T> {}
impl<T> Sp<T> {
    #[inline(always)]
    fn p(self) -> *mut T {
        self.0
    }
}

/// Per-thread scratch: the activation quantisation and the attention of one head.
struct Th {
    q: QBuf,
    q_cap: (usize, usize),
    kt: Vec<f32>,
    s: Vec<f32>,
    /// rotated input rows (q8g files exported with --rotate)
    rx: Vec<f32>,
}
impl Th {
    fn new() -> Th {
        Th { q: QBuf::new(16, 4), q_cap: (16, 4), kt: Vec::new(), s: Vec::new(), rx: Vec::new() }
    }
    fn need_q(&mut self, rows: usize, k: usize) {
        if self.q_cap.0 < rows * k || self.q_cap.1 < rows {
            let cap = (self.q_cap.0.max(rows * k), self.q_cap.1.max(rows));
            self.q = QBuf::new(cap.0, cap.1);
            self.q_cap = cap;
        }
    }
}

fn grow(v: &mut Vec<f32>, n: usize) {
    if v.len() < n {
        v.resize(n, 0.0);
    }
}

#[inline(always)]
fn r4(n: usize) -> usize {
    (n + 3) & !3
}

#[derive(Clone)]
pub struct Head {
    pub name: String,
    pub k: usize,
    w: *const f32,
    b: *const f32,
    /// 0 = after the encoder LayerNorm; l > 0 = the output of layer l (1-based) through its own LayerNorm (the layers above it are not run)
    pub layer: usize,
    ln: (*const f32, *const f32),
}

pub struct Model {
    pub cfg: Cfg,
    mode: i32,
    threads: usize,
    /// input normalisation: (x - mean) / (std + 1e-7) with std over n - ddof (1: the Quranalign ONNX; 0: HF's feature extractor, xlsr3)
    norm_ddof: usize,
    /// int8 activations scaled per (row, 128 inputs) (./kernb.rs) instead of per row
    act_block: bool,
    fe0_w: *const f32,
    fe_b: [*const f32; 7],
    fe_ln: [(*const f32, *const f32); 7],
    fe_w: [Option<Mat>; 7],
    fp_ln: (*const f32, *const f32),
    fp: (Mat, *const f32),
    pos: Vec<Mat>,
    pos_b: *const f32,
    layers: Vec<Layer>,
    enc_ln: (*const f32, *const f32),
    /// output heads: [0] = the letters CTC ("letters", the model's own lm_head), then the extra CTC heads the file carries
    /// ("bpe", "fplus", "qps": head.<name>.w [d][k] + .b, optionally on layer head.<name>.layer with its LayerNorm head.<name>.ln.g / .b)
    heads: Vec<Head>,
    head: usize,
    /// 7-bit copies packed at load (f32 file, int8 mode)
    _packed: Vec<W7>,
    th: Vec<Th>,
    // activations
    wav: Vec<f32>,
    fa: Vec<f32>,
    fb: Vec<f32>,
    col: Vec<f32>,
    feat: Vec<f32>,
    h: Vec<f32>,
    hn: Vec<f32>,
    qb: Vec<f32>,
    kb: Vec<f32>,
    vb: Vec<f32>,
    ctx: Vec<f32>,
    big: Vec<f32>,
    tmp: Vec<f32>,
    pub out: Vec<f32>,
}

impl Model {
    /// `mode`: 0 r8, 6 r8mm (aarch64), 4 r16, 1 i16, 2 f32 (needs an f32 weight file). The weights must stay alive and unmoved while the
    /// Model lives (it points into them).
    pub unsafe fn new(base: *const u8, len: usize, mode: i32) -> Result<Model, String> {
        let t = parse(base, len)?;
        let miss = |n: &str| format!("wav2vec2: weight file has no {n}");
        let f = |n: &str, cnt: usize| -> Result<*const f32, String> {
            match t.get(n) {
                Some(x) if x.kind == 0 && x.dims.iter().product::<usize>() == cnt => Ok(x.ptr as *const f32),
                _ => Err(miss(n)),
            }
        };
        let c = f("config", 24)?;
        let cv = |i: usize| *c.add(i) as usize;
        if cv(0) != 1 || cv(6) != 7 {
            return Err("wav2vec2: unknown config version".into());
        }
        let mut kernels = [0; 7];
        let mut strides = [0; 7];
        for i in 0..7 {
            kernels[i] = cv(10 + i);
            strides[i] = cv(17 + i);
        }
        let cfg = Cfg { layers: cv(1), dim: cv(2), heads: cv(3), ff: cv(4), conv_dim: cv(5), pos_kernel: cv(7), pos_groups: cv(8), vocab: cv(9), kernels, strides };
        let (d, cd) = (cfg.dim, cfg.conv_dim);
        if d % (16 * cfg.heads.max(1)) != 0 || d / cfg.heads != 64 || cd % 16 != 0 || cfg.ff % 16 != 0 || d % cfg.pos_groups != 0 || (d / cfg.pos_groups) % 8 != 0 || cfg.pos_kernel % 2 != 0 || cfg.vocab < 2 || kernels[0] != 10 {
            return Err(format!("wav2vec2: a config this core cannot run ({cfg:?})"));
        }
        let rot = matches!(t.get("rot128"), Some(x) if x.kind == 0);
        let mut packed = Vec::new();
        let mut mat = |n: &str, k: usize, nn: usize| -> Result<Mat, String> {
            match t.get(n) {
                Some(x) if x.dims == [k, nn] && x.kind == 6 => {
                    if mode == 2 {
                        return Err("wav2vec2: mode 2 (f32) needs an f32 weight file (export-wav2vec2.py --store f32)".into());
                    }
                    Ok(Mat { k, n: nn, f: core::ptr::null(), q: Some(W7Ref { codes: x.ptr, ws: x.ptr.add(k * nn) as *const f32, n: nn, k }), gs: core::ptr::null(), rot: false })
                }
                Some(x) if x.dims == [k, nn] && x.kind == 7 => {
                    if mode == 2 {
                        return Err("wav2vec2: mode 2 (f32) needs an f32 weight file (export-wav2vec2.py --store f32)".into());
                    }
                    let gs = x.ptr.add(k * nn) as *const f32;
                    // ws: the first group's scales (unused: a q8g matrix always runs the block kernel)
                    // rotated: every kind-7 matrix of a file with 'rot128' (export --rotate), or this one when the file marks it '<name>.rot'
                    // (a trained ternary / E8 student: its rotated transformer linears next to unrotated q8g front-end matrices, or the reverse)
                    let rot = rot || t.contains_key(&format!("{n}.rot"));
                    Ok(Mat { k, n: nn, f: core::ptr::null(), q: Some(W7Ref { codes: x.ptr, ws: gs, n: nn, k }), gs, rot })
                }
                Some(x) if x.dims == [k, nn] && x.kind == 0 => {
                    let fp = x.ptr as *const f32;
                    let q = if mode == 2 {
                        None
                    } else {
                        packed.push(pack_w7(fp, k, nn));
                        Some(packed.last().unwrap().view())
                    };
                    Ok(Mat { k, n: nn, f: fp, q, gs: core::ptr::null(), rot: false })
                }
                _ => Err(miss(n)),
            }
        };
        let mut fe_w = [None; 7];
        let mut fe_b = [core::ptr::null(); 7];
        let mut fe_ln = [(core::ptr::null(), core::ptr::null()); 7];
        for i in 0..7 {
            if i > 0 {
                fe_w[i] = Some(mat(&format!("fe.{i}.w"), kernels[i] * cd, cd)?);
            }
            fe_b[i] = f(&format!("fe.{i}.b"), cd)?;
            fe_ln[i] = (f(&format!("fe.{i}.g"), cd)?, f(&format!("fe.{i}.beta"), cd)?);
        }
        let fe0_w = f("fe.0.w", 10 * cd)?;
        let fp_ln = (f("fp.g", cd)?, f("fp.beta", cd)?);
        let fp = (mat("fp.w", cd, d)?, f("fp.b", d)?);
        let gd = d / cfg.pos_groups;
        let mut pos = Vec::new();
        for g in 0..cfg.pos_groups {
            pos.push(mat(&format!("pos.{g}.w"), cfg.pos_kernel * gd, gd)?);
        }
        let pos_b = f("pos.b", d)?;
        let mut layers = Vec::new();
        for l in 0..cfg.layers {
            let lin = |mat: &mut dyn FnMut(&str, usize, usize) -> Result<Mat, String>, n: &str, k: usize, nn: usize| -> Result<(Mat, *const f32), String> {
                Ok((mat(&format!("L{l}.{n}.w"), k, nn)?, f(&format!("L{l}.{n}.b"), nn)?))
            };
            layers.push(Layer {
                ln1: (f(&format!("L{l}.ln1.g"), d)?, f(&format!("L{l}.ln1.b"), d)?),
                q: lin(&mut mat, "q", d, d)?,
                k: lin(&mut mat, "k", d, d)?,
                v: lin(&mut mat, "v", d, d)?,
                o: lin(&mut mat, "out", d, d)?,
                ln2: (f(&format!("L{l}.ln2.g"), d)?, f(&format!("L{l}.ln2.b"), d)?),
                ff1: lin(&mut mat, "ff1", d, cfg.ff)?,
                ff2: lin(&mut mat, "ff2", cfg.ff, d)?,
            });
        }
        let norm_ddof = match t.get("norm.ddof") { Some(x) if x.kind == 0 => *(x.ptr as *const f32) as usize, _ => 1 };
        let enc_ln = (f("enc.g", d)?, f("enc.b", d)?);
        // heads: "letters" = head.w (the Quranalign model's lm_head) or head.letters.w; then whichever of the named heads the file carries
        // (xlsr3 exports: fplus = its lm_head, qps, taf; trained students: + letters / bpe). The first present is the default.
        let mut heads = Vec::new();
        if t.contains_key("head.w") {
            heads.push(Head { name: "letters".into(), k: cfg.vocab, w: f("head.w", d * cfg.vocab)?, b: f("head.b", cfg.vocab)?, layer: 0, ln: (core::ptr::null(), core::ptr::null()) });
        }
        for name in ["letters", "fplus", "qps", "bpe", "taf"] {
            if let Some(x) = t.get(&format!("head.{name}.w")) {
                if x.kind != 0 || x.dims.len() != 2 || x.dims[0] != d || x.dims[1] < 2 {
                    return Err(format!("wav2vec2: head.{name}.w must be f32 [{d}][k]"));
                }
                let k = x.dims[1];
                let layer = match t.get(&format!("head.{name}.layer")) { Some(l) if l.kind == 0 => *(l.ptr as *const f32) as usize, _ => 0 };
                if layer > cfg.layers {
                    return Err(format!("wav2vec2: head.{name} reads layer {layer} of {}", cfg.layers));
                }
                let ln = if layer > 0 { (f(&format!("head.{name}.ln.g"), d)?, f(&format!("head.{name}.ln.b"), d)?) } else { (core::ptr::null(), core::ptr::null()) };
                heads.push(Head { name: name.into(), k, w: x.ptr as *const f32, b: f(&format!("head.{name}.b"), k)?, layer, ln });
            }
        }
        if heads.is_empty() {
            return Err("wav2vec2: weight file has no output head (head.w or head.<name>.w)".into());
        }
        Ok(Model {
            cfg,
            mode,
            threads: 1,
            norm_ddof,
            act_block: true,
            fe0_w,
            fe_b,
            fe_ln,
            fe_w,
            fp_ln,
            fp,
            pos,
            pos_b,
            layers,
            enc_ln,
            heads,
            head: 0,
            _packed: packed,
            th: vec![Th::new()],
            wav: Vec::new(),
            fa: Vec::new(),
            fb: Vec::new(),
            col: Vec::new(),
            feat: Vec::new(),
            h: Vec::new(),
            hn: Vec::new(),
            qb: Vec::new(),
            kb: Vec::new(),
            vb: Vec::new(),
            ctx: Vec::new(),
            big: Vec::new(),
            tmp: Vec::new(),
            out: Vec::new(),
        })
    }

    pub fn mode(&self) -> i32 {
        self.mode
    }

    /// The output heads the file carries ("letters" first).
    pub fn heads(&self) -> Vec<&Head> {
        self.heads.iter().collect()
    }

    /// Select the output head by name; false if the file has none of that name.
    pub fn set_head(&mut self, name: &str) -> bool {
        match self.heads.iter().position(|h| h.name == name) {
            Some(i) => {
                self.head = i;
                true
            }
            None => false,
        }
    }

    /// Classes per output row of the selected head (letters: 39).
    pub fn k(&self) -> usize {
        self.heads[self.head].k
    }

    /// Switch kernel (not to / from f32 on a q8 file); the results of 0 / 1 / 4 / 6 are the same.
    pub fn set_mode(&mut self, mode: i32) -> bool {
        if (mode == 2) != (self.mode == 2) {
            return false;
        }
        self.mode = mode;
        true
    }

    /// Worker threads for the next runs (1 = none; native only, the wasm build always runs on one).
    pub fn set_threads(&mut self, n: usize) {
        self.threads = if cfg!(target_arch = "wasm32") { 1 } else { n.clamp(1, 64) };
        while self.th.len() < self.threads {
            self.th.push(Th::new());
        }
    }

    /// Activation scales per (row, 128 inputs) (true, the default) or per row (false: zipformer's w7lin as it is). Different rows.
    pub fn set_act_block(&mut self, on: bool) {
        self.act_block = on;
    }

    pub fn act_block(&self) -> bool {
        self.act_block
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Run `f(thread, lo, hi)` over [0, n) in `threads` contiguous parts, each a multiple of `align` (but the last).
    fn par(&mut self, n: usize, align: usize, f: impl Fn(&mut Th, usize, usize) + Sync) {
        let nt = self.threads.min(n.div_ceil(align)).max(1);
        if nt == 1 {
            f(&mut self.th[0], 0, n);
            return;
        }
        let per = n.div_ceil(nt).div_ceil(align) * align;
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::scope(|s| {
            let f = &f;
            let mut rest = &mut self.th[..];
            let mut lo = 0;
            let mut first = None;
            while lo < n {
                let hi = (lo + per).min(n);
                let (one, r) = rest.split_first_mut().unwrap();
                rest = r;
                if first.is_none() {
                    first = Some((one, lo, hi));
                } else {
                    s.spawn(move || f(one, lo, hi));
                }
                lo = hi;
            }
            if let Some((one, lo, hi)) = first {
                f(one, lo, hi);
            }
        });
        #[cfg(target_arch = "wasm32")]
        {
            let _ = per;
            f(&mut self.th[0], 0, n);
        }
    }

    /// y[m][n] (=, or += with `acc`) x[m][k] . W + bias. m % 4 == 0 (the buffers are padded to 4 rows). Threaded by rows.
    unsafe fn lin(&mut self, x: *const f32, m: usize, w: &Mat, bias: *const f32, y: *mut f32, acc: bool) {
        let (k, n, mode) = (w.k, w.n, self.mode);
        let (xs, ys) = (Sp(x as *mut f32), Sp(y));
        if mode == 2 || w.q.is_none() {
            // fp32: kern::dense (rows in fours); += through a scratch
            let tp = if acc {
                grow(&mut self.tmp, m * n);
                Sp(self.tmp.as_mut_ptr())
            } else {
                ys
            };
            let wf = Sp(w.f as *mut f32);
            let b = Sp(bias as *mut f32);
            self.par(m, 4, |_, lo, hi| {
                dense(xs.p().add(lo * k), hi - lo, k, wf.p(), b.p(), n, tp.p().add(lo * n));
                if acc {
                    add_into(ys.p().add(lo * n), tp.p().add(lo * n), (hi - lo) * n);
                }
            });
            return;
        }
        let q = w.q.unwrap();
        let b = Sp(bias as *mut f32);
        let gs = kernb::Gs(w.gs);
        let rot = w.rot;
        let blk = (self.act_block && k % kernb::QB == 0) || !w.gs.is_null();
        self.par(m, 4, |th, lo, hi| {
            let epi = if acc { Epi { bias: b.p(), act: 2, resid: ys.p().add(lo * n) } } else { Epi { bias: b.p(), ..NO_EPI } };
            if blk {
                th.need_q((hi - lo) * (k / kernb::QB), kernb::QB);
                let mut xp = xs.p().add(lo * k) as *const f32;
                if rot {
                    grow(&mut th.rx, (hi - lo) * k);
                    core::ptr::copy_nonoverlapping(xp, th.rx.as_mut_ptr(), (hi - lo) * k);
                    for c in th.rx[..(hi - lo) * k].chunks_exact_mut(128) {
                        fwht128(c);
                    }
                    xp = th.rx.as_ptr();
                }
                kernb::wlin(&mut th.q, mode, xp, hi - lo, &q, gs, ys.p().add(lo * n), epi);
                return;
            }
            th.need_q(hi - lo, k);
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            if mode == 0 || mode == 4 {
                avx2::w7lin(&mut th.q, xs.p().add(lo * k), hi - lo, &q, ys.p().add(lo * n), epi);
                return;
            }
            w7lin_ref(&mut th.q, mode, xs.p().add(lo * k), hi - lo, &q, ys.p().add(lo * n), epi);
        });
    }

    /// LayerNorm over the last axis (d % 4 == 0) of x[m][d] into y (may be x), then GELU when `gelu`. Threaded by rows.
    unsafe fn norm(&mut self, x: *const f32, m: usize, d: usize, g: (*const f32, *const f32), y: *mut f32, gelu: bool) {
        let (xs, ys, gs, bs) = (Sp(x as *mut f32), Sp(y), Sp(g.0 as *mut f32), Sp(g.1 as *mut f32));
        self.par(m, 16, |_, lo, hi| {
            for r in lo..hi {
                layer_norm(xs.p().add(r * d), d, gs.p(), bs.p(), ys.p().add(r * d));
                if gelu {
                    gelu_inplace(ys.p().add(r * d), d);
                }
            }
        });
    }

    unsafe fn gelu_rows(&mut self, x: *mut f32, m: usize, d: usize) {
        let xs = Sp(x);
        self.par(m, 16, |_, lo, hi| gelu_inplace(xs.p().add(lo * d), (hi - lo) * d));
    }

    /// One block of raw samples -> log-probs [T][vocab] in `self.out`; returns T. The input is normalised here (as the graph).
    pub unsafe fn run(&mut self, wav: &[f32]) -> usize {
        let cfg = self.cfg.clone();
        let t = frames_for(&cfg, wav.len());
        if t == 0 {
            self.out.clear();
            return 0;
        }
        // normalisation: (x - mean) / (sqrt(var * n / (n - 1)) + 1e-7), as the graph (sums in f64)
        let n = wav.len();
        let mean = wav.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
        let var = wav.iter().map(|&v| (v as f64 - mean) * (v as f64 - mean)).sum::<f64>() / n as f64;
        let std = (var * n as f64 / (n as f64 - self.norm_ddof as f64).max(1.0)).sqrt() as f32;
        let (mean, inv) = (mean as f32, std + 1e-7);
        self.wav.clear();
        self.wav.extend(wav.iter().map(|&v| (v - mean) / inv));
        let (d, cd) = (cfg.dim, cfg.conv_dim);
        let tp = r4(t);
        grow(&mut self.feat, tp * cd);
        self.feat[t * cd..tp * cd].fill(0.0);
        // feature extractor, FT final frames at a time
        let mut f0 = 0;
        while f0 < t {
            let f1 = (f0 + FT).min(t);
            self.fe_tile(f0, f1);
            f0 = f1;
        }
        // feature projection
        grow(&mut self.hn, tp * d.max(cd));
        grow(&mut self.h, tp * d);
        let (feat, hn, h) = (self.feat.as_ptr(), self.hn.as_mut_ptr(), self.h.as_mut_ptr());
        self.norm(feat, tp, cd, self.fp_ln, hn, false);
        let fp = self.fp;
        self.lin(hn, tp, &fp.0, fp.1, h, false);
        // positional conv: per group, the im2col [tp][kernel * gd] (frames outside [0, t) zero) -> [tp][gd], then GELU(+ bias), added
        self.pos_conv(t, tp);
        // layers
        let heads = cfg.heads;
        grow(&mut self.qb, tp * d);
        grow(&mut self.kb, tp * d);
        grow(&mut self.vb, tp * d);
        grow(&mut self.ctx, tp * d);
        grow(&mut self.big, tp * cfg.ff);
        let hd = self.heads[self.head].clone();
        let last = if hd.layer > 0 { hd.layer } else { cfg.layers };
        for l in 0..last {
            let ly = &self.layers[l];
            let (ln1, q, k, v, o, ln2, ff1, ff2) = (ly.ln1, ly.q, ly.k, ly.v, ly.o, ly.ln2, ly.ff1, ly.ff2);
            let (h, hn, qb, kb, vb, ctx, big) = (self.h.as_mut_ptr(), self.hn.as_mut_ptr(), self.qb.as_mut_ptr(), self.kb.as_mut_ptr(), self.vb.as_mut_ptr(), self.ctx.as_mut_ptr(), self.big.as_mut_ptr());
            self.norm(h, tp, d, ln1, hn, false);
            self.lin(hn, tp, &q.0, q.1, qb, false);
            self.lin(hn, tp, &k.0, k.1, kb, false);
            self.lin(hn, tp, &v.0, v.1, vb, false);
            self.attention(t, tp, heads);
            self.lin(ctx, tp, &o.0, o.1, h, true);
            self.norm(h, tp, d, ln2, hn, false);
            self.lin(hn, tp, &ff1.0, ff1.1, big, false);
            self.gelu_rows(big, tp, cfg.ff);
            self.lin(big, tp, &ff2.0, ff2.1, h, true);
        }
        let (h, hn) = (self.h.as_mut_ptr(), self.hn.as_mut_ptr());
        self.norm(h, tp, d, if hd.layer > 0 { hd.ln } else { self.enc_ln }, hn, false);
        let vocab = hd.k;
        self.out.resize(t * vocab, 0.0);
        dense(hn, t, d, hd.w, hd.b, vocab, self.out.as_mut_ptr());
        for r in 0..t {
            log_softmax(&mut self.out[r * vocab..(r + 1) * vocab]);
        }
        t
    }

    /// Frames [f0, f1) of the feature extractor's output into feat (each conv's needed range recomputed from the samples).
    unsafe fn fe_tile(&mut self, f0: usize, f1: usize) {
        let cfg = self.cfg.clone();
        let cd = cfg.conv_dim;
        // the range of every layer's output this tile needs: [a[l], b[l])
        let (mut a, mut b) = ([0usize; 7], [0usize; 7]);
        a[6] = f0;
        b[6] = f1;
        for l in (1..7).rev() {
            a[l - 1] = a[l] * cfg.strides[l];
            b[l - 1] = (b[l] - 1) * cfg.strides[l] + cfg.kernels[l];
        }
        // conv 0 (1 -> cd, kernel 10, stride 5) as a K = 10 GEMM in fp32, + bias, LN, GELU
        let n0 = b[0] - a[0];
        let m0 = r4(n0);
        grow(&mut self.col, m0 * 10);
        grow(&mut self.fa, m0 * cd);
        {
            let (s0, st) = (a[0] * cfg.strides[0], cfg.strides[0]);
            for i in 0..n0 {
                self.col[i * 10..i * 10 + 10].copy_from_slice(&self.wav[s0 + i * st..s0 + i * st + 10]);
            }
            self.col[n0 * 10..m0 * 10].fill(0.0);
        }
        let (col, fa) = (Sp(self.col.as_mut_ptr()), Sp(self.fa.as_mut_ptr()));
        let (w0, b0) = (Sp(self.fe0_w as *mut f32), Sp(self.fe_b[0] as *mut f32));
        self.par(m0, 4, |_, lo, hi| dense(col.p().add(lo * 10), hi - lo, 10, w0.p(), b0.p(), cd, fa.p().add(lo * cd)));
        self.norm(fa.p(), m0, cd, self.fe_ln[0], fa.p(), true);
        // convs 1..6: im2col rows (kernel consecutive frames of the previous output, channel-last: one copy of kernel * cd), GEMM, LN, GELU
        let mut nin = n0;
        for l in 1..7 {
            let (kw, st) = (cfg.kernels[l], cfg.strides[l]);
            let n = b[l] - a[l];
            let m = r4(n);
            debug_assert!((n - 1) * st + kw <= nin);
            let x: *const f32 = if kw == st {
                // non-overlapping windows: the input rows are already the im2col (padded rows zeroed below)
                grow(&mut self.fa, m * kw * cd);
                self.fa[n * kw * cd..m * kw * cd].fill(0.0);
                self.fa.as_ptr()
            } else {
                grow(&mut self.col, m * kw * cd);
                for i in 0..n {
                    self.col[i * kw * cd..(i + 1) * kw * cd].copy_from_slice(&self.fa[i * st * cd..(i * st + kw) * cd]);
                }
                self.col[n * kw * cd..m * kw * cd].fill(0.0);
                self.col.as_ptr()
            };
            grow(&mut self.fb, m * cd);
            let w = self.fe_w[l].unwrap();
            let fb = self.fb.as_mut_ptr();
            self.lin(x, m, &w, self.fe_b[l], fb, false);
            self.norm(fb, m, cd, self.fe_ln[l], fb, true);
            core::mem::swap(&mut self.fa, &mut self.fb);
            nin = n;
        }
        let _ = nin;
        self.feat[f0 * cd..f1 * cd].copy_from_slice(&self.fa[..(f1 - f0) * cd]);
    }

    unsafe fn pos_conv(&mut self, t: usize, tp: usize) {
        let cfg = self.cfg.clone();
        let (d, pk, groups) = (cfg.dim, cfg.pos_kernel, cfg.pos_groups);
        let gd = d / groups;
        let kk = pk * gd;
        grow(&mut self.col, tp * kk);
        grow(&mut self.ctx, tp * d);
        grow(&mut self.tmp, tp * gd);
        let half = pk / 2;
        for g in 0..groups {
            // im2col: row r = frames r - half .. r + half - 1 (output r of the padded conv; the extra last output is dropped)
            let (col, h) = (Sp(self.col.as_mut_ptr()), Sp(self.h.as_mut_ptr()));
            self.par(tp, 4, |_, lo, hi| {
                for r in lo..hi {
                    let row = col.p().add(r * kk);
                    for j in 0..pk {
                        let src = r as isize + j as isize - half as isize;
                        let dst = row.add(j * gd);
                        if r < t && src >= 0 && (src as usize) < t {
                            core::ptr::copy_nonoverlapping(h.p().add(src as usize * d + g * gd), dst, gd);
                        } else {
                            core::ptr::write_bytes(dst, 0, gd);
                        }
                    }
                }
            });
            let w = self.pos[g];
            let (colp, tmpp) = (self.col.as_ptr(), self.tmp.as_mut_ptr());
            self.lin(colp, tp, &w, self.pos_b.add(g * gd), tmpp, false);
            for r in 0..tp {
                self.ctx[r * d + g * gd..r * d + (g + 1) * gd].copy_from_slice(&self.tmp[r * gd..(r + 1) * gd]);
            }
        }
        let ctx = self.ctx.as_mut_ptr();
        self.gelu_rows(ctx, tp, d);
        add_into(self.h.as_mut_ptr(), self.ctx.as_ptr(), t * d);
    }

    /// Full self-attention of qb / kb / vb [tp][d] (t real frames) into ctx: one head per job; per head K^T once, then blocks of QBLK
    /// queries: scores [QBLK][t] (stays in cache), softmax(scores / sqrt(64)), times V (read in place), straight into ctx's columns.
    unsafe fn attention(&mut self, t: usize, tp: usize, heads: usize) {
        const QBLK: usize = 48;
        let d = self.cfg.dim;
        let hd = d / heads;
        let (qb, kb, vb, ctx) = (Sp(self.qb.as_mut_ptr()), Sp(self.kb.as_mut_ptr()), Sp(self.vb.as_mut_ptr()), Sp(self.ctx.as_mut_ptr()));
        let scale = 1.0 / (hd as f32).sqrt();
        self.par(heads, 1, |th, lo, hi| {
            grow(&mut th.kt, hd * t);
            grow(&mut th.s, QBLK * t);
            for h in lo..hi {
                for r in 0..t {
                    for c in 0..hd {
                        th.kt[c * t + r] = *kb.p().add(r * d + h * hd + c);
                    }
                }
                let mut r0 = 0;
                while r0 < t {
                    let rows = (t - r0).min(QBLK);
                    gemm(qb.p().add(r0 * d + h * hd), d, th.kt.as_ptr(), t, th.s.as_mut_ptr(), t, rows, hd, t);
                    for r in 0..rows {
                        softmax(th.s.as_mut_ptr().add(r * t), t, scale);
                    }
                    gemm(th.s.as_ptr(), t, vb.p().add(h * hd), d, ctx.p().add(r0 * d + h * hd), d, rows, t, hd);
                    r0 += rows;
                }
            }
        });
        // the padding rows stay finite (zeros) for the next GEMM
        self.ctx[t * d..tp * d].fill(0.0);
    }

    /// The kernel check (as the other cores' verify_mode): one GEMM of a fixed pseudo-random input through `mode` and through i16 (mode
    /// 1, the integer reference) must agree bit for bit. Uses the first layer's q matrix; false for mode 2 / no codes.
    pub unsafe fn kernel_agrees(&mut self, mode: i32) -> bool {
        let (w, gs) = match self.layers.first().and_then(|l| l.q.0.q.map(|q| (q, kernb::Gs(l.q.0.gs)))) {
            Some(w) => w,
            None => return false,
        };
        let m = 8;
        let mut x = vec![0.0f32; m * w.k];
        let mut s: u32 = 12345;
        for v in x.iter_mut() {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            *v = ((s as f32) / 4294967296.0 - 0.5) * 8.0;
        }
        let blk = self.act_block || !gs.0.is_null();
        let run = |th: &mut Th, md: i32| -> Vec<u32> {
            th.need_q(m, w.k);
            let mut y = vec![0.0f32; m * w.n];
            if blk {
                th.need_q(m * (w.k / kernb::QB), kernb::QB);
                kernb::wlin(&mut th.q, md, x.as_ptr(), m, &w, gs, y.as_mut_ptr(), NO_EPI);
                return y.iter().map(|v| v.to_bits()).collect();
            }
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            if md == 0 || md == 4 {
                avx2::w7lin(&mut th.q, x.as_ptr(), m, &w, y.as_mut_ptr(), NO_EPI);
                return y.iter().map(|v| v.to_bits()).collect();
            }
            w7lin_ref(&mut th.q, md, x.as_ptr(), m, &w, y.as_mut_ptr(), NO_EPI);
            y.iter().map(|v| v.to_bits()).collect()
        };
        let th = &mut self.th[0];
        run(th, mode) == run(th, 1)
    }
}

/// x <- x H (the 128-point Sylvester Hadamard, entries +-1, unnormalised: additions only, exact and the same on every target)
fn fwht128(x: &mut [f32]) {
    let mut h = 1;
    while h < 128 {
        for i in (0..128).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (x[j], x[j + h]);
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
        h *= 2;
    }
}

unsafe fn add_into(y: *mut f32, x: *const f32, n: usize) {
    let mut i = 0;
    while i + 4 <= n {
        v128_store(y.add(i) as *mut v128, f32x4_add(v128_load(y.add(i) as *const v128), v128_load(x.add(i) as *const v128)));
        i += 4;
    }
    while i < n {
        *y.add(i) += *x.add(i);
        i += 1;
    }
}

/// (x - mean) / sqrt(var + eps) * g + b (the graph's order), d % 4 == 0; y may be x.
unsafe fn layer_norm(x: *const f32, d: usize, g: *const f32, b: *const f32, y: *mut f32) {
    let mut s = f32x4_splat(0.0);
    let mut i = 0;
    while i < d {
        s = f32x4_add(s, v128_load(x.add(i) as *const v128));
        i += 4;
    }
    let mean = hsum(s) / d as f32;
    let mv = f32x4_splat(mean);
    let mut s2 = f32x4_splat(0.0);
    i = 0;
    while i < d {
        let c = f32x4_sub(v128_load(x.add(i) as *const v128), mv);
        s2 = f32x4_add(s2, f32x4_mul(c, c));
        i += 4;
    }
    let den = f32x4_splat((hsum(s2) / d as f32 + LN_EPS).sqrt());
    i = 0;
    while i < d {
        let c = f32x4_div(f32x4_sub(v128_load(x.add(i) as *const v128), mv), den);
        v128_store(y.add(i) as *mut v128, f32x4_add(f32x4_mul(c, v128_load(g.add(i) as *const v128)), v128_load(b.add(i) as *const v128)));
        i += 4;
    }
}

/// erf on f32x4: Abramowitz & Stegun 7.1.26 (|error| <= 1.5e-7), exp4 for e^-x^2.
#[inline(always)]
unsafe fn erf4(x: v128) -> v128 {
    let a = f32x4_abs(x);
    let t = f32x4_div(f32x4_splat(1.0), madd(a, f32x4_splat(0.327_591_1), f32x4_splat(1.0)));
    let mut p = f32x4_splat(1.061_405_4);
    for c in [-1.453_152_1f32, 1.421_413_7, -0.284_496_74, 0.254_829_6] {
        p = madd(p, t, f32x4_splat(c));
    }
    let e = exp4(f32x4_neg(f32x4_mul(a, a)));
    let r = f32x4_sub(f32x4_splat(1.0), f32x4_mul(f32x4_mul(p, t), e));
    v128_or(r, v128_and(x, i32x4_splat(i32::MIN)))
}

/// GELU (erf form, the graph's: x * (1 + erf(x / sqrt 2)) * 0.5) in place, n % 4 == 0.
unsafe fn gelu_inplace(x: *mut f32, n: usize) {
    let (r2, one, half) = (f32x4_splat(core::f32::consts::SQRT_2), f32x4_splat(1.0), f32x4_splat(0.5));
    let mut i = 0;
    while i < n {
        let p = x.add(i) as *mut v128;
        let v = v128_load(p);
        v128_store(p, f32x4_mul(f32x4_mul(v, f32x4_add(erf4(f32x4_div(v, r2)), one)), half));
        i += 4;
    }
}

/// softmax(x * scale) of x[n] in place (n any): exp((x - max) * scale) / sum.
unsafe fn softmax(x: *mut f32, n: usize, scale: f32) {
    let n4 = n & !3;
    let mut mx = f32x4_splat(f32::NEG_INFINITY);
    let mut i = 0;
    while i < n4 {
        mx = f32x4_max(mx, v128_load(x.add(i) as *const v128));
        i += 4;
    }
    let mut m = f32x4_extract_lane::<0>(mx).max(f32x4_extract_lane::<1>(mx)).max(f32x4_extract_lane::<2>(mx)).max(f32x4_extract_lane::<3>(mx));
    for j in n4..n {
        m = m.max(*x.add(j));
    }
    let (mv, sv) = (f32x4_splat(m), f32x4_splat(scale));
    let mut s = f32x4_splat(0.0);
    i = 0;
    while i < n4 {
        let e = exp4(f32x4_mul(f32x4_sub(v128_load(x.add(i) as *const v128), mv), sv));
        v128_store(x.add(i) as *mut v128, e);
        s = f32x4_add(s, e);
        i += 4;
    }
    let mut sum = hsum(s);
    for j in n4..n {
        let e = ((*x.add(j) - m) * scale).exp_();
        *x.add(j) = e;
        sum += e;
    }
    let inv = f32x4_splat(1.0 / sum);
    i = 0;
    while i < n4 {
        v128_store(x.add(i) as *mut v128, f32x4_mul(v128_load(x.add(i) as *const v128), inv));
        i += 4;
    }
    let inv = 1.0 / sum;
    for j in n4..n {
        *x.add(j) *= inv;
    }
}

/// Register tiles of the fp32 GEMM: R rows x 4C columns, accumulators in registers (fixed sizes: the compiler keeps them there).
/// aarch64 (32 vector registers): 6 x 16; x86 SSE / wasm (16): 4 x 12.
#[cfg(target_arch = "aarch64")]
const GR: usize = 6;
#[cfg(target_arch = "aarch64")]
const GC: usize = 4;
#[cfg(not(target_arch = "aarch64"))]
const GR: usize = 4;
#[cfg(not(target_arch = "aarch64"))]
const GC: usize = 3;

#[inline(always)]
unsafe fn gtile<const R: usize, const C: usize>(a: *const f32, lda: usize, b: *const f32, ldb: usize, c: *mut f32, ldc: usize, k: usize) {
    let mut acc = [[f32x4_splat(0.0); C]; R];
    for kk in 0..k {
        let bp = b.add(kk * ldb);
        let mut bv = [f32x4_splat(0.0); C];
        for j in 0..C {
            bv[j] = v128_load(bp.add(4 * j) as *const v128);
        }
        for i in 0..R {
            let av = f32x4_splat(*a.add(i * lda + kk));
            for j in 0..C {
                acc[i][j] = madd(av, bv[j], acc[i][j]);
            }
        }
    }
    for i in 0..R {
        for j in 0..C {
            v128_store(c.add(i * ldc + 4 * j) as *mut v128, acc[i][j]);
        }
    }
}

/// c[m][n] = a[m][k] . b[k][n] (fp32, row strides lda / ldb / ldc): GR x 4GC register tiles, then 4-column and scalar tails; each
/// output one fused multiply-add per input in input order (as kern::dense).
unsafe fn gemm(a: *const f32, lda: usize, b: *const f32, ldb: usize, c: *mut f32, ldc: usize, m: usize, k: usize, n: usize) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        let done = avx2::gemm16(a, lda, b, ldb, c, ldc, m, k, n);
        if done == n {
            return;
        }
        return gemm_v(a, lda, b.add(done), ldb, c.add(done), ldc, m, k, n - done);
    }
    #[allow(unreachable_code)]
    gemm_v(a, lda, b, ldb, c, ldc, m, k, n)
}

/// gemm on the 128-bit shim.
unsafe fn gemm_v(a: *const f32, lda: usize, b: *const f32, ldb: usize, c: *mut f32, ldc: usize, m: usize, k: usize, n: usize) {
    let nw = n / (4 * GC) * (4 * GC);
    let n4 = n & !3;
    let mut r = 0;
    while r < m {
        let full = m - r >= GR;
        let (ar, cr) = (a.add(r * lda), c.add(r * ldc));
        let mut col = 0;
        while col < nw {
            if full {
                gtile::<GR, GC>(ar, lda, b.add(col), ldb, cr.add(col), ldc, k);
            } else {
                gtile::<1, GC>(ar, lda, b.add(col), ldb, cr.add(col), ldc, k);
            }
            col += 4 * GC;
        }
        while col < n4 {
            if full {
                gtile::<GR, 1>(ar, lda, b.add(col), ldb, cr.add(col), ldc, k);
            } else {
                gtile::<1, 1>(ar, lda, b.add(col), ldb, cr.add(col), ldc, k);
            }
            col += 4;
        }
        let rows = if full { GR } else { 1 };
        for cc in n4..n {
            for i in 0..rows {
                let mut s = 0.0f32;
                for kk in 0..k {
                    s = (*ar.add(i * lda + kk)).mul_add(*b.add(kk * ldb + cc), s);
                }
                *cr.add(i * ldc + cc) = s;
            }
        }
        r += rows;
    }
}

fn log_softmax(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let s: f32 = x.iter().map(|&v| (v - m).exp_()).sum();
    let l = m + s.ln_();
    for v in x.iter_mut() {
        *v -= l;
    }
}

// ---------------- the web module (feature module-wav2vec2): one model per instance ----------------

static mut MODEL: Option<Model> = None;
static mut ERR: [u8; 256] = [0; 256];
static mut INPUT: Vec<f32> = Vec::new();

#[cfg_attr(feature = "module-wav2vec2", no_mangle)]
pub extern "C" fn alloc(n: usize) -> *mut u8 {
    unsafe { std::alloc::alloc_zeroed(std::alloc::Layout::from_size_align(n.max(16), 16).unwrap()) }
}

#[cfg_attr(feature = "module-wav2vec2", no_mangle)]
pub unsafe extern "C" fn dealloc(p: *mut u8, n: usize) {
    std::alloc::dealloc(p, std::alloc::Layout::from_size_align(n.max(16), 16).unwrap())
}

/// Load the weights at `base` (they stay where they are: the module points into them). 0 = ok, 1 = rejected (w2v_err says why).
/// The kernel is the run's (w2v_run); an f32 file runs any kernel (int8 ones pack the 7-bit codes here), a q8 file all but f32.
#[cfg_attr(feature = "module-wav2vec2", no_mangle)]
pub unsafe extern "C" fn w2v_init(base: *const u8, len: usize) -> i32 {
    MODEL = None;
    // an f32 file loads in f32 mode (the web's parity reference; packing its 7-bit copies would double the memory), a q8 file in i16
    // (any int8 kernel then)
    let mode = match file_is_f32(base, len) {
        Ok(true) => 2,
        _ => 1,
    };
    match Model::new(base, len, mode) {
        Ok(m) => {
            MODEL = Some(m);
            0
        }
        Err(e) => {
            let b = e.as_bytes();
            let n = b.len().min(255);
            ERR[..n].copy_from_slice(&b[..n]);
            ERR[n] = 0;
            1
        }
    }
}

#[cfg_attr(feature = "module-wav2vec2", no_mangle)]
pub unsafe extern "C" fn w2v_err() -> *const u8 {
    ERR.as_ptr()
}

#[cfg_attr(feature = "module-wav2vec2", no_mangle)]
pub unsafe extern "C" fn w2v_vocab() -> usize {
    MODEL.as_ref().map_or(0, |m| m.k())
}

/// Output heads in the file (0 = letters; then bpe / fplus / qps as present).
#[cfg_attr(feature = "module-wav2vec2", no_mangle)]
pub unsafe extern "C" fn w2v_head_count() -> usize {
    MODEL.as_ref().map_or(0, |m| m.heads.len())
}

/// Head `i`'s name, NUL-terminated (in a static buffer, valid until the next call); null past the end.
#[cfg_attr(feature = "module-wav2vec2", no_mangle)]
pub unsafe extern "C" fn w2v_head_name(i: usize) -> *const u8 {
    static mut NAME: [u8; 32] = [0; 32];
    match MODEL.as_ref().and_then(|m| m.heads.get(i)) {
        Some(h) => {
            let b = h.name.as_bytes();
            let n = b.len().min(31);
            NAME[..n].copy_from_slice(&b[..n]);
            NAME[n] = 0;
            NAME.as_ptr()
        }
        None => core::ptr::null(),
    }
}

/// Select head `i` for the next runs (w2v_vocab then gives its classes); 0 on success, -1 past the end.
#[cfg_attr(feature = "module-wav2vec2", no_mangle)]
pub unsafe extern "C" fn w2v_set_head(i: usize) -> i32 {
    match MODEL.as_mut() {
        Some(m) if i < m.heads.len() => {
            m.head = i;
            0
        }
        _ => -1,
    }
}

/// Room for `n` samples (valid until the next w2v_input).
#[cfg_attr(feature = "module-wav2vec2", no_mangle)]
pub unsafe extern "C" fn w2v_input(n: usize) -> *mut f32 {
    INPUT.resize(n, 0.0);
    INPUT.as_mut_ptr()
}

/// Run the first `n` samples of the input in `kernel` (0 r8, 4 r16, 1 i16, 2 f32): the frames (w2v_logprobs: [frames][vocab]), -1 when
/// no model or the kernel does not fit the file.
#[cfg_attr(feature = "module-wav2vec2", no_mangle)]
pub unsafe extern "C" fn w2v_run(n: usize, kernel: i32) -> i32 {
    let m = match MODEL.as_mut() {
        Some(m) => m,
        None => return -1,
    };
    if kernel != m.mode() && !m.set_mode(kernel) {
        return -1;
    }
    let n = n.min(INPUT.len());
    m.run(&INPUT[..n]) as i32
}

#[cfg_attr(feature = "module-wav2vec2", no_mangle)]
pub unsafe extern "C" fn w2v_logprobs() -> *const f32 {
    MODEL.as_ref().map_or(core::ptr::null(), |m| m.out.as_ptr())
}

/// The relaxed 8-bit dot of 127 x -1 (the SDK's kernel pick, as the other modules' relaxed_dot_probe).
#[cfg(feature = "module-wav2vec2")]
#[no_mangle]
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
