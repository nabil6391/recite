//! zipformer: the ternary Tilawa listener (Tilawa v2 Lite / Tiny made ternary, CC BY 4.0: tilawa_v2_{lite,tiny}_tern_tz.bin; the 1.x
//! spliced-clean{,-lite}-tern files ran here until 2026-12-02; a streaming causal Zipformer2-CTC) on our own WebAssembly SIMD kernels (./kern.rs), without ONNX Runtime. The model's shape (dims,
//! layers per stack, heads, feed-forward dims, conv kernels, downsampling, output dim) comes from the weight file (`Cfg`), so one module
//! runs any of them. One call = one streaming window, as @tilawa/core runs the ONNX: fbank [45][80] in, log-probs
//! [8][vocab] out (the config's vocab: 38 for v2), every encoder cache kept in the module's memory (same maths as icefall `streaming_forward`, chunk 16, left context 128).
//!
//! Weights: scripts/export-zipformer.py (from the drop-in ONNX of asr-training tajweed/tilawa_tern/export_tt.py). The encoder matrices (272
//! full, 204 Lite) run ternary (2-bit codes, int8 activations); the front end (convs + ConvNeXt + its output linear), linear_pos and the CTC
//! head in fp32 / 7-bit.
//! Exports: alloc, tz_init(base, len) -> 0 | error, tz_reset, tz_input -> *f32 [45 * 80], tz_step(kernel), tz_logprobs -> *f32 [8 * vocab], tz_vocab,
//! tz_tap(i) -> *f32 (debug: 0 = front-end output [16][d0], 1..ns = stack outputs [16][d], ns + 1 = encoder output [8][out_dim]), relaxed_dot_probe.
//! The fbank and the stream's window cursor live in the module too (./fbank.rs): tz_samples(n) -> *f32 (room for n samples), tz_feed(n)
//! -> frames so far, tz_pad(value) -> pad frames added (end of stream), tz_window() -> 1 if the next 45-frame window was copied into the
//! input (cursor + 32), then tz_step as before.
//! Output heads on a tap (./head.rs, our P8x2 phoneme heads on v2 Lite): tz_head_init(base, len) after tz_init, then tz_head() after each
//! tz_step -> *f32 [tz_head_rows()][tz_head_k()] (40 ms rows, 8 per window like the CTC's).
//!
//! Consecutive windows advance by 32 of the 45 frames (tilawaAsr.ts), as the encoder caches assume; the front end reuses the conv rows
//! whose receptive field lies in the overlap (conv0 11 of 43 rows, conv1 5 of 21, conv2 3 of 19: bit-identical), so a step after the
//! first computes 304 of the 364 im2col rows. A step allocates nothing: all scratch lives in `State`.
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments, static_mut_refs)]
// the module-wav2vec2 build compiles this module for its kernels (kern) only: the rest is unused there
#![cfg_attr(feature = "module-wav2vec2", allow(dead_code, unused_imports))]
use crate::mathf::Mathf;
use crate::simd::*;
use std::collections::HashMap;

mod fbank;
pub mod gpu_plan;
mod head;
pub(crate) mod kern;
#[cfg(not(target_arch = "wasm32"))]
pub mod native;
use kern::*;

/// `--features prof`: time since the previous tick goes to category `c` (0 front, 1 glue, 2 attention scores, 3 nonlin attention,
/// 4 self-attention sums, 5 conv module, 6 norms/bypass, 7 ctc, 8 + i: the ternary matmuls of stack i, 16..: front-end parts);
/// tz_prof(c) reads and clears. Bench only (scratch bench), not in the shipped modules.
#[cfg(feature = "prof")]
mod prof {
    #[link(wasm_import_module = "env")]
    extern "C" {
        pub fn now() -> f64;
    }
    pub static mut T: [f64; 32] = [0.0; 32];
    pub static mut LAST: f64 = 0.0;
    pub static mut STACK: usize = 0;
}
#[inline(always)]
#[allow(unused_variables)]
unsafe fn tick(c: usize) {
    #[cfg(feature = "prof")]
    {
        let n = prof::now();
        prof::T[c] += n - prof::LAST;
        prof::LAST = n;
    }
}
#[cfg(feature = "prof")]
#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_prof(c: usize) -> f64 {
    let v = prof::T[c];
    prof::T[c] = 0.0;
    v
}
/// a ternary matmul inside a layer: the code before it since the last tick is category `c`
#[inline(always)]
unsafe fn tl(c: usize, q: &mut QBuf, mode: i32, x: *const f32, m: usize, t: &Tern, y: *mut f32, epi: Epi) {
    tick(c);
    tlin(q, mode, x, m, t, y, epi);
    #[cfg(feature = "prof")]
    tick(8 + prof::STACK);
}

#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub extern "C" fn alloc(n: usize) -> *mut u8 {
    unsafe { std::alloc::alloc_zeroed(std::alloc::Layout::from_size_align(n.max(16), 16).unwrap()) }
}

/// The model's shape, from the weight file's `config` tensor (scripts/export-zipformer.py: header [version, stacks, chunk, left, qd, pd, vd, posd,
/// out_dim, vocab], then per stack [dim, layers, heads, ff, kernel, ds]); a file without it is the full model (spliced-clean, the first
/// files). Head dims, chunk / left context and the front end are the same for every Tilawa model and stay constants below (checked); the
/// vocab is the config's (43: the 1.x listeners' muaalem phonemes; 38: Tilawa v2's tilawa-atomic-v3), read back by tz_vocab().
struct Cfg {
    dims: Vec<usize>,
    layers: Vec<usize>,
    heads: Vec<usize>,
    kern: Vec<usize>,
    ds: Vec<usize>,
    out_dim: usize,
    vocab: usize,
}
impl Cfg {
    fn full() -> Cfg {
        Cfg { dims: vec![192, 256, 384, 512, 384, 256], layers: vec![2, 2, 3, 4, 3, 2], heads: vec![4, 4, 4, 8, 4, 4], kern: vec![31, 31, 15, 15, 15, 31], ds: vec![1, 2, 4, 8, 4, 2], out_dim: 512, vocab: 43 }
    }
    /// Err(4): a config this module cannot run (another chunk / context / head layout, a vocab outside 2..=MAX_VOCAB, or dims the kernels' tiles do not cover)
    unsafe fn read(w: &W) -> Result<Cfg, i32> {
        let t = match w.m.get("config") {
            None => return Ok(Cfg::full()),
            Some(t) => t,
        };
        let n = t.dims.iter().product::<usize>();
        let v: Vec<usize> = (0..n).map(|i| *(t.ptr as *const f32).add(i) as usize).collect();
        if t.kind != 0 || n < 10 || v[0] != 1 {
            return Err(4);
        }
        let ns = v[1];
        if n != 10 + 6 * ns || ns == 0 || v[2] != CHUNK || v[3] != LEFT || v[4] != QD || v[5] != PD || v[6] != VD || v[7] != POSD || v[9] < 2 || v[9] > MAX_VOCAB {
            return Err(4);
        }
        let st = |j: usize| (0..ns).map(|i| v[10 + 6 * i + j]).collect::<Vec<usize>>();
        let c = Cfg { dims: st(0), layers: st(1), heads: st(2), kern: st(4), ds: st(5), out_dim: v[8], vocab: v[9] };
        let ok = c.out_dim == *c.dims.iter().max().unwrap()
            && c.dims.iter().all(|&d| d % 16 == 0 && d >= 64)
            && c.kern.iter().all(|&k| k % 2 == 1 && k >= 3)
            && c.ds.iter().all(|&d| d > 0 && CHUNK % d == 0 && (CHUNK / d) % 2 == 0 && LEFT % d == 0)
            && c.layers.iter().all(|&l| l > 0)
            && c.heads.iter().all(|&h| h > 0);
        if ok { Ok(c) } else { Err(4) }
    }
}

const CHUNK: usize = 16;
const LEFT: usize = 128;
const QD: usize = 32; // query / key head dim
const PD: usize = 4; // pos head dim
const VD: usize = 12; // value head dim
const POSD: usize = 48;
const WIN: usize = 45;
const MELS: usize = 80;
/// The largest vocab a config may declare (the CTC head's output; 43 and 38 today).
const MAX_VOCAB: usize = 256;
const OUT: usize = 8;

struct Conv {
    inp: Tern,
    inp_b: *const f32,
    cw: Vec<f32>, // causal_conv weights transposed [(K + 1) / 2][d]
    causal_b: *const f32,
    hw: Vec<f32>, // chunkwise_conv weights transposed [K][d]
    chunk_b: *const f32,
    cs: Vec<f32>, // chunk_scale transposed [S][d]
    out: Tern,
    out_b: *const f32,
    cache: Vec<f32>, // the last K / 2 gated inputs, time-major [K / 2][d]
}

/// The attention-side caches (keys, nonlin-attention values, the two value sets) hold 2 (L + S) rows each; the window of L + S rows
/// (L cached, then this step's S) starts at row `off`, which advances by S per step and slides back to 0 with one copy of L rows when
/// the next window would not fit (every (L + S) / S steps), instead of a memmove of L rows per step.
struct Layer {
    aw: Tern,
    aw_b: *const f32,
    pos: Vec<f32>, // linear_pos(pos_emb) [2S + L - 1][h * 4]
    ff: [(Tern, *const f32, Tern, *const f32); 3],
    na_in: Tern,
    na_in_b: *const f32,
    na_out: Tern,
    na_out_b: *const f32,
    sa_in: [Tern; 2],
    sa_in_b: [*const f32; 2],
    sa_out: [Tern; 2],
    sa_out_b: [*const f32; 2],
    conv: [Conv; 2],
    norm_b: *const f32,
    norm_s: f32, // exp(log_scale)
    bp_mid: *const f32,
    bp: *const f32,
    key: Vec<f32>, // [2 (L + S)][32h]
    nl: Vec<f32>,  // [2 (L + S)][hid]
    val: [Vec<f32>; 2], // [2 (L + S)][12h]
    off: usize,
}

struct Stack {
    d: usize,
    h: usize,
    s: usize,
    l: usize,
    ds: usize,
    ds_w: *const f32, // SimpleDownsample weights (stacks 1..5)
    comb: *const f32, // out_combiner bypass scale
    layers: Vec<Layer>,
}

struct Front {
    c0w: Vec<f32>, // [kh][kw][ci][co]
    c0b: *const f32,
    c1w: Vec<f32>,
    c1b: *const f32,
    c2w: Vec<f32>,
    c2b: *const f32,
    dw: Vec<f32>, // [kh][kw][c]
    dwb: *const f32,
    pw1: *const f32, // [128][384]
    pw1b: *const f32,
    pw2: *const f32, // [384][128]
    pw2b: *const f32,
    out: *const f32, // [2432][d0]
    outb: *const f32,
    norm_b: *const f32,
    norm_s: f32,
    d0: usize, // the first stack's dim = the front end's output width
    /// the conv outputs of the previous window are in the a / b / c buffers (false after a reset: the first window computes everything
    /// and the ConvNeXt's 3 cached rows are zero)
    valid: bool,
    /// 7-bit weight copies of the big layers for the int8 kernels (kern::W7): conv 32 -> 128 as [288][128], pw1, pw2, out
    q7: Option<[W7; 4]>,
    /// optional 2-bit ternary front-end matrices (kind 5: conv.7, pw1, pw2, out) executed directly via kern::tlin
    ft: [Option<Tern>; 4],
}

struct State {
    cfg: Cfg,
    fe: Front,
    stacks: Vec<Stack>,
    ds_out: *const f32,
    ctc_w: *const f32, // [out_dim][vocab]
    ctc_b: *const f32,
    processed: usize,
    /// the last tz_front's attention padding count (LEFT - processed before it, at least 0)
    gpu_pad: u32,
    fb: fbank::Fbank,
    samples: Vec<f32>,
    input: Vec<f32>,
    lp: Vec<f32>,
    q: QBuf,
    // front-end buffers (kept between windows: conv0 [43][80][8], conv1 [21][39][32], conv2 / ConvNeXt input [22][19][128]) and scratch
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    t: Vec<f32>,
    att: Vec<f32>,
    emb: Vec<f32>,
    x0: Vec<f32>,
    xs: Vec<f32>,
    orig: Vec<f32>,
    tmp: Vec<f32>,
    tmp2: Vec<f32>,
    full: Vec<f32>,
    taps: Vec<Vec<f32>>,
    /// Decoded f32 tensor buffers (kinds 2..=5) owned by this model so re-init frees them instead of leaking.
    _owned: Vec<Vec<f32>>,
    #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
    _tmac_buf: Vec<u8>,
}

static mut ST: Option<State> = None;
static mut ERR: [u8; 256] = [0; 256];

struct Ten {
    kind: u8,
    dims: Vec<usize>,
    ptr: *const u8,
    bytes: usize,
    /// per-column scales of an int8 tensor stored with them (kind 3 / 4): the 7-bit codes' exact scales (W::s7)
    s7: Option<*const f32>,
    /// zero-copy 2-bit ternary view for kind 5 matrices ([K][N] packed as [N][K] tiles + scales [N])
    tern: Option<Tern>,
}

fn f16_to_f32(h: u16) -> f32 {
    let (sign, e, m) = (((h >> 15) as u32) << 31, ((h >> 10) & 31) as u32, (h & 1023) as u32);
    let bits = if e == 0 {
        if m == 0 {
            sign
        } else {
            // subnormal: m * 2^-24
            return f32::from_bits(sign) + (if sign != 0 { -1.0 } else { 1.0 }) * (m as f32) * (1.0 / 16777216.0);
        }
    } else if e == 31 {
        sign | 0x7f80_0000 | (m << 13)
    } else {
        sign | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// kinds 2 (fp16) and 3 / 4 (int8 + scales) decoded to f32 once, at load; owned by State::_owned
unsafe fn decode(kind: u8, dims: &[usize], p: *const u8, bytes: usize, owned: &mut Vec<Vec<f32>>) -> Result<(*const u8, Option<*const f32>), i32> {
    let mut cnt: usize = 1;
    for &d in dims {
        cnt = cnt.checked_mul(d).ok_or(2)?;
    }
    let mut v = vec![0.0f32; cnt];
    let mut s7 = None;
    if kind == 2 {
        if bytes < cnt.checked_mul(2).ok_or(2)? {
            return Err(2);
        }
        for i in 0..cnt {
            v[i] = f16_to_f32(u16::from_le_bytes([*p.add(2 * i), *p.add(2 * i + 1)]));
        }
    } else if kind == 5 {
        // ternary codes in the kernels' tile layout (as kind 1, codes [N][K] + scales [N]) of a matrix the core reads as f32 [K][N] (dims):
        // the front end's output linear, linear_pos, a 2-bit front end (export-zipformer.py)
        if dims.len() != 2 {
            return Err(2);
        }
        let (k, n) = (dims[0], dims[1]);
        let need = (n.checked_mul(k).ok_or(2)? / 4).checked_add(n.checked_mul(4).ok_or(2)?).ok_or(2)?;
        if n % (4 * G) != 0 || k % 16 != 0 || bytes < need {
            return Err(2);
        }
        let sc = p.add(n * k / 4) as *const f32;
        for c in 0..n {
            let (tile, g, col) = (c / (4 * G), (c % (4 * G)) / 4, c % 4);
            for kk in 0..k {
                let b = *p.add(((tile * (k / 16) + kk / 16) * G + g) * 16 + col * 4 + kk % 4);
                let code = (b >> (2 * ((kk % 16) / 4))) & 3;
                v[kk * n + c] = (code as f32 - 1.0) * *sc.add(c);
            }
        }
    } else {
        let c4 = cnt.checked_add(3).ok_or(2)? & !3;
        if bytes < c4.checked_add(4).ok_or(2)? || (bytes - c4) % 4 != 0 || cnt == 0 || dims.is_empty() {
            return Err(2);
        }
        let ns = (bytes - c4) / 4;
        let sc = p.add(c4) as *const f32;
        let per = if ns == 1 { 0 } else if kind == 3 && ns == dims[dims.len() - 1] { 1 } else if kind == 4 && ns == dims[0] { cnt / ns } else { return Err(2) };
        for i in 0..cnt {
            let s = match per {
                0 => *sc,
                1 => *sc.add(i % ns),
                q => *sc.add(i / q),
            };
            v[i] = (*p.add(i) as i8 as f32) * s;
        }
        if ns > 1 {
            s7 = Some(sc);
        }
    }
    let ptr = v.as_ptr() as *const u8;
    owned.push(v);
    Ok((ptr, s7))
}

unsafe fn parse(base: *const u8, len: usize) -> Result<(HashMap<String, Ten>, Vec<Vec<f32>>), i32> {
    let rd32 = |o: usize| -> Result<usize, i32> {
        let end = o.checked_add(4).ok_or(2)?;
        if end > len {
            return Err(2);
        }
        Ok(u32::from_le_bytes([*base.add(o), *base.add(o + 1), *base.add(o + 2), *base.add(o + 3)]) as usize)
    };
    if len < 8 || base.is_null() || core::slice::from_raw_parts(base, 4) != b"TZC1" {
        return Err(1);
    }
    let n = rd32(4)?;
    let mut o = 8usize;
    let mut m = HashMap::new();
    let mut owned = Vec::new();
    for _ in 0..n {
        if o.checked_add(2).map_or(true, |e| e > len) {
            return Err(2);
        }
        let l = (*base.add(o) as usize) | ((*base.add(o + 1) as usize) << 8);
        o += 2;
        if o.checked_add(l).and_then(|e| e.checked_add(2)).map_or(true, |e| e > len) {
            return Err(2);
        }
        let name = String::from_utf8_lossy(core::slice::from_raw_parts(base.add(o), l)).into_owned();
        o += l;
        let kind = *base.add(o);
        let nd = *base.add(o + 1) as usize;
        o += 2;
        let dim_bytes = nd.checked_mul(4).ok_or(2)?;
        if o.checked_add(dim_bytes).and_then(|e| e.checked_add(8)).map_or(true, |e| e > len) {
            return Err(2);
        }
        let mut dims = Vec::with_capacity(nd);
        for i in 0..nd {
            dims.push(rd32(o + 4 * i)?);
        }
        o += dim_bytes;
        let off = rd32(o)?;
        let bytes = rd32(o + 4)?;
        o += 8;
        if off.checked_add(bytes).map_or(true, |e| e > len) || off % 16 != 0 {
            return Err(2);
        }
        let t = match kind {
            0 | 1 => Ten { kind, dims, ptr: base.add(off), bytes, s7: None, tern: None },
            2..=5 => {
                let raw = base.add(off);
                let (ptr, s7) = decode(kind, &dims, raw, bytes, &mut owned)?;
                let tern = if kind == 5 && dims.len() == 2 {
                    let (k, n) = (dims[0], dims[1]);
                    Some(Tern { codes: raw, #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))] tmac: core::ptr::null(), ws: raw.add(n * k / 4) as *const f32, n, k })
                } else {
                    None
                };
                Ten { kind: 0, dims, ptr, bytes, s7, tern }
            }
            _ => return Err(2),
        };
        m.insert(name, t);
    }
    Ok((m, owned))
}

struct W<'a> {
    m: &'a HashMap<String, Ten>,
    miss: Option<String>,
}
impl W<'_> {
    fn f(&mut self, name: &str) -> *const f32 {
        match self.m.get(name) {
            Some(t) if t.kind == 0 => t.ptr as *const f32,
            _ => {
                self.miss.get_or_insert_with(|| name.to_string());
                core::ptr::null()
            }
        }
    }
    /// the exact 7-bit scales an int8-stored matrix carries (export-zipformer.py --store q8), for its W7 copy
    fn s7(&self, name: &str) -> Option<*const f32> {
        self.m.get(name).and_then(|t| t.s7)
    }
    /// zero-copy 2-bit ternary view for kind 5 front-end matrices (conv.7, pw1, pw2, out)
    fn tern5(&self, name: &str) -> Option<Tern> {
        self.m.get(name).and_then(|t| t.tern)
    }
    fn dims(&self, name: &str) -> Vec<usize> {
        self.m.get(name).map(|t| t.dims.clone()).unwrap_or_default()
    }
    fn t(&mut self, name: &str) -> Tern {
        match self.m.get(name) {
            Some(t) if t.kind == 1 && t.dims.len() == 2 => {
                let (n, k) = (t.dims[0], t.dims[1]);
                let need = n.checked_mul(k).map(|nk| nk / 4).and_then(|q| n.checked_mul(4).and_then(|s| q.checked_add(s)));
                if n % (4 * G) == 0 && k % 16 == 0 && need.map_or(false, |b| t.bytes >= b) {
                    Tern { codes: t.ptr, #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))] tmac: core::ptr::null(), ws: unsafe { t.ptr.add(n * k / 4) } as *const f32, n, k }
                } else {
                    self.miss.get_or_insert_with(|| name.to_string());
                    Tern { codes: core::ptr::null(), #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))] tmac: core::ptr::null(), ws: core::ptr::null(), n: 0, k: 0 }
                }
            }
            _ => {
                self.miss.get_or_insert_with(|| name.to_string());
                Tern { codes: core::ptr::null(), #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))] tmac: core::ptr::null(), ws: core::ptr::null(), n: 0, k: 0 }
            }
        }
    }
    fn scalar(&mut self, name: &str) -> f32 {
        let p = self.f(name);
        if p.is_null() { 0.0 } else { unsafe { *p } }
    }
}

/// torch Conv2d weight [co][ci][kh][kw] -> [kh][kw][ci][co]
unsafe fn conv_cl(w: *const f32, co: usize, ci: usize, kh: usize, kw: usize) -> Vec<f32> {
    let mut o = vec![0.0f32; co * ci * kh * kw];
    if w.is_null() {
        return o;
    }
    for a in 0..co {
        for b in 0..ci {
            for y in 0..kh {
                for x in 0..kw {
                    o[((y * kw + x) * ci + b) * co + a] = *w.add(((a * ci + b) * kh + y) * kw + x);
                }
            }
        }
    }
    o
}

/// [d][n] -> [n][d] (zeros for a null pointer)
unsafe fn transpose(p: *const f32, d: usize, n: usize) -> Vec<f32> {
    let mut o = vec![0.0f32; n * d];
    if !p.is_null() {
        for c in 0..d {
            for i in 0..n {
                o[i * d + c] = *p.add(c * n + i);
            }
        }
    }
    o
}

/// CompactRelPositionalEncoding(48) rows for relative positions -(S + L - 1) .. S - 1 (icefall, in f32)
fn pos_emb(s: usize, l: usize) -> Vec<f32> {
    let n = 2 * s + l - 1;
    let mut pe = vec![0.0f32; n * POSD];
    let cl = (POSD as f32).sqrt();
    let ls = POSD as f32 / (2.0 * core::f32::consts::PI);
    for i in 0..n {
        let x = i as f32 - (s + l - 1) as f32;
        let xc = cl * x.signum() * ((x.abs() + cl).ln_() - cl.ln_());
        let xc = if x == 0.0 { 0.0 } else { xc };
        let at = (xc / ls).atan_();
        for f in 0..POSD / 2 {
            let a = at * (f + 1) as f32;
            pe[i * POSD + 2 * f] = a.cos_();
            pe[i * POSD + 2 * f + 1] = a.sin_();
        }
        pe[i * POSD + POSD - 1] = 1.0;
    }
    pe
}

#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_init(base: *const u8, len: usize) -> i32 {
    head::HD = None; // a head belongs to the encoder it was checked against
    gpu_plan::tz_gpu_plan_free();
    let (m, owned) = match parse(base, len) {
        Ok(x) => x,
        Err(e) => return e,
    };
    let mut w = W { m: &m, miss: None };
    let cfg = match Cfg::read(&w) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let ns = cfg.dims.len();
    let d0 = cfg.dims[0];
    let e = "encoder_embed.";
    let c2_t = w.tern5(&format!("{e}conv.7.weight"));
    let fe = Front {
        c0w: conv_cl(w.f(&format!("{e}conv.0.weight")), 8, 1, 3, 3),
        c0b: w.f(&format!("{e}conv.0.bias")),
        c1w: conv_cl(w.f(&format!("{e}conv.4.weight")), 32, 8, 3, 3),
        c1b: w.f(&format!("{e}conv.4.bias")),
        c2w: if c2_t.is_some() {
            let p = w.f(&format!("{e}conv.7.weight"));
            if !p.is_null() && w.dims(&format!("{e}conv.7.weight")) == [288, 128] {
                core::slice::from_raw_parts(p, 288 * 128).to_vec()
            } else {
                vec![0.0; 288 * 128]
            }
        } else {
            conv_cl(w.f(&format!("{e}conv.7.weight")), 128, 32, 3, 3)
        },
        c2b: w.f(&format!("{e}conv.7.bias")),
        dw: transpose(w.f(&format!("{e}convnext.depthwise_conv.weight")), 128, 49),
        dwb: w.f(&format!("{e}convnext.depthwise_conv.bias")),
        pw1: w.f(&format!("{e}convnext.pointwise_conv1.weight")),
        pw1b: w.f(&format!("{e}convnext.pointwise_conv1.bias")),
        pw2: w.f(&format!("{e}convnext.pointwise_conv2.weight")),
        pw2b: w.f(&format!("{e}convnext.pointwise_conv2.bias")),
        out: w.f(&format!("{e}out.weight")),
        outb: w.f(&format!("{e}out.bias")),
        norm_b: w.f(&format!("{e}out_norm.bias")),
        norm_s: w.scalar(&format!("{e}out_norm.log_scale")).exp_(),
        d0,
        valid: false,
        q7: None,
        ft: [
            c2_t,
            w.tern5(&format!("{e}convnext.pointwise_conv1.weight")),
            w.tern5(&format!("{e}convnext.pointwise_conv2.weight")),
            w.tern5(&format!("{e}out.weight")),
        ],
    };
    let mut fe = fe;
    if w.dims(&format!("{e}out.weight")) != vec![2432, d0] {
        w.miss.get_or_insert_with(|| format!("{e}out.weight shape"));
    }
    if w.miss.is_none() {
        let mut q7 = [pack_w7(fe.c2w.as_ptr(), 288, 128), pack_w7(fe.pw1, 128, 384), pack_w7(fe.pw2, 384, 128), pack_w7(fe.out, 2432, d0)];
        // stored as 7-bit codes: their own scales (the recomputed max / 63 can be an ulp off), so the int8 kernels match the fp32 file exactly
        for (q, n) in q7.iter_mut().zip(["conv.7.weight", "convnext.pointwise_conv1.weight", "convnext.pointwise_conv2.weight", "out.weight"]) {
            if let Some(sc) = w.s7(&format!("{e}{n}")) {
                q.ws.copy_from_slice(core::slice::from_raw_parts(sc, q.n));
            }
        }
        fe.q7 = Some(q7);
    }
    let mut stacks = Vec::new();
    let mut li = 0;
    // scratch sizes: the widest [s][n] a layer writes (tmp), the conv module's time-major gated input [K / 2 + s][d] (tmp2), the attention
    // weights [h][s][l + s] (att), and the largest activation block the ternary kernels quantise (M x K)
    let (mut tmpn, mut tmp2n, mut attn, mut big) = (0usize, 0usize, 0usize, 304 * 384);
    for i in 0..ns {
        let (d, h, kn) = (cfg.dims[i], cfg.heads[i], cfg.kern[i]);
        let (s, l) = (CHUNK / cfg.ds[i], LEFT / cfg.ds[i]);
        let hid = 3 * d / 4;
        let pe = pos_emb(s, l);
        let npos = 2 * s + l - 1;
        let mut layers = Vec::new();
        for j in 0..cfg.layers[i] {
            let p = if i == 0 { format!("encoder.encoders.0.layers.{j}.") } else { format!("encoder.encoders.{i}.encoder.layers.{j}.") };
            let lp = w.f(&format!("linear_pos.{li}"));
            if w.dims(&format!("linear_pos.{li}")) != vec![POSD, h * PD] {
                w.miss.get_or_insert_with(|| format!("linear_pos.{li} shape"));
            }
            li += 1;
            let mut pos = vec![0.0f32; npos * h * PD];
            if !lp.is_null() {
                for r in 0..npos {
                    for c in 0..h * PD {
                        let mut acc = 0.0f32;
                        for k in 0..POSD {
                            acc += pe[r * POSD + k] * *lp.add(k * h * PD + c);
                        }
                        pos[r * h * PD + c] = acc;
                    }
                }
            }
            let mut ffm = |n: usize| (w.t(&format!("{p}feed_forward{n}.in_proj.weight")), w.f(&format!("{p}feed_forward{n}.in_proj.bias")), w.t(&format!("{p}feed_forward{n}.out_proj.weight")), w.f(&format!("{p}feed_forward{n}.out_proj.bias")));
            let ffs = [ffm(1), ffm(2), ffm(3)];
            let mut conv = |n: usize| {
                let c = format!("{p}conv_module{n}.");
                let kh = kn / 2;
                Conv {
                    inp: w.t(&format!("{c}in_proj.weight")),
                    inp_b: w.f(&format!("{c}in_proj.bias")),
                    cw: transpose(w.f(&format!("{c}depthwise_conv.causal_conv.weight")), d, kh + 1),
                    causal_b: w.f(&format!("{c}depthwise_conv.causal_conv.bias")),
                    hw: transpose(w.f(&format!("{c}depthwise_conv.chunkwise_conv.weight")), d, kn),
                    chunk_b: w.f(&format!("{c}depthwise_conv.chunkwise_conv.bias")),
                    cs: transpose(w.f(&format!("{c}depthwise_conv.chunk_scale")), d, s),
                    out: w.t(&format!("{c}out_proj.weight")),
                    out_b: w.f(&format!("{c}out_proj.bias")),
                    cache: vec![0.0; kh * d],
                }
            };
            let convs = [conv(1), conv(2)];
            layers.push(Layer {
                aw: w.t(&format!("{p}self_attn_weights.in_proj.weight")),
                aw_b: w.f(&format!("{p}self_attn_weights.in_proj.bias")),
                pos,
                ff: ffs,
                na_in: w.t(&format!("{p}nonlin_attention.in_proj.weight")),
                na_in_b: w.f(&format!("{p}nonlin_attention.in_proj.bias")),
                na_out: w.t(&format!("{p}nonlin_attention.out_proj.weight")),
                na_out_b: w.f(&format!("{p}nonlin_attention.out_proj.bias")),
                sa_in: [w.t(&format!("{p}self_attn1.in_proj.weight")), w.t(&format!("{p}self_attn2.in_proj.weight"))],
                sa_in_b: [w.f(&format!("{p}self_attn1.in_proj.bias")), w.f(&format!("{p}self_attn2.in_proj.bias"))],
                sa_out: [w.t(&format!("{p}self_attn1.out_proj.weight")), w.t(&format!("{p}self_attn2.out_proj.weight"))],
                sa_out_b: [w.f(&format!("{p}self_attn1.out_proj.bias")), w.f(&format!("{p}self_attn2.out_proj.bias"))],
                conv: convs,
                norm_b: w.f(&format!("{p}norm.bias")),
                norm_s: w.scalar(&format!("{p}norm.log_scale")).exp_(),
                bp_mid: w.f(&format!("{p}bypass_mid.bypass_scale")),
                bp: w.f(&format!("{p}bypass.bypass_scale")),
                key: vec![0.0; 2 * (l + s) * QD * h],
                nl: vec![0.0; 2 * (l + s) * hid],
                val: [vec![0.0; 2 * (l + s) * VD * h], vec![0.0; 2 * (l + s) * VD * h]],
                off: 0,
            });
            let ly = layers.last().unwrap();
            let mut wide = [ly.aw.n, ly.na_in.n, ly.sa_in[0].n, ly.conv[0].inp.n, ly.ff[0].0.n, ly.ff[1].0.n, ly.ff[2].0.n];
            wide.sort_unstable();
            let kmax = [d, hid, VD * h, ly.ff[0].0.n, ly.ff[1].0.n, ly.ff[2].0.n].into_iter().max().unwrap();
            tmpn = tmpn.max(s * wide[6]);
            tmp2n = tmp2n.max((kn / 2 + s) * d).max(s * hid).max(s * VD * h);
            attn = attn.max(h * s * (l + s));
            big = big.max(s * kmax);
        }
        stacks.push(Stack {
            d,
            h,
            s,
            l,
            ds: cfg.ds[i],
            ds_w: if i > 0 { w.f(&format!("downsample.{}", i - 1)) } else { core::ptr::null() },
            comb: if i > 0 { w.f(&format!("encoder.encoders.{i}.out_combiner.bypass_scale")) } else { core::ptr::null() },
            layers,
        });
    }
    let ds_out = w.f(&format!("downsample.{}", ns - 1));
    let ctc_w = w.f("ctc_output.1.weight");
    let ctc_b = w.f("ctc_output.1.bias");
    if w.dims("ctc_output.1.weight") != vec![cfg.out_dim, cfg.vocab] {
        w.miss.get_or_insert_with(|| "ctc_output.1.weight shape".to_string());
    }
    if let Some(name) = w.miss {
        let b = name.as_bytes();
        let n = b.len().min(255);
        ERR[..n].copy_from_slice(&b[..n]);
        ERR[n] = 0;
        return 3;
    }
    let dmax = cfg.out_dim;
    ST = Some(State {
        fe,
        stacks,
        ds_out,
        ctc_w,
        ctc_b,
        processed: 0,
        gpu_pad: 0,
        fb: fbank::Fbank::new(),
        samples: Vec::new(),
        input: vec![0.0; WIN * MELS],
        lp: vec![0.0; OUT * cfg.vocab],
        q: QBuf { xq: vec![0; big], xq16: vec![0; big], #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))] luts: vec![i8x16_splat(0); big / 2], xs: vec![0.0; 364], rs: vec![0; 364] },
        a: vec![0.0; 43 * 80 * 8 + 64],
        b: vec![0.0; 21 * 39 * 32 + 64],
        // + 3 rows: the conv-as-GEMM (front) runs its rows in fours and writes the up to 3 padding rows after the last (they were
        // overwriting the next heap block: found by the native port under valgrind, 2026-12-06)
        c: vec![0.0; 22 * 19 * 128 + 3 * 128],
        t: vec![0.0; 22 * 19 * 384 + 64],
        att: vec![0.0; attn + 64],
        emb: vec![0.0; CHUNK * dmax],
        x0: vec![0.0; CHUNK * dmax],
        xs: vec![0.0; CHUNK * dmax],
        orig: vec![0.0; CHUNK * dmax],
        tmp: vec![0.0; tmpn + 64],
        tmp2: vec![0.0; tmp2n + 64],
        full: vec![0.0; CHUNK * dmax],
        taps: (0..ns + 2).map(|i| vec![0.0; if i == ns + 1 { OUT * dmax } else { CHUNK * dmax }]).collect(),
        _owned: owned,
        #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
        _tmac_buf: Vec::new(),
        cfg,
    });
    0
}

#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub extern "C" fn tz_has_tmac() -> i32 {
    if cfg!(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))) { 1 } else { 0 }
}

#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_err() -> *const u8 {
    ERR.as_ptr()
}

#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_reset() {
    let s = ST.as_mut().unwrap();
    s.processed = 0;
    s.fb.reset();
    s.fe.valid = false;
    for st in s.stacks.iter_mut() {
        for ly in st.layers.iter_mut() {
            ly.key.fill(0.0);
            ly.nl.fill(0.0);
            ly.val[0].fill(0.0);
            ly.val[1].fill(0.0);
            ly.off = 0;
            ly.conv[0].cache.fill(0.0);
            ly.conv[1].cache.fill(0.0);
        }
    }
}

#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_input() -> *mut f32 {
    ST.as_mut().unwrap().input.as_mut_ptr()
}
/// Room for n samples (16 kHz, [-1, 1]) to tz_feed.
#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_samples(n: usize) -> *mut f32 {
    let s = ST.as_mut().unwrap();
    if s.samples.len() < n {
        s.samples.resize(n, 0.0);
    }
    s.samples.as_mut_ptr()
}
/// The first n samples of tz_samples into the fbank; returns the frames so far.
#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_feed(n: usize) -> u32 {
    let s = ST.as_mut().unwrap();
    s.fb.push(&s.samples[..n]) as u32
}
/// Frames of `value` until the next window is full (end of stream); returns how many were added.
#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_pad(value: f32) -> u32 {
    ST.as_mut().unwrap().fb.pad(value) as u32
}
/// The next window into the input and the cursor on by 32: 1, or 0 when fewer than 45 frames are waiting.
#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_window() -> i32 {
    let s = ST.as_mut().unwrap();
    s.fb.window(&mut s.input) as i32
}
#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_logprobs() -> *const f32 {
    ST.as_ref().unwrap().lp.as_ptr()
}
/// The CTC head's classes per row (the config's vocab, blank included): tz_logprobs() is [8][tz_vocab()].
#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_vocab() -> usize {
    ST.as_ref().unwrap().cfg.vocab
}
#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_tap(i: usize) -> *const f32 {
    ST.as_ref().unwrap().taps[i].as_ptr()
}

/// channel-last 2-D conv, output rows ot0..: x [T][F][ci] -> y [To][Fo][co], kernel 3x3 [kh][kw][ci][co], stride (st, sf), freq padding
/// pf; then SwooshR. Two frequency positions at a time (the weight vectors loaded once for both; one when the pair would cross the
/// padding or the end), CB output vectors (4 CB channels) each, one accumulator per vector; the same taps in the same order per output.
unsafe fn conv3<const CB: usize>(x: *const f32, t: usize, f: usize, ci: usize, w: *const f32, b: *const f32, co: usize, st: usize, sf: usize, pf: usize, y: *mut f32, ot0: usize) {
    let to = (t - 3) / st + 1;
    let fo = (f + 2 * pf - 3) / sf + 1;
    for ot in ot0..to {
        let mut of = 0;
        while of < fo {
            if pf == 0 && of + 1 < fo {
                conv3_at::<CB, 2>(x, f, ci, w, b, co, st, sf, pf, y.add((ot * fo + of) * co), ot, of);
                of += 2;
            } else {
                conv3_at::<CB, 1>(x, f, ci, w, b, co, st, sf, pf, y.add((ot * fo + of) * co), ot, of);
                of += 1;
            }
        }
    }
}
/// NP output positions (ot, of..of + NP) of conv3 into y (consecutive)
#[inline(always)]
unsafe fn conv3_at<const CB: usize, const NP: usize>(x: *const f32, f: usize, ci: usize, w: *const f32, b: *const f32, co: usize, st: usize, sf: usize, pf: usize, y: *mut f32, ot: usize, of: usize) {
    let mut c = 0;
    while c < co {
        let mut acc = [[f32x4_splat(0.0); CB]; NP];
        for p in 0..NP {
            for j in 0..CB {
                acc[p][j] = v128_load(b.add(c + 4 * j) as *const v128);
            }
        }
        for kh in 0..3 {
            for kw in 0..3 {
                let fi = (of * sf + kw) as isize - pf as isize;
                if fi < 0 || fi >= f as isize {
                    continue; // NP == 1 here (pf > 0)
                }
                let xp = x.add(((ot * st + kh) * f + fi as usize) * ci);
                let wp = w.add((kh * 3 + kw) * ci * co + c);
                for i in 0..ci {
                    for j in 0..CB {
                        let wv = v128_load(wp.add(i * co + 4 * j) as *const v128);
                        for p in 0..NP {
                            acc[p][j] = madd(f32x4_splat(*xp.add(p * sf * ci + i)), wv, acc[p][j]);
                        }
                    }
                }
            }
        }
        for p in 0..NP {
            for j in 0..CB {
                v128_store(y.add(p * co + c + 4 * j) as *mut v128, swooshr4(acc[p][j]));
            }
        }
        c += 4 * CB;
    }
}

/// NP positions (ot, of..) of the ConvNeXt depthwise 7x7 (pad (0, 3)) over xc [22][19][128] into y (consecutive rows of 128): 16 channels
/// (4 accumulators) per position at a time, the tap's weights loaded once; per output the taps in the same order
#[inline(always)]
unsafe fn dw7_at<const NP: usize>(xc: *const f32, dw: *const f32, dwb: *const f32, y: *mut f32, ot: usize, of: usize) {
    let mut ch = 0;
    while ch < 128 {
        let mut acc = [[f32x4_splat(0.0); 4]; NP];
        for p in 0..NP {
            for j in 0..4 {
                acc[p][j] = v128_load(dwb.add(ch + 4 * j) as *const v128);
            }
        }
        for kh in 0..7 {
            for kw in 0..7 {
                let wp = dw.add((kh * 7 + kw) * 128 + ch);
                let mut wv = [f32x4_splat(0.0); 4];
                for j in 0..4 {
                    wv[j] = v128_load(wp.add(4 * j) as *const v128);
                }
                for p in 0..NP {
                    let fi = (of + p) as isize + kw as isize - 3;
                    if fi < 0 || fi >= 19 {
                        continue;
                    }
                    let xp = xc.add(((ot + kh) * 19 + fi as usize) * 128 + ch);
                    for j in 0..4 {
                        acc[p][j] = madd(v128_load(xp.add(4 * j) as *const v128), wv[j], acc[p][j]);
                    }
                }
            }
        }
        for p in 0..NP {
            for j in 0..4 {
                v128_store(y.add(p * 128 + ch + 4 * j) as *mut v128, acc[p][j]);
            }
        }
        ch += 16;
    }
}

/// BiasNorm in place on rows x d: x * (mean((x - b)^2))^-0.5 * scale
unsafe fn biasnorm(x: *mut f32, rows: usize, d: usize, b: *const f32, scale: f32) {
    for r in 0..rows {
        let xr = x.add(r * d);
        let mut q = f32x4_splat(0.0);
        let mut i = 0;
        while i < d {
            let t = f32x4_sub(v128_load(xr.add(i) as *const v128), v128_load(b.add(i) as *const v128));
            q = f32x4_add(q, f32x4_mul(t, t));
            i += 4;
        }
        let sc = f32x4_splat(scale / (hsum(q) / d as f32).sqrt());
        i = 0;
        while i < d {
            let p = xr.add(i) as *mut v128;
            v128_store(p, f32x4_mul(v128_load(p), sc));
            i += 4;
        }
    }
}

/// x = orig + (x - orig) * scale, rows x d
unsafe fn bypass(orig: *const f32, x: *mut f32, rows: usize, d: usize, scale: *const f32) {
    for r in 0..rows {
        let mut i = 0;
        while i < d {
            let o = v128_load(orig.add(r * d + i) as *const v128);
            let p = x.add(r * d + i) as *mut v128;
            v128_store(p, f32x4_add(o, f32x4_mul(f32x4_sub(v128_load(p), o), v128_load(scale.add(i) as *const v128))));
            i += 4;
        }
    }
}

/// softmax over n values in place. Weights below 1e-30 (masked keys at -1000, anything 69+ below the max) are flushed to zero: exp4
/// clamps at e^-87.3 ~ 1e-38, which would make the weighted sums produce denormals (microcode assists on x86; Naml's L10 lost a third of
/// its step to them). The sum runs in blocks of 4 (hsum each), then the tail.
unsafe fn softmax(x: *mut f32, n: usize) {
    let n4 = n & !3;
    let mut mv = f32x4_splat(f32::NEG_INFINITY);
    let mut i = 0;
    while i < n4 {
        mv = f32x4_max(mv, v128_load(x.add(i) as *const v128));
        i += 4;
    }
    let mut mx = f32x4_extract_lane::<0>(mv).max(f32x4_extract_lane::<1>(mv)).max(f32x4_extract_lane::<2>(mv)).max(f32x4_extract_lane::<3>(mv));
    for j in n4..n {
        mx = mx.max(*x.add(j));
    }
    let tiny = f32x4_splat(1e-30);
    let mut sum = 0.0f32;
    i = 0;
    while i < n4 {
        let p = x.add(i) as *mut v128;
        let e = exp4(f32x4_sub(v128_load(p), f32x4_splat(mx)));
        let e = v128_and(e, f32x4_ge(e, tiny));
        v128_store(p, e);
        sum += hsum(e);
        i += 4;
    }
    for j in n4..n {
        let e = (*x.add(j) - mx).exp_();
        let e = if e < 1e-30 { 0.0 } else { e };
        *x.add(j) = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    let iv = f32x4_splat(inv);
    i = 0;
    while i < n4 {
        let p = x.add(i) as *mut v128;
        v128_store(p, f32x4_mul(v128_load(p), iv));
        i += 4;
    }
    for j in n4..n {
        *x.add(j) *= inv;
    }
}

/// The front end (Conv2dSubsampling streaming_forward): input [45][80] -> out [16][d0] (d0 = the first stack's dim, 192). The integer kernels run the big layers on
/// 7-bit weights x int8 activations (kern::w7lin), mode 2 (f32) in fp32. After the first window, the conv rows whose receptive field lies in the
/// 13 overlapping frames come from the previous window's buffers (see the module note).
unsafe fn front(s: &mut State, out: *mut f32, mode: i32) {
    let int8 = mode != 2;
    let fe = &mut s.fe;
    let (a, b, c, t) = (s.a.as_mut_ptr(), s.b.as_mut_ptr(), s.c.as_mut_ptr(), s.t.as_mut_ptr());
    let reuse = fe.valid;
    // conv 1 -> 8, k3, pad (0, 1): [43][80][8]; rows 0..11 = the previous window's rows 32..43
    let r0 = if reuse { 11 } else { 0 };
    if reuse {
        core::ptr::copy_nonoverlapping(a.add(32 * 80 * 8), a, 11 * 80 * 8);
    }
    conv3::<2>(s.input.as_ptr(), WIN, MELS, 1, fe.c0w.as_ptr(), fe.c0b, 8, 1, 1, 1, a, r0);
    tick(16);
    // conv 8 -> 32, k3, stride 2: [21][39][32]; rows 0..5 = the previous rows 16..21
    let r1 = if reuse { 5 } else { 0 };
    if reuse {
        core::ptr::copy_nonoverlapping(b.add(16 * 39 * 32), b, 5 * 39 * 32);
    }
    conv3::<4>(a, 43, 80, 8, fe.c1w.as_ptr(), fe.c1b, 32, 2, 2, 0, b, r1);
    tick(17);
    // conv 32 -> 128, k3, stride (1, 2) into rows 3.. of xc [22][19][128]; rows 0..3 = the ConvNeXt's cache (the previous rows 16..19),
    // rows 3..6 = the previous rows 19..22 (same frames): one copy of rows 16..22 to 0..6
    let xc = c;
    let r2 = if reuse { 3 } else { 0 }; // first conv2 output row to compute
    if reuse {
        core::ptr::copy_nonoverlapping(xc.add(16 * 19 * 128), xc, 6 * 19 * 128);
    } else {
        core::ptr::write_bytes(xc, 0, 3 * 19 * 128);
    }
    let q7 = if int8 { fe.q7.as_ref() } else { None };
    if fe.ft[0].is_some() || q7.is_some() {
        // im2col [(19 - r2) * 19 (+ pad rows to a multiple of 4)][288] into t (free until the depthwise conv), then one GEMM with the
        // SwooshR epilogue
        let rows = (19 - r2) * 19;
        for ot in r2..19 {
            for of in 0..19 {
                let row = t.add(((ot - r2) * 19 + of) * 288);
                for kh in 0..3 {
                    for kw in 0..3 {
                        core::ptr::copy_nonoverlapping(b.add(((ot + kh) * 39 + of * 2 + kw) * 32), row.add((kh * 3 + kw) * 32), 32);
                    }
                }
            }
        }
        let m = rows.div_ceil(4) * 4;
        core::ptr::write_bytes(t.add(rows * 288), 0, (m - rows) * 288);
        tick(18);
        let epi = Epi { bias: fe.c2b, act: 3, ..NO_EPI };
        if let Some(ref tn) = fe.ft[0] {
            tlin(&mut s.q, mode, t, m, tn, xc.add((3 + r2) * 19 * 128), epi);
        } else {
            w7lin(&mut s.q, mode, t, m, &q7.unwrap()[0], xc.add((3 + r2) * 19 * 128), epi);
        }
    } else {
        conv3::<4>(b, 21, 39, 32, fe.c2w.as_ptr(), fe.c2b, 128, 1, 2, 0, xc.add(3 * 19 * 128), r2);
    }
    fe.valid = true;
    // ConvNeXt: T = 16, bypass = x[:16] (= xc rows 3..19)
    tick(19);
    // depthwise 7x7, pad (0, 3): [16][19][128] into t, two frequency positions at a time
    for ot in 0..16 {
        let mut of = 0;
        while of < 19 {
            if of + 1 < 19 {
                dw7_at::<2>(xc, fe.dw.as_ptr(), fe.dwb, t.add((ot * 19 + of) * 128), ot, of);
                of += 2;
            } else {
                dw7_at::<1>(xc, fe.dw.as_ptr(), fe.dwb, t.add((ot * 19 + of) * 128), ot, of);
                of += 1;
            }
        }
    }
    // pointwise 128 -> 384 (+ SwooshL) -> 128, + bypass: 304 positions; the hidden layer after t's first 16 x 19 x 128
    tick(20);
    let hb = t.add(16 * 19 * 128);
    if let Some(ref tn) = fe.ft[1] {
        tlin(&mut s.q, mode, t, 304, tn, hb, Epi { bias: fe.pw1b, act: 1, ..NO_EPI });
    } else if let Some(q7) = q7 {
        w7lin(&mut s.q, mode, t, 304, &q7[1], hb, Epi { bias: fe.pw1b, act: 1, ..NO_EPI });
    } else {
        dense(t, 304, 128, fe.pw1, fe.pw1b, 384, hb);
        act_inplace(hb, 304 * 384, 1);
    }
    tick(21);
    if let Some(ref tn) = fe.ft[2] {
        tlin(&mut s.q, mode, hb, 304, tn, t, Epi { bias: fe.pw2b, ..NO_EPI });
    } else if let Some(q7) = q7 {
        w7lin(&mut s.q, mode, hb, 304, &q7[2], t, Epi { bias: fe.pw2b, ..NO_EPI });
    } else {
        dense(hb, 304, 384, fe.pw2, fe.pw2b, 128, t);
    }
    tick(22);
    let mut i = 0;
    while i < 16 * 19 * 128 {
        let p = t.add(i) as *mut v128;
        v128_store(p, f32x4_add(v128_load(p), v128_load(xc.add(3 * 19 * 128 + i) as *const v128)));
        i += 4;
    }
    // [t][f][c] -> [t][c * 19 + f]
    tick(23);
    let flat = hb;
    for tt in 0..16 {
        for f in 0..19 {
            for ch in 0..128 {
                *flat.add(tt * 2432 + ch * 19 + f) = *t.add((tt * 19 + f) * 128 + ch);
            }
        }
    }
    tick(24);
    if let Some(ref tn) = fe.ft[3] {
        tlin(&mut s.q, mode, flat, 16, tn, out, Epi { bias: fe.outb, ..NO_EPI });
    } else if let Some(q7) = q7 {
        w7lin(&mut s.q, mode, flat, 16, &q7[3], out, Epi { bias: fe.outb, ..NO_EPI });
    } else {
        dense(flat, 16, 2432, fe.out, fe.outb, fe.d0, out);
    }
    tick(25);
    biasnorm(out, 16, fe.d0, fe.norm_b, fe.norm_s);
}

/// One encoder layer on x [S][d] (in place). mask: keys j < masked are padding.
unsafe fn layer(q: &mut QBuf, mode: i32, ly: &mut Layer, st: (usize, usize, usize, usize), x: *mut f32, orig: *mut f32, tmp: *mut f32, tmp2: *mut f32, att: *mut f32, masked: usize) {
    let (d, h, s, l) = st;
    let kl = l + s;
    let hid = 3 * d / 4;
    let off = ly.off;
    core::ptr::copy_nonoverlapping(x, orig, s * d);
    // attention weights: in_proj -> q [32h] | k [32h] | p [4h]
    let nq = (2 * QD + PD) * h;
    tl(1, q, mode, x, s, &ly.aw, tmp, Epi { bias: ly.aw_b, ..NO_EPI });
    let kd = QD * h;
    let key = ly.key.as_mut_ptr().add(off * kd);
    for t in 0..s {
        core::ptr::copy_nonoverlapping(tmp.add(t * nq + kd), key.add((l + t) * kd), kd);
    }
    // scores: q . k over the 32 dims + p . pos over the 4; keys four at a time (independent accumulators, the same per-key order)
    let pos = ly.pos.as_ptr();
    for hh in 0..h {
        for t in 0..s {
            let qv = tmp.add(t * nq + hh * QD);
            let pv = v128_load(tmp.add(t * nq + 2 * kd + hh * PD) as *const v128);
            let row = att.add((hh * s + t) * kl);
            let pe0 = pos.add(((s - 1) - t) * h * PD + hh * PD); // + j * h * PD
            let mut j = 0;
            while j < masked {
                *row.add(j) = -1000.0;
                j += 1;
            }
            while j + 4 <= kl {
                let mut acc = [f32x4_splat(0.0); 4];
                let kv = key.add(j * kd + hh * QD);
                let mut c = 0;
                while c < QD {
                    let qc = v128_load(qv.add(c) as *const v128);
                    for i in 0..4 {
                        acc[i] = f32x4_add(acc[i], f32x4_mul(qc, v128_load(kv.add(i * kd + c) as *const v128)));
                    }
                    c += 4;
                }
                for i in 0..4 {
                    let ps = f32x4_mul(pv, v128_load(pe0.add((j + i) * h * PD) as *const v128));
                    *row.add(j + i) = hsum(acc[i]) + hsum(ps);
                }
                j += 4;
            }
            while j < kl {
                let kv = key.add(j * kd + hh * QD);
                let mut acc = f32x4_splat(0.0);
                let mut c = 0;
                while c < QD {
                    acc = f32x4_add(acc, f32x4_mul(v128_load(qv.add(c) as *const v128), v128_load(kv.add(c) as *const v128)));
                    c += 4;
                }
                let ps = f32x4_mul(pv, v128_load(pe0.add(j * h * PD) as *const v128));
                *row.add(j) = hsum(acc) + hsum(ps);
                j += 1;
            }
            softmax(row, kl);
        }
    }
    // feed_forward1
    let (fi, fib, fo, fob) = ly.ff[0];
    tl(2, q, mode, x, s, &fi, tmp, Epi { bias: fib, act: 1, ..NO_EPI });
    tl(1, q, mode, tmp, s, &fo, core::ptr::null_mut(), Epi { bias: fob, act: 2, resid: x });
    // nonlin attention (head 0 of the weights): v = tanh(a) * b into the cache, then (att_0 . v) * c
    tl(1, q, mode, x, s, &ly.na_in, tmp, Epi { bias: ly.na_in_b, ..NO_EPI });
    let nl = ly.nl.as_mut_ptr().add(off * hid);
    for t in 0..s {
        let r = tmp.add(t * 3 * hid);
        let mut c = 0;
        while c < hid {
            let sv = tanh4(v128_load(r.add(c) as *const v128));
            v128_store(nl.add((l + t) * hid + c) as *mut v128, f32x4_mul(v128_load(r.add(hid + c) as *const v128), sv));
            c += 4;
        }
    }
    // two rows t at a time (the cache rows loaded once for both), 16 channels (4 accumulators) at a time
    let mut t = 0;
    while t < s {
        let (w0, w1) = (att.add(t * kl), att.add((t + 1) * kl));
        let (o0, o1) = (tmp2.add(t * hid), tmp2.add((t + 1) * hid));
        let (g0, g1) = (tmp.add(t * 3 * hid + 2 * hid), tmp.add((t + 1) * 3 * hid + 2 * hid));
        let mut c = 0;
        while c < hid {
            let nv = if c + 16 <= hid { 4 } else { 1 };
            let mut a0 = [f32x4_splat(0.0); 4];
            let mut a1 = [f32x4_splat(0.0); 4];
            for j in masked..kl {
                let (s0, s1) = (f32x4_splat(*w0.add(j)), f32x4_splat(*w1.add(j)));
                let vp = nl.add(j * hid + c);
                for i in 0..nv {
                    let v = v128_load(vp.add(4 * i) as *const v128);
                    a0[i] = f32x4_add(a0[i], f32x4_mul(s0, v));
                    a1[i] = f32x4_add(a1[i], f32x4_mul(s1, v));
                }
            }
            for i in 0..nv {
                v128_store(o0.add(c + 4 * i) as *mut v128, f32x4_mul(a0[i], v128_load(g0.add(c + 4 * i) as *const v128)));
                v128_store(o1.add(c + 4 * i) as *mut v128, f32x4_mul(a1[i], v128_load(g1.add(c + 4 * i) as *const v128)));
            }
            c += 4 * nv;
        }
        t += 2;
    }
    tl(3, q, mode, tmp2, s, &ly.na_out, core::ptr::null_mut(), Epi { bias: ly.na_out_b, act: 2, resid: x });
    // self_attn1, conv1, ff2, bypass_mid, self_attn2, conv2, ff3
    for half in 0..2 {
        // self attention with value cache `half`
        let vd = VD * h;
        tl(1, q, mode, x, s, &ly.sa_in[half], tmp, Epi { bias: ly.sa_in_b[half], ..NO_EPI });
        let v = ly.val[half].as_mut_ptr().add(off * vd);
        core::ptr::copy_nonoverlapping(tmp, v.add(l * vd), s * vd);
        for t in 0..s {
            for hh in 0..h {
                let wr = att.add((hh * s + t) * kl);
                let o = tmp2.add(t * vd + hh * VD);
                let mut acc = [f32x4_splat(0.0); 3];
                for j in masked..kl {
                    let wv = f32x4_splat(*wr.add(j));
                    let vp = v.add(j * vd + hh * VD);
                    for c in 0..3 {
                        acc[c] = f32x4_add(acc[c], f32x4_mul(wv, v128_load(vp.add(4 * c) as *const v128)));
                    }
                }
                for c in 0..3 {
                    v128_store(o.add(4 * c) as *mut v128, acc[c]);
                }
            }
        }
        tl(4, q, mode, tmp2, s, &ly.sa_out[half], core::ptr::null_mut(), Epi { bias: ly.sa_out_b[half], act: 2, resid: x });
        // convolution module
        let cv = &mut ly.conv[half];
        tl(1, q, mode, x, s, &cv.inp, tmp, Epi { bias: cv.inp_b, ..NO_EPI });
        let kh = cv.cache.len() / d; // K / 2
        let k = 2 * kh + 1;
        let kc = kh + 1; // causal kernel (K + 1) / 2
        // gated input, time-major into tmp2: xc [kh + s][d] = cache ++ x * sigmoid(gate)
        let xc = tmp2;
        core::ptr::copy_nonoverlapping(cv.cache.as_ptr(), xc, kh * d);
        for t in 0..s {
            let r = tmp.add(t * 2 * d);
            let o = xc.add((kh + t) * d);
            let mut c = 0;
            while c < d {
                v128_store(o.add(c) as *mut v128, f32x4_mul(v128_load(r.add(c) as *const v128), sigmoid4(v128_load(r.add(d + c) as *const v128))));
                c += 4;
            }
        }
        core::ptr::copy_nonoverlapping(xc.add(s * d), cv.cache.as_mut_ptr(), kh * d);
        // depthwise, 4 channels at a time: causal (kc taps over xc) + chunkwise (k taps over x zero-padded) * chunk scale -> tmp [s][d],
        // SwooshR. Per channel the same operations in the same order as the per-tap scalar form (bias first, taps ascending).
        let (cw, hw, cs) = (cv.cw.as_ptr(), cv.hw.as_ptr(), cv.cs.as_ptr());
        for t in 0..s {
            let i0 = kh.saturating_sub(t);
            let i1 = (kh + s).saturating_sub(t).min(k); // chunkwise taps i with 0 <= t + i - kh < s
            let o = tmp.add(t * d);
            let mut c = 0;
            while c < d {
                let mut a = v128_load(cv.causal_b.add(c) as *const v128);
                for i in 0..kc {
                    a = f32x4_add(a, f32x4_mul(v128_load(cw.add(i * d + c) as *const v128), v128_load(xc.add((t + i) * d + c) as *const v128)));
                }
                let mut b = v128_load(cv.chunk_b.add(c) as *const v128);
                for i in i0..i1 {
                    b = f32x4_add(b, f32x4_mul(v128_load(hw.add(i * d + c) as *const v128), v128_load(xc.add((t + i) * d + c) as *const v128)));
                }
                v128_store(o.add(c) as *mut v128, f32x4_add(f32x4_mul(b, v128_load(cs.add(t * d + c) as *const v128)), a));
                c += 4;
            }
        }
        act_inplace(tmp, s * d, 3);
        tl(5, q, mode, tmp, s, &cv.out, core::ptr::null_mut(), Epi { bias: cv.out_b, act: 2, resid: x });
        // feed forward 2 (after the first half) / 3 (after the second)
        let (fi, fib, fo, fob) = ly.ff[1 + half];
        tl(1, q, mode, x, s, &fi, tmp, Epi { bias: fib, act: 1, ..NO_EPI });
        tl(1, q, mode, tmp, s, &fo, core::ptr::null_mut(), Epi { bias: fob, act: 2, resid: x });
        if half == 0 {
            bypass(orig, x, s, d, ly.bp_mid);
            tick(6);
        }
    }
    biasnorm(x, s, d, ly.norm_b, ly.norm_s);
    bypass(orig, x, s, d, ly.bp);
    // the caches' window advances by s; slide back when the next window would not fit
    ly.off += s;
    if ly.off + kl + s > 2 * kl {
        let o = ly.off;
        ly.key.copy_within(o * kd..(o + l) * kd, 0);
        ly.nl.copy_within(o * hid..(o + l) * hid, 0);
        for v in ly.val.iter_mut() {
            v.copy_within(o * VD * h..(o + l) * VD * h, 0);
        }
        ly.off = 0;
    }
    tick(6);
}

#[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
unsafe fn ensure_tmac(s: &mut State) {
    if !s._tmac_buf.is_empty() {
        return;
    }
    let mut total = 0usize;
    let count_tern = |t: &Tern, total: &mut usize| {
        if !t.codes.is_null() && t.n % 16 == 0 && t.k % 16 == 0 {
            *total += (t.n / 16) * (t.k / 4) * 16;
        }
    };
    for ft in s.fe.ft.iter().flatten() {
        count_tern(ft, &mut total);
    }
    for stk in &s.stacks {
        for ly in &stk.layers {
            count_tern(&ly.aw, &mut total);
            for (t0, _, t1, _) in &ly.ff {
                count_tern(t0, &mut total);
                count_tern(t1, &mut total);
            }
            count_tern(&ly.na_in, &mut total);
            count_tern(&ly.na_out, &mut total);
            for t in &ly.sa_in {
                count_tern(t, &mut total);
            }
            for t in &ly.sa_out {
                count_tern(t, &mut total);
            }
            for c in &ly.conv {
                count_tern(&c.inp, &mut total);
                count_tern(&c.out, &mut total);
            }
        }
    }
    if total == 0 {
        return;
    }
    s._tmac_buf.resize(total, 0);
    let mut off = 0usize;
    let base = s._tmac_buf.as_mut_ptr();
    let repack = |t: &mut Tern, off: &mut usize| {
        if t.codes.is_null() || t.n % 16 != 0 || t.k % 16 != 0 {
            return;
        }
        let dst = base.add(*off);
        *off += (t.n / 16) * (t.k / 4) * 16;
        for t16 in 0..t.n / 16 {
            for k16 in 0..t.k / 16 {
                for col in 0..16 {
                    let t8 = t16 * 2 + col / 8;
                    let g = (col % 8) / 4;
                    let c = col % 4;
                    let src_base = ((t8 * (t.k / 16) + k16) * 2 + g) * 16 + 4 * c;
                    for b in 0..4 {
                        let mut v = 0u8;
                        for j in 0..4 {
                            v |= ((*t.codes.add(src_base + j) >> (2 * b)) & 3) << (2 * j);
                        }
                        *dst.add((t16 * (t.k / 4) + k16 * 4 + b) * 16 + col) = v;
                    }
                }
            }
        }
        t.tmac = dst;
    };
    for ft in s.fe.ft.iter_mut().flatten() {
        repack(ft, &mut off);
    }
    for stk in &mut s.stacks {
        for ly in &mut stk.layers {
            repack(&mut ly.aw, &mut off);
            for (t0, _, t1, _) in &mut ly.ff {
                repack(t0, &mut off);
                repack(t1, &mut off);
            }
            repack(&mut ly.na_in, &mut off);
            repack(&mut ly.na_out, &mut off);
            for t in &mut ly.sa_in {
                repack(t, &mut off);
            }
            for t in &mut ly.sa_out {
                repack(t, &mut off);
            }
            for c in &mut ly.conv {
                repack(&mut c.inp, &mut off);
                repack(&mut c.out, &mut off);
            }
        }
    }
}

/// The front end alone (the encoder runs on the GPU: ./gpu_plan.rs): the loaded window -> [16][d0] rows (returned; tap 0 too), and the
/// stream's position on by one window. tz_gpu_pad() is then the padding count of that window's attention (the GPU plan's A word 0).
#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_front(mode: i32) -> *const f32 {
    #[cfg(target_arch = "aarch64")]
    SME_F32.store(mode == 7, core::sync::atomic::Ordering::Relaxed);
    let s = ST.as_mut().unwrap();
    let emb = s.emb.as_mut_ptr();
    front(s, emb, mode);
    let d0 = s.fe.d0;
    s.taps[0][..CHUNK * d0].copy_from_slice(&s.emb[..CHUNK * d0]);
    s.gpu_pad = LEFT.saturating_sub(s.processed) as u32;
    s.processed += CHUNK;
    emb
}
#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_gpu_pad() -> u32 {
    ST.as_ref().unwrap().gpu_pad
}

#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_step(mode: i32) {
    #[cfg(target_arch = "aarch64")]
    SME_F32.store(mode == 7, core::sync::atomic::Ordering::Relaxed);
    let s = ST.as_mut().unwrap();
    #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
    if mode == 5 {
        ensure_tmac(s);
    }
    tick(1);
    let emb = s.emb.as_mut_ptr();
    front(s, emb, mode);
    tick(0);
    let d0 = s.fe.d0;
    s.taps[0][..CHUNK * d0].copy_from_slice(&s.emb[..CHUNK * d0]);
    // padding mask over LEFT + CHUNK positions at the embed rate: j < LEFT - processed are padding
    let pad = LEFT.saturating_sub(s.processed);
    let mut cur: *const f32 = emb; // [16][dprev]
    let mut dprev = d0;
    let (x0, xs, orig, tmp, tmp2, att) = (s.x0.as_mut_ptr(), s.xs.as_mut_ptr(), s.orig.as_mut_ptr(), s.tmp.as_mut_ptr(), s.tmp2.as_mut_ptr(), s.att.as_mut_ptr());
    for (i, stk) in s.stacks.iter_mut().enumerate() {
        let d = stk.d;
        // convert_num_channels to d
        let dc = d.min(dprev);
        for t in 0..CHUNK {
            core::ptr::copy_nonoverlapping(cur.add(t * dprev), x0.add(t * d), dc);
            if dc < d {
                core::ptr::write_bytes(x0.add(t * d + dc), 0, d - dc);
            }
        }
        let ds = stk.ds;
        let sn = stk.s;
        // downsample: xs[t] = sum_j w[j] x0[t ds + j]
        if ds > 1 {
            for t in 0..sn {
                let mut c = 0;
                while c < d {
                    let mut a = f32x4_splat(0.0);
                    for j in 0..ds {
                        a = f32x4_add(a, f32x4_mul(f32x4_splat(*stk.ds_w.add(j)), v128_load(x0.add((t * ds + j) * d + c) as *const v128)));
                    }
                    v128_store(xs.add(t * d + c) as *mut v128, a);
                    c += 4;
                }
            }
        } else {
            core::ptr::copy_nonoverlapping(x0, xs, CHUNK * d);
        }
        // the stack's mask: position j (of L + S) is padding iff j * ds < pad
        let masked = pad.div_ceil(ds);
        #[cfg(feature = "prof")]
        {
            prof::STACK = i;
        }
        for ly in stk.layers.iter_mut() {
            layer(&mut s.q, mode, ly, (d, stk.h, sn, stk.l), xs, orig, tmp, tmp2, att, masked);
        }
        // upsample + out_combiner into the stack's tap: y = o + (x[t / ds] - o) * comb
        let y = s.taps[1 + i].as_mut_ptr();
        if ds > 1 {
            for t in 0..CHUNK {
                let mut c = 0;
                while c < d {
                    let o = v128_load(x0.add(t * d + c) as *const v128);
                    let v = f32x4_add(o, f32x4_mul(f32x4_sub(v128_load(xs.add((t / ds) * d + c) as *const v128), o), v128_load(stk.comb.add(c) as *const v128)));
                    v128_store(y.add(t * d + c) as *mut v128, v);
                    c += 4;
                }
            }
        } else {
            core::ptr::copy_nonoverlapping(xs, y, CHUNK * d);
        }
        cur = y;
        dprev = d;
    }
    // full-dim output (icefall _get_full_dim_output): the last stack's output, then from each earlier stack with a wider dim the channels
    // above the width so far (full: out5[:256] ++ out4[256:384] ++ out3[384:512]; Lite: out5[:256] alone)
    let ns = s.cfg.dims.len();
    let od = s.cfg.out_dim;
    let full = s.full.as_mut_ptr();
    let mut cur_d = s.cfg.dims[ns - 1];
    for t in 0..CHUNK {
        core::ptr::copy_nonoverlapping(s.taps[ns].as_ptr().add(t * cur_d), full.add(t * od), cur_d);
    }
    for i in (0..ns - 1).rev() {
        let d = s.cfg.dims[i];
        if d > cur_d {
            for t in 0..CHUNK {
                core::ptr::copy_nonoverlapping(s.taps[1 + i].as_ptr().add(t * d + cur_d), full.add(t * od + cur_d), d - cur_d);
            }
            cur_d = d;
        }
    }
    let enc = s.taps[ns + 1].as_mut_ptr();
    let (w0, w1) = (f32x4_splat(*s.ds_out), f32x4_splat(*s.ds_out.add(1)));
    for t in 0..OUT {
        let mut c = 0;
        while c < od {
            let v = f32x4_add(f32x4_mul(w0, v128_load(full.add((2 * t) * od + c) as *const v128)), f32x4_mul(w1, v128_load(full.add((2 * t + 1) * od + c) as *const v128)));
            v128_store(enc.add(t * od + c) as *mut v128, v);
            c += 4;
        }
    }
    tick(1);
    let nv = s.cfg.vocab;
    dense(enc, OUT, od, s.ctc_w, s.ctc_b, nv, s.lp.as_mut_ptr());
    for t in 0..OUT {
        let r = &mut s.lp[t * nv..(t + 1) * nv];
        let mx = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lse = mx + r.iter().map(|v| (v - mx).exp_()).sum::<f32>().ln_();
        for v in r.iter_mut() {
            *v -= lse;
        }
    }
    s.processed += CHUNK;
    tick(7);
}

/// as fastconformer: lane 0 of the relaxed 8-bit dot of 127s by 0xFF bytes (65534 = x86 without VNNI -> r16 is faster), 0 without relaxed SIMD
#[cfg_attr(feature = "module-zipformer", no_mangle)]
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
