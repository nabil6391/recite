//! FireRedStreamVad (github FireRedTeam/FireRedVAD, Apache-2.0) in WebAssembly SIMD: the Kaldi fbank + global CMVN of its Python front end
//! (fireredvad/core/audio_feat.py: kaldi_native_fbank with 80 mel bins, 25 / 10 ms, dither 0, snip_edges, povey window, pre-emphasis 0.97,
//! DC removal, 512-point FFT, power, mel 1127 ln(1 + f / 700) from 20 Hz, energies floored at float epsilon, natural log) and its causal
//! DFSMN (8 FSMN blocks of 256-128 with 20-frame look-back memories, one 256 DNN layer, sigmoid), streamed with the memories' last 19 inputs
//! carried between calls. One thread, no allocation after `fr_init`.
//!
//! Weights: scripts/export-firered-vad.py (FRV1, fp16 or f32 matrices, decoded to f32 here; activations f32) or
//! scripts/export-firered-vad-ternary.py (FRV2: the ternary FireRedStreamVad of asr-training tfvad, every matrix and memory filter as 2-bit
//! trits {-1, 0, +1} + f32 scales per output row (+ per input column, or per row and 8-input group)); a pruned file has fewer fc2 rows
//! (the first memory's channels; the rest of the residual stream's first layer is 0) and dnn units, read from the file.
//!
//! Two builds (scripts/build-firered.sh); src/asr/vad/fireRedVad.ts loads the relaxed one where relaxed SIMD validates:
//!  - firered_vad_relaxed.wasm (SIMD128 + relaxed SIMD): f32x4.relaxed_madd in the float parts, and two kernels for the ternary matrices:
//!    `r8` (fastconformer's: 2-bit codes w + 1, 4 per byte; each input row, times the column scales, quantised to int8 per 128-input block; i32
//!    sums with i32x4.relaxed_dot_i8x16_i7x16_add_s, activation i8 x code 0..2 as the 7-bit operand, the same on x86 pmaddubsw and ARM
//!    sdot; the codes' +1 removed with the block's activation sum; quant8 for the two-pass and zero-point modes the accuracy needs) and
//!    `i16`. fr_init picks r8 where the relaxed dot product is ARM-like and i16 where it is x86-like (auto_kernel); fr_set_kernel overrides.
//!  - firered_vad_simd.wasm (SIMD128 only): the `i16` kernel (i16 activations, per-row absmax / 32767, x the trits widened to i16 at load,
//!    i32x4.dot_i16x8_s); the float parts with mul + add.
//! Zero-skip (both builds, both kernels): the inputs of the ReLU-fed matrices (fc2, the blocks' 256-128) are mostly exact zeros. Their
//! quantisation also lists each row's nonzero inputs (r8: the codes other than a zero input's), and when a batch's share of them is low
//! (sparse_wins; fr_set_sparse forces it either way) the sums run over the list only: acc += v_j x the trits of input j (columns laid out
//! [k][n] at load), two inputs per i32x4.dot_i16x8_s; r8 adds the zero code x the block's trit sums. The integer sums are the dense
//! kernels' exactly and the float epilogue is theirs, so the outputs are the same bit for bit.
//! In both, per-group-scaled ternary matrices (fc1), the ternary memory filters and the 256-1 output row are decoded to f32. The fbank is
//! f32 (as kaldi_native_fbank) with 4 frames in the 4 lanes of each vector: the 512-point real FFT as a 256-point complex radix-2 FFT + the
//! real-input split, the bit reversal folded into the frame load (4 x 4 transposes), the split's 1/4 folded into the mel weights, a vector
//! natural log. Maxima / ReLUs use f32x4.pmax (one maxps on x86; f32x4.max costs several instructions there for the NaN rules).
//! Driven by src/asr/vad/fireRedVad.ts; checked against the Python package by test/fireRedVad.test.ts (fp16) and
//! test/fireRedVadTernary.test.ts (ternary vs the torch ternary model), both builds and kernels; per-part profile: `--features prof`.
//!
//! Frame i (0-based since `fr_reset`) covers samples [160 i, 160 i + 400). `fr_process` takes the next samples, computes every frame they
//! complete, and writes one raw speech probability per frame (and optionally its features).
#![allow(clippy::missing_safety_doc, static_mut_refs, clippy::too_many_arguments)]
use crate::simd::*;

#[cfg(not(target_arch = "wasm32"))]
pub mod native;

/// The maths of the tables and the sigmoid: wasm32 uses std's own calls (the shipped modules), the native builds libm's (musl's
/// algorithms: the same bits as wasm32's, not the platform libm's last-bit differences), as zipformer / fastconformer.
mod m {
    #[cfg(target_arch = "wasm32")]
    mod f {
        pub fn ln(x: f64) -> f64 { x.ln() }
        pub fn cos(x: f64) -> f64 { x.cos() }
        pub fn sin(x: f64) -> f64 { x.sin() }
        pub fn powf(x: f64, e: f64) -> f64 { x.powf(e) }
        pub fn expf(x: f32) -> f32 { x.exp() }
    }
    #[cfg(not(target_arch = "wasm32"))]
    mod f {
        pub fn ln(x: f64) -> f64 { libm::log(x) }
        pub fn cos(x: f64) -> f64 { libm::cos(x) }
        pub fn sin(x: f64) -> f64 { libm::sin(x) }
        pub fn powf(x: f64, e: f64) -> f64 { libm::pow(x, e) }
        pub fn expf(x: f32) -> f32 { libm::expf(x) }
    }
    pub use f::*;
}

const FL: usize = 400;
const FS: usize = 160;
const NFFT: usize = 512;
/// The real FFT's complex half size.
const NC: usize = NFFT / 2;
/// Stride of the fbank's per-frame sample buffers.
const DS: usize = FL + 8;
const NB: usize = 80;
const H: usize = 256;
const P: usize = 128;
const NT: usize = 20;
const LB: usize = NT - 1;
const NBLK: usize = 8;
/// Frames per model batch (the matmuls reuse each weight row across the batch).
const TB: usize = 32;
/// Samples kept between calls: at most one batch of frames.
const MAXBUF: usize = (TB - 1) * FS + FL;
/// r8: activation quantisation block (one int8 scale + zero point + sum per row and QB inputs); the integer matrices have k = 128 or 256.
/// (Features qb32 / qb64 for experiments: smaller blocks were slower and less accurate than Q_DUAL on the memory outputs.)
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
const QB: usize = if cfg!(feature = "qb32") { 32 } else if cfg!(feature = "qb64") { 64 } else { 128 };
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
const fn qblock() -> usize {
    QB
}
#[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
const fn qblock() -> usize {
    16
}
/// Zero-skip: entries per row of Scratch::nzo (the blocks' ends, k / QB <= H / 16, + a leading 0).
const NZO: usize = H / 16 + 1;
/// Zero-skip: entries per row of Scratch::nzi / nzv (256 + the 8-entry slack of the branch-free stores).
const NZS: usize = H + 8;
/// Rows per r8 matmul tile.
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
const MR: usize = 4;
/// r8 activation quantisation modes (see quant8).
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
const Q_SYM: u8 = 0;
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
const Q_ZP: u8 = 1;
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
const Q_DUAL: u8 = 2;
/// The mode per matrix, by its input width: 128 = the memory output (the residual stream: outlier channels, absmax ~17x the mean |x|)
/// -> Q_DUAL; 256 = a ReLU output -> Q_ZP. (Features q128-*/q256-* for experiments.)
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
fn qmode(k: usize) -> u8 {
    if k == 128 {
        if cfg!(feature = "q128-sym") { Q_SYM } else if cfg!(feature = "q128-zp") { Q_ZP } else { Q_DUAL }
    } else if cfg!(feature = "q256-sym") { Q_SYM } else if cfg!(feature = "q256-dual") { Q_DUAL } else { Q_ZP }
}

/// `--features prof`: wall time per part (ms, summed) in PROF: 0 fbank, 1 fc1, 2 fc2, 3 blocks' 128-256, 4 blocks' 256-128, 5 memories,
/// 6 dnn, 7 output, 8 activation quantisation (inside the matrices' times), 9 FFT + power, 10 frame preparation (both inside fbank).
#[cfg(feature = "prof")]
mod prof {
    #[link(wasm_import_module = "env")]
    extern "C" {
        pub fn prof_now() -> f64;
    }
    pub static mut T: [f64; 16] = [0.0; 16];
}
#[cfg(feature = "prof")]
#[cfg_attr(feature = "module-firered", no_mangle)]
pub unsafe extern "C" fn fr_prof() -> *mut f64 {
    prof::T.as_mut_ptr()
}
macro_rules! tick {
    ($i:expr, $e:expr) => {{
        #[cfg(feature = "prof")]
        let t0 = unsafe { prof::prof_now() };
        let r = $e;
        #[cfg(feature = "prof")]
        unsafe { prof::T[$i] += prof::prof_now() - t0; }
        r
    }};
}

/// Ternary kernels: r8 (relaxed build only) and i16.
const K_R8: i32 = 0;
const K_I16: i32 = 1;
/// The kernel of the loaded weights (set by fr_init) and the one asked for by fr_set_kernel (-1: automatic).
static mut KERNEL: i32 = K_I16;
static mut WANT: i32 = -1;
/// Zero-skip on the ReLU-fed matrices: -1 automatic (per batch, by the share of nonzero inputs), 0 never (dense), 1 always.
static mut SPARSE: i32 = -1;
/// Automatic: zero-skip when the batch's nonzero inputs are at most this share of its inputs, in 1/256. On a Zen 3 VPS (i16, per 256-128
/// matrix and frame, with the quantisation) dense is ~1.05 us and zero-skip ~0.22 + 2.2 x the nonzero share us: even at ~37 %. (The
/// ReLU outputs are 91-96 % zeros in the blocks, 74 % in fc1's.)
const SP_MAX: usize = 96;

/// Zero-skip mode for the ReLU-fed ternary matrices (fc2 and the blocks' 256-128): -1 = automatic (the default), 0 = never, 1 = always.
/// The outputs are the same bit for bit either way (the same integer sums; only exact-zero products are skipped). Returns the mode.
#[cfg_attr(feature = "module-firered", no_mangle)]
pub unsafe extern "C" fn fr_set_sparse(m: i32) -> i32 {
    SPARSE = if m == 0 || m == 1 { m } else { -1 };
    SPARSE
}

/// Zero-skip for a batch of t rows of k inputs with nnz nonzero ones?
#[inline(always)]
unsafe fn sparse_wins(nnz: usize, t: usize, k: usize) -> bool {
    SPARSE == 1 || (SPARSE < 0 && nnz * 256 <= SP_MAX * t * k)
}

/// The automatic choice. The relaxed build runs r8 where the relaxed 8-bit dot product treats its 7-bit operand as signed (ARM: sdot, one
/// instruction per 16 products), and i16 where it is unsigned (x86 without VNNI: pmaddubsw + pmaddwd + paddd per 16 products, no faster
/// than i16 there and, with the two-pass quantisation the accuracy needs, slower: 2.96 vs 2.04 ms per second of audio on a Zen 3 VPS).
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
fn auto_kernel() -> i32 {
    if !r8_ok() {
        return K_I16;
    }
    let a = core::hint::black_box(i8x16_splat(1));
    let b = core::hint::black_box(i8x16_splat(-1));
    if i32x4_extract_lane::<0>(i32x4_relaxed_dot_i8x16_i7x16_add(a, b, i32x4_splat(0))) < 0 { K_R8 } else { K_I16 }
}
#[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
fn auto_kernel() -> i32 {
    K_I16
}

/// r8 needs the CPU's 8-bit dot product: always in the relaxed wasm module (the runtime validated it), on aarch64 (phones, Apple Silicon)
/// where it has dotprod (ARMv8.2: most phones since 2018, all Apple Silicon; the shim's `sdot`), elsewhere the portable lanes.
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
fn r8_ok() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        true
    }
}

#[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
fn r8_ok() -> bool {
    false
}

/// Ask for a ternary kernel for the next fr_init: 0 = r8 (relaxed build only), 1 = i16, -1 = automatic (the default). Returns the kernel
/// fr_init will use.
#[cfg_attr(feature = "module-firered", no_mangle)]
pub unsafe extern "C" fn fr_set_kernel(k: i32) -> i32 {
    WANT = if k == K_R8 && cfg!(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))) && r8_ok() { K_R8 } else if k == K_I16 { K_I16 } else { -1 };
    if WANT < 0 { auto_kernel() } else { WANT }
}

/// The kernel the loaded weights run on: 0 = r8, 1 = i16.
#[cfg_attr(feature = "module-firered", no_mangle)]
pub unsafe extern "C" fn fr_kernel() -> i32 {
    KERNEL
}

#[cfg_attr(feature = "module-firered", no_mangle)]
pub extern "C" fn alloc(n: usize) -> *mut u8 {
    unsafe { std::alloc::alloc_zeroed(std::alloc::Layout::from_size_align(n.max(16), 16).unwrap()) }
}
#[cfg_attr(feature = "module-firered", no_mangle)]
pub unsafe extern "C" fn dealloc(p: *mut u8, n: usize) {
    std::alloc::dealloc(p, std::alloc::Layout::from_size_align(n.max(16), 16).unwrap())
}

/// a * b + c (relaxed build: fused or not, as the hardware does it).
#[inline(always)]
unsafe fn madd(a: v128, b: v128, c: v128) -> v128 {
    #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
    {
        f32x4_relaxed_madd(a, b, c)
    }
    #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
    {
        f32x4_add(f32x4_mul(a, b), c)
    }
}
/// Max of the 4 lanes (no NaNs here: f32x4.pmax, one maxps on x86, where f32x4.max / f32.max need several instructions for the NaN and
/// signed-zero rules; likewise pmin and the ReLUs).
#[inline(always)]
unsafe fn hmax(v: v128) -> f32 {
    let m = f32x4_pmax(v, i32x4_shuffle::<2, 3, 0, 1>(v, v));
    f32x4_extract_lane::<0>(f32x4_pmax(m, i32x4_shuffle::<1, 0, 3, 2>(m, m)))
}
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
#[inline(always)]
unsafe fn hmin(v: v128) -> f32 {
    let m = f32x4_pmin(v, i32x4_shuffle::<2, 3, 0, 1>(v, v));
    f32x4_extract_lane::<0>(f32x4_pmin(m, i32x4_shuffle::<1, 0, 3, 2>(m, m)))
}
#[inline(always)]
unsafe fn hsum(v: v128) -> f32 {
    f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v) + f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v)
}
/// Round to the nearest integer (ties to even, as f32x4.nearest) as i32 lanes, |v| < 2^22: v + 1.5 * 2^23 puts the integer in the
/// mantissa (2 ops instead of nearest + the saturating truncation, which x86 has no single instruction for).
#[inline(always)]
unsafe fn round_i32(v: v128) -> v128 {
    i32x4_sub(f32x4_add(v, f32x4_splat(12582912.0)), i32x4_splat(0x4b40_0000))
}

/// y = x . W^T + b, W [n][k] (n padded to a multiple of 8).
struct Lin {
    k: usize,
    n: usize,
    b: Vec<f32>,
    /// Dense: W transposed [k][n] (empty for ternary).
    wt: Vec<f32>,
    /// Ternary: one scale per output (padded to n) and the column scales (empty: none; the input is multiplied by them before it is
    /// quantised).
    ts: Vec<f32>,
    tc: Vec<f32>,
    /// r8: 2-bit codes w + 1, per tile of 8 outputs: [n / 8][k / 16][2 groups of 4 outputs][16 bytes], byte j bits 2s..2s+1 = output
    /// 4 g + j / 4, input 16 kc + 4 s + j % 4 (fastconformer's "dot4" order, G = 2).
    #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
    codes: Vec<u8>,
    /// r8: the activation quantisation (Q_SYM, Q_ZP, Q_DUAL) and, for Q_ZP, the trit sums per (block, output) [k / QB][n].
    #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
    qm: u8,
    #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
    wsum: Vec<f32>,
    /// i16: the trits as i16 pairs [k / 2][n][2] (k padded to `kp`, a multiple of 8).
    tw: Vec<i16>,
    kp: usize,
    /// Zero-skip (ReLU-fed integer matrices; empty otherwise): the trits as i16 columns [k][n], and for r8 the integer trit sums per
    /// (block, output) [k / QB][n].
    wcol: Vec<i16>,
    #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
    tsum: Vec<i32>,
}
impl Lin {
    fn tern(&self) -> bool {
        self.wt.is_empty()
    }
}

/// A tensor as stored: dense f32 values, or trits (-1, 0, 1) + scales [rows][cols / g] (g = cols: one per row) + one per column (or empty)
/// + the group size g.
enum Ten {
    D(Vec<f32>),
    T(Vec<i8>, Vec<f32>, Vec<f32>, usize),
}
impl Ten {
    fn dense(self, cols: usize) -> Vec<f32> {
        match self {
            Ten::D(v) => v,
            Ten::T(t, s, c, g) => t.iter().enumerate().map(|(i, &x)| x as f32 * s[(i / cols) * (cols / g) + (i % cols) / g] * if c.is_empty() { 1.0 } else { c[i % cols] }).collect(),
        }
    }
}

struct Fbank {
    win: [f32; FL],
    /// 256-point FFT twiddles e^(-2 pi i j / 256), j < 128.
    cos: [f32; NC / 2],
    sin: [f32; NC / 2],
    /// Real-input split: cos / -sin of 2 pi k / 512, k < 256.
    rc: [f32; NC],
    rs: [f32; NC],
    rev: [u8; NC],
    /// Mel band b: bins first[b] .. first[b] + len[b], weights (x 0.25) at w[off[b]..].
    first: [usize; NB],
    len: [usize; NB],
    off: [usize; NB],
    w: Vec<f32>,
    mean: [f32; NB],
    istd: [f32; NB],
    /// 4 frames per vector: the complex FFT buffer, the power spectrum.
    zr: Vec<v128>,
    zi: Vec<v128>,
    pw: Vec<v128>,
    /// 4 frames' DC-removed, pre-emphasised, windowed samples, frame f from index f DS + 4 (index f DS + 3: the pre-emphasis' d[-1]).
    d: Vec<f32>,
}

struct State {
    fb: Fbank,
    fc1: Lin,
    fc2: Lin,
    blocks: Vec<(Lin, Lin)>,
    /// Memory filters [layer][tap][P] (tap NT - 1 = the current frame).
    taps: Vec<Vec<f32>>,
    /// Channels of the first memory (fc2's rows; < P when a pruned FRV2 file drops fc2 rows that never fire: the live channels come
    /// first in the residual stream, the rest of the first memory's output is 0) and the dnn width (< H when pruned). Multiples of 8.
    p0: usize,
    hd: usize,
    dnn: Lin,
    out_w: Vec<f32>,
    out_b: f32,
    /// Per layer: the memory's input, LB cached rows + up to TB new ones [LB + TB][P].
    hist: Vec<Vec<f32>>,
    samples: Vec<f32>,
    /// A matmul's quantised input rows: i16 [TB][256 + 8] + one scale per row (i16), or i8 [TB][256] + a scale and a sum per (row, block)
    /// (r8).
    q: Vec<i16>,
    qs: Vec<f32>,
    xq: Vec<i8>,
    xq2: Vec<i8>,
    xz: Vec<f32>,
    rsum: Vec<i32>,
    rsum2: Vec<i32>,
    /// Zero-skip: per input row the nonzero inputs' indices and values [TB][NZS] and, per (row, block), the end of the block's entries
    /// [TB][NZO] (entry 0 = 0); r8: per (row, block) the code of a zero input.
    nzi: Vec<u16>,
    nzv: Vec<i16>,
    nzo: Vec<u32>,
    q0: Vec<i32>,
    feat: Vec<f32>,
    a: Vec<f32>,
    mem: Vec<f32>,
}

static mut S: Option<Box<State>> = None;

fn mel(f: f64) -> f64 {
    1127.0 * m::ln(1.0 + f / 700.0)
}

fn half(h: u16) -> f32 {
    let s = ((h as u32) & 0x8000) << 16;
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 { s } else {
            // subnormal: normalise
            let mut e2 = -14i32;
            let mut m2 = m;
            while m2 & 0x400 == 0 { m2 <<= 1; e2 -= 1; }
            s | (((e2 + 127) as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 { s | 0x7f80_0000 | (m << 13) } else { s | (((e - 15 + 127) as u32) << 23) | (m << 13) };
    f32::from_bits(bits)
}

struct Reader<'a> {
    d: &'a [u8],
    o: usize,
    fp16: bool,
    /// FRV2: every tensor carries its kind (0 f32, 1 fp16, 2 ternary).
    v2: bool,
}
impl Reader<'_> {
    /// FRV2 tensor [rows, cols]: u32 rows, u32 cols, u32 kind; kind 2 = f32 scales [rows] + 2-bit codes (4 per byte, element i at bits
    /// 2 (i % 4); 0 -> 0, 1 -> +1, 3 -> -1) for rows * cols elements, row-major; kind 3 = the same with f32 column scales [cols] after the
    /// row scales (W = row scale * trit * column scale); kind 4 = u32 G, u32 1 if column scales follow, scales [rows][cols / G], (column
    /// scales), codes.
    fn tensor2(&mut self, rows: usize, cols: usize) -> Option<Ten> {
        if self.u32()? != rows || self.u32()? != cols { return None; }
        let n = rows * cols;
        match self.u32()? {
            0 => {
                let b = self.d.get(self.o..self.o + 4 * n)?;
                self.o += 4 * n;
                Some(Ten::D((0..n).map(|i| f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])).collect()))
            }
            1 => {
                let b = self.d.get(self.o..self.o + 2 * n)?;
                self.o += 2 * n;
                Some(Ten::D((0..n).map(|i| half(u16::from_le_bytes([b[2 * i], b[2 * i + 1]]))).collect()))
            }
            kind @ (2..=4) => {
                let (g, col) = if kind == 4 { (self.u32()?, self.u32()? == 1) } else { (cols, kind == 3) };
                if g == 0 || cols % g != 0 || (g != cols && g % 8 != 0) { return None; }
                let ns = rows * (cols / g);
                let b = self.d.get(self.o..self.o + 4 * ns)?;
                let s: Vec<f32> = (0..ns).map(|i| f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])).collect();
                self.o += 4 * ns;
                let mut cs = Vec::new();
                if col {
                    let b = self.d.get(self.o..self.o + 4 * cols)?;
                    cs = (0..cols).map(|i| f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])).collect();
                    self.o += 4 * cols;
                }
                let nb = n.div_ceil(4);
                let c = self.d.get(self.o..self.o + nb)?;
                self.o += nb;
                let mut t = Vec::with_capacity(n);
                for i in 0..n {
                    t.push(match (c[i / 4] >> (2 * (i % 4))) & 3 { 0 => 0i8, 1 => 1, 3 => -1, _ => return None });
                }
                Some(Ten::T(t, s, cs, g))
            }
            _ => None,
        }
    }
    fn u32(&mut self) -> Option<usize> {
        let v = u32::from_le_bytes(self.d.get(self.o..self.o + 4)?.try_into().ok()?);
        self.o += 4;
        Some(v as usize)
    }
    /// A tensor [rows, cols]; matrices in the file's precision, the rest f32.
    fn tensor(&mut self, rows: usize, cols: usize, matrix: bool) -> Option<Vec<f32>> {
        if self.u32()? != rows || self.u32()? != cols { return None; }
        let n = rows * cols;
        let mut v = Vec::with_capacity(n);
        if matrix && self.fp16 {
            let b = self.d.get(self.o..self.o + 2 * n)?;
            for i in 0..n { v.push(half(u16::from_le_bytes([b[2 * i], b[2 * i + 1]]))); }
            self.o += 2 * n;
        } else {
            let b = self.d.get(self.o..self.o + 4 * n)?;
            for i in 0..n { v.push(f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])); }
            self.o += 4 * n;
        }
        Some(v)
    }
    /// Dense f32 values of a non-matrix tensor (bias, CMVN, ...) in either format.
    fn vec(&mut self, rows: usize, cols: usize, matrix: bool) -> Option<Vec<f32>> {
        if self.v2 { Some(self.tensor2(rows, cols)?.dense(cols)) } else { self.tensor(rows, cols, matrix) }
    }
    /// `relu_in`: the input is a ReLU output (mostly exact zeros): also lay the trits out for the zero-skip kernel.
    fn lin(&mut self, n: usize, k: usize, bias: bool, relu_in: bool) -> Option<Lin> {
        let np = n.div_ceil(8) * 8;
        let w = if self.v2 { self.tensor2(n, k)? } else { Ten::D(self.tensor(n, k, true)?) };
        let b = if bias { self.vec(1, n, false)? } else { vec![0.0; n] };
        let mut bp = vec![0.0f32; np];
        bp[..n].copy_from_slice(&b);
        let mut l = Lin {
            k, n: np, b: bp, wt: Vec::new(), ts: Vec::new(), tc: Vec::new(),
            #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
            codes: Vec::new(),
            #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
            qm: Q_SYM,
            #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
            wsum: Vec::new(),
            tw: Vec::new(),
            kp: 0,
            wcol: Vec::new(),
            #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
            tsum: Vec::new(),
        };
        // ternary with one scale per output row (+ column scales): the integer kernel; the rest (dense, group scales) as f32
        let r8 = unsafe { KERNEL } == K_R8;
        let int_ok = if r8 { k % 16 == 0 && k % qblock() == 0 && n == np } else { k % 8 == 0 };
        match w {
            Ten::T(t, s, tc, g) if g == k && int_ok => {
                let mut ts = vec![0.0f32; np];
                ts[..n].copy_from_slice(&s);
                l.ts = ts;
                l.tc = tc;
                #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
                if r8 {
                    let mut codes = vec![0u8; np * k / 4];
                    for o in 0..n {
                        for c in 0..k {
                            let (tile, g, j0) = (o / 8, (o % 8) / 4, o % 4);
                            let (kc, s, kj) = (c / 16, (c % 16) / 4, c % 4);
                            let byte = ((tile * (k / 16) + kc) * 2 + g) * 16 + j0 * 4 + kj;
                            codes[byte] |= ((t[o * k + c] + 1) as u8) << (2 * s);
                        }
                    }
                    l.codes = codes;
                    l.qm = qmode(k);
                    if l.qm == Q_ZP {
                        let mut ws = vec![0.0f32; (k / QB) * np];
                        for o in 0..n { for c in 0..k { ws[(c / QB) * np + o] += t[o * k + c] as f32; } }
                        l.wsum = ws;
                    }
                }
                // zero-skip: r8 only with the single-pass modes (a zero input has one code per block)
                #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
                let zs_ok = !r8 || l.qm != Q_DUAL;
                #[cfg(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))))]
                let zs_ok = true;
                if relu_in && zs_ok && k <= H {
                    let mut wc = vec![0i16; k * np];
                    for r in 0..n { for c in 0..k { wc[c * np + r] = t[r * k + c] as i16; } }
                    l.wcol = wc;
                    #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
                    if r8 {
                        let mut ts = vec![0i32; (k / QB) * np];
                        for o in 0..n { for c in 0..k { ts[(c / QB) * np + o] += t[o * k + c] as i32; } }
                        l.tsum = ts;
                    }
                }
                if !r8 {
                    let kp = k.div_ceil(8) * 8;
                    let mut tw = vec![0i16; kp * np];
                    for r in 0..n { for c in 0..k { tw[((c / 2) * np + r) * 2 + (c & 1)] = t[r * k + c] as i16; } }
                    l.tw = tw;
                    l.kp = kp;
                }
            }
            w => {
                let w = w.dense(k);
                let mut wt = vec![0.0f32; k * np];
                for r in 0..n { for c in 0..k { wt[c * np + r] = w[r * k + c]; } }
                l.wt = wt;
            }
        }
        Some(l)
    }
    /// Memory filters of `cn` channels, as [tap][cn].
    fn taps(&mut self, cn: usize) -> Option<Vec<f32>> {
        let t = self.vec(cn, NT, false)?;
        let mut o = vec![0.0f32; NT * cn];
        for c in 0..cn { for k in 0..NT { o[k * cn + c] = t[c * NT + k]; } }
        Some(o)
    }
    /// A pruned width: the next tensor's row count (not consumed), a multiple of 8 in 8..=max.
    fn width(&self, max: usize) -> Option<usize> {
        let n = u32::from_le_bytes(self.d.get(self.o..self.o + 4)?.try_into().ok()?) as usize;
        if n == 0 || n > max || n % 8 != 0 { return None; }
        Some(n)
    }
}

fn load(d: &[u8]) -> Option<State> {
    let v2 = match d.get(0..4)? { b"FRV1" => false, b"FRV2" => true, _ => return None };
    let mut r = Reader { d, o: 4, fp16: false, v2 };
    let flag = r.u32()?;
    if v2 { if flag != 0 { return None; } } else { r.fp16 = match flag { 0 => false, 1 => true, _ => return None }; }
    let fc1 = r.lin(H, NB, true, false)?;
    let p0 = r.width(P)?;
    let fc2 = r.lin(p0, H, true, true)?;
    let mut taps = vec![r.taps(p0)?];
    let mut blocks = Vec::new();
    for _ in 1..NBLK {
        let a = r.lin(H, P, true, false)?;
        let b = r.lin(P, H, false, true)?;
        taps.push(r.taps(P)?);
        blocks.push((a, b));
    }
    let hd = r.width(H)?;
    let dnn = r.lin(hd, P, true, false)?;
    let out_w = r.vec(1, hd, true)?;
    let out_b = r.vec(1, 1, false)?[0];
    let mean = r.vec(1, NB, false)?;
    let istd = r.vec(1, NB, false)?;
    if r.o != d.len() { return None; }

    // fbank tables (Kaldi MelBanks, povey window), computed in f64, used in f32
    let pi = core::f64::consts::PI;
    let mut win = [0.0f32; FL];
    let a = 2.0 * pi / (FL as f64 - 1.0);
    for (i, w) in win.iter_mut().enumerate() { *w = m::powf(0.5 - 0.5 * m::cos(a * i as f64), 0.85) as f32; }
    let mut rev = [0u8; NC];
    for (i, v) in rev.iter_mut().enumerate() { *v = (i as u8).reverse_bits(); }
    let (mut cos, mut sin) = ([0.0f32; NC / 2], [0.0f32; NC / 2]);
    for j in 0..NC / 2 {
        cos[j] = m::cos(2.0 * pi * j as f64 / NC as f64) as f32;
        sin[j] = -m::sin(2.0 * pi * j as f64 / NC as f64) as f32;
    }
    let (mut rc, mut rs) = ([0.0f32; NC], [0.0f32; NC]);
    for k in 0..NC {
        rc[k] = m::cos(2.0 * pi * k as f64 / NFFT as f64) as f32;
        rs[k] = -m::sin(2.0 * pi * k as f64 / NFFT as f64) as f32;
    }
    let (lo, hi) = (mel(20.0), mel(8000.0));
    let delta = (hi - lo) / (NB as f64 + 1.0);
    let (mut first, mut len, mut off) = ([0usize; NB], [0usize; NB], [0usize; NB]);
    let mut wv = Vec::new();
    for b in 0..NB {
        let (l, c, rr) = (lo + b as f64 * delta, lo + (b as f64 + 1.0) * delta, lo + (b as f64 + 2.0) * delta);
        let mut f0 = usize::MAX;
        off[b] = wv.len();
        for i in 0..NFFT / 2 {
            let m = mel(16000.0 / NFFT as f64 * i as f64);
            if m > l && m < rr {
                if f0 == usize::MAX { f0 = i; }
                // x 0.25: the real-input split computes 2 X
                wv.push((0.25 * if m <= c { (m - l) / (c - l) } else { (rr - m) / (rr - c) }) as f32);
            }
        }
        first[b] = f0;
        len[b] = wv.len() - off[b];
    }
    let mut fm = [0.0f32; NB];
    let mut fi = [0.0f32; NB];
    fm.copy_from_slice(&mean);
    fi.copy_from_slice(&istd);
    let z = f32x4_splat(0.0);
    let fb = Fbank {
        win, cos, sin, rc, rs, rev, first, len, off, w: wv, mean: fm, istd: fi,
        zr: vec![z; NC], zi: vec![z; NC], pw: vec![z; NC], d: vec![0.0; 4 * DS],
    };
    Some(State {
        fb, fc1, fc2, blocks, taps, p0, hd, dnn, out_w, out_b,
        hist: (0..NBLK).map(|_| vec![0.0f32; (LB + TB) * P]).collect(),
        samples: Vec::with_capacity(MAXBUF),
        q: vec![0; TB * (H + 8)],
        qs: vec![0.0; TB * (H / 16)],
        xq: vec![0; TB * H],
        xq2: vec![0; TB * H],
        xz: vec![0.0; TB * (H / 16)],
        rsum: vec![0; TB * (H / 16)],
        rsum2: vec![0; TB * (H / 16)],
        nzi: vec![0; TB * NZS],
        nzv: vec![0; TB * NZS],
        nzo: vec![0; TB * NZO],
        q0: vec![0; TB * (H / 16)],
        feat: vec![0.0; TB * NB],
        a: vec![0.0; TB * H],
        mem: vec![0.0; TB * P],
    })
}

/// Load a weight file (FRV1 / FRV2). 0 = ok, 1 = rejected.
#[cfg_attr(feature = "module-firered", no_mangle)]
pub unsafe extern "C" fn fr_init(p: *const u8, n: usize) -> i32 {
    compact_init();
    let prev = KERNEL;
    KERNEL = if WANT < 0 { auto_kernel() } else { WANT };
    match load(core::slice::from_raw_parts(p, n)) {
        Some(s) => { S = Some(Box::new(s)); 0 }
        None => { KERNEL = prev; 1 }
    }
}

/// A new stream: no pending samples, empty memories.
#[cfg_attr(feature = "module-firered", no_mangle)]
pub unsafe extern "C" fn fr_reset() {
    if let Some(s) = S.as_mut() {
        s.samples.clear();
        for h in s.hist.iter_mut() { h.fill(0.0); }
    }
}

/// Natural log of f32x4 (Cephes logf: x = m 2^e, m in [sqrt(1/2), sqrt(2)), degree-8 polynomial; ~1 ulp), x positive and normal.
#[inline(always)]
unsafe fn log4(x: v128) -> v128 {
    let mut e = f32x4_convert_i32x4(i32x4_sub(u32x4_shr(x, 23), i32x4_splat(126)));
    // the mantissa in [0.5, 1)
    let m = v128_or(v128_and(x, u32x4_splat(0x007f_ffff)), i32x4_splat(0x3f00_0000));
    let small = f32x4_lt(m, f32x4_splat(core::f32::consts::FRAC_1_SQRT_2));
    e = f32x4_sub(e, v128_and(small, f32x4_splat(1.0)));
    let x = f32x4_add(f32x4_sub(m, f32x4_splat(1.0)), v128_and(small, m));
    let z = f32x4_mul(x, x);
    let mut y = f32x4_splat(7.037_683_6e-2);
    for c in [-1.151_461e-1f32, 1.167_699_9e-1, -1.242_014_1e-1, 1.424_932_3e-1, -1.666_805_8e-1, 2.000_071_5e-1, -2.499_999_4e-1, 3.333_333_1e-1] {
        y = f32x4_add(f32x4_mul(y, x), f32x4_splat(c));
    }
    y = f32x4_mul(f32x4_mul(y, x), z);
    y = f32x4_add(y, f32x4_mul(e, f32x4_splat(-2.121_944_4e-4)));
    y = f32x4_sub(y, f32x4_mul(z, f32x4_splat(0.5)));
    f32x4_add(f32x4_add(x, y), f32x4_mul(e, f32x4_splat(0.693_359_4)))
}

/// Rows of a 4 x 4 matrix of f32 (one per vector) to its columns.
#[inline(always)]
unsafe fn transpose4(m: [v128; 4]) -> [v128; 4] {
    let t0 = i32x4_shuffle::<0, 4, 1, 5>(m[0], m[1]);
    let t1 = i32x4_shuffle::<0, 4, 1, 5>(m[2], m[3]);
    let t2 = i32x4_shuffle::<2, 6, 3, 7>(m[0], m[1]);
    let t3 = i32x4_shuffle::<2, 6, 3, 7>(m[2], m[3]);
    [i32x4_shuffle::<0, 1, 4, 5>(t0, t1), i32x4_shuffle::<2, 3, 6, 7>(t0, t1), i32x4_shuffle::<0, 1, 4, 5>(t2, t3), i32x4_shuffle::<2, 3, 6, 7>(t2, t3)]
}

impl Fbank {
    /// Frames starting at x[st + 160 f], f < nf (<= 4), into out[f][0..80]: one frame per vector lane.
    unsafe fn frames4(&mut self, x: &[f32], st: usize, nf: usize, out: *mut f32) {
        let d = self.d.as_mut_ptr();
        tick!(10, {
            for f in 0..nf {
                let xs = x.as_ptr().add(st + f * FS);
                let d = d.add(f * DS);
                // DC removal, pre-emphasis (d[i] - 0.97 d[i - 1], d[-1] = d[0]), povey window: kaldi's order of operations, in f32
                let mut sv = f32x4_splat(0.0);
                let mut i = 0;
                while i < FL { sv = f32x4_add(sv, v128_load(xs.add(i) as *const v128)); i += 4; }
                let mv = f32x4_splat(hsum(sv) / FL as f32);
                let mut i = 0;
                while i < FL { v128_store(d.add(4 + i) as *mut v128, f32x4_sub(v128_load(xs.add(i) as *const v128), mv)); i += 4; }
                *d.add(3) = *d.add(4);
                // in place from the end: chunk i reads d[i - 1 .. i + 3), not yet overwritten
                let pe = f32x4_splat(0.97);
                let mut i = FL;
                while i > 0 {
                    i -= 4;
                    let y = f32x4_sub(v128_load(d.add(4 + i) as *const v128), f32x4_mul(pe, v128_load(d.add(3 + i) as *const v128)));
                    v128_store(d.add(4 + i) as *mut v128, f32x4_mul(y, v128_load(self.win.as_ptr().add(i) as *const v128)));
                }
            }
            // z[j] = y[2 j] + i y[2 j + 1], frame f in lane f, stored bit-reversed: 4 j of 4 frames at a time (even / odd split, 4 x 4
            // transposes). Lanes >= nf hold a stale frame (finite; their results are not written out). Zero beyond 400 samples.
            let (re, im) = (self.zr.as_mut_ptr(), self.zi.as_mut_ptr());
            for j4 in 0..FL / 8 {
                let mut e = [f32x4_splat(0.0); 4];
                let mut o = [f32x4_splat(0.0); 4];
                for f in 0..4 {
                    let p = d.add(f * DS + 4 + 8 * j4);
                    let (v0, v1) = (v128_load(p as *const v128), v128_load(p.add(4) as *const v128));
                    e[f] = i32x4_shuffle::<0, 2, 4, 6>(v0, v1);
                    o[f] = i32x4_shuffle::<1, 3, 5, 7>(v0, v1);
                }
                let (te, to) = (transpose4(e), transpose4(o));
                for jj in 0..4 {
                    let r = self.rev[4 * j4 + jj] as usize;
                    *re.add(r) = te[jj];
                    *im.add(r) = to[jj];
                }
            }
            let z = f32x4_splat(0.0);
            for j in FL / 2..NC {
                let r = self.rev[j] as usize;
                *re.add(r) = z;
                *im.add(r) = z;
            }
        });
        tick!(9, self.fft_power());
        // mel energies, floor, log, CMVN
        let pw = self.pw.as_ptr();
        let eps = f32x4_splat(f32::EPSILON);
        for b in 0..NB {
            let (f0, w) = (self.first[b], self.w.as_ptr().add(self.off[b]));
            let mut e = f32x4_splat(0.0);
            for i in 0..self.len[b] { e = madd(v128_load32_splat(w.add(i) as *const u32), *pw.add(f0 + i), e); }
            let v = f32x4_mul(f32x4_sub(log4(f32x4_pmax(eps, e)), f32x4_splat(self.mean[b])), f32x4_splat(self.istd[b]));
            let o = out.add(b);
            *o = f32x4_extract_lane::<0>(v);
            if nf > 1 { *o.add(NB) = f32x4_extract_lane::<1>(v); }
            if nf > 2 { *o.add(2 * NB) = f32x4_extract_lane::<2>(v); }
            if nf > 3 { *o.add(3 * NB) = f32x4_extract_lane::<3>(v); }
        }
    }

    /// The 256-point complex FFT of zr + i zi (bit-reversed input), then the real-input split: pw[k] = 4 |X[k]|^2, k < 256.
    #[inline(always)]
    unsafe fn fft_power(&mut self) {
        let (re, im) = (self.zr.as_mut_ptr(), self.zi.as_mut_ptr());
        // stages 1 and 2 (twiddles 1, -i) as one radix-4 pass
        let mut s = 0;
        while s < NC {
            let (a0r, a0i, a1r, a1i) = (*re.add(s), *im.add(s), *re.add(s + 1), *im.add(s + 1));
            let (a2r, a2i, a3r, a3i) = (*re.add(s + 2), *im.add(s + 2), *re.add(s + 3), *im.add(s + 3));
            let (b0r, b0i, b1r, b1i) = (f32x4_add(a0r, a1r), f32x4_add(a0i, a1i), f32x4_sub(a0r, a1r), f32x4_sub(a0i, a1i));
            let (b2r, b2i, b3r, b3i) = (f32x4_add(a2r, a3r), f32x4_add(a2i, a3i), f32x4_sub(a2r, a3r), f32x4_sub(a2i, a3i));
            // b3 * -i = (b3i, -b3r)
            *re.add(s) = f32x4_add(b0r, b2r);
            *im.add(s) = f32x4_add(b0i, b2i);
            *re.add(s + 2) = f32x4_sub(b0r, b2r);
            *im.add(s + 2) = f32x4_sub(b0i, b2i);
            *re.add(s + 1) = f32x4_add(b1r, b3i);
            *im.add(s + 1) = f32x4_sub(b1i, b3r);
            *re.add(s + 3) = f32x4_sub(b1r, b3i);
            *im.add(s + 3) = f32x4_add(b1i, b3r);
            s += 4;
        }
        let mut size = 8;
        while size <= NC {
            let (hf, step) = (size / 2, NC / size);
            for k in 0..hf {
                let (wr, wi) = (f32x4_splat(self.cos[k * step]), f32x4_splat(self.sin[k * step]));
                let mut s = 0;
                while s < NC {
                    let (a, b) = (s + k, s + k + hf);
                    let (br, bi) = (*re.add(b), *im.add(b));
                    let xr = f32x4_sub(f32x4_mul(br, wr), f32x4_mul(bi, wi));
                    let xi = f32x4_add(f32x4_mul(br, wi), f32x4_mul(bi, wr));
                    let (ar, ai) = (*re.add(a), *im.add(a));
                    *re.add(b) = f32x4_sub(ar, xr);
                    *im.add(b) = f32x4_sub(ai, xi);
                    *re.add(a) = f32x4_add(ar, xr);
                    *im.add(a) = f32x4_add(ai, xi);
                    s += size;
                }
            }
            size <<= 1;
        }
        // 2 X[k] = (Z[k] + conj Z[N - k]) - i W^k (Z[k] - conj Z[N - k]), W = e^(-2 pi i / 512)
        let pw = self.pw.as_mut_ptr();
        for k in 0..NC {
            let j = (NC - k) & (NC - 1);
            let (zr, zi, yr, yi) = (*re.add(k), *im.add(k), *re.add(j), *im.add(j));
            let (c, s) = (f32x4_splat(self.rc[k]), f32x4_splat(self.rs[k]));
            let (sr, dr, si, di) = (f32x4_add(zr, yr), f32x4_sub(zr, yr), f32x4_add(zi, yi), f32x4_sub(zi, yi));
            let xr = f32x4_add(f32x4_add(sr, f32x4_mul(s, dr)), f32x4_mul(c, si));
            let xi = f32x4_sub(f32x4_add(di, f32x4_mul(s, si)), f32x4_mul(c, dr));
            *pw.add(k) = f32x4_add(f32x4_mul(xr, xr), f32x4_mul(xi, xi));
        }
    }
}

/// y[t][0..n] = act(b + x[t] . W): x [t][k], y [t][n], W dense.
unsafe fn gemm(x: &[f32], t: usize, l: &Lin, y: &mut [f32], relu: bool) {
    let (k, n) = (l.k, l.n);
    let w = l.wt.as_ptr();
    let zero = f32x4_splat(0.0);
    let mut t0 = 0;
    while t0 < t {
        let tr = (t - t0).min(4);
        let mut n0 = 0;
        while n0 < n {
            let b0 = v128_load(l.b.as_ptr().add(n0) as *const v128);
            let b1 = v128_load(l.b.as_ptr().add(n0 + 4) as *const v128);
            let mut acc = [[b0, b1]; 4];
            if tr == 4 {
                let (x0, x1, x2, x3) = (x.as_ptr().add(t0 * k), x.as_ptr().add((t0 + 1) * k), x.as_ptr().add((t0 + 2) * k), x.as_ptr().add((t0 + 3) * k));
                for kk in 0..k {
                    let wp = w.add(kk * n + n0);
                    let w0 = v128_load(wp as *const v128);
                    let w1 = v128_load(wp.add(4) as *const v128);
                    let a0 = v128_load32_splat(x0.add(kk) as *const u32);
                    let a1 = v128_load32_splat(x1.add(kk) as *const u32);
                    let a2 = v128_load32_splat(x2.add(kk) as *const u32);
                    let a3 = v128_load32_splat(x3.add(kk) as *const u32);
                    acc[0][0] = madd(a0, w0, acc[0][0]);
                    acc[0][1] = madd(a0, w1, acc[0][1]);
                    acc[1][0] = madd(a1, w0, acc[1][0]);
                    acc[1][1] = madd(a1, w1, acc[1][1]);
                    acc[2][0] = madd(a2, w0, acc[2][0]);
                    acc[2][1] = madd(a2, w1, acc[2][1]);
                    acc[3][0] = madd(a3, w0, acc[3][0]);
                    acc[3][1] = madd(a3, w1, acc[3][1]);
                }
            } else {
                for kk in 0..k {
                    let wp = w.add(kk * n + n0);
                    let w0 = v128_load(wp as *const v128);
                    let w1 = v128_load(wp.add(4) as *const v128);
                    for (i, a) in acc.iter_mut().enumerate().take(tr) {
                        let xv = v128_load32_splat(x.as_ptr().add((t0 + i) * k + kk) as *const u32);
                        a[0] = madd(xv, w0, a[0]);
                        a[1] = madd(xv, w1, a[1]);
                    }
                }
            }
            for (i, a) in acc.iter().enumerate().take(tr) {
                let yp = y.as_mut_ptr().add((t0 + i) * n + n0);
                let (v0, v1) = if relu { (f32x4_pmax(zero, a[0]), f32x4_pmax(zero, a[1])) } else { (a[0], a[1]) };
                v128_store(yp as *mut v128, v0);
                v128_store(yp.add(4) as *mut v128, v1);
            }
            n0 += 8;
        }
        t0 += tr;
    }
}

/// Row r of a ternary matmul's input, 4 values from j: x (times the column scales, if any).
#[inline(always)]
unsafe fn ld_in(xr: *const f32, cp: *const f32, col: bool, j: usize) -> v128 {
    let v = v128_load(xr.add(j) as *const v128);
    if col { f32x4_mul(v, v128_load(cp.add(j) as *const v128)) } else { v }
}

/// r8: rows x[t][k] (times the column scales) to int8 per (row, QB block), per the Lin's quantisation mode `qm`:
///  - Q_SYM: q = round(v / s), s = absmax / 127;
///  - Q_ZP (a zero point, for rows that are mostly one-signed, as after a ReLU): q = round((v - z) / s), z = (max + min) / 2,
///    s = (max - min) / 254: twice the levels of Q_SYM on a non-negative row;
///  - Q_DUAL (two int8 passes, for rows with outlier channels): q1 = round(v / s), q2 = round(256 (v / s - q1)) (|q2| <= 128, saturated
///    to 127), v ~ s (q1 + q2 / 256): ~15-bit precision for two dot products per weight.
/// Out: xq = q1 [t][k], xq2 = q2, per (row, block) [t][k / QB]: scales xs, zero points xz, sums of q1 / q2 rs / rs2.
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
unsafe fn quant8(x: &[f32], t: usize, l: &Lin, s: &mut Scratch) {
    let k = l.k;
    let (cp, col) = (l.tc.as_ptr(), !l.tc.is_empty());
    let kb = k / QB;
    let magic = f32x4_splat(12582912.0);
    let hsum_i = |v: v128| i32x4_extract_lane::<0>(v) + i32x4_extract_lane::<1>(v) + i32x4_extract_lane::<2>(v) + i32x4_extract_lane::<3>(v);
    for r in 0..t {
        let xr = x.as_ptr().add(r * k);
        let (qr, qr2) = (s.xq.as_mut_ptr().add(r * k), s.xq2.as_mut_ptr().add(r * k));
        for b in 0..kb {
            let (j0, j1) = (b * QB, (b + 1) * QB);
            let (z, m) = if l.qm == Q_ZP {
                let (mut lo, mut hi) = (f32x4_splat(f32::MAX), f32x4_splat(f32::MIN));
                let mut j = j0;
                while j < j1 { let v = ld_in(xr, cp, col, j); lo = f32x4_pmin(lo, v); hi = f32x4_pmax(hi, v); j += 4; }
                let (lo, hi) = (hmin(lo), hmax(hi));
                (0.5 * (hi + lo), 0.5 * (hi - lo))
            } else {
                let mut mv = f32x4_splat(0.0);
                let mut j = j0;
                while j < j1 { mv = f32x4_pmax(mv, f32x4_abs(ld_in(xr, cp, col, j))); j += 4; }
                (0.0, hmax(mv))
            };
            s.qs[r * kb + b] = m / 127.0;
            s.xz[r * kb + b] = z;
            let sc = f32x4_splat(if m > 0.0 { 127.0 / m } else { 0.0 });
            let zv = f32x4_splat(z);
            if !l.wcol.is_empty() {
                // the stored code of a zero input (the same operations, saturated as the stores)
                let v = f32x4_mul(if l.qm == Q_ZP { f32x4_sub(f32x4_splat(0.0), zv) } else { f32x4_splat(0.0) }, sc);
                let q = i32x4_sub(f32x4_add(v, magic), i32x4_splat(0x4b40_0000));
                s.q0[r * kb + b] = i8x16_extract_lane::<0>(i8x16_narrow_i16x8(i16x8_narrow_i32x4(q, q), i16x8_narrow_i32x4(q, q))) as i32;
            }
            let (mut sum, mut sum2) = (i32x4_splat(0), i32x4_splat(0));
            let mut j = j0;
            while j < j1 {
                let mut q = [i32x4_splat(0); 4];
                let mut q2 = [i32x4_splat(0); 4];
                for (i, qi) in q.iter_mut().enumerate() {
                    let v = ld_in(xr, cp, col, j + 4 * i);
                    let v = f32x4_mul(if l.qm == Q_ZP { f32x4_sub(v, zv) } else { v }, sc);
                    let u = f32x4_add(v, magic);
                    *qi = i32x4_sub(u, i32x4_splat(0x4b40_0000));
                    if l.qm == Q_DUAL {
                        q2[i] = round_i32(f32x4_mul(f32x4_sub(v, f32x4_sub(u, magic)), f32x4_splat(256.0)));
                    }
                }
                sum = i32x4_add(sum, i32x4_add(i32x4_add(q[0], q[1]), i32x4_add(q[2], q[3])));
                v128_store(qr.add(j) as *mut v128, i8x16_narrow_i16x8(i16x8_narrow_i32x4(q[0], q[1]), i16x8_narrow_i32x4(q[2], q[3])));
                if l.qm == Q_DUAL {
                    let p = i8x16_narrow_i16x8(i16x8_narrow_i32x4(q2[0], q2[1]), i16x8_narrow_i32x4(q2[2], q2[3]));
                    // the sum of the stored (saturated) values
                    sum2 = i32x4_add(sum2, i32x4_extadd_pairwise_i16x8(i16x8_extadd_pairwise_i8x16(p)));
                    v128_store(qr2.add(j) as *mut v128, p);
                }
                j += 16;
            }
            s.rsum[r * kb + b] = hsum_i(sum);
            s.rsum2[r * kb + b] = hsum_i(sum2);
        }
    }
}

#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
#[inline(always)]
unsafe fn unpack(p: v128, s: u32) -> v128 {
    v128_and(u16x8_shr(p, 2 * s), u8x16_splat(3))
}

/// r8 tile: R rows from row r0 x 8 outputs (tile `ct`): per QB block, i32 sums of int8 x code (relaxed dot; D: also of the second pass
/// q2); y = the sum over blocks of ((sum - activation sum) (+ (sum2 - sum2 of activations) / 256)) * the block's activation scale
/// (+ zero point * the block's trit sums, Z), times the output's scale, + bias (ReLU).
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
#[inline(always)]
unsafe fn r8_tile<const R: usize, const D: bool, const Z: bool>(s: &Scratch, l: &Lin, ct: usize, r0: usize, y: *mut f32, relu: bool) {
    let (k, n) = (l.k, l.n);
    let kb = k / QB;
    let (xq, xq2) = (s.xq.as_ptr(), s.xq2.as_ptr());
    let mut wp = l.codes.as_ptr().add(ct * 2 * k);
    let mut f = [[f32x4_splat(0.0); 2]; R];
    for b in 0..kb {
        let mut acc = [[i32x4_splat(0); 2]; R];
        let mut acc2 = [[i32x4_splat(0); 2]; R];
        for kc in 0..QB / 16 {
            let k0 = b * QB + kc * 16;
            let p0 = v128_load(wp as *const v128);
            let p1 = v128_load(wp.add(16) as *const v128);
            wp = wp.add(32);
            for sh in 0..4u32 {
                let (u0, u1) = (unpack(p0, sh), unpack(p1, sh));
                for r in 0..R {
                    let o = (r0 + r) * k + k0 + 4 * sh as usize;
                    let a = v128_load32_splat(xq.add(o) as *const u32);
                    acc[r][0] = i32x4_relaxed_dot_i8x16_i7x16_add(a, u0, acc[r][0]);
                    acc[r][1] = i32x4_relaxed_dot_i8x16_i7x16_add(a, u1, acc[r][1]);
                    if D {
                        let a2 = v128_load32_splat(xq2.add(o) as *const u32);
                        acc2[r][0] = i32x4_relaxed_dot_i8x16_i7x16_add(a2, u0, acc2[r][0]);
                        acc2[r][1] = i32x4_relaxed_dot_i8x16_i7x16_add(a2, u1, acc2[r][1]);
                    }
                }
            }
        }
        for r in 0..R {
            let i = (r0 + r) * kb + b;
            let c = i32x4_splat(*s.rsum.as_ptr().add(i));
            let xr = f32x4_splat(*s.qs.as_ptr().add(i) * if D { 1.0 / 256.0 } else { 1.0 });
            for g in 0..2 {
                let mut v = i32x4_sub(acc[r][g], c);
                if D {
                    // 256 (sum1 - rs1) + (sum2 - rs2), exact in i32 (|.| < 2^24), times s / 256
                    v = i32x4_add(i32x4_shl(v, 8), i32x4_sub(acc2[r][g], i32x4_splat(*s.rsum2.as_ptr().add(i))));
                }
                f[r][g] = madd(f32x4_convert_i32x4(v), xr, f[r][g]);
                if Z {
                    f[r][g] = madd(f32x4_splat(*s.xz.as_ptr().add(i)), v128_load(l.wsum.as_ptr().add(b * n + ct * 8 + 4 * g) as *const v128), f[r][g]);
                }
            }
        }
    }
    let c0 = ct * 8;
    let zero = f32x4_splat(0.0);
    for g in 0..2 {
        let ws = v128_load(l.ts.as_ptr().add(c0 + 4 * g) as *const v128);
        let bs = v128_load(l.b.as_ptr().add(c0 + 4 * g) as *const v128);
        for r in 0..R {
            let mut v = madd(f[r][g], ws, bs);
            if relu { v = f32x4_pmax(zero, v); }
            v128_store(y.add((r0 + r) * n + c0 + 4 * g) as *mut v128, v);
        }
    }
}

/// All row tiles of one output tile: MR rows at a time (D: MR / 2, the accumulators of both passes), then the remainder.
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
#[inline(always)]
unsafe fn r8_rows<const D: bool, const Z: bool>(s: &Scratch, l: &Lin, ct: usize, t: usize, y: *mut f32, relu: bool) {
    let mut r0 = 0;
    if D {
        // 2 rows: 3 or 4 were no faster on x86 (register spills)
        while r0 + 2 <= t { r8_tile::<2, D, Z>(s, l, ct, r0, y, relu); r0 += 2; }
        if t > r0 { r8_tile::<1, D, Z>(s, l, ct, r0, y, relu); }
        return;
    }
    while r0 + MR <= t { r8_tile::<MR, D, Z>(s, l, ct, r0, y, relu); r0 += MR; }
    match t - r0 {
        1 => r8_tile::<1, D, Z>(s, l, ct, r0, y, relu),
        2 => r8_tile::<2, D, Z>(s, l, ct, r0, y, relu),
        3 => r8_tile::<3, D, Z>(s, l, ct, r0, y, relu),
        _ => {}
    }
}

/// gemm for a ternary Lin, r8.
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
unsafe fn tgemm_r8(x: &[f32], t: usize, l: &Lin, y: &mut [f32], relu: bool, s: &mut Scratch) {
    tick!(8, quant8(x, t, l, s));
    if !l.wcol.is_empty() && SPARSE != 0 {
        let nnz = tick!(8, nz_scan8(t, l.k, s));
        if sparse_wins(nnz, t, l.k) {
            return if l.qm == Q_ZP { sp_r8::<true>(l, t, y, relu, s) } else { sp_r8::<false>(l, t, y, relu, s) };
        }
    }
    let yp = y.as_mut_ptr();
    for ct in 0..l.n / 8 {
        match l.qm {
            Q_DUAL => r8_rows::<true, false>(s, l, ct, t, yp, relu),
            Q_ZP => r8_rows::<false, true>(s, l, ct, t, yp, relu),
            _ => r8_rows::<false, false>(s, l, ct, t, yp, relu),
        }
    }
}

/// Zero-skip compaction table: for each 8-lane mask, the byte shuffle that moves the i16 lanes set in it to the front, in order.
static mut COMPACT: [[u8; 16]; 256] = [[0; 16]; 256];
fn compact_init() {
    for m in 0..256usize {
        let mut e = [0x80u8; 16];
        let mut c = 0;
        for l in 0..8 {
            if m >> l & 1 == 1 { e[2 * c] = 2 * l as u8; e[2 * c + 1] = 2 * l as u8 + 1; c += 1; }
        }
        unsafe { COMPACT[m] = e; }
    }
}

/// Zero-skip scan of 8 i16 values p (inputs j..j + 8, nonzero where `nz`, an i16x8 mask): stores the nonzero ones (index, value) at
/// entry e, branch-free (a shuffle from COMPACT; 8 entries written, slack after each row). Returns the next entry.
#[inline(always)]
unsafe fn nz_put(p: v128, nz: v128, j: usize, ip: *mut u16, vp: *mut i16, e: usize) -> usize {
    let bm = i16x8_bitmask(nz) as usize;
    let sh = v128_load(COMPACT.as_ptr().add(bm) as *const v128);
    v128_store(vp.add(e) as *mut v128, i8x16_swizzle(p, sh));
    let ids = i16x8_add(i16x8(0, 1, 2, 3, 4, 5, 6, 7), i16x8_splat(j as i16));
    v128_store(ip.add(e) as *mut v128, i8x16_swizzle(ids, sh));
    e + bm.count_ones() as usize
}

/// Zero-skip sums for one row over a list of (input j, value v) entries [0, cnt): for G groups of 8 outputs from n0, acc[g][h] (outputs
/// n0 + 8 g + 4 h .. + 4) = sum of v * trit[j][o], the trits as i16 columns [k][n]. Two entries per i32x4.dot_i16x8_s (their columns
/// interleaved); exact integer sums, the same as the dense kernels' over all inputs (the skipped products are 0).
#[inline(always)]
unsafe fn sp_acc<const G: usize>(wcol: *const i16, n: usize, n0: usize, idx: *const u16, val: *const i16, cnt: usize) -> [[v128; 2]; G] {
    let mut acc = [[i32x4_splat(0); 2]; G];
    let mut i = 0;
    while i + 2 <= cnt {
        let xv = i32x4_splat((*val.add(i) as u16 as u32 | ((*val.add(i + 1) as u16 as u32) << 16)) as i32);
        let c1 = wcol.add(*idx.add(i) as usize * n + n0);
        let c2 = wcol.add(*idx.add(i + 1) as usize * n + n0);
        for (g, a) in acc.iter_mut().enumerate() {
            let (u, w) = (v128_load(c1.add(8 * g) as *const v128), v128_load(c2.add(8 * g) as *const v128));
            a[0] = i32x4_add(a[0], i32x4_dot_i16x8(i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(u, w), xv));
            a[1] = i32x4_add(a[1], i32x4_dot_i16x8(i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(u, w), xv));
        }
        i += 2;
    }
    if i < cnt {
        // the last entry alone: its column paired with itself, times (v, 0)
        let xv = i32x4_splat(*val.add(i) as u16 as i32);
        let c1 = wcol.add(*idx.add(i) as usize * n + n0);
        for (g, a) in acc.iter_mut().enumerate() {
            let u = v128_load(c1.add(8 * g) as *const v128);
            a[0] = i32x4_add(a[0], i32x4_dot_i16x8(i16x8_shuffle::<0, 0, 1, 1, 2, 2, 3, 3>(u, u), xv));
            a[1] = i32x4_add(a[1], i32x4_dot_i16x8(i16x8_shuffle::<4, 4, 5, 5, 6, 6, 7, 7>(u, u), xv));
        }
    }
    acc
}

/// Outputs per zero-skip pass (accumulators held in registers; each pass re-reads the row's list).
const SPG: usize = 4;

/// i16 zero-skip: per row, the sums over its nonzero inputs (sp_acc), then the dense kernel's epilogue (the same float operations).
unsafe fn sp_i16(l: &Lin, t: usize, y: &mut [f32], relu: bool, sc: &Scratch) {
    let n = l.n;
    let (w, zero) = (l.wcol.as_ptr(), f32x4_splat(0.0));
    for r in 0..t {
        let (idx, val, cnt) = (sc.nzi.as_ptr().add(r * NZS), sc.nzv.as_ptr().add(r * NZS), sc.nzo[r * NZO + 1] as usize);
        let f = f32x4_splat(sc.qs[r]);
        let yr = y.as_mut_ptr().add(r * n);
        let epi = |acc: &[[v128; 2]], n0: usize| {
            for (g, a) in acc.iter().enumerate() {
                let o = n0 + 8 * g;
                let s0 = v128_load(l.ts.as_ptr().add(o) as *const v128);
                let s1 = v128_load(l.ts.as_ptr().add(o + 4) as *const v128);
                let b0 = v128_load(l.b.as_ptr().add(o) as *const v128);
                let b1 = v128_load(l.b.as_ptr().add(o + 4) as *const v128);
                let mut v0 = madd(f32x4_convert_i32x4(a[0]), f32x4_mul(s0, f), b0);
                let mut v1 = madd(f32x4_convert_i32x4(a[1]), f32x4_mul(s1, f), b1);
                if relu { v0 = f32x4_pmax(zero, v0); v1 = f32x4_pmax(zero, v1); }
                v128_store(yr.add(o) as *mut v128, v0);
                v128_store(yr.add(o + 4) as *mut v128, v1);
            }
        };
        let mut n0 = 0;
        while n0 + 8 * SPG <= n { epi(&sp_acc::<SPG>(w, n, n0, idx, val, cnt), n0); n0 += 8 * SPG; }
        match (n - n0) / 8 {
            1 => epi(&sp_acc::<1>(w, n, n0, idx, val, cnt), n0),
            2 => epi(&sp_acc::<2>(w, n, n0, idx, val, cnt), n0),
            3 => epi(&sp_acc::<3>(w, n, n0, idx, val, cnt), n0),
            _ => {}
        }
    }
}

/// r8 zero-skip scan after quant8: per (row, QB block) the inputs whose code differs from a zero input's (q0), as (index, q - q0).
/// Returns the number of entries.
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
unsafe fn nz_scan8(t: usize, k: usize, s: &mut Scratch) -> usize {
    let kb = k / QB;
    let (ip, vp, op) = (s.nzi.as_mut_ptr(), s.nzv.as_mut_ptr(), s.nzo.as_mut_ptr());
    let mut tot = 0;
    for r in 0..t {
        let qr = s.xq.as_ptr().add(r * k);
        let mut e = 0usize;
        let (ri, rv) = (ip.add(r * NZS), vp.add(r * NZS));
        for b in 0..kb {
            let q0 = i16x8_splat(s.q0[r * kb + b] as i16);
            let mut j = b * QB;
            while j < (b + 1) * QB {
                let p = v128_load(qr.add(j) as *const v128);
                let (lo, hi) = (i16x8_sub(i16x8_extend_low_i8x16(p), q0), i16x8_sub(i16x8_extend_high_i8x16(p), q0));
                e = nz_put(lo, v128_not(i16x8_eq(lo, i16x8_splat(0))), j, ri, rv, e);
                e = nz_put(hi, v128_not(i16x8_eq(hi, i16x8_splat(0))), j + 8, ri, rv, e);
                j += 16;
            }
            *op.add(r * NZO + b + 1) = e as u32;
        }
        *op.add(r * NZO) = 0;
        tot += e;
    }
    tot
}

/// r8 zero-skip: per row and block, v = sum over the listed inputs of (q - q0) trit + q0 x the block's trit sum (= the dense kernel's
/// sum of q x trit, exactly), then r8_tile's float operations in its order.
#[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
unsafe fn sp_r8<const Z: bool>(l: &Lin, t: usize, y: &mut [f32], relu: bool, s: &Scratch) {
    let (k, n) = (l.k, l.n);
    let kb = k / QB;
    let (w, zero) = (l.wcol.as_ptr(), f32x4_splat(0.0));
    for r in 0..t {
        let (idx, val) = (s.nzi.as_ptr().add(r * NZS), s.nzv.as_ptr().add(r * NZS));
        let ends = s.nzo.as_ptr().add(r * NZO);
        let yr = y.as_mut_ptr().add(r * n);
        let pass = |g_n: usize, n0: usize| {
            let mut f = [[zero; 2]; SPG];
            for b in 0..kb {
                let (e0, e1) = (*ends.add(b) as usize, *ends.add(b + 1) as usize);
                let (ii, vv, cnt) = (idx.add(e0), val.add(e0), e1 - e0);
                let mut acc = [[i32x4_splat(0); 2]; SPG];
                match g_n {
                    1 => acc[..1].copy_from_slice(&sp_acc::<1>(w, n, n0, ii, vv, cnt)),
                    2 => acc[..2].copy_from_slice(&sp_acc::<2>(w, n, n0, ii, vv, cnt)),
                    3 => acc[..3].copy_from_slice(&sp_acc::<3>(w, n, n0, ii, vv, cnt)),
                    _ => acc = sp_acc::<SPG>(w, n, n0, ii, vv, cnt),
                }
                let i = r * kb + b;
                let q0 = i32x4_splat(s.q0[i]);
                let xr = f32x4_splat(s.qs[i] * 1.0);
                for g in 0..g_n {
                    for h in 0..2 {
                        let o = n0 + 8 * g + 4 * h;
                        let v = i32x4_add(acc[g][h], i32x4_mul(q0, v128_load(l.tsum.as_ptr().add(b * n + o) as *const v128)));
                        f[g][h] = madd(f32x4_convert_i32x4(v), xr, f[g][h]);
                        if Z {
                            f[g][h] = madd(f32x4_splat(s.xz[i]), v128_load(l.wsum.as_ptr().add(b * n + o) as *const v128), f[g][h]);
                        }
                    }
                }
            }
            for g in 0..g_n {
                for h in 0..2 {
                    let o = n0 + 8 * g + 4 * h;
                    let mut v = madd(f[g][h], v128_load(l.ts.as_ptr().add(o) as *const v128), v128_load(l.b.as_ptr().add(o) as *const v128));
                    if relu { v = f32x4_pmax(zero, v); }
                    v128_store(yr.add(o) as *mut v128, v);
                }
            }
        };
        let mut n0 = 0;
        while n0 + 8 * SPG <= n { pass(SPG, n0); n0 += 8 * SPG; }
        if n > n0 { pass((n - n0) / 8, n0); }
    }
}

/// gemm for a ternary Lin, i16: each input row (times the column scales, if any) quantised to i16 (absmax / 32767), integer sums of
/// trit x i16 in pairs (i32x4.dot_i16x8_s, 8 outputs x 4 frames per tile), y = sum * scale[n] * frame scale + b (ReLU). Exact integer
/// sums: |sum| <= 256 * 32767 < 2^31.
unsafe fn tgemm_i16(x: &[f32], t: usize, l: &Lin, y: &mut [f32], relu: bool, sc: &mut Scratch) {
    let (k, n, kp) = (l.k, l.n, l.kp);
    let (q, qs) = (&mut *sc.q, &mut *sc.qs);
    // zero-skip candidate: also list each row's nonzero inputs
    let zs = !l.wcol.is_empty() && SPARSE != 0;
    let (ip, vp, op) = (sc.nzi.as_mut_ptr(), sc.nzv.as_mut_ptr(), sc.nzo.as_mut_ptr());
    let mut nnz = 0;
    // k is a multiple of 8 for every layer (128, 256)
    tick!(8, for r in 0..t {
        let xr = x.as_ptr().add(r * k);
        let (cp, col) = (l.tc.as_ptr(), !l.tc.is_empty());
        let mut mv = f32x4_splat(0.0);
        let mut j = 0;
        while j < k { mv = f32x4_pmax(mv, f32x4_abs(ld_in(xr, cp, col, j))); j += 4; }
        let m = hmax(mv);
        let s = f32x4_splat(if m > 0.0 { 32767.0 / m } else { 0.0 });
        qs[r] = m / 32767.0;
        let qr = q.as_mut_ptr().add(r * kp);
        let mut j = 0;
        while j < k {
            let a = round_i32(f32x4_mul(ld_in(xr, cp, col, j), s));
            let b = round_i32(f32x4_mul(ld_in(xr, cp, col, j + 4), s));
            let p = i16x8_narrow_i32x4(a, b);
            v128_store(qr.add(j) as *mut v128, p);
            if zs { nnz = nz_put(p, v128_not(i16x8_eq(p, i16x8_splat(0))), j, ip, vp, nnz); }
            j += 8;
        }
        for jj in k..kp { *qr.add(jj) = 0; }
        if zs { *op.add(r * NZO + 1) = (nnz - r * NZS) as u32; nnz = (r + 1) * NZS; }
    });
    if zs {
        let tot: usize = (0..t).map(|r| *op.add(r * NZO + 1) as usize).sum();
        if sparse_wins(tot, t, k) { return sp_i16(l, t, y, relu, sc); }
    }
    let w = l.tw.as_ptr();
    let qp = q.as_ptr();
    let zero = f32x4_splat(0.0);
    let mut t0 = 0;
    while t0 < t {
        let tr = (t - t0).min(4);
        let mut n0 = 0;
        while n0 < n {
            let mut acc = [[i32x4_splat(0); 2]; 4];
            if tr == 4 {
                let (q0, q1, q2, q3) = (qp.add(t0 * kp), qp.add((t0 + 1) * kp), qp.add((t0 + 2) * kp), qp.add((t0 + 3) * kp));
                for kk in 0..kp / 2 {
                    let wp = w.add((kk * n + n0) * 2);
                    let w0 = v128_load(wp as *const v128);
                    let w1 = v128_load(wp.add(8) as *const v128);
                    let x0 = v128_load32_splat(q0.add(2 * kk) as *const u32);
                    let x1 = v128_load32_splat(q1.add(2 * kk) as *const u32);
                    let x2 = v128_load32_splat(q2.add(2 * kk) as *const u32);
                    let x3 = v128_load32_splat(q3.add(2 * kk) as *const u32);
                    acc[0][0] = i32x4_add(acc[0][0], i32x4_dot_i16x8(w0, x0));
                    acc[0][1] = i32x4_add(acc[0][1], i32x4_dot_i16x8(w1, x0));
                    acc[1][0] = i32x4_add(acc[1][0], i32x4_dot_i16x8(w0, x1));
                    acc[1][1] = i32x4_add(acc[1][1], i32x4_dot_i16x8(w1, x1));
                    acc[2][0] = i32x4_add(acc[2][0], i32x4_dot_i16x8(w0, x2));
                    acc[2][1] = i32x4_add(acc[2][1], i32x4_dot_i16x8(w1, x2));
                    acc[3][0] = i32x4_add(acc[3][0], i32x4_dot_i16x8(w0, x3));
                    acc[3][1] = i32x4_add(acc[3][1], i32x4_dot_i16x8(w1, x3));
                }
            } else {
                for kk in 0..kp / 2 {
                    let wp = w.add((kk * n + n0) * 2);
                    let w0 = v128_load(wp as *const v128);
                    let w1 = v128_load(wp.add(8) as *const v128);
                    for (i, a) in acc.iter_mut().enumerate().take(tr) {
                        let xv = v128_load32_splat(qp.add((t0 + i) * kp + 2 * kk) as *const u32);
                        a[0] = i32x4_add(a[0], i32x4_dot_i16x8(w0, xv));
                        a[1] = i32x4_add(a[1], i32x4_dot_i16x8(w1, xv));
                    }
                }
            }
            let s0 = v128_load(l.ts.as_ptr().add(n0) as *const v128);
            let s1 = v128_load(l.ts.as_ptr().add(n0 + 4) as *const v128);
            let b0 = v128_load(l.b.as_ptr().add(n0) as *const v128);
            let b1 = v128_load(l.b.as_ptr().add(n0 + 4) as *const v128);
            for (i, a) in acc.iter().enumerate().take(tr) {
                let f = f32x4_splat(qs[t0 + i]);
                let mut v0 = madd(f32x4_convert_i32x4(a[0]), f32x4_mul(s0, f), b0);
                let mut v1 = madd(f32x4_convert_i32x4(a[1]), f32x4_mul(s1, f), b1);
                if relu { v0 = f32x4_pmax(zero, v0); v1 = f32x4_pmax(zero, v1); }
                let yp = y.as_mut_ptr().add((t0 + i) * n + n0);
                v128_store(yp as *mut v128, v0);
                v128_store(yp.add(4) as *mut v128, v1);
            }
            n0 += 8;
        }
        t0 += tr;
    }
}

/// R rows from r0 of one FSMN memory, 4 channels from c: out = in + sum_k taps[k] * hist[r + k] (+ residual). (Holding the taps in
/// registers, 10 at a time, to load each history row once for all R rows was slower in V8: spills.)
#[inline(always)]
unsafe fn fsmn_tile<const R: usize>(hist: *const f32, taps: *const f32, r0: usize, c: usize, out: *mut f32, residual: bool, cn: usize) {
    let mut acc = [f32x4_splat(0.0); R];
    for (i, a) in acc.iter_mut().enumerate() { *a = v128_load(hist.add((LB + r0 + i) * cn + c) as *const v128); }
    for k in 0..NT {
        let tk = v128_load(taps.add(k * cn + c) as *const v128);
        for (i, a) in acc.iter_mut().enumerate() { *a = madd(tk, v128_load(hist.add((r0 + i + k) * cn + c) as *const v128), *a); }
    }
    for (i, a) in acc.iter().enumerate() {
        let op = out.add((r0 + i) * P + c);
        let v = if residual { f32x4_add(*a, v128_load(op as *const v128)) } else { *a };
        v128_store(op as *mut v128, v);
    }
}

/// The memory of one FSMN layer of `cn` channels: its input rows are hist[LB..LB + t] (row stride cn); out[t] (row stride P, channels
/// 0..cn) = in[t] + sum_k taps[k] * hist[t + k] (+ residual), then the last LB inputs become the cache. 8 rows per tile share each tap load.
unsafe fn fsmn(hist: &mut [f32], taps: &[f32], t: usize, out: &mut [f32], residual: bool, cn: usize) {
    let (h, tp, o) = (hist.as_ptr(), taps.as_ptr(), out.as_mut_ptr());
    let mut c = 0;
    while c < cn {
        let mut r0 = 0;
        while r0 + 8 <= t {
            fsmn_tile::<8>(h, tp, r0, c, o, residual, cn);
            r0 += 8;
        }
        match t - r0 {
            1 => fsmn_tile::<1>(h, tp, r0, c, o, residual, cn),
            2 => fsmn_tile::<2>(h, tp, r0, c, o, residual, cn),
            3 => fsmn_tile::<3>(h, tp, r0, c, o, residual, cn),
            4 => fsmn_tile::<4>(h, tp, r0, c, o, residual, cn),
            5 => fsmn_tile::<5>(h, tp, r0, c, o, residual, cn),
            6 => fsmn_tile::<6>(h, tp, r0, c, o, residual, cn),
            7 => fsmn_tile::<7>(h, tp, r0, c, o, residual, cn),
            _ => {}
        }
        c += 4;
    }
    hist.copy_within(t * cn..(t + LB) * cn, 0);
}

/// The matmuls' quantisation buffers (the i16 kernel uses q + qs; r8 xq (+ xq2) + qs + xz + rsum (+ rsum2)).
struct Scratch<'a> {
    q: &'a mut [i16],
    qs: &'a mut [f32],
    #[cfg_attr(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))), allow(dead_code))]
    xq: &'a mut [i8],
    #[cfg_attr(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))), allow(dead_code))]
    xq2: &'a mut [i8],
    #[cfg_attr(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))), allow(dead_code))]
    xz: &'a mut [f32],
    #[cfg_attr(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))), allow(dead_code))]
    rsum: &'a mut [i32],
    #[cfg_attr(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))), allow(dead_code))]
    rsum2: &'a mut [i32],
    nzi: &'a mut [u16],
    nzv: &'a mut [i16],
    nzo: &'a mut [u32],
    #[cfg_attr(not(any(target_feature = "relaxed-simd", not(target_arch = "wasm32"))), allow(dead_code))]
    q0: &'a mut [i32],
}

unsafe fn mm(x: &[f32], t: usize, l: &Lin, y: &mut [f32], relu: bool, s: &mut Scratch) {
    if !l.tern() { return gemm(x, t, l, y, relu); }
    #[cfg(any(target_feature = "relaxed-simd", not(target_arch = "wasm32")))]
    if KERNEL == K_R8 { return tgemm_r8(x, t, l, y, relu, s); }
    tgemm_i16(x, t, l, y, relu, s)
}

unsafe fn model(s: &mut State, t: usize, probs: *mut f32) {
    let st = &mut *s;
    let sc = &mut Scratch { q: &mut st.q, qs: &mut st.qs, xq: &mut st.xq, xq2: &mut st.xq2, xz: &mut st.xz, rsum: &mut st.rsum, rsum2: &mut st.rsum2, nzi: &mut st.nzi, nzv: &mut st.nzv, nzo: &mut st.nzo, q0: &mut st.q0 };
    tick!(1, mm(&st.feat, t, &st.fc1, &mut st.a, true, sc));
    tick!(2, mm(&st.a, t, &st.fc2, &mut st.hist[0][LB * st.p0..], true, sc));
    tick!(5, {
        fsmn(&mut st.hist[0], &st.taps[0], t, &mut st.mem, false, st.p0);
        if st.p0 < P { for r in 0..t { st.mem[r * P + st.p0..(r + 1) * P].fill(0.0); } }
    });
    for i in 0..NBLK - 1 {
        let (fa, fb) = (&st.blocks[i].0, &st.blocks[i].1);
        tick!(3, mm(&st.mem, t, fa, &mut st.a, true, sc));
        tick!(4, mm(&st.a, t, fb, &mut st.hist[i + 1][LB * P..], false, sc));
        tick!(5, fsmn(&mut st.hist[i + 1], &st.taps[i + 1], t, &mut st.mem, true, P));
    }
    tick!(6, mm(&st.mem, t, &st.dnn, &mut st.a, true, sc));
    tick!(7, for r in 0..t {
        let mut acc = f32x4_splat(0.0);
        let mut c = 0;
        while c < st.hd {
            acc = madd(v128_load(st.a.as_ptr().add(r * st.hd + c) as *const v128), v128_load(st.out_w.as_ptr().add(c) as *const v128), acc);
            c += 4;
        }
        let z = hsum(acc) + st.out_b;
        *probs.add(r) = 1.0 / (1.0 + m::expf(-z));
    });
}

/// The next `n` samples (float, scaled by `scale`: 32768 for [-1, 1) audio): computes the frames they complete, writes their raw speech
/// probabilities to `probs` (room for n / 160 + 3) and, when `feats` is not null, their features [frames][80]. Returns the frame count
/// (-1 before fr_init).
#[cfg_attr(feature = "module-firered", no_mangle)]
pub unsafe extern "C" fn fr_process(x: *const f32, n: usize, scale: f32, probs: *mut f32, feats: *mut f32) -> i32 {
    let Some(s) = S.as_mut() else { return -1 };
    if n == 0 || x.is_null() { return 0; }
    let s = &mut **s;
    let x = core::slice::from_raw_parts(x, n);
    let mut done = 0usize;
    let mut i = 0;
    loop {
        // take samples until a batch of frames is ready or the input is used up
        let take = (MAXBUF - s.samples.len()).min(n - i);
        s.samples.extend(x[i..i + take].iter().map(|&v| v * scale));
        i += take;
        let len = s.samples.len();
        let t = if len >= FL { ((len - FL) / FS + 1).min(TB) } else { 0 };
        if t == 0 { break; }
        tick!(0, {
            let mut f = 0;
            while f < t {
                s.fb.frames4(&s.samples, f * FS, (t - f).min(4), s.feat.as_mut_ptr().add(f * NB));
                f += 4;
            }
        });
        s.samples.drain(..t * FS);
        if !feats.is_null() { core::ptr::copy_nonoverlapping(s.feat.as_ptr(), feats.add(done * NB), t * NB); }
        model(s, t, probs.add(done));
        done += t;
        if t < TB { break; }
    }
    done as i32
}
