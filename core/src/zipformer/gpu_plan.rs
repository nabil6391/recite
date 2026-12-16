//! Tilawa's encoder (the Zipformer stacks + the CTC head) as a GPU plan: the weights in GPU layout, the WGSL shaders and the list of
//! dispatches, built here from the loaded model (tz_init) so the browser (WebGPU: packages/recite-sdk/src/core/models/tilawa/zipformerWebGpuCore.ts,
//! reading tz_gpu_plan() out of the wasm module) and the native library (wgpu: crate::gpu::PlanGpu) run one and the same plan. The front end
//! stays on the CPU (tz_front: the int8 kernels, or fp32 with mode 2); its [16][d0] rows go in, the [8][vocab] log-probs come out.
//!
//! The maths are zipformer's mode 2 (fp32 activations, exact ternary weights) op for op; exp / log / tanh are the GPU's, so the rows match the
//! CPU's to ~1e-4, not bit for bit.
//!
//! Every shader has one bind-group layout: 0 W (the weights, read-only u32 words; f32 tensors as their bits), 1 A (all activations, one
//! read-write f32 buffer: word 0 = the step's padding count, then the input, scratch, the taps, the output), 2 Ci / 3 Co (the encoder
//! caches before / after this step: two copies swapped every step, as Naml's s8 GPU core does), 4 the op's 16 u32 parameters (a uniform
//! at a dynamic offset, 256 bytes per op). The caches hold L rows per layer (keys, nonlin-attention values, the two value sets) and K / 2
//! rows per conv module; every step reads Ci and writes all of Co.
//!
//! Serialized (tz_gpu_plan, u32 words): magic 'TZG1', shaders, ops, W words, A words, C words, in_off, in_len, out_off, out_len, taps,
//! [off, len] per tap, then per shader its byte length and UTF-8 bytes padded to 4, per op [shader, workgroups, 16 params], then W.
use super::kern::{Tern, G};
use super::*;

pub const MAGIC: u32 = u32::from_le_bytes(*b"TZG1");
const NONE: u32 = u32::MAX;

pub struct Plan {
    pub shaders: Vec<String>,
    /// (shader, workgroups, params)
    pub ops: Vec<(u32, u32, [u32; 16])>,
    pub w: Vec<u32>,
    pub a_len: usize,
    pub c_len: usize,
    pub in_off: usize,
    pub in_len: usize,
    pub out_off: usize,
    pub out_len: usize,
    /// (offset in A, floats): 0 = the input [16][d0], 1..ns = stack outputs [16][d], ns + 1 = the encoder output [8][out_dim] (as tz_tap)
    pub taps: Vec<(usize, usize)>,
}

impl Plan {
    pub fn serialize(&self) -> Vec<u32> {
        let mut o = vec![MAGIC, self.shaders.len() as u32, self.ops.len() as u32, self.w.len() as u32, self.a_len as u32, self.c_len as u32];
        o.extend([self.in_off, self.in_len, self.out_off, self.out_len, self.taps.len()].map(|v| v as u32));
        for &(a, b) in &self.taps {
            o.extend([a as u32, b as u32]);
        }
        for s in &self.shaders {
            let b = s.as_bytes();
            o.push(b.len() as u32);
            for c in b.chunks(4) {
                let mut q = [0u8; 4];
                q[..c.len()].copy_from_slice(c);
                o.push(u32::from_le_bytes(q));
            }
        }
        for (sh, g, p) in &self.ops {
            o.push(*sh);
            o.push(*g);
            o.extend_from_slice(p);
        }
        o.extend_from_slice(&self.w);
        o
    }
}

const HEAD: &str = r#"
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read_write> A: array<f32>;
@group(0) @binding(2) var<storage, read_write> Ci: array<f32>;
@group(0) @binding(3) var<storage, read_write> Co: array<f32>;
struct Prm { v: array<vec4<u32>, 4> };
@group(0) @binding(4) var<uniform> p: Prm;
fn u(i: u32) -> u32 { return p.v[i >> 2u][i & 3u]; }
fn wf(i: u32) -> f32 { return bitcast<f32>(W[i]); }
fn padn() -> u32 { return bitcast<u32>(A[0]); }
fn sigm(v: f32) -> f32 { if (v >= 0.0) { return 1.0 / (1.0 + exp(-v)); } let e = exp(v); return e / (1.0 + e); }
fn softplus(z: f32) -> f32 { return max(z, 0.0) + log(1.0 + exp(-abs(z))); }
fn swooshl(x: f32) -> f32 { return softplus(x - 4.0) - 0.08 * x - 0.035; }
fn swooshr(x: f32) -> f32 { return softplus(x - 1.0) - 0.08 * x - 0.313261687; }
fn tanh_(x: f32) -> f32 { return 2.0 * sigm(2.0 * x) - 1.0; }
var<workgroup> red: array<f32, 64>;
fn rsum(li: u32, v: f32) -> f32 {
  red[li] = v; workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let r = red[0]; workgroupBarrier(); return r;
}
fn rmax(li: u32, v: f32) -> f32 {
  red[li] = v; workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) { if (li < s) { red[li] = max(red[li], red[li + s]); } workgroupBarrier(); }
  let r = red[0]; workgroupBarrier(); return r;
}
"#;

/// y[M][N] = x[M][K] (ternary W)^T * scale[n] + bias; act 0 store, 1 SwooshL, 2 y += (the residual add), 3 SwooshR. 16 output columns x 16
/// lanes per workgroup; x in K-chunks of 128 through workgroup memory; codes [N][K / 16] words, 2 bits per weight (code - 1).
/// Params: 0 x, 1 K, 2 N, 3 codes (W word), 4 scales (W), 5 bias (W or NONE), 6 y, 7 act.
const MM: &str = r#"
const M = {M}u;
var<workgroup> xs: array<f32, {MX}>;
var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let r = li / 16u; let l = li % 16u;
  let xo = u(0); let K = u(1); let N = u(2); let wo = u(3);
  let n = wid.x * 16u + r;
  let KW = K / 16u;
  var acc: array<f32, M>;
  for (var m = 0u; m < M; m++) { acc[m] = 0.0; }
  for (var k0 = 0u; k0 < K; k0 += 128u) {
    for (var i = li; i < M * 128u; i += 256u) {
      let k = k0 + (i & 127u);
      var v = 0.0;
      if (k < K) { v = A[xo + (i >> 7u) * K + k]; }
      xs[i] = v;
    }
    workgroupBarrier();
    let kk = k0 + l * 8u;
    if (n < N && kk < K) {
      let word = W[wo + n * KW + kk / 16u] >> ((l & 1u) * 16u);
      for (var j = 0u; j < 8u; j++) {
        let wv = f32((word >> (2u * j)) & 3u) - 1.0;
        for (var m = 0u; m < M; m++) { acc[m] += wv * xs[m * 128u + l * 8u + j]; }
      }
    }
    workgroupBarrier();
  }
  for (var m = 0u; m < M; m++) {
    part[li] = acc[m];
    workgroupBarrier();
    if (l == 0u && n < N) {
      var v = 0.0;
      for (var i = 0u; i < 16u; i++) { v += part[r * 16u + i]; }
      v = v * wf(u(4) + n);
      if (u(5) != 0xffffffffu) { v += wf(u(5) + n); }
      let act = u(7);
      let o = u(6) + m * N + n;
      if (act == 1u) { v = swooshl(v); }
      if (act == 3u) { v = swooshr(v); }
      if (act == 2u) { A[o] = A[o] + v; } else { A[o] = v; }
    }
    workgroupBarrier();
  }
}
"#;

/// Attention weights of one (head, row): q . k over 32 dims + p . pos over 4; keys j < masked = -1000; softmax (weights < 1e-30 -> 0).
/// Params: 0 q (A: the in_proj rows [S][nq]), 1 nq, 2 kd, 3 key cache (C), 4 L, 5 S, 6 h, 7 pos (W [2S + L - 1][4h]), 8 att (A), 9 ds.
const ATT: &str = r#"
var<workgroup> sc: array<f32, 256>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let qo = u(0); let nq = u(1); let kd = u(2); let ko = u(3); let L = u(4); let S = u(5); let h = u(6); let po = u(7);
  let hh = wid.x / S; let t = wid.x % S; let kl = L + S;
  let masked = (padn() + u(9) - 1u) / u(9);
  let q = qo + t * nq + hh * 32u;
  let pq = qo + t * nq + 2u * kd + hh * 4u;
  var mx = -3.4e38;
  for (var j = li; j < kl; j += 64u) {
    var s = -1000.0;
    if (j >= masked) {
      var a = 0.0;
      if (j < L) { for (var c = 0u; c < 32u; c++) { a += A[q + c] * Ci[ko + j * kd + hh * 32u + c]; } }
      else { let kr = qo + (j - L) * nq + kd + hh * 32u; for (var c = 0u; c < 32u; c++) { a += A[q + c] * A[kr + c]; } }
      let pe = po + ((S - 1u - t) + j) * h * 4u + hh * 4u;
      var b = 0.0;
      for (var c = 0u; c < 4u; c++) { b += A[pq + c] * wf(pe + c); }
      s = a + b;
    }
    sc[j] = s;
    mx = max(mx, s);
  }
  mx = rmax(li, mx);
  var sum = 0.0;
  for (var j = li; j < kl; j += 64u) {
    var e = exp(sc[j] - mx);
    if (e < 1e-30) { e = 0.0; }
    sc[j] = e; sum += e;
  }
  let inv = 1.0 / rsum(li, sum);
  for (var j = li; j < kl; j += 64u) { A[u(8) + (hh * S + t) * kl + j] = sc[j] * inv; }
}
"#;

/// Co[base + r w + c] = row r + S of (the cache's L rows ++ this step's S rows): Params 0 base (C), 1 L, 2 w, 3 S, 4 cur (A), 5 stride, 6 col.
const ROLL: &str = r#"
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let L = u(1); let w = u(2); let S = u(3);
  let i = gid.x;
  if (i >= L * w) { return; }
  let r = i / w; let c = i % w; let src = r + S;
  var v = 0.0;
  if (src < L) { v = Ci[u(0) + src * w + c]; } else { v = A[u(4) + (src - L) * u(5) + u(6) + c]; }
  Co[u(0) + i] = v;
}
"#;

/// Elementwise ops, one thread per output value. Params 0 op, then per op:
///  0 copy: 1 src, 2 dst, 3 n
///  1 nonlin gate: 1 in [S][3hid], 2 out [S][hid], 3 S, 4 hid: out = tanh(a) * b
///  2 conv gate: 1 in [S][2d], 2 out [S][d], 3 S, 4 d: out = a * sigmoid(b)
///  3 bypass: 1 x, 2 orig, 3 n, 4 d, 5 scale (W): x = orig + (x - orig) * scale
///  4 embed: 1 cur [16][dp], 2 x0 [16][d], 3 dp, 4 d (zero columns above dp)
///  5 down: 1 x0, 2 xs [S][d], 3 S, 4 d, 5 ds, 6 w (W): xs[t] = sum_j w[j] x0[t ds + j] (ds 1: a copy)
///  6 up: 1 x0, 2 xs, 3 y [16][d], 4 d, 5 ds, 6 comb (W): y[t] = x0 + (xs[t / ds] - x0) * comb (ds 1: a copy)
///  7 final: 1 table (W: [od][tap offset, tap width]), 2 enc [8][od], 3 od, 4 w (W, 2): enc[t] = w0 full[2t] + w1 full[2t + 1]
///  8 nonlin attention: 1 att (head 0 rows [S][kl]), 2 cache (C [L][hid]), 3 cur [S][hid], 4 gate (in [S][3hid], at 2hid), 5 out [S][hid], 6 S, 7 hid, 8 L, 9 ds
///  9 value attention: 1 att [h][S][kl], 2 cache (C [L][vd]), 3 cur [S][vd], 4 out [S][vd], 5 S, 6 vd, 7 L, 8 ds
/// 10 depthwise conv: 1 gated [S][d], 2 cache (C [kh][d]), 3 out [S][d], 4 S, 5 d, 6 kh, 7 cw (W [kh + 1][d]), 8 cb, 9 hw (W [2kh + 1][d]), 10 hb, 11 cs (W [S][d]); SwooshR
const EW: &str = r#"
fn nthreads() -> u32 {
  switch u(0) {
    case 0u: { return u(3); }
    case 1u, 2u: { return u(3) * u(4); }
    case 3u: { return u(3); }
    case 4u: { return 16u * u(4); }
    case 5u: { return u(3) * u(4); }
    case 6u: { return 16u * u(4); }
    case 7u: { return 8u * u(3); }
    case 8u: { return u(6) * u(7); }
    case 9u: { return u(5) * u(6); }
    default: { return u(4) * u(5); }
  }
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= nthreads()) { return; }
  switch u(0) {
    case 0u: { A[u(2) + i] = A[u(1) + i]; }
    case 1u: { let h = u(4); let t = i / h; let c = i % h; A[u(2) + i] = tanh_(A[u(1) + t * 3u * h + c]) * A[u(1) + t * 3u * h + h + c]; }
    case 2u: { let d = u(4); let t = i / d; let c = i % d; A[u(2) + i] = A[u(1) + t * 2u * d + c] * sigm(A[u(1) + t * 2u * d + d + c]); }
    case 3u: { let o = A[u(2) + i]; A[u(1) + i] = o + (A[u(1) + i] - o) * wf(u(5) + i % u(4)); }
    case 4u: { let d = u(4); let t = i / d; let c = i % d; var v = 0.0; if (c < u(3)) { v = A[u(1) + t * u(3) + c]; } A[u(2) + i] = v; }
    case 5u: {
      let d = u(4); let ds = u(5); let t = i / d; let c = i % d;
      if (ds == 1u) { A[u(2) + i] = A[u(1) + i]; }
      else { var a = 0.0; for (var j = 0u; j < ds; j++) { a += wf(u(6) + j) * A[u(1) + (t * ds + j) * d + c]; } A[u(2) + i] = a; }
    }
    case 6u: {
      let d = u(4); let ds = u(5); let t = i / d; let c = i % d;
      if (ds == 1u) { A[u(3) + i] = A[u(2) + i]; }
      else { let o = A[u(1) + i]; A[u(3) + i] = o + (A[u(2) + (t / ds) * d + c] - o) * wf(u(6) + c); }
    }
    case 7u: {
      let od = u(3); let t = i / od; let c = i % od;
      let to = W[u(1) + 2u * c]; let tw = W[u(1) + 2u * c + 1u];
      A[u(2) + i] = wf(u(4)) * A[to + (2u * t) * tw + c] + wf(u(4) + 1u) * A[to + (2u * t + 1u) * tw + c];
    }
    case 8u: {
      let S = u(6); let hid = u(7); let L = u(8); let t = i / hid; let c = i % hid; let kl = L + S;
      let masked = (padn() + u(9) - 1u) / u(9);
      var a = 0.0;
      for (var j = masked; j < kl; j++) {
        var v = 0.0;
        if (j < L) { v = Ci[u(2) + j * hid + c]; } else { v = A[u(3) + (j - L) * hid + c]; }
        a += A[u(1) + t * kl + j] * v;
      }
      A[u(5) + i] = a * A[u(4) + t * 3u * hid + 2u * hid + c];
    }
    case 9u: {
      let S = u(5); let vd = u(6); let L = u(7); let t = i / vd; let c = i % vd; let hh = c / 12u; let kl = L + S;
      let masked = (padn() + u(8) - 1u) / u(8);
      var a = 0.0;
      for (var j = masked; j < kl; j++) {
        var v = 0.0;
        if (j < L) { v = Ci[u(2) + j * vd + c]; } else { v = A[u(3) + (j - L) * vd + c]; }
        a += A[u(1) + (hh * S + t) * kl + j] * v;
      }
      A[u(4) + i] = a;
    }
    default: {
      let S = u(4); let d = u(5); let kh = u(6); let t = i / d; let c = i % d;
      var a = wf(u(8) + c);
      for (var k = 0u; k <= kh; k++) {
        let r = t + k;
        var x = 0.0;
        if (r < kh) { x = Ci[u(2) + r * d + c]; } else { x = A[u(1) + (r - kh) * d + c]; }
        a += wf(u(7) + k * d + c) * x;
      }
      var b = wf(u(10) + c);
      let i0 = select(0u, kh - t, kh > t);
      let i1 = min(kh + S - t, 2u * kh + 1u);
      for (var k = i0; k < i1; k++) {
        let r = t + k;
        var x = 0.0;
        if (r < kh) { x = Ci[u(2) + r * d + c]; } else { x = A[u(1) + (r - kh) * d + c]; }
        b += wf(u(9) + k * d + c) * x;
      }
      A[u(3) + i] = swooshr(b * wf(u(11) + t * d + c) + a);
    }
  }
}
"#;

/// BiasNorm, one workgroup per row: x *= scale / sqrt(mean((x - b)^2)). Params 0 x, 1 d, 2 b (W), 3 scale (f32 bits).
const NORM: &str = r#"
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let d = u(1); let x = u(0) + wid.x * d;
  var q = 0.0;
  for (var c = li; c < d; c += 64u) { let t = A[x + c] - wf(u(2) + c); q += t * t; }
  let s = bitcast<f32>(u(3)) / sqrt(rsum(li, q) / f32(d));
  for (var c = li; c < d; c += 64u) { A[x + c] = A[x + c] * s; }
}
"#;

/// The CTC head and log-softmax, one workgroup per row: Params 0 enc [8][od], 1 od, 2 V, 3 w (W [od][V]), 4 b (W), 5 out [8][V].
const CTC: &str = r#"
var<workgroup> lg: array<f32, 256>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let od = u(1); let V = u(2); let e = u(0) + wid.x * od;
  var mx = -3.4e38;
  for (var v = li; v < V; v += 64u) {
    var s = wf(u(4) + v);
    for (var c = 0u; c < od; c++) { s += A[e + c] * wf(u(3) + c * V + v); }
    lg[v] = s; mx = max(mx, s);
  }
  mx = rmax(li, mx);
  var sum = 0.0;
  for (var v = li; v < V; v += 64u) { sum += exp(lg[v] - mx); }
  let lse = mx + log(rsum(li, sum));
  for (var v = li; v < V; v += 64u) { A[u(5) + wid.x * V + v] = lg[v] - lse; }
}
"#;

const SH_ATT: u32 = 0;
const SH_ROLL: u32 = 1;
const SH_EW: u32 = 2;
const SH_NORM: u32 = 3;
const SH_CTC: u32 = 4;
const SH_MM: u32 = 5; // + the index of the row count in `mm_rows`

struct B {
    w: Vec<u32>,
}
impl B {
    fn f(&mut self, v: &[f32]) -> u32 {
        let o = self.w.len() as u32;
        self.w.extend(v.iter().map(|x| x.to_bits()));
        o
    }
    unsafe fn p(&mut self, p: *const f32, n: usize) -> u32 {
        if p.is_null() {
            return NONE;
        }
        self.f(core::slice::from_raw_parts(p, n))
    }
    /// a kind-1 ternary matrix [N][K] in the kernels' tiles -> codes [N][K / 16] words (2 bits per weight, k ascending), then scales [N]
    unsafe fn t(&mut self, t: &Tern) -> (u32, u32) {
        let (n, k) = (t.n, t.k);
        let wo = self.w.len() as u32;
        for c in 0..n {
            let (tile, g, col) = (c / (4 * G), (c % (4 * G)) / 4, c % 4);
            for w16 in 0..k / 16 {
                let mut word = 0u32;
                for j in 0..16 {
                    let kk = w16 * 16 + j;
                    let b = *t.codes.add(((tile * (k / 16) + kk / 16) * G + g) * 16 + col * 4 + kk % 4);
                    word |= (((b >> (2 * ((kk % 16) / 4))) & 3) as u32) << (2 * j);
                }
                self.w.push(word);
            }
        }
        let so = self.p(t.ws, n);
        (wo, so)
    }
}

/// The plan of the loaded model (tz_init first).
pub(super) unsafe fn build(s: &State) -> Plan {
    let cfg = &s.cfg;
    let ns = cfg.dims.len();
    let d0 = s.fe.d0;
    let od = cfg.out_dim;
    let dmax = *cfg.dims.iter().max().unwrap();
    let mut b = B { w: Vec::new() };
    let mut mm_rows: Vec<usize> = Vec::new();
    let mut ops: Vec<(u32, u32, [u32; 16])> = Vec::new();
    // A: word 0 the padding count, then the input (tap 0), scratch, the taps, the output
    let mut a_len = 4usize;
    let mut take = |n: usize| {
        let o = a_len;
        a_len += (n + 3) & !3;
        o
    };
    let inp = take(CHUNK * d0);
    let (mut tmpn, mut tmp2n, mut attn, mut hidn) = (0usize, 0usize, 0usize, 0usize);
    for st in &s.stacks {
        let (d, h, sn, l) = (st.d, st.h, st.s, st.l);
        for ly in &st.layers {
            let wide = [ly.aw.n, ly.na_in.n, ly.sa_in[0].n, ly.conv[0].inp.n, ly.ff[0].0.n, ly.ff[1].0.n, ly.ff[2].0.n].into_iter().max().unwrap();
            tmpn = tmpn.max(sn * wide);
            tmp2n = tmp2n.max(sn * d.max(3 * d / 4).max(VD * h));
            attn = attn.max(h * sn * (l + sn));
            hidn = hidn.max(sn * 3 * d / 4);
        }
    }
    let x0 = take(CHUNK * dmax);
    let xs = take(CHUNK * dmax);
    let orig = take(CHUNK * dmax);
    let tmp = take(tmpn);
    let tmp2 = take(tmp2n);
    let nln = take(hidn);
    let gate = take(CHUNK * dmax);
    let att = take(attn);
    let mut taps = vec![(inp, CHUNK * d0)];
    for &d in &cfg.dims {
        taps.push((take(CHUNK * d), CHUNK * d));
    }
    let enc = take(OUT * od);
    taps.push((enc, OUT * od));
    let out = take(OUT * cfg.vocab);
    let mut c_len = 0usize;
    let mut ctake = |n: usize| {
        let o = c_len;
        c_len += n;
        o as u32
    };

    let ew = |ops: &mut Vec<(u32, u32, [u32; 16])>, n: usize, prm: &[u32]| {
        let mut p = [0u32; 16];
        p[..prm.len()].copy_from_slice(prm);
        ops.push((SH_EW, n.div_ceil(64) as u32, p));
    };
    let op = |ops: &mut Vec<(u32, u32, [u32; 16])>, sh: u32, groups: usize, prm: &[u32]| {
        let mut p = [0u32; 16];
        p[..prm.len()].copy_from_slice(prm);
        ops.push((sh, groups as u32, p));
    };
    let mut mm = |ops: &mut Vec<(u32, u32, [u32; 16])>, b: &mut B, x: usize, m: usize, t: &Tern, bias: *const f32, y: usize, act: u32| {
        let si = match mm_rows.iter().position(|&r| r == m) {
            Some(i) => i,
            None => {
                mm_rows.push(m);
                mm_rows.len() - 1
            }
        };
        let (wo, so) = b.t(t);
        let bo = b.p(bias, t.n);
        let mut p = [0u32; 16];
        p[..8].copy_from_slice(&[x as u32, t.k as u32, t.n as u32, wo, so, bo, y as u32, act]);
        ops.push((SH_MM + si as u32, t.n.div_ceil(16) as u32, p));
    };

    let mut prev = (inp, d0);
    for (i, st) in s.stacks.iter().enumerate() {
        let (d, h, sn, l, ds) = (st.d, st.h, st.s, st.l, st.ds);
        let (kd, nq, vd, hid) = (QD * h, (2 * QD + PD) * h, VD * h, 3 * d / 4);
        ew(&mut ops, CHUNK * d, &[4, prev.0 as u32, x0 as u32, prev.1 as u32, d as u32]);
        let dsw = if ds > 1 { b.p(st.ds_w, ds) } else { NONE };
        ew(&mut ops, sn * d, &[5, x0 as u32, xs as u32, sn as u32, d as u32, ds as u32, dsw]);
        for ly in &st.layers {
            let (ck, cn, cv0, cv1) = (ctake(l * kd), ctake(l * hid), ctake(l * vd), ctake(l * vd));
            let kh = ly.conv[0].cache.len() / d;
            let cc = [ctake(kh * d), ctake(kh * d)];
            let (n, x) = (sn * d, xs as u32);
            ew(&mut ops, n, &[0, x, orig as u32, n as u32]);
            mm(&mut ops, &mut b, xs, sn, &ly.aw, ly.aw_b, tmp, 0);
            let pos = b.f(&ly.pos);
            op(&mut ops, SH_ATT, h * sn, &[tmp as u32, nq as u32, kd as u32, ck, l as u32, sn as u32, h as u32, pos, att as u32, ds as u32]);
            op(&mut ops, SH_ROLL, (l * kd).div_ceil(64), &[ck, l as u32, kd as u32, sn as u32, tmp as u32, nq as u32, kd as u32]);
            let (fi, fib, fo, fob) = ly.ff[0];
            mm(&mut ops, &mut b, xs, sn, &fi, fib, tmp, 1);
            mm(&mut ops, &mut b, tmp, sn, &fo, fob, xs, 2);
            mm(&mut ops, &mut b, xs, sn, &ly.na_in, ly.na_in_b, tmp, 0);
            ew(&mut ops, sn * hid, &[1, tmp as u32, nln as u32, sn as u32, hid as u32]);
            op(&mut ops, SH_ROLL, (l * hid).div_ceil(64), &[cn, l as u32, hid as u32, sn as u32, nln as u32, hid as u32, 0]);
            ew(&mut ops, sn * hid, &[8, att as u32, cn, nln as u32, tmp as u32, tmp2 as u32, sn as u32, hid as u32, l as u32, ds as u32]);
            mm(&mut ops, &mut b, tmp2, sn, &ly.na_out, ly.na_out_b, xs, 2);
            for half in 0..2 {
                let cv = [cv0, cv1][half];
                mm(&mut ops, &mut b, xs, sn, &ly.sa_in[half], ly.sa_in_b[half], tmp, 0);
                ew(&mut ops, sn * vd, &[9, att as u32, cv, tmp as u32, tmp2 as u32, sn as u32, vd as u32, l as u32, ds as u32]);
                op(&mut ops, SH_ROLL, (l * vd).div_ceil(64), &[cv, l as u32, vd as u32, sn as u32, tmp as u32, vd as u32, 0]);
                mm(&mut ops, &mut b, tmp2, sn, &ly.sa_out[half], ly.sa_out_b[half], xs, 2);
                let c = &ly.conv[half];
                mm(&mut ops, &mut b, xs, sn, &c.inp, c.inp_b, tmp, 0);
                ew(&mut ops, sn * d, &[2, tmp as u32, gate as u32, sn as u32, d as u32]);
                let (cw, cb, hw, hb, cs) = (b.f(&c.cw), b.p(c.causal_b, d), b.f(&c.hw), b.p(c.chunk_b, d), b.f(&c.cs));
                ew(&mut ops, sn * d, &[10, gate as u32, cc[half], tmp as u32, sn as u32, d as u32, kh as u32, cw, cb, hw, hb, cs]);
                op(&mut ops, SH_ROLL, (kh * d).div_ceil(64), &[cc[half], kh as u32, d as u32, sn as u32, gate as u32, d as u32, 0]);
                mm(&mut ops, &mut b, tmp, sn, &c.out, c.out_b, xs, 2);
                let (fi, fib, fo, fob) = ly.ff[1 + half];
                mm(&mut ops, &mut b, xs, sn, &fi, fib, tmp, 1);
                mm(&mut ops, &mut b, tmp, sn, &fo, fob, xs, 2);
                if half == 0 {
                    let bp = b.p(ly.bp_mid, d);
                    ew(&mut ops, n, &[3, x, orig as u32, n as u32, d as u32, bp]);
                }
            }
            let nb = b.p(ly.norm_b, d);
            op(&mut ops, SH_NORM, sn, &[x, d as u32, nb, ly.norm_s.to_bits()]);
            let bp = b.p(ly.bp, d);
            ew(&mut ops, n, &[3, x, orig as u32, n as u32, d as u32, bp]);
        }
        let comb = if ds > 1 { b.p(st.comb, d) } else { NONE };
        let tap = taps[1 + i].0;
        ew(&mut ops, CHUNK * d, &[6, x0 as u32, xs as u32, tap as u32, d as u32, ds as u32, comb]);
        prev = (tap, d);
    }
    // full-dim output: channel c from the last stack, or (c >= its width) the latest earlier stack wider than c
    let mut table = vec![0u32; 2 * od];
    let mut cur_d = cfg.dims[ns - 1];
    for c in 0..cur_d {
        table[2 * c] = taps[ns].0 as u32;
        table[2 * c + 1] = cur_d as u32;
    }
    for i in (0..ns - 1).rev() {
        let d = cfg.dims[i];
        if d > cur_d {
            for c in cur_d..d {
                table[2 * c] = taps[1 + i].0 as u32;
                table[2 * c + 1] = d as u32;
            }
            cur_d = d;
        }
    }
    let to = b.w.len() as u32;
    b.w.extend_from_slice(&table);
    let dso = b.p(s.ds_out, 2);
    ew(&mut ops, OUT * od, &[7, to, enc as u32, od as u32, dso]);
    let (cw, cb) = (b.p(s.ctc_w, od * cfg.vocab), b.p(s.ctc_b, cfg.vocab));
    op(&mut ops, SH_CTC, OUT, &[enc as u32, od as u32, cfg.vocab as u32, cw, cb, out as u32]);

    let mut shaders: Vec<String> = [ATT, ROLL, EW, NORM, CTC].iter().map(|c| format!("{HEAD}{c}")).collect();
    for &m in &mm_rows {
        shaders.push(format!("{HEAD}{}", MM.replace("{MX}", &(m * 128).to_string()).replace("{M}", &m.to_string())));
    }
    Plan { shaders, ops, w: b.w, a_len, c_len, in_off: inp, in_len: CHUNK * d0, out_off: out, out_len: OUT * cfg.vocab, taps }
}

static mut PLAN: Vec<u32> = Vec::new();

/// The serialized plan of the loaded model (built on the first call after tz_init); tz_gpu_plan_len() words.
#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_gpu_plan() -> *const u32 {
    if PLAN.is_empty() {
        if let Some(s) = ST.as_ref() {
            PLAN = build(s).serialize();
        }
    }
    PLAN.as_ptr()
}
#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_gpu_plan_len() -> usize {
    PLAN.len()
}
/// Free the serialized plan (once the GPU has its copy).
#[cfg_attr(feature = "module-zipformer", no_mangle)]
pub unsafe extern "C" fn tz_gpu_plan_free() {
    PLAN = Vec::new();
}
