//! Naml's core on the GPU, natively (cargo feature `gpu`): the SDK's WebGPU core (packages/recite-sdk/src/core/models/fastConformerWebGpuCore.ts,
//! its WGSL verbatim, the same 124 dispatches for 8 blocks) through wgpu: Vulkan on Android / Linux, Metal on macOS / iOS. One call = the
//! front end's frames [6][512] (the CPU front end, fastconformer/fe.rs) -> 8 or 10 blocks -> head -> [8][K] log-probs read back; the k/v and
//! conv caches stay on the GPU (two copies each, swapped every call). Weights: s8l10_{P8,L8,L10}_core_gpu.bin (scripts/export-s8gpu.py,
//! the 2-bit q2 format). Not bit for bit the CPU kernels (GPU fp32 sums in another order; with shader-f16 the activations are cached in
//! f16, as on the web): ~1e-6 relative per layer on the web.
//!
//! Options (`GpuOptions`): f16 (where the adapter has shader-f16; the web's default) and subgroups (the web uses them where the
//! subgroup size is >= 16; off by default here).

use std::num::NonZeroU64;

const T: usize = 6;
const LC: usize = 70;
const H: usize = 8;
const DH: usize = 64;
const D: usize = 512;
const C: usize = 4;
const ROWS: usize = 8;
const LANES: usize = 32;
const MATS: [&str; 8] = [
    "feed_forward1.linear1",
    "feed_forward1.linear2",
    "self_attn.linear_qkv",
    "self_attn.linear_out",
    "conv.pointwise_conv1",
    "conv.pointwise_conv2",
    "feed_forward2.linear1",
    "feed_forward2.linear2",
];

#[derive(Clone, Copy, Debug)]
pub struct GpuOptions {
    /// Cache activations and decode weights in f16 where the adapter has shader-f16 (the web's choice).
    pub f16: bool,
    /// Reduce across lanes with subgroup shuffles where the adapter has subgroups.
    pub subgroups: bool,
}

impl Default for GpuOptions {
    fn default() -> Self {
        GpuOptions { f16: true, subgroups: false }
    }
}

const MATHS: &str = r#"
fn sigm(v: f32) -> f32 { if (v >= 0.0) { return 1.0 / (1.0 + exp(-v)); } let e = exp(v); return e / (1.0 + e); }
fn erf_(x: f32) -> f32 {   // Abramowitz-Stegun 7.1.26, |error| < 1.5e-7
  let a = abs(x); let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
  return select(-y, y, x >= 0.0);
}"#;

fn wgsl_q2(m: usize, rows: usize, lanes: usize, subgroups: bool, f16: bool) -> String {
    let wg = rows * lanes;
    let enable = format!("{}{}", if subgroups { "enable subgroups;\n" } else { "" }, if f16 { "enable f16;\n" } else { "" });
    let part_decl = if subgroups { String::new() } else { format!("var<workgroup> part: array<f32, {}>;\n", wg * m) };
    let x_ty = if f16 { "vec4<f16>" } else { "vec4<f32>" };
    let x_load = if f16 { "vec4<f16>(x[mm * K4 + kb * 64u + k4])" } else { "x[mm * K4 + kb * 64u + k4]" };
    let wv = if f16 { "vec4<f16>(c & vec4<u32>(1u)) - vec4<f16>(c >> vec4<u32>(1u))" } else { "vec4<f32>(c & vec4<u32>(1u)) - vec4<f32>(c >> vec4<u32>(1u))" };
    let dot = if f16 { "f32(dot(xs[m * 64u + xi], wv))" } else { "dot(xs[m * 64u + xi], wv)" };
    let reduce = if subgroups {
        r#"
  for (var m = 0u; m < M; m++) {
    var v = acc[m];
    v += subgroupShuffleXor(v, 8u);
    v += subgroupShuffleXor(v, 4u);
    v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 1u);
    if (l == 0u && n < p.N) {
      if ((p.flags & 1u) != 0u) { v = v + bias[n]; }
      if ((p.flags & 2u) != 0u) { v = v * sigm(v); }
      if ((p.flags & 8u) != 0u) { v = v * (erf_(v / 1.4142135381698608) + 1.0) * 0.5; }
      let o = m * p.N + n;
      if ((p.flags & 4u) != 0u) { y[o] = y[o] + p.alpha * v; } else { y[o] = v; }
    }
  }"#
    } else {
        r#"
  for (var m = 0u; m < M; m++) { part[(r * M + m) * LANES + l] = acc[m]; }
  workgroupBarrier();
  if (l < M && n < p.N) {
    let m = l;
    let base = (r * M + m) * LANES;
    var v = 0.0;
    for (var i = 0u; i < LANES; i++) { v += part[base + i]; }
    if ((p.flags & 1u) != 0u) { v = v + bias[n]; }
    if ((p.flags & 2u) != 0u) { v = v * sigm(v); }
    if ((p.flags & 8u) != 0u) { v = v * (erf_(v / 1.4142135381698608) + 1.0) * 0.5; }
    let o = m * p.N + n;
    if ((p.flags & 4u) != 0u) { y[o] = y[o] + p.alpha * v; } else { y[o] = v; }
  }"#
    };
    format!(
        r#"{enable}struct P {{ K: u32, N: u32, flags: u32, alpha: f32 }};
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> sc: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
const M = {m}u; const ROWS = {rows}u; const LANES = {lanes}u; const WG = {wg}u;
var<workgroup> xs: array<{x_ty}, {xn}>;
{part_decl}{MATHS}
@compute @workgroup_size({wg})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {{
  let r = li / LANES; let l = li % LANES;
  let n = wid.x * ROWS + r;
  let K4 = p.K / 4u;
  let W = p.K / 16u;
  let KB = p.K / 256u;
  var acc: array<f32, M>;
  for (var m = 0u; m < M; m++) {{ acc[m] = 0.0; }}
  for (var kb = 0u; kb < KB; kb++) {{
    for (var i = li; i < M * 64u; i += WG) {{
      let mm = i >> 6u;
      let k4 = i & 63u;
      xs[i] = {x_load};
    }}
    workgroupBarrier();
    if (n < p.N) {{
      let word = w[n * W + kb * 16u + l];
      let s = sc[n * KB + kb];
      var ps: array<f32, M>;
      for (var m = 0u; m < M; m++) {{ ps[m] = 0.0; }}
      for (var j = 0u; j < 4u; j++) {{
        let c = (vec4<u32>(word >> (8u * j)) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(3u);
        let wv = {wv};
        let xi = l * 4u + j;
        for (var m = 0u; m < M; m++) {{ ps[m] += {dot}; }}
      }}
      for (var m = 0u; m < M; m++) {{ acc[m] += s * ps[m]; }}
    }}
    workgroupBarrier();
  }}{reduce}
}}"#,
        xn = m * 64
    )
}

fn wgsl_f32(m: usize, rows: usize, lanes: usize) -> String {
    let wg = rows * lanes;
    format!(
        r#"
struct P {{ K: u32, N: u32, flags: u32, alpha: f32 }};
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> sc: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
const M = {m}u; const ROWS = {rows}u; const LANES = {lanes}u;
var<workgroup> part: array<f32, {pn}>;
{MATHS}
@compute @workgroup_size({wg})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {{
  let r = li / LANES; let l = li % LANES;
  let n = wid.x * ROWS + r;
  let K4 = p.K / 4u;
  var acc: array<f32, M>;
  for (var m = 0u; m < M; m++) {{ acc[m] = 0.0; }}
  if (n < p.N) {{
    for (var k4 = l; k4 < K4; k4 += LANES) {{
      let wv = w[n * K4 + k4];
      for (var m = 0u; m < M; m++) {{ acc[m] += dot(x[m * K4 + k4], wv); }}
    }}
  }}
  for (var m = 0u; m < M; m++) {{ part[li * M + m] = acc[m]; }}
  workgroupBarrier();
  if (l < M && n < p.N) {{
    let m = l;
    var v = 0.0;
    for (var i = 0u; i < LANES; i++) {{ v += part[(r * LANES + i) * M + m]; }}
    if ((p.flags & 1u) != 0u) {{ v = v + bias[n]; }}
    if ((p.flags & 2u) != 0u) {{ v = v * sigm(v); }}
    if ((p.flags & 8u) != 0u) {{ v = v * (erf_(v / 1.4142135381698608) + 1.0) * 0.5; }}
    let o = m * p.N + n;
    if ((p.flags & 4u) != 0u) {{ y[o] = y[o] + p.alpha * v; }} else {{ y[o] = v; }}
  }}
}}"#,
        pn = wg * m
    )
}

const WGSL_LN: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
const D = 512u;
var<workgroup> red: array<f32, 128>;
fn reduce(li: u32) {
  for (var st = 64u; st > 0u; st >>= 1u) { if (li < st) { red[li] += red[li + st]; } workgroupBarrier(); }
}
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let base = wid.x * D;
  var v: array<f32, 4>; var s = 0.0;
  for (var i = 0u; i < 4u; i++) { v[i] = x[base + li + 128u * i]; s += v[i]; }
  red[li] = s; workgroupBarrier(); reduce(li);
  let mean = red[0] / f32(D); workgroupBarrier();
  var q = 0.0;
  for (var i = 0u; i < 4u; i++) { let d = v[i] - mean; q += d * d; }
  red[li] = q; workgroupBarrier(); reduce(li);
  let inv = 1.0 / sqrt(red[0] / f32(D) + 1e-5);
  for (var i = 0u; i < 4u; i++) { let k = li + 128u * i; y[base + k] = (v[i] - mean) * inv * g[k] + b[k]; }
}"#;

const WGSL_ATT: &str = r#"
struct A { layer: u32, offP: u32, offU: u32, offV: u32 };
struct S { filled: u32 };
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> kvin: array<f32>;
@group(0) @binding(2) var<storage, read> wb: array<f32>;
@group(0) @binding(3) var<storage, read_write> att: array<f32>;
@group(0) @binding(4) var<storage, read_write> kvout: array<f32>;
@group(0) @binding(5) var<uniform> a: A;
@group(0) @binding(6) var<uniform> st: S;
const T = 6u; const NK = 76u; const LC = 70u; const DH = 64u; const H = 8u; const QS = 1536u;
var<workgroup> qu: array<f32, 384>;
var<workgroup> qv: array<f32, 384>;
var<workgroup> sc: array<f32, 456>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let h = wid.x;
  let kb = ((a.layer * 2u) * H + h) * LC * DH;
  let vb = ((a.layer * 2u + 1u) * H + h) * LC * DH;
  for (var i = li; i < T * DH; i += 128u) {
    let t = i / DH; let d = i % DH;
    let q = qkv[t * QS + h * DH + d];
    qu[i] = q + wb[a.offU + h * DH + d];
    qv[i] = q + wb[a.offV + h * DH + d];
  }
  workgroupBarrier();
  let lim = LC - min(st.filled, LC);
  for (var i = li; i < T * NK; i += 128u) {
    let t = i / NK; let j = i % NK;
    var s1 = 0.0; var s2 = 0.0;
    let pb = a.offP + h * DH * 81u + 5u - t + j;
    if (j < LC) {
      for (var d = 0u; d < DH; d++) { s1 += qu[t * DH + d] * kvin[kb + j * DH + d]; s2 += qv[t * DH + d] * wb[pb + d * 81u]; }
    } else {
      let kr = (j - LC) * QS + 512u + h * DH;
      for (var d = 0u; d < DH; d++) { s1 += qu[t * DH + d] * qkv[kr + d]; s2 += qv[t * DH + d] * wb[pb + d * 81u]; }
    }
    var sv = (s1 + s2) / 8.0;
    if (j < lim) { sv = sv - 1e9; }
    sc[i] = sv;
  }
  workgroupBarrier();
  if (li < T) {
    var mx = -3.4e38;
    for (var j = 0u; j < NK; j++) { mx = max(mx, sc[li * NK + j]); }
    var sum = 0.0;
    for (var j = 0u; j < NK; j++) { let e = exp(sc[li * NK + j] - mx); sc[li * NK + j] = e; sum += e; }
    for (var j = 0u; j < NK; j++) { sc[li * NK + j] = sc[li * NK + j] / sum; }
  }
  workgroupBarrier();
  for (var i = li; i < T * DH; i += 128u) {
    let t = i / DH; let d = i % DH;
    var o = 0.0;
    for (var j = 0u; j < LC; j++) { o += sc[t * NK + j] * kvin[vb + j * DH + d]; }
    for (var j = LC; j < NK; j++) { o += sc[t * NK + j] * qkv[(j - LC) * QS + 1024u + h * DH + d]; }
    att[t * 512u + h * DH + d] = o;
  }
  for (var i = li; i < LC * DH; i += 128u) {
    let j = i / DH; let d = i % DH; let js = j + 4u;
    if (js < LC) { kvout[kb + i] = kvin[kb + js * DH + d]; kvout[vb + i] = kvin[vb + js * DH + d]; }
    else { let r = (js - LC) * QS + h * DH + d; kvout[kb + i] = qkv[r + 512u]; kvout[vb + i] = qkv[r + 1024u]; }
  }
}"#;

fn wgsl_conv() -> String {
    format!(
        r#"
struct G {{ layer: u32, offW: u32, offB: u32, pad: u32 }};
@group(0) @binding(0) var<storage, read> hb: array<f32>;
@group(0) @binding(1) var<storage, read> ccin: array<f32>;
@group(0) @binding(2) var<storage, read> wb: array<f32>;
@group(0) @binding(3) var<storage, read_write> outb: array<f32>;
@group(0) @binding(4) var<storage, read_write> ccout: array<f32>;
@group(0) @binding(5) var<uniform> g: G;
{MATHS}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
  let c = gid.x;
  var s: array<f32, 14>;
  for (var i = 0u; i < 14u; i++) {{ s[i] = 0.0; }}
  for (var i = 0u; i < 4u; i++) {{ s[i] = ccin[(g.layer * 4u + i) * 512u + c]; }}
  for (var t = 0u; t < 6u; t++) {{ s[4u + t] = hb[t * 1024u + c] * sigm(hb[t * 1024u + 512u + c]); }}
  for (var t = 0u; t < 6u; t++) {{
    var acc = 0.0;
    for (var i = 0u; i < 9u; i++) {{ acc += wb[g.offW + c * 9u + i] * s[t + i]; }}
    acc += wb[g.offB + c];
    outb[t * 512u + c] = acc * sigm(acc);
  }}
  for (var i = 0u; i < 4u; i++) {{ ccout[(g.layer * 4u + i) * 512u + c] = s[4u + i]; }}
}}"#
    )
}

fn wgsl_lsm(k: usize) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(8)
fn main(@builtin(local_invocation_index) r: u32) {{
  let b = r * {k}u;
  var mx = -3.4e38;
  for (var j = 0u; j < {k}u; j++) {{ mx = max(mx, x[b + j]); }}
  var s = 0.0;
  for (var j = 0u; j < {k}u; j++) {{ s += exp(x[b + j] - mx); }}
  let ls = log(s);
  for (var j = 0u; j < {k}u; j++) {{ y[b + j] = x[b + j] - mx - ls; }}
}}"#
    )
}

const WGSL_SCSM: &str = r#"
struct SM { K: u32, Kp: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: SM;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let b = wid.x * p.K;
  var mx = -3.4e38;
  for (var i = li; i < p.K; i += 256u) { mx = max(mx, x[b + i]); }
  red[li] = mx; workgroupBarrier();
  for (var st = 128u; st > 0u; st >>= 1u) { if (li < st) { red[li] = max(red[li], red[li + st]); } workgroupBarrier(); }
  let m = red[0]; workgroupBarrier();
  var s = 0.0;
  for (var i = li; i < p.K; i += 256u) { s += exp(x[b + i] - m); }
  red[li] = s; workgroupBarrier();
  for (var st = 128u; st > 0u; st >>= 1u) { if (li < st) { red[li] += red[li + st]; } workgroupBarrier(); }
  let ls = log(red[0]);
  for (var i = li; i < p.Kp; i += 256u) {
    var v = 0.0;
    if (i < p.K) { v = exp(x[b + i] - m - ls); }
    y[wid.x * p.Kp + i] = v;
  }
}"#;

struct Pack {
    layers: usize,
    head_out: usize,
    sc: Option<(usize, f32, usize, usize)>, // after, alpha, K, Kp
    tensors: std::collections::HashMap<String, (u64, u64)>,
    mats: std::collections::HashMap<String, (u32, u32)>,
    data: Vec<u8>,
}

fn parse_pack(file: &[u8]) -> Result<Pack, String> {
    if file.len() < 8 || &file[..4] != b"S8G1" {
        return Err("gpu: not an S8G1 weight file (s8l10_*_core_gpu.bin)".into());
    }
    let n = u32::from_le_bytes([file[4], file[5], file[6], file[7]]) as usize;
    let meta: serde_json::Value = serde_json::from_slice(&file[8..8 + n]).map_err(|e| format!("gpu: bad meta ({e})"))?;
    let start = (8 + n).div_ceil(256) * 256;
    let u = |v: &serde_json::Value| v.as_u64().unwrap_or(0);
    let layers = u(&meta["layers"]) as usize;
    let head_out = u(&meta["headOut"]) as usize;
    let sc = if meta["sc"].is_object() {
        let s = &meta["sc"];
        Some((u(&s["after"]) as usize, s["alpha"].as_f64().unwrap_or(0.0) as f32, u(&s["K"]) as usize, u(&s["Kp"]) as usize))
    } else {
        None
    };
    let mut tensors = std::collections::HashMap::new();
    for (k, v) in meta["tensors"].as_object().ok_or("gpu: no tensors")? {
        tensors.insert(k.clone(), (u(&v[0]), u(&v[1])));
    }
    let mut mats = std::collections::HashMap::new();
    for m in meta["mats"].as_array().ok_or("gpu: no mats")? {
        mats.insert(m["name"].as_str().unwrap_or("").to_string(), (u(&m["K"]) as u32, u(&m["N"]) as u32));
    }
    if layers == 0 || head_out == 0 {
        return Err("gpu: bad meta (layers / headOut)".into());
    }
    Ok(Pack { layers, head_out, sc, tensors, mats, data: file[start..].to_vec() })
}

struct Op {
    p: usize,
    bg: wgpu::BindGroup,
    n: u32,
}

/// The GPU core (one per Naml listener).
pub struct S8Gpu {
    dev: wgpu::Device,
    queue: wgpu::Queue,
    pipes: Vec<wgpu::ComputePipeline>,
    ops: [Vec<Op>; 2],
    s0: wgpu::Buffer,
    step: wgpu::Buffer,
    out: wgpu::Buffer,
    kv: [wgpu::Buffer; 2],
    cc: [wgpu::Buffer; 2],
    staging: wgpu::Buffer,
    par: usize,
    /// Blocks, log-prob columns per 40 ms row, dispatches per call.
    pub layers: usize,
    pub classes: usize,
    pub dispatches: usize,
    /// The adapter ("name (backend, device type)") and whether f16 / subgroups are on.
    pub adapter: String,
    pub f16: bool,
    pub subgroups: bool,
}

impl S8Gpu {
    pub fn new(weights: &[u8], opts: GpuOptions) -> Result<S8Gpu, String> {
        let pack = parse_pack(weights)?;
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL, ..Default::default() });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, force_fallback_adapter: false, compatible_surface: None }))
            .map_err(|e| format!("gpu: no Vulkan / Metal adapter ({e})"))?;
        let info = adapter.get_info();
        let have = adapter.features();
        let f16 = opts.f16 && have.contains(wgpu::Features::SHADER_F16);
        let subgroups = opts.subgroups && have.contains(wgpu::Features::SUBGROUP);
        let mut features = wgpu::Features::empty();
        if f16 {
            features |= wgpu::Features::SHADER_F16;
        }
        if subgroups {
            features |= wgpu::Features::SUBGROUP;
        }
        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffer_binding_size = adapter.limits().max_storage_buffer_binding_size;
        limits.max_buffer_size = adapter.limits().max_buffer_size;
        let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("s8gpu"), required_features: features, required_limits: limits, ..Default::default() }))
            .map_err(|e| format!("gpu: device ({e})"))?;
        let nl = pack.layers;
        let ko = pack.head_out / 2;

        use wgpu::BufferUsages as BU;
        let buf = |size: usize, usage: BU| dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: (size.max(16).div_ceil(16) * 16) as u64, usage, mapped_at_creation: false });
        let sto = BU::STORAGE | BU::COPY_SRC | BU::COPY_DST;
        let uniform = |words: [u32; 4]| {
            let b = buf(16, BU::UNIFORM | BU::COPY_DST);
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            queue.write_buffer(&b, 0, &bytes);
            b
        };
        let entry = |b: u32, kind: u8| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: match kind {
                    0 => wgpu::BufferBindingType::Storage { read_only: true },
                    1 => wgpu::BufferBindingType::Storage { read_only: false },
                    _ => wgpu::BufferBindingType::Uniform,
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = |kinds: &[u8]| {
            let e: Vec<_> = kinds.iter().enumerate().map(|(i, &k)| entry(i as u32, k)).collect();
            dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &e })
        };
        // 0 ro, 1 rw, 2 uniform
        let l_mm = layout(&[0, 0, 0, 0, 1, 2]);
        let l_ln = layout(&[0, 0, 0, 1]);
        let l_att = layout(&[0, 0, 0, 1, 1, 2, 2]);
        let l_conv = layout(&[0, 0, 0, 1, 1, 2]);
        let l_lsm = layout(&[0, 1]);
        let l_scsm = layout(&[0, 1, 2]);
        let pipe = |l: &wgpu::BindGroupLayout, code: &str| {
            let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[l], push_constant_ranges: &[] });
            let m = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(code.into()) });
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: Some(&pl), module: &m, entry_point: Some("main"), compilation_options: Default::default(), cache: None })
        };
        const Q2_ROWS: usize = 16;
        const Q2_LANES: usize = 16;
        // pipeline indices
        const MM: usize = 0;
        const HEAD: usize = 1;
        const LN: usize = 2;
        const ATT: usize = 3;
        const CONV: usize = 4;
        const LSM: usize = 5;
        const SC: usize = 6;
        const SCSM: usize = 7;
        let mut pipes = vec![
            pipe(&l_mm, &wgsl_q2(T, Q2_ROWS, Q2_LANES, subgroups, f16)),
            pipe(&l_mm, &wgsl_f32(4, ROWS, LANES)),
            pipe(&l_ln, WGSL_LN),
            pipe(&l_att, WGSL_ATT),
            pipe(&l_conv, &wgsl_conv()),
            pipe(&l_lsm, &wgsl_lsm(ko)),
        ];
        if pack.sc.is_some() {
            pipes.push(pipe(&l_mm, &wgsl_f32(T, ROWS, LANES)));
            pipes.push(pipe(&l_scsm, WGSL_SCSM));
        }

        // the whole pack in one buffer; tensors bound as 256-aligned ranges of it
        let wb = buf(pack.data.len(), BU::STORAGE | BU::COPY_DST);
        queue.write_buffer(&wb, 0, &pack.data[..pack.data.len() / 4 * 4]);
        let ent = |name: &str| pack.tensors.get(name).copied().ok_or_else(|| format!("gpu: no tensor {name}"));

        let s0 = buf(T * D * 4, sto);
        let s1 = buf(T * D * 4, sto);
        let a = buf(T * D * 4, sto);
        let a2 = buf(T * D * 4, sto);
        let f = buf(T * 2048 * 4, sto);
        let q = buf(T * 1536 * 4, sto);
        let lg = buf(2 * pack.head_out * 4 * 2, sto);
        let out = buf(8 * ko * 4, sto);
        let dummy = buf(16, sto);
        let step = buf(16, BU::UNIFORM | BU::COPY_DST);
        let scl = buf(pack.sc.map_or(16, |s| T * s.2 * 4), sto);
        let scp = buf(pack.sc.map_or(16, |s| T * s.3 * 4), sto);
        let kv = [buf(nl * 2 * H * LC * DH * 4, sto), buf(nl * 2 * H * LC * DH * 4, sto)];
        let cc = [buf(nl * 4 * D * 4, sto), buf(nl * 4 * D * 4, sto)];
        let staging = buf(8 * ko * 4, BU::MAP_READ | BU::COPY_DST);

        enum R<'a> {
            B(&'a wgpu::Buffer),
            T(String),
            U([u32; 4]),
        }
        let mk = |l: &wgpu::BindGroupLayout, res: &[R]| -> Result<wgpu::BindGroup, String> {
            let ubufs: Vec<wgpu::Buffer> = res.iter().filter_map(|r| if let R::U(w) = r { Some(uniform(*w)) } else { None }).collect();
            let mut ui = 0;
            let mut entries = Vec::new();
            for (i, r) in res.iter().enumerate() {
                let resource = match r {
                    R::B(b) => b.as_entire_binding(),
                    R::T(name) => {
                        let (off, size) = ent(name)?;
                        wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &wb, offset: off, size: NonZeroU64::new(size) })
                    }
                    R::U(_) => {
                        ui += 1;
                        ubufs[ui - 1].as_entire_binding()
                    }
                };
                entries.push(wgpu::BindGroupEntry { binding: i as u32, resource });
            }
            Ok(dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: l, entries: &entries }))
        };
        let off = |name: &str| ent(name).map(|e| (e.0 / 4) as u32);
        let s = [&s0, &s1];
        let mut ops: [Vec<Op>; 2] = [Vec::new(), Vec::new()];
        for par in 0..2 {
            let o = &mut ops[par];
            let t = |n: String| R::T(n);
            for l in 0..nl {
                let (x, xn) = (s[l % 2], s[(l + 1) % 2]);
                let m = |n: &str| format!("layers.{l}.{n}");
                let nm = |n: &str| format!("m.layers.{l}.{n}");
                let ln = |o: &mut Vec<Op>, x: &wgpu::Buffer, y: &wgpu::Buffer, g: String| -> Result<(), String> {
                    o.push(Op { p: LN, bg: mk(&l_ln, &[R::B(x), t(format!("{g}.weight")), t(format!("{g}.bias")), R::B(y)])?, n: T as u32 });
                    Ok(())
                };
                // flags: 1 bias, 2 SiLU, 4 accumulate (y += alpha * v: the residual add), 8 GELU
                let mm = |o: &mut Vec<Op>, mat: String, x: &wgpu::Buffer, y: &wgpu::Buffer, flags: u32, alpha: f32| -> Result<(), String> {
                    let (k, n) = *pack.mats.get(&mat).ok_or_else(|| format!("gpu: no matrix {mat}"))?;
                    let bg = mk(&l_mm, &[R::B(x), t(format!("{mat}.q2")), t(format!("{mat}.scales")), t(format!("m.{mat}.bias")), R::B(y), R::U([k, n, flags | 1, alpha.to_bits()])])?;
                    o.push(Op { p: MM, bg, n: (n as usize).div_ceil(Q2_ROWS) as u32 });
                    Ok(())
                };
                ln(o, x, &a, nm("norm_feed_forward1"))?;
                mm(o, m(MATS[0]), &a, &f, 2, 0.0)?;
                mm(o, m(MATS[1]), &f, x, 4, 0.5)?;
                ln(o, x, &a, nm("norm_self_att"))?;
                mm(o, m(MATS[2]), &a, &q, 0, 0.0)?;
                let u = [l as u32, off(&m("self_attn.pos_p"))?, off(&nm("self_attn.pos_bias_u"))?, off(&nm("self_attn.pos_bias_v"))?];
                o.push(Op { p: ATT, bg: mk(&l_att, &[R::B(&q), R::B(&kv[par]), R::B(&wb), R::B(&a2), R::B(&kv[1 - par]), R::U(u), R::B(&step)])?, n: H as u32 });
                mm(o, m(MATS[3]), &a2, x, 4, 1.0)?;
                ln(o, x, &a, nm("norm_conv"))?;
                mm(o, m(MATS[4]), &a, &f, 0, 0.0)?;
                let u = [l as u32, off(&nm("conv.depthwise_conv.weight"))?, off(&nm("conv.depthwise_conv.bias"))?, 0];
                o.push(Op { p: CONV, bg: mk(&l_conv, &[R::B(&f), R::B(&cc[par]), R::B(&wb), R::B(&a2), R::B(&cc[1 - par]), R::U(u)])?, n: (D / 64) as u32 });
                mm(o, m(MATS[5]), &a2, x, 4, 1.0)?;
                ln(o, x, &a, nm("norm_feed_forward2"))?;
                mm(o, m(MATS[6]), &a, &f, 2, 0.0)?;
                mm(o, m(MATS[7]), &f, x, 4, 0.5)?;
                ln(o, x, xn, nm("norm_out"))?;
                if let Some((after, alpha, k, kp)) = pack.sc {
                    if l + 1 == after {
                        // x += alpha * (softmax(x Wh + bh) Wp + bp)
                        o.push(Op { p: SC, bg: mk(&l_mm, &[R::B(xn), t("sc.heads.weight".into()), R::B(&dummy), t("sc.heads.bias".into()), R::B(&scl), R::U([512, k as u32, 1, 0])])?, n: k.div_ceil(ROWS) as u32 });
                        o.push(Op { p: SCSM, bg: mk(&l_scsm, &[R::B(&scl), R::B(&scp), R::U([k as u32, kp as u32, 0, 0])])?, n: T as u32 });
                        o.push(Op { p: SC, bg: mk(&l_mm, &[R::B(&scp), t("sc.proj.weightT".into()), R::B(&dummy), t("sc.proj.bias".into()), R::B(xn), R::U([kp as u32, 512, 1 | 4, alpha.to_bits()])])?, n: (512 / ROWS) as u32 });
                    }
                }
            }
            // head on the C = 4 kept frames: LayerNorm, 512 -> 768 + GELU, 768 -> headOut, [8][headOut / 2] log-softmax
            let xl = s[nl % 2];
            o.push(Op { p: LN, bg: mk(&l_ln, &[R::B(xl), t("head.norm.weight".into()), t("head.norm.bias".into()), R::B(&a)])?, n: C as u32 });
            o.push(Op { p: HEAD, bg: mk(&l_mm, &[R::B(&a), t("head.body.0.weight".into()), R::B(&dummy), t("head.body.0.bias".into()), R::B(&f), R::U([512, 768, 1 | 8, 0])])?, n: (768 / ROWS) as u32 });
            o.push(Op { p: HEAD, bg: mk(&l_mm, &[R::B(&f), t("head.out.weight".into()), R::B(&dummy), t("head.out.bias".into()), R::B(&lg), R::U([768, pack.head_out as u32, 1, 0])])?, n: pack.head_out.div_ceil(ROWS) as u32 });
            o.push(Op { p: LSM, bg: mk(&l_lsm, &[R::B(&lg), R::B(&out)])?, n: 1 });
        }
        let dispatches = ops[0].len();
        let mut g = S8Gpu {
            dev,
            queue,
            pipes,
            ops,
            s0,
            step,
            out,
            kv,
            cc,
            staging,
            par: 0,
            layers: nl,
            classes: ko,
            dispatches,
            adapter: format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type),
            f16,
            subgroups,
        };
        g.reset();
        Ok(g)
    }

    /// Zero the caches (a new recitation).
    pub fn reset(&mut self) {
        let mut enc = self.dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        for b in self.kv.iter().chain(self.cc.iter()) {
            enc.clear_buffer(b, 0, None);
        }
        self.queue.submit(Some(enc.finish()));
        self.par = 0;
    }

    /// One call: `frames` = the front end's [6][512] output, `filled` = min(frames done, 70); `out` gets the [8][classes] log-probs.
    pub fn step(&mut self, frames: &[f32], filled: usize, out: &mut [f32]) -> Result<(), String> {
        let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        self.queue.write_buffer(&self.s0, 0, &bytes(&frames[..T * D]));
        let mut w = [0u8; 16];
        w[..4].copy_from_slice(&(filled as u32).to_le_bytes());
        self.queue.write_buffer(&self.step, 0, &w);
        let mut enc = self.dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            for op in &self.ops[self.par] {
                pass.set_pipeline(&self.pipes[op.p]);
                pass.set_bind_group(0, &op.bg, &[]);
                pass.dispatch_workgroups(op.n, 1, 1);
            }
        }
        let n = (8 * self.classes * 4) as u64;
        enc.copy_buffer_to_buffer(&self.out, 0, &self.staging, 0, n);
        self.queue.submit(Some(enc.finish()));
        self.par ^= 1;
        let slice = self.staging.slice(..n);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.dev.poll(wgpu::PollType::Wait).map_err(|e| format!("gpu: poll ({e})"))?;
        rx.recv().map_err(|e| format!("gpu: map ({e})"))?.map_err(|e| format!("gpu: map ({e})"))?;
        {
            let data = slice.get_mapped_range();
            for (o, c) in out.iter_mut().zip(data.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        self.staging.unmap();
        Ok(())
    }
}

/// A GPU plan (zipformer/gpu_plan.rs: Tilawa's encoder) on wgpu, as the SDK's zipformerWebGpuCore.ts runs it in the browser: one bind-group layout
/// for every shader (W, A, Ci, Co, the op's parameters at a dynamic offset), one command buffer per step, the caches swapped every step.
pub struct PlanGpu {
    dev: wgpu::Device,
    queue: wgpu::Queue,
    pipes: Vec<wgpu::ComputePipeline>,
    ops: Vec<(usize, u32)>,
    bgs: [wgpu::BindGroup; 2],
    a: wgpu::Buffer,
    c: [wgpu::Buffer; 2],
    staging: wgpu::Buffer,
    par: usize,
    in_off: usize,
    in_len: usize,
    out_off: usize,
    out_len: usize,
    taps: Vec<(usize, usize)>,
    pub dispatches: usize,
    /// The adapter ("name (backend, device type)").
    pub adapter: String,
}

impl PlanGpu {
    pub fn new(plan: &crate::zipformer::gpu_plan::Plan) -> Result<PlanGpu, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL, ..Default::default() });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, force_fallback_adapter: false, compatible_surface: None }))
            .map_err(|e| format!("gpu: no Vulkan / Metal adapter ({e})"))?;
        let info = adapter.get_info();
        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffer_binding_size = adapter.limits().max_storage_buffer_binding_size;
        limits.max_buffer_size = adapter.limits().max_buffer_size;
        let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("tzgpu"), required_limits: limits, ..Default::default() }))
            .map_err(|e| format!("gpu: device ({e})"))?;
        dev.push_error_scope(wgpu::ErrorFilter::Validation);
        use wgpu::BufferUsages as BU;
        let buf = |bytes: usize, usage: BU| dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: (bytes.max(16).div_ceil(16) * 16) as u64, usage, mapped_at_creation: false });
        let le = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let w = buf(plan.w.len() * 4, BU::STORAGE | BU::COPY_DST);
        queue.write_buffer(&w, 0, &le(&plan.w));
        let a = buf(plan.a_len * 4, BU::STORAGE | BU::COPY_SRC | BU::COPY_DST);
        let c = [buf(plan.c_len * 4, BU::STORAGE | BU::COPY_DST), buf(plan.c_len * 4, BU::STORAGE | BU::COPY_DST)];
        const SLOT: usize = 256;
        let mut prm = vec![0u32; plan.ops.len() * SLOT / 4];
        for (i, (_, _, p)) in plan.ops.iter().enumerate() {
            prm[i * SLOT / 4..i * SLOT / 4 + 16].copy_from_slice(p);
        }
        let u = buf(prm.len() * 4, BU::UNIFORM | BU::COPY_DST);
        queue.write_buffer(&u, 0, &le(&prm));
        let entry = |b: u32, ty: wgpu::BufferBindingType, dynamic: bool| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: dynamic, min_binding_size: None },
            count: None,
        };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[entry(0, wgpu::BufferBindingType::Storage { read_only: true }, false), entry(1, rw, false), entry(2, rw, false), entry(3, rw, false), entry(4, wgpu::BufferBindingType::Uniform, true)],
        });
        let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&bgl], push_constant_ranges: &[] });
        let pipes = plan
            .shaders
            .iter()
            .map(|code| {
                let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(code.as_str().into()) });
                dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: Some(&pl), module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None })
            })
            .collect();
        let bg = |ci: &wgpu::Buffer, co: &wgpu::Buffer| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: w.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: ci.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: co.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &u, offset: 0, size: NonZeroU64::new(64) }) },
                ],
            })
        };
        let bgs = [bg(&c[0], &c[1]), bg(&c[1], &c[0])];
        let tap_max = plan.taps.iter().map(|t| t.1).max().unwrap_or(0);
        let staging = buf((plan.out_len + tap_max) * 4, BU::MAP_READ | BU::COPY_DST);
        if let Some(e) = pollster::block_on(dev.pop_error_scope()) {
            return Err(format!("gpu: plan rejected ({e})"));
        }
        let mut g = PlanGpu {
            ops: plan.ops.iter().map(|o| (o.0 as usize, o.1)).collect(),
            dispatches: plan.ops.len(),
            dev,
            queue,
            pipes,
            bgs,
            a,
            c,
            staging,
            par: 0,
            in_off: plan.in_off,
            in_len: plan.in_len,
            out_off: plan.out_off,
            out_len: plan.out_len,
            taps: plan.taps.clone(),
            adapter: format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type),
        };
        g.reset();
        Ok(g)
    }

    /// Zero the caches (a new recitation).
    pub fn reset(&mut self) {
        let mut enc = self.dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        for b in &self.c {
            enc.clear_buffer(b, 0, None);
        }
        self.queue.submit(Some(enc.finish()));
        self.par = 0;
    }

    /// One window: `input` the front end's rows (tap 0), `pad` its attention padding count (tz_gpu_pad); `out` gets the log-probs and,
    /// with `tap = Some((i, t))`, `t` gets tap i (for a head on the CPU).
    pub fn step(&mut self, input: &[f32], pad: u32, out: &mut [f32], tap: Option<(usize, &mut [f32])>) -> Result<(), String> {
        let mut head = vec![pad];
        head.extend(input[..self.in_len].iter().map(|v| v.to_bits()));
        let bytes: Vec<u8> = head.iter().flat_map(|x| x.to_le_bytes()).collect();
        // word 0 (the padding count) and the input (A[in_off..]: in_off = 4, right after word 0's 16-byte slot)
        self.queue.write_buffer(&self.a, 0, &bytes[..4]);
        self.queue.write_buffer(&self.a, (self.in_off * 4) as u64, &bytes[4..]);
        let mut enc = self.dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            for (i, &(p, n)) in self.ops.iter().enumerate() {
                pass.set_pipeline(&self.pipes[p]);
                pass.set_bind_group(0, &self.bgs[self.par], &[(i * 256) as u32]);
                pass.dispatch_workgroups(n, 1, 1);
            }
        }
        let n = self.out_len * 4;
        enc.copy_buffer_to_buffer(&self.a, (self.out_off * 4) as u64, &self.staging, 0, n as u64);
        let tl = tap.as_ref().map(|(i, _)| self.taps[*i]);
        if let Some((o, l)) = tl {
            enc.copy_buffer_to_buffer(&self.a, (o * 4) as u64, &self.staging, n as u64, (l * 4) as u64);
        }
        self.queue.submit(Some(enc.finish()));
        self.par ^= 1;
        let total = n + tl.map_or(0, |t| t.1 * 4);
        let slice = self.staging.slice(..total as u64);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.dev.poll(wgpu::PollType::Wait).map_err(|e| format!("gpu: poll ({e})"))?;
        rx.recv().map_err(|e| format!("gpu: map ({e})"))?.map_err(|e| format!("gpu: map ({e})"))?;
        {
            let data = slice.get_mapped_range();
            let f = |c: &[u8]| f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            for (o, c) in out.iter_mut().zip(data[..n].chunks_exact(4)) {
                *o = f(c);
            }
            if let Some((_, t)) = tap {
                for (o, c) in t.iter_mut().zip(data[n..].chunks_exact(4)) {
                    *o = f(c);
                }
            }
        }
        self.staging.unmap();
        Ok(())
    }
}
