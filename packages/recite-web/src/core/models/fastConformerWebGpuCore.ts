/**
 * The Naml models' (S8-L10) streaming core written directly in WebGPU, no ONNX Runtime: one call = front-end frames [6][512] -> 8 or 10
 * blocks -> head, the [8][K] log-probs back on the CPU (Naml Tajweed: P8, phonemes, K = 90 incl. a pad class; Naml Letters: L8 and Naml Letters
 * Plus: L10, letters, K = 38; L10 has self-conditioning after block 8). 124 dispatches (8 blocks) in one command buffer and one submit per
 * call; the k/v/conv caches stay on the GPU (two copies each, swapped every call). The ternary matmul reads 2 bits per weight
 * (s8l10_{P8,L8,L10}_core_gpu.bin, scripts/export-s8gpu.py: the same weight values as the _nb8 files).
 *
 * Port of asr-bench site/ternary/tern.js (S8Gpu, matmul tiling q2 8x32), measured on ternary-bench.html (Nabil's M4 Pro, 2026-11-18:
 * 1.8-1.9 ms per call vs 6.8-11.2 ms for ORT WebGPU on the _nb8 file; per layer within ~1e-6 relative of ORT, identical phonemes).
 * The math mirrors s8l10_P8_core_C4R2_L70_nb8.onnx node for node. Same step interface as the wasm core (./ternaryCore.ts): reset(),
 * step(frames, filled) (a FramesStepCore, ./onnx.ts); the front end is not in here (hasFront = false): wasmFrontCore (TernaryFront) or onnxFrontCore.
 *
 * The catalog's 'webgpu' runtime, platforms 'web' only (a port does not need it). The GPU is injected: `create(weights, navigator.gpu)`
 * (adapter + device requested here, as the app did) or `fromDevice(weights, device)` with a device of the caller's. TypeScript's DOM lib
 * has no WebGPU types, so the few WebGPU calls here are typed loosely.
 */
/* eslint-disable @typescript-eslint/no-explicit-any */
type Gpu = any;

/** The WebGPU entry point the core needs: `navigator.gpu` (browser window or worker). */
export interface GpuLike {
  requestAdapter(options?: { powerPreference?: 'high-performance' | 'low-power' }): Promise<{ requestDevice(): Promise<unknown> } | null>;
}

// WebGPU flag values (GPUBufferUsage, GPUShaderStage, GPUMapMode), spelled out so the file needs no WebGPU globals to type-check.
const U = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128 } as const;
const COMPUTE = 4, MAP_READ = 1;

/** Weight files (scripts/export-s8gpu.py), by core. */
export const S8_GPU_CORES = { P8: 's8l10_P8_core_gpu.bin', L8: 's8l10_L8_core_gpu.bin', L10: 's8l10_L10_core_gpu.bin' } as const;
export type S8GpuCoreName = keyof typeof S8_GPU_CORES;

const T = 6, LC = 70, H = 8, DH = 64, D = 512, C = 4, ROWS = 8, LANES = 32;
const MATS = ['feed_forward1.linear1', 'feed_forward1.linear2', 'self_attn.linear_qkv', 'self_attn.linear_out', 'conv.pointwise_conv1', 'conv.pointwise_conv2', 'feed_forward2.linear1', 'feed_forward2.linear2'];

interface Pack {
  layers: number; headOut: number; out: string;
  sc: { after: number; alpha: number; K: number; Kp: number } | null;
  tensors: Record<string, [number, number, string, number[]]>; mats: { name: string; K: number; N: number }[]; data: Uint8Array;
}

function parsePack(file: Uint8Array): Pack {
  const dv = new DataView(file.buffer, file.byteOffset, file.byteLength);
  if (String.fromCharCode(file[0], file[1], file[2], file[3]) !== 'S8G1') throw new Error('s8 WebGPU core: not an S8G1 weight file');
  const n = dv.getUint32(4, true);
  const meta = JSON.parse(new TextDecoder().decode(file.subarray(8, 8 + n)));
  const start = Math.ceil((8 + n) / 256) * 256;
  return { ...meta, data: file.subarray(start) };
}

// ---------------------------------------------------------------- WGSL (verbatim from asr-bench site/ternary/tern.js)
const MATHS = /* wgsl */`
fn sigm(v: f32) -> f32 { if (v >= 0.0) { return 1.0 / (1.0 + exp(-v)); } let e = exp(v); return e / (1.0 + e); }
fn erf_(x: f32) -> f32 {   // Abramowitz-Stegun 7.1.26, |error| < 1.5e-7
  let a = abs(x); let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
  return select(-y, y, x >= 0.0);
}`;

function wgslMatmul(fmt: 'q2' | 'bm' | 'f32', M: number, ROWS: number, LANES: number, useSubgroups = false, useF16 = false): string {
  const WG = ROWS * LANES;
  if (fmt === 'q2') {
    // q2 optimised kernel: ROWS=16 x LANES=16 (WG=256). Each 256-element K-block = 16 u32 words (1 per lane) = 1 scale block.
    // Cooperatively caches x[M, 256] (M*64 vec4<f16|f32>: 3 KB f16 or 6 KB f32 for M=6) in workgroup memory -> 16x less global x VRAM traffic.
    // Reduces across the 16 lanes via subgroupShuffleXor (zero shared mem / barriers) when WebGPU `subgroups` is available,
    // else contiguous workgroup memory reduction (<= 12 KB total workgroup storage, within the 16 KB guaranteed minimum).
    // When `shader-f16` is available, caches `xs` and decodes ternary weights in vec4<f16> (2x ALU throughput on Apple / modern Android GPUs)
    // while accumulating `ps` and `acc` in f32.
    const enable = (useSubgroups ? 'enable subgroups;\n' : '') + (useF16 ? 'enable f16;\n' : '');
    const partDecl = useSubgroups ? '' : `var<workgroup> part: array<f32, ${WG * M}>;\n`;
    const xVecTy = useF16 ? 'vec4<f16>' : 'vec4<f32>';
    const xLoad = useF16 ? 'vec4<f16>(x[mm * K4 + kb * 64u + k4])' : 'x[mm * K4 + kb * 64u + k4]';
    const wvExpr = useF16
      ? 'vec4<f16>(c & vec4<u32>(1u)) - vec4<f16>(c >> vec4<u32>(1u))'
      : 'vec4<f32>(c & vec4<u32>(1u)) - vec4<f32>(c >> vec4<u32>(1u))';
    const dotExpr = useF16 ? 'f32(dot(xs[m * 64u + xi], wv))' : 'dot(xs[m * 64u + xi], wv)';
    const reduceAndStore = useSubgroups
      ? `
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
  }`
      : `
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
  }`;
    return /* wgsl */`${enable}struct P { K: u32, N: u32, flags: u32, alpha: f32 };
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> sc: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
const M = ${M}u; const ROWS = ${ROWS}u; const LANES = ${LANES}u; const WG = ${WG}u;
var<workgroup> xs: array<${xVecTy}, ${M * 64}>;
${partDecl}${MATHS}
@compute @workgroup_size(${WG})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let r = li / LANES; let l = li % LANES;
  let n = wid.x * ROWS + r;
  let K4 = p.K / 4u;
  let W = p.K / 16u;
  let KB = p.K / 256u;
  var acc: array<f32, M>;
  for (var m = 0u; m < M; m++) { acc[m] = 0.0; }
  for (var kb = 0u; kb < KB; kb++) {
    for (var i = li; i < M * 64u; i += WG) {
      let mm = i >> 6u;
      let k4 = i & 63u;
      xs[i] = ${xLoad};
    }
    workgroupBarrier();
    if (n < p.N) {
      let word = w[n * W + kb * 16u + l];
      let s = sc[n * KB + kb];
      var ps: array<f32, M>;
      for (var m = 0u; m < M; m++) { ps[m] = 0.0; }
      for (var j = 0u; j < 4u; j++) {
        let c = (vec4<u32>(word >> (8u * j)) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(3u);
        let wv = ${wvExpr};
        let xi = l * 4u + j;
        for (var m = 0u; m < M; m++) { ps[m] += ${dotExpr}; }
      }
      for (var m = 0u; m < M; m++) { acc[m] += s * ps[m]; }
    }
    workgroupBarrier();
  }${reduceAndStore}
}`;
  }
  const wty = { bm: 'array<vec2<u32>>', f32: 'array<vec4<f32>>' }[fmt];
  const body = {
    bm: `
    let W = p.K / 32u; let KB = p.K / 256u;
    for (var wi = l; wi < W; wi += LANES) {
      let pm = w[n * W + wi];
      let s = sc[n * KB + (wi >> 3u)];
      var ps: array<f32, M>;
      for (var m = 0u; m < M; m++) { ps[m] = 0.0; }
      for (var j = 0u; j < 8u; j++) {
        let sh = vec4<u32>(4u * j) + vec4<u32>(0u, 1u, 2u, 3u);
        let wv = vec4<f32>((vec4<u32>(pm.x) >> sh) & vec4<u32>(1u)) - vec4<f32>((vec4<u32>(pm.y) >> sh) & vec4<u32>(1u));
        let xi = wi * 8u + j;
        for (var m = 0u; m < M; m++) { ps[m] += dot(x[m * K4 + xi], wv); }
      }
      for (var m = 0u; m < M; m++) { acc[m] += s * ps[m]; }
    }`,
    f32: `
    for (var k4 = l; k4 < K4; k4 += LANES) {
      let wv = w[n * K4 + k4];
      for (var m = 0u; m < M; m++) { acc[m] += dot(x[m * K4 + k4], wv); }
    }`,
  }[fmt];
  return /* wgsl */`
struct P { K: u32, N: u32, flags: u32, alpha: f32 };
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: ${wty};
@group(0) @binding(2) var<storage, read> sc: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
const M = ${M}u; const ROWS = ${ROWS}u; const LANES = ${LANES}u;
var<workgroup> part: array<f32, ${WG * M}>;
${MATHS}
@compute @workgroup_size(${WG})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let r = li / LANES; let l = li % LANES;
  let n = wid.x * ROWS + r;
  let K4 = p.K / 4u;
  var acc: array<f32, M>;
  for (var m = 0u; m < M; m++) { acc[m] = 0.0; }
  if (n < p.N) {${body}
  }
  for (var m = 0u; m < M; m++) { part[li * M + m] = acc[m]; }
  workgroupBarrier();
  if (l < M && n < p.N) {
    let m = l;
    var v = 0.0;
    for (var i = 0u; i < LANES; i++) { v += part[(r * LANES + i) * M + m]; }
    if ((p.flags & 1u) != 0u) { v = v + bias[n]; }
    if ((p.flags & 2u) != 0u) { v = v * sigm(v); }
    if ((p.flags & 8u) != 0u) { v = v * (erf_(v / 1.4142135381698608) + 1.0) * 0.5; }
    let o = m * p.N + n;
    if ((p.flags & 4u) != 0u) { y[o] = y[o] + p.alpha * v; } else { y[o] = v; }
  }
}`;
}

const WGSL_LN = /* wgsl */`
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
}`;

const WGSL_ATT = /* wgsl */`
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
}`;

const WGSL_CONV = /* wgsl */`
struct G { layer: u32, offW: u32, offB: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> hb: array<f32>;
@group(0) @binding(1) var<storage, read> ccin: array<f32>;
@group(0) @binding(2) var<storage, read> wb: array<f32>;
@group(0) @binding(3) var<storage, read_write> outb: array<f32>;
@group(0) @binding(4) var<storage, read_write> ccout: array<f32>;
@group(0) @binding(5) var<uniform> g: G;
${MATHS}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  var s: array<f32, 14>;
  for (var i = 0u; i < 14u; i++) { s[i] = 0.0; }
  for (var i = 0u; i < 4u; i++) { s[i] = ccin[(g.layer * 4u + i) * 512u + c]; }
  for (var t = 0u; t < 6u; t++) { s[4u + t] = hb[t * 1024u + c] * sigm(hb[t * 1024u + 512u + c]); }
  for (var t = 0u; t < 6u; t++) {
    var acc = 0.0;
    for (var i = 0u; i < 9u; i++) { acc += wb[g.offW + c * 9u + i] * s[t + i]; }
    acc += wb[g.offB + c];
    outb[t * 512u + c] = acc * sigm(acc);
  }
  for (var i = 0u; i < 4u; i++) { ccout[(g.layer * 4u + i) * 512u + c] = s[4u + i]; }
}`;

const wgslLsm = (K: number) => /* wgsl */`
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(8)
fn main(@builtin(local_invocation_index) r: u32) {
  let b = r * ${K}u;
  var mx = -3.4e38;
  for (var j = 0u; j < ${K}u; j++) { mx = max(mx, x[b + j]); }
  var s = 0.0;
  for (var j = 0u; j < ${K}u; j++) { s += exp(x[b + j] - mx); }
  let ls = log(s);
  for (var j = 0u; j < ${K}u; j++) { y[b + j] = x[b + j] - mx - ls; }
}`;

// Self-conditioning (10-block cores): row softmax of the [6][K] CTC logits as exp(log_softmax) (the ONNX graph's LogSoftmax -> Exp), written
// with row stride Kp (zero padding) for the next vec4 matmul. One workgroup per row.
const WGSL_SCSM = /* wgsl */`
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
}`;

interface Op { p: Gpu; bg: Gpu; n: number }

export class FastConformerWebGpuCore {
  /** The front end is not in here (TernaryFront or the ONNX front end runs before it). */
  readonly hasFront = false;
  private dev: Gpu;
  private ops: Op[][] = [[], []];
  private B!: Record<string, Gpu>;
  private kv!: Gpu[];
  private cc!: Gpu[];
  private staging!: Gpu;
  private par = 0;
  private lost: string | null = null;
  private readonly stepWord = new Uint32Array(4);
  /** Dispatches per call. */
  readonly dispatches: number;
  /** Blocks (8 or 10), log-prob columns per 40 ms slot (90 phoneme classes / 38 letters), the ONNX output it replaces (ph8, let8, let10). */
  readonly layers: number;
  readonly classes: number;
  readonly out: string;

  /** `weights`: one of S8_GPU_CORES; `gpu`: `navigator.gpu` (undefined where the browser has none). Throws when there is no WebGPU adapter / device. */
  static async create(weights: Uint8Array, gpu: GpuLike | null | undefined): Promise<FastConformerWebGpuCore> {
    if (!gpu) throw new Error('WebGPU is not available');
    const adapter = (await gpu.requestAdapter({ powerPreference: 'high-performance' })) as Gpu;
    if (!adapter) throw new Error('no WebGPU adapter');
    const requiredFeatures: string[] = [];
    if (adapter.features?.has?.('subgroups')) requiredFeatures.push('subgroups');
    if (adapter.features?.has?.('shader-f16')) requiredFeatures.push('shader-f16');
    const dev = await adapter.requestDevice(requiredFeatures.length ? { requiredFeatures } : undefined);
    return FastConformerWebGpuCore.fromDevice(weights, dev, adapter.info ?? dev.adapterInfo);
  }

  /** The core on a GPUDevice of the caller's (default limits are enough). `destroy()` destroys that device. */
  static async fromDevice(weights: Uint8Array, device: unknown, adapterInfo?: { subgroupMinSize?: number }): Promise<FastConformerWebGpuCore> {
    const dev = device as Gpu;
    const hasScope = typeof dev.pushErrorScope === 'function' && typeof dev.popErrorScope === 'function';
    if (hasScope) dev.pushErrorScope('validation');
    let core: FastConformerWebGpuCore;
    try {
      core = new FastConformerWebGpuCore(dev, parsePack(weights), adapterInfo ?? dev.adapterInfo);
    } catch (e) {
      if (hasScope) await dev.popErrorScope().catch(() => undefined);
      throw e;
    }
    if (hasScope) {
      const err = await dev.popErrorScope();
      if (err) {
        console.error('s8 WebGPU core validation error:', err.message);
        throw new Error('s8 WebGPU core validation: ' + err.message);
      }
    }
    await dev.queue.onSubmittedWorkDone();
    return core;
  }

  private constructor(dev: Gpu, pack: Pack, adapterInfo?: { subgroupMinSize?: number }) {
    this.dev = dev;
    const NL = this.layers = pack.layers, KO = this.classes = pack.headOut / 2;
    this.out = pack.out;
    dev.lost.then((i: { message: string }) => { this.lost = i.message || 'device lost'; });
    const buf = (size: number, usage: number = U.STORAGE | U.COPY_SRC | U.COPY_DST) => dev.createBuffer({ size: Math.max(16, Math.ceil(size / 16) * 16), usage });
    const uniform = (words: (number | { f: number })[]) => {
      const ab = new ArrayBuffer(16), u = new Uint32Array(ab), f = new Float32Array(ab);
      words.forEach((w, i) => { if (typeof w === 'object') f[i] = w.f; else u[i] = w; });
      const b = buf(16, U.UNIFORM | U.COPY_DST); dev.queue.writeBuffer(b, 0, ab); return b;
    };
    const ro = (b: number) => ({ binding: b, visibility: COMPUTE, buffer: { type: 'read-only-storage' } });
    const rw = (b: number) => ({ binding: b, visibility: COMPUTE, buffer: { type: 'storage' } });
    const un = (b: number) => ({ binding: b, visibility: COMPUTE, buffer: { type: 'uniform' } });
    const layouts: Record<string, Gpu> = {
      mm: dev.createBindGroupLayout({ entries: [ro(0), ro(1), ro(2), ro(3), rw(4), un(5)] }),
      ln: dev.createBindGroupLayout({ entries: [ro(0), ro(1), ro(2), rw(3)] }),
      att: dev.createBindGroupLayout({ entries: [ro(0), ro(1), ro(2), rw(3), rw(4), un(5), un(6)] }),
      conv: dev.createBindGroupLayout({ entries: [ro(0), ro(1), ro(2), rw(3), rw(4), un(5)] }),
      lsm: dev.createBindGroupLayout({ entries: [ro(0), rw(1)] }),
      scsm: dev.createBindGroupLayout({ entries: [ro(0), rw(1), un(2)] }),
    };
    const pipe = (layout: string, code: string) => dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [layouts[layout]] }), compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } });
    const Q2_ROWS = 16, Q2_LANES = 16;
    const useSubgroups = Boolean(dev.features?.has?.('subgroups')) && (adapterInfo?.subgroupMinSize ?? 0) >= Q2_LANES;
    const useF16 = Boolean(dev.features?.has?.('shader-f16'));
    const P = { mm: pipe('mm', wgslMatmul('q2', T, Q2_ROWS, Q2_LANES, useSubgroups, useF16)), head: pipe('mm', wgslMatmul('f32', 4, ROWS, LANES)), ln: pipe('ln', WGSL_LN), att: pipe('att', WGSL_ATT), conv: pipe('conv', WGSL_CONV), lsm: pipe('lsm', wgslLsm(KO)),
      sc: pack.sc ? pipe('mm', wgslMatmul('f32', T, ROWS, LANES)) : null, scsm: pack.sc ? pipe('scsm', WGSL_SCSM) : null };
    const bg = (layout: string, res: Gpu[]) => dev.createBindGroup({ layout: layouts[layout], entries: res.map((r, i) => ({ binding: i, resource: r.buffer ? r : { buffer: r } })) });

    // the whole pack in one buffer; tensors bound as 256-aligned ranges of it
    const wb = buf(pack.data.byteLength, U.STORAGE | U.COPY_DST);
    dev.queue.writeBuffer(wb, 0, pack.data.buffer, pack.data.byteOffset, Math.floor(pack.data.byteLength / 4) * 4);
    const ent = (name: string) => { const e = pack.tensors[name]; if (!e) throw new Error('s8 WebGPU core: no tensor ' + name); return e; };
    const range = (name: string) => { const e = ent(name); return { buffer: wb, offset: e[0], size: e[1] }; };
    const off = (name: string) => ent(name)[0] / 4;

    const B = this.B = {
      S0: buf(T * D * 4), S1: buf(T * D * 4), A: buf(T * D * 4), A2: buf(T * D * 4), F: buf(T * 2048 * 4), Q: buf(T * 1536 * 4),
      LG: buf(2 * pack.headOut * 4 * 2), OUT: buf(8 * KO * 4), dummy: buf(16), step: buf(16, U.UNIFORM | U.COPY_DST),
      SCL: buf(pack.sc ? T * pack.sc.K * 4 : 16), SCP: buf(pack.sc ? T * pack.sc.Kp * 4 : 16),
    };
    const S = [B.S0, B.S1];
    this.kv = [buf(NL * 2 * H * LC * DH * 4), buf(NL * 2 * H * LC * DH * 4)];   // [layer][k|v][head][70][64]
    this.cc = [buf(NL * 4 * D * 4), buf(NL * 4 * D * 4)];                       // [layer][4][512]
    this.staging = dev.createBuffer({ size: 8 * KO * 4, usage: U.MAP_READ | U.COPY_DST });

    for (const par of [0, 1]) {
      const o = this.ops[par];
      const LN = (x: Gpu, y: Gpu, g: string, rows = T) => o.push({ p: P.ln, bg: bg('ln', [x, range(g + '.weight'), range(g + '.bias'), y]), n: rows });
      // flags: 1 bias, 2 SiLU, 4 accumulate (y += alpha * v: the residual add)
      const MM = (mat: string, x: Gpu, y: Gpu, flags: number, alpha = 0) => {
        const e = pack.mats.find(m => m.name === mat)!;
        o.push({ p: P.mm, bg: bg('mm', [x, range(mat + '.q2'), range(mat + '.scales'), range('m.' + mat + '.bias'), y, uniform([e.K, e.N, flags | 1, { f: alpha }])]), n: Math.ceil(e.N / Q2_ROWS) });
      };
      for (let l = 0; l < NL; l++) {
        const X = S[l % 2], Xn = S[(l + 1) % 2], m = (n: string) => `layers.${l}.` + n, nm = (n: string) => `m.layers.${l}.` + n;
        LN(X, B.A, nm('norm_feed_forward1'));
        MM(m(MATS[0]), B.A, B.F, 2); MM(m(MATS[1]), B.F, X, 4, 0.5);
        LN(X, B.A, nm('norm_self_att'));
        MM(m(MATS[2]), B.A, B.Q, 0);
        o.push({ p: P.att, bg: bg('att', [B.Q, this.kv[par], wb, B.A2, this.kv[1 - par],
          uniform([l, off(m('self_attn.pos_p')), off(nm('self_attn.pos_bias_u')), off(nm('self_attn.pos_bias_v'))]), B.step]), n: H });
        MM(m(MATS[3]), B.A2, X, 4, 1);
        LN(X, B.A, nm('norm_conv'));
        MM(m(MATS[4]), B.A, B.F, 0);
        o.push({ p: P.conv, bg: bg('conv', [B.F, this.cc[par], wb, B.A2, this.cc[1 - par],
          uniform([l, off(nm('conv.depthwise_conv.weight')), off(nm('conv.depthwise_conv.bias')), 0])]), n: D / 64 });
        MM(m(MATS[5]), B.A2, X, 4, 1);
        LN(X, B.A, nm('norm_feed_forward2'));
        MM(m(MATS[6]), B.A, B.F, 2); MM(m(MATS[7]), B.F, X, 4, 0.5);
        LN(X, Xn, nm('norm_out'));
        if (pack.sc && l + 1 === pack.sc.after) {   // x += alpha * (softmax(x Wh + bh) Wp + bp)
          const sc = pack.sc;
          o.push({ p: P.sc, bg: bg('mm', [Xn, range('sc.heads.weight'), B.dummy, range('sc.heads.bias'), B.SCL, uniform([512, sc.K, 1, { f: 0 }])]), n: Math.ceil(sc.K / ROWS) });
          o.push({ p: P.scsm, bg: bg('scsm', [B.SCL, B.SCP, uniform([sc.K, sc.Kp])]), n: T });
          o.push({ p: P.sc, bg: bg('mm', [B.SCP, range('sc.proj.weightT'), B.dummy, range('sc.proj.bias'), Xn, uniform([sc.Kp, 512, 1 | 4, { f: sc.alpha }])]), n: 512 / ROWS });
        }
      }
      // head on the C = 4 kept frames: LayerNorm, 512 -> 768 + GELU, 768 -> headOut (P8 180), [8][headOut / 2] log-softmax
      LN(S[NL % 2], B.A, 'head.norm', C);
      o.push({ p: P.head, bg: bg('mm', [B.A, range('head.body.0.weight'), B.dummy, range('head.body.0.bias'), B.F, uniform([512, 768, 1 | 8, { f: 0 }])]), n: 768 / ROWS });
      o.push({ p: P.head, bg: bg('mm', [B.F, range('head.out.weight'), B.dummy, range('head.out.bias'), B.LG, uniform([768, pack.headOut, 1, { f: 0 }])]), n: Math.ceil(pack.headOut / ROWS) });
      o.push({ p: P.lsm, bg: bg('lsm', [B.LG, B.OUT]), n: 1 });
    }
    this.dispatches = this.ops[0].length;
    this.reset();
  }

  /** Zero the caches (a new recitation). */
  reset(): void {
    if (this.lost) return;
    const enc = this.dev.createCommandEncoder();
    for (const b of this.kv) enc.clearBuffer(b);
    for (const b of this.cc) enc.clearBuffer(b);
    this.dev.queue.submit([enc.finish()]);
    this.par = 0;
  }

  /** One call: `frames` = the front end's [6][512] output, `filled` = min(frames done, 70). Returns the [8][classes] log-probs. */
  async step(frames: Float32Array, filled: number): Promise<Float32Array> {
    if (this.lost) throw new Error('s8 WebGPU core: ' + this.lost);
    const q = this.dev.queue;
    this.stepWord[0] = filled;
    q.writeBuffer(this.B.S0, 0, frames.buffer, frames.byteOffset, T * D * 4);
    q.writeBuffer(this.B.step, 0, this.stepWord);
    const enc = this.dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (const op of this.ops[this.par]) { pass.setPipeline(op.p); pass.setBindGroup(0, op.bg); pass.dispatchWorkgroups(op.n); }
    pass.end();
    enc.copyBufferToBuffer(this.B.OUT, 0, this.staging, 0, 8 * this.classes * 4);
    q.submit([enc.finish()]);
    this.par ^= 1;
    await this.staging.mapAsync(MAP_READ);
    try {
      return new Float32Array(this.staging.getMappedRange()).slice();
    } finally {
      this.staging.unmap();
    }
  }

  destroy(): void { this.dev.destroy(); }
}
