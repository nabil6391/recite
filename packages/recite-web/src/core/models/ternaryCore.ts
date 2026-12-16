/**
 * Naml Tajweed's step core on the CPU without ONNX Runtime: native/recite-core/src/fastconformer (Rust -> wasm32, scripts/build-fastconformer.sh) runs the S8-L10
 * P{8,10} cached step core (FastConformer blocks + phoneme head, 6 frames per call) with hand-written ternary SIMD kernels on 2-bit
 * weights (s8l10_P{l}_core_tern.bin, scripts/export-fastconformer.py; the same weight values as the _nb8 file). The k/v/conv caches live in
 * the module's memory. Same inputs and outputs as the ORT core: frames [6, 512] from the front end, `filled`, log-probs [2C, K].
 *
 * Kernels: 'r8' = int8 activations x ternary weights with relaxed-SIMD 8-bit dot products (Chrome 114+), 'i16' = the same integer maths
 * with plain SIMD128 16-bit dot products, 'f32' = fp32 activations (exact ternary, slower). 'r16' = r8's data and integer maths with
 * the relaxed 8-bit dot into int16 lanes and int16 accumulators per 128-block (exact: bit-identical to r8 / i16), for x86 without AVX-VNNI
 * (Zen 2-4, Intel client before Alder Lake), where it is faster than r8; create's `auto` picks it there (kernelFromProbe). On a 4 GB Android 10 phone (Chrome 157):
 * r8 18 ms, i16 71 ms, ORT wasm int8 122 ms per 0.32 s step (asr-bench simd.html, 2026-11-18).
 */

import { KERNEL_ID, allocCopy, fixedInput, loadWasm, verifyKernel, type TernaryKernel } from './wasmUtil.ts';
export { KERNEL_ID, type TernaryKernel };

/**
 * r8 or r16 from the relaxed module's relaxed_dot_probe() (lane 0 of the relaxed 8-bit dot of 127s by 0xFF bytes): 65534 = pmaddubsw's
 * int16 saturation, i.e. x86 without AVX-VNNI, where V8 lowers r8's dot to 5-6 instructions and r16's to 1 (pmaddubsw): r16. Every other
 * value (-508 signed: ARM sdot, AVX-VNNI-INT8; 129540: AVX-VNNI vpdpbusd, one instruction) keeps r8.
 */
export const kernelFromProbe = (v: number): 'r8' | 'r16' => (v === 65534 ? 'r16' : 'r8');

/** Tiny modules that only validate where the feature exists: SIMD128 (one v128.const) and relaxed SIMD (one relaxed dot product). */
const V128 = [0xfd, 12, ...new Array<number>(16).fill(0)];
const PROBE_SIMD = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 22, 1, 20, 0, ...V128, 11]);
const PROBE_RELAXED = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 61, 1, 59, 0, ...V128, ...V128, ...V128, 0xfd, 0x93, 2, 11]);

/** The best kernel this runtime can run, or null without wasm SIMD (r8 = the relaxed module; create's `auto` may then pick r16). */
export function bestTernaryKernel(): 'r8' | 'i16' | null {
  if (typeof WebAssembly === 'undefined') return null;
  try {
    if (WebAssembly.validate(PROBE_RELAXED)) return 'r8';
    if (WebAssembly.validate(PROBE_SIMD)) return 'i16';
  } catch { /* no SIMD */ }
  return null;
}

/**
 * `make(kernel)`, and if that throws with 'r8' (a relaxed-SIMD module that validates in the probe but does not compile or run here, or
 * fails its kernel check outright), `make('i16')`: the plain SIMD128 module. For every loader that picks a module build by
 * bestTernaryKernel() (Naml's core and front end, Tilawa's core, the FireRed VAD). An error with 'i16' is thrown as it is.
 */
export async function withRelaxedFallback<T>(kernel: 'r8' | 'i16', make: (k: 'r8' | 'i16') => Promise<T>, label = 'wasm core'): Promise<T> {
  try {
    return await make(kernel);
  } catch (e) {
    if (kernel !== 'r8') throw e;
    console.warn(`${label}: the relaxed-SIMD module failed here, using the SIMD128 one:`, e);
    return make('i16');
  }
}

/** The module file a kernel needs (in /models/fastconformer); r8 and r16 share the relaxed one. */
export const ternaryModuleFile = (k: TernaryKernel): string => (k === 'i16' || k === 'tmac' ? 'fastconformer_simd.wasm' : 'fastconformer_relaxed.wasm');
/** Weight files (scripts/export-fastconformer.py): 'P8' = Naml Tajweed's phoneme core (head 180 = 2 x 90: 88 units + blank
 * + one dead pad class, scripts/pad-s8-head.py; the mix_wc head since 2026-11-27, before it 156 = 2 x 78), 'L8' = Naml Letters' letter core (76 = 2 x 38),
 * 'L10' = Naml Letters Plus (10 blocks with the self-conditioning block after block 8, letter head). */
export const TERNARY_CORES = {
  P8: { file: 's8l10_P8_core_tern.bin', layers: 8, headOut: 180 },
  L8: { file: 's8l10_L8_core_tern.bin', layers: 8, headOut: 76 },
  L10: { file: 's8l10_L10_core_tern.bin', layers: 10, headOut: 76 },
} as const;
export type TernaryCoreName = keyof typeof TERNARY_CORES;
/** The front end's weights for the module (scripts/export-fastconformer.py, from s8l10_fe_C4R2.onnx). */
export const TERNARY_FRONT_FILE = 's8l10_fe_C4R2_cpu.bin';

interface Exports {
  memory: WebAssembly.Memory;
  alloc(n: number): number;
  core_init(base: number, layers: number, headOut: number): number;
  core_reset(): void;
  core_frames(): number;
  core_logprobs(): number;
  core_step(filled: number, kernel: number): void;
  relaxed_dot_probe?(): number;
  core_has_tmac?(): number;
  fe_init(base: number): number;
  fe_wav(): number;
  fe_run(out: number): void;
  fe_reset(): void;
}

function f16ToF32(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >>> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + f / 1024);
}

/**
 * Unpacks compact S8T2 / S8F2 containers (scripts/export-fastconformer.py --compact: int8 FE/head/P0..P7 + fp16 scales, -35.6% gzip)
 * into S8T1 / S8F1 in ~11 ms at load time so native/recite-core/src/fastconformer runs unmodified. Passes S8T1 / S8F1 through untouched.
 */
export function unpackS8Compact(src: Uint8Array): Uint8Array {
  if (src.length < 8) return src;
  const m0 = src[0], m1 = src[1], m2 = src[2], m3 = src[3];
  const isT2 = m0 === 0x53 && m1 === 0x38 && m2 === 0x54 && m3 === 0x32; // 'S8T2'
  const isF2 = m0 === 0x53 && m1 === 0x38 && m2 === 0x46 && m3 === 0x32; // 'S8F2'
  if (!isT2 && !isF2) return src;
  const dv = new DataView(src.buffer, src.byteOffset, src.byteLength);
  const count = dv.getUint32(4, true);
  const decoded: Uint8Array[] = new Array(count);
  for (let i = 0; i < count; i++) {
    const off = dv.getUint32(8 + i * 12, true);
    const len = dv.getUint32(8 + i * 12 + 4, true);
    const kind = dv.getUint32(8 + i * 12 + 8, true);
    const sl = src.subarray(off, off + len);
    if (kind === 0) {
      decoded[i] = sl;
    } else if (kind === 1) {
      const n = len >>> 1;
      const out = new Uint8Array(n * 4);
      const f32 = new Float32Array(out.buffer);
      const sdv = new DataView(sl.buffer, sl.byteOffset, sl.byteLength);
      for (let j = 0; j < n; j++) f32[j] = f16ToF32(sdv.getUint16(j * 2, true));
      decoded[i] = out;
    } else if (kind === 2) {
      const sdv = new DataView(sl.buffer, sl.byteOffset, sl.byteLength);
      const rows = sdv.getUint32(0, true), cols = sdv.getUint32(4, true);
      const qLen = (rows * cols + 3) & ~3;
      const q = new Int8Array(sl.buffer, sl.byteOffset + 8, rows * cols);
      const sc = new Float32Array(sl.buffer, sl.byteOffset + 8 + qLen, cols);
      const out = new Uint8Array(rows * cols * 4);
      const f32 = new Float32Array(out.buffer);
      for (let r = 0; r < rows; r++) {
        const base = r * cols;
        for (let c = 0; c < cols; c++) f32[base + c] = q[base + c] * sc[c];
      }
      decoded[i] = out;
    } else if (kind === 3) {
      const sdv = new DataView(sl.buffer, sl.byteOffset, sl.byteLength);
      const n = sdv.getUint32(0, true), grpSize = sdv.getUint32(4, true);
      const ng = Math.ceil(n / grpSize);
      const qLen = (n + 3) & ~3;
      const q = new Int8Array(sl.buffer, sl.byteOffset + 8, n);
      const sc = new Float32Array(sl.buffer, sl.byteOffset + 8 + qLen, ng);
      const out = new Uint8Array(n * 4);
      const f32 = new Float32Array(out.buffer);
      for (let g = 0; g < ng; g++) {
        const base = g * grpSize, end = Math.min(base + grpSize, n), s = sc[g];
        for (let j = base; j < end; j++) f32[j] = q[j] * s;
      }
      decoded[i] = out;
    } else {
      throw new Error(`fastconformer: unknown compact tensor kind ${kind}`);
    }
  }
  const hdr = 8 + count * 4;
  let o = (hdr + 15) & ~15;
  const offs = new Uint32Array(count);
  for (let i = 0; i < count; i++) { offs[i] = o; o += (decoded[i]!.length + 15) & ~15; }
  const out = new Uint8Array(o);
  out[0] = 0x53; out[1] = 0x38; out[2] = isT2 ? 0x54 : 0x46; out[3] = 0x31; // 'S8T1' / 'S8F1'
  const odv = new DataView(out.buffer);
  odv.setUint32(4, count, true);
  for (let i = 0; i < count; i++) {
    odv.setUint32(8 + i * 4, offs[i]!, true);
    out.set(decoded[i]!, offs[i]!);
  }
  return out;
}

export class TernaryCore {
  private ex: Exports;
  readonly kernel: TernaryKernel;
  /** The module also runs the front end (`front` given to create): stepWav() takes the audio window. */
  readonly hasFront: boolean;
  /** Log-probs per call: 2C slots x headOut / 2 units. */
  private nOut: number;

  private constructor(ex: Exports, kernel: TernaryKernel, hasFront: boolean, headOut: number) {
    this.ex = ex;
    this.kernel = kernel;
    this.hasFront = hasFront;
    this.nOut = 4 * headOut;
  }

  /**
   * `module`: the bytes of ternaryModuleFile(kernel); `core` + `weights`: which core (TERNARY_CORES) and the bytes of its file;
   * `front`: TERNARY_FRONT_FILE, to run the front end too (then the step needs no ONNX Runtime). `auto`: with kernel 'r8', run r16
   * instead where the module's relaxed dot product shows it is faster (kernelFromProbe; the app's path); `kernel` says which runs.
   * Throws if the module cannot run here.
   */
  static async create(opts: { module: Uint8Array; core: TernaryCoreName; weights: Uint8Array; front?: Uint8Array; kernel: TernaryKernel; auto?: boolean }): Promise<TernaryCore> {
    const c = TERNARY_CORES[opts.core];
    const ex = await loadWasm<Exports>(opts.module);
    const put = (b: Uint8Array) => allocCopy(ex, b, 'fastconformer');
    const rc = ex.core_init(put(unpackS8Compact(opts.weights)), c.layers, c.headOut);
    if (rc) throw new Error(`fastconformer: weight file rejected (${rc})`);
    if (opts.front) {
      const rf = ex.fe_init(put(unpackS8Compact(opts.front)));
      if (rf) throw new Error(`fastconformer: front-end file rejected (${rf})`);
    }
    let kernel: TernaryKernel = opts.kernel;
    if (opts.auto && opts.kernel === 'r8' && ex.relaxed_dot_probe) kernel = kernelFromProbe(ex.relaxed_dot_probe());
    else if (opts.auto && opts.kernel === 'i16' && ex.core_has_tmac?.() === 1) kernel = 'tmac';
    // auto: keep the picked kernel only if it gives the i16 kernel's numbers here (verifyKernel), on fixed frames from a clean cache
    if (opts.auto) {
      const frames = fixedInput(6 * 512, 2), n = 4 * c.headOut;
      kernel = verifyKernel(kernel, (k) => {
        ex.core_reset();
        new Float32Array(ex.memory.buffer, ex.core_frames(), frames.length).set(frames);
        ex.core_step(0, KERNEL_ID[k]);
        return new Float32Array(ex.memory.buffer, ex.core_logprobs(), n).slice();
      });
      ex.core_reset();
    }
    return new TernaryCore(ex, kernel, !!opts.front, c.headOut);
  }

  /** Front end + step on a 12800-sample window ((C + R + 2M) frames of 80 ms, M before and after); returns log-probs [8, headOut / 2] (P8: [8, 90]). */
  stepWav(win: Float32Array, filled: number): Float32Array {
    if (!this.hasFront) throw new Error('fastconformer: no front end loaded');
    new Float32Array(this.ex.memory.buffer, this.ex.fe_wav(), 12800).set(win);
    this.ex.fe_run(this.ex.core_frames());
    this.ex.core_step(filled, KERNEL_ID[this.kernel]);
    return new Float32Array(this.ex.memory.buffer, this.ex.core_logprobs(), this.nOut).slice();
  }

  /**
   * Forget the caches (new recitation): the k/v and conv caches, and the front end's rows cached from the previous window (fe_run
   * assumes each window is the previous one shifted by C frames; call this whenever that is not so).
   */
  reset(): void {
    this.ex.core_reset();
  }

  /** One step: frames [6 * 512] from the front end, `filled` = min(frames decoded so far, 70). Returns log-probs [2C, headOut / 2] (a copy). */
  step(frames: Float32Array, filled: number): Float32Array {
    new Float32Array(this.ex.memory.buffer, this.ex.core_frames(), 6 * 512).set(frames);
    this.ex.core_step(filled, KERNEL_ID[this.kernel]);
    return new Float32Array(this.ex.memory.buffer, this.ex.core_logprobs(), this.nOut).slice();
  }

  /** Bytes of the module's memory (weights + caches + scratch). */
  get memoryBytes(): number {
    return this.ex.memory.buffer.byteLength;
  }
}

/**
 * The module's front end alone (12800-sample window -> frames [6][512]), before a step core that has none (the WebGPU core,
 * ./fastConformerWebGpuCore.ts): the same front end as TernaryCore's, so no ONNX Runtime on that path either. `module`: either fastconformer module
 * (the front end is the same in both); `front`: TERNARY_FRONT_FILE.
 */
export class TernaryFront {
  private ex: Exports;
  private out: number;

  private constructor(ex: Exports, out: number) {
    this.ex = ex;
    this.out = out;
  }

  static async create(opts: { module: Uint8Array; front: Uint8Array }): Promise<TernaryFront> {
    const ex = await loadWasm<Exports>(opts.module);
    const rf = ex.fe_init(allocCopy(ex, unpackS8Compact(opts.front), 'fastconformer'));
    if (rf) throw new Error(`fastconformer: front-end file rejected (${rf})`);
    const out = ex.alloc(6 * 512 * 4);
    if (!out) throw new Error('fastconformer: WASM alloc failed');
    return new TernaryFront(ex, out);
  }

  /** Frames [6 * 512] of the window (a copy). Assumes the window is the previous one shifted by C frames; reset() when it is not. */
  run(win: Float32Array): Float32Array {
    new Float32Array(this.ex.memory.buffer, this.ex.fe_wav(), 12800).set(win);
    this.ex.fe_run(this.out);
    return new Float32Array(this.ex.memory.buffer, this.out, 6 * 512).slice();
  }

  /** Forget the rows cached from the previous window (new recitation). */
  reset(): void {
    this.ex.fe_reset();
  }
}
