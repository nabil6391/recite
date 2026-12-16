/**
 * Tilawa v2 Ternary's listener on the CPU without ONNX Runtime ('zipformer' runtime of the catalog): native/recite-core/src/zipformer (Rust -> wasm32, the app's
 * scripts/build-zipformer.sh) runs the whole
 * streaming Zipformer2-CTC window (front end + the encoder layers + CTC head) with our ternary SIMD kernels on 2-bit weights
 * (tilawa_v2_lite_tern_tz.bin: Tilawa v2 Lite made ternary; tilawa_v2_tiny_tern_tz.bin: our v2 Tiny; scripts/export-zipformer.py --store q8).
 * The weight file carries the model's shape and vocab, so one module runs any of them. Every encoder cache lives in the module's memory.
 * Same contract as the ONNX models: fbank [45 x 80] in, log-probs [8 x vocab] out (vocab: the file's config, 38 for v2: `vocab`).
 * Optionally an output head on one of its taps (create's `head`, native/recite-core/src/zipformer/head.rs): our P8x2 phoneme heads, [8 x 90] per window too.
 *
 * Kernels as Naml's core (../ternaryCore.ts): 'r8' relaxed-SIMD 8-bit dot (Chrome 114+), 'r16' its int16-accumulator form for x86 without
 * AVX-VNNI (picked automatically from the module's probe), 'i16' plain SIMD128, 'f32' fp32 activations (exact ternary; reference).
 *
 * The fbank runs in the module too (native/recite-core/src/zipformer/fbank.rs, the port of upstream's src/runtime/fbank.ts; the JS copy was removed with the ONNX path), with the stream's window cursor: feed() raw
 * samples, then run() every window nextWindow() reports; pad() at the end of the stream. step() still takes a ready window of frames.
 * Platform-free: the caller brings the module and weight bytes (its own loading); the kernel choice is bestTernaryKernel() (../ternaryCore.ts).
 * The encoder can run on WebGPU instead (setGpu with ./zipformerWebGpuCore.ts on gpuPlan(): the module builds the plan; the front end and a head stay here; runAsync).
 */
import { kernelFromProbe } from '../ternaryCore.ts';
import { KERNEL_ID, allocCopy, loadWasm, type TernaryKernel, fixedInput, verifyKernel } from '../wasmUtil.ts';
/** Module and weight files (the catalog's 'zipformer' runtime; in the app: /models/tilawa). */
export const tzModuleFile = (k: TernaryKernel): string => (k === 'i16' || k === 'tmac' ? 'zipformer_simd.wasm' : 'zipformer_relaxed.wasm');
/** Tilawa v2 Lite made ternary (ours, CC BY 4.0; catalog 'tilawa-v2-lite-ternary'). */
export const TZ_V2_LITE_WEIGHTS_FILE = 'tilawa_v2_lite_tern_tz.bin';
/** Tilawa v2 Tiny, trained ternary (ours, CC BY 4.0; catalog 'tilawa-v2-tiny-ternary'). */
export const TZ_V2_TINY_WEIGHTS_FILE = 'tilawa_v2_tiny_tern_tz.bin';
/** Our P8x2 phoneme heads on v2 Lite's taps (scripts/export-tz-head.py; catalog tilawa-v2-lite-tajweed: inter1 = stack 1's output, the
 * tajweed head; tilawa-v2-lite-p8: the encoder output, recognition only), with their units (Quran Phonetic Script runs, 89 + blank 89). */
export const TZ_V2_LITE_I1_HEAD_FILE = 'tilawa_v2_lite_i1_P8x2_head.bin';
export const TZ_V2_LITE_FINAL_HEAD_FILE = 'tilawa_v2_lite_final_P8x2_head.bin';
/** The v2 tier manifest both run with (@tilawa/core 2.x src/models-v2.json, tier 'lite': tokens, fbank, windows, states). */
export const TZ_V2_MANIFEST_FILE = 'tilawa-v2-lite-c16-l128-int8-1.json';
const WIN = 45, MELS = 80, ROWS = 8;

interface Exports {
  memory: WebAssembly.Memory;
  alloc(n: number): number;
  tz_init(base: number, len: number): number;
  tz_err(): number;
  tz_reset(): void;
  tz_input(): number;
  tz_samples(n: number): number;
  tz_feed(n: number): number;
  tz_pad(value: number): number;
  tz_window(): number;
  tz_step(kernel: number): void;
  tz_logprobs(): number;
  tz_vocab(): number;
  tz_tap(i: number): number;
  tz_head_init(base: number, len: number): number;
  tz_head(): number;
  tz_head_k(): number;
  tz_head_rows(): number;
  relaxed_dot_probe(): number;
  tz_has_tmac?(): number;
  // the encoder on the GPU (gpu_plan.rs; modules built since 2026-12-11)
  tz_front?(kernel: number): number;
  tz_gpu_pad?(): number;
  tz_gpu_plan?(): number;
  tz_gpu_plan_len?(): number;
  tz_gpu_plan_free?(): void;
  tz_head_tap?(): number;
}

/** Tilawa's encoder on a GPU (./zipformerWebGpuCore.ts ZipformerWebGpuCore): the front end's rows in, the log-probs (and a head's tap) out. */
export interface ZipformerEncoderGpu {
  readonly inLen: number;
  reset(): void;
  step(input: Float32Array, pad: number, tap?: number): Promise<{ lp: Float32Array; tap?: Float32Array }>;
  destroy(): void;
}

export class ZipformerCore {
  private ex: Exports;
  private gpu: ZipformerEncoderGpu | null = null;
  readonly kernel: TernaryKernel;
  /** Classes per output row, blank included (the weight file's config: 38 for Tilawa v2). */
  readonly vocab: number;

  private constructor(ex: Exports, kernel: TernaryKernel) {
    this.ex = ex;
    this.kernel = kernel;
    this.vocab = ex.tz_vocab();
  }

  /**
   * `auto`: with 'r8', run r16 where the probe shows x86 without VNNI. `head`: an output head file on one of the encoder's taps
   * (scripts/export-tz-head.py: our P8x2 phoneme heads, tilawa_v2_lite_{i1,final}_P8x2_head.bin), run by head(). Throws if the module,
   * the weights or the head are rejected.
   */
  static async create(opts: { module: Uint8Array; weights: Uint8Array; kernel: TernaryKernel; auto?: boolean; head?: Uint8Array }): Promise<ZipformerCore> {
    const ex = await loadWasm<Exports>(opts.module);
    const p = allocCopy(ex, opts.weights, 'zipformer');
    const rc = ex.tz_init(p, opts.weights.length);
    if (rc) {
      const b = new Uint8Array(ex.memory.buffer, ex.tz_err(), 256);
      throw new Error(`zipformer: weight file rejected (${rc}${rc === 3 ? `: ${new TextDecoder().decode(b.subarray(0, b.indexOf(0)))}` : ''})`);
    }
    if (opts.head) {
      const h = ex.alloc(opts.head.length);
      if (!h) throw new Error('zipformer: WASM alloc failed');
      new Uint8Array(ex.memory.buffer, h, opts.head.length).set(opts.head);
      const hr = ex.tz_head_init(h, opts.head.length);
      if (hr) {
        const b = new Uint8Array(ex.memory.buffer, ex.tz_err(), 256);
        throw new Error(`zipformer: head file rejected (${hr}${hr === 3 ? `: ${new TextDecoder().decode(b.subarray(0, b.indexOf(0)))}` : ''})`);
      }
    }
    let kernel: TernaryKernel = opts.kernel;
    if (opts.auto && opts.kernel === 'r8') kernel = kernelFromProbe(ex.relaxed_dot_probe());
    else if (opts.auto && opts.kernel === 'i16' && ex.tz_has_tmac?.() === 1) kernel = 'tmac';
    // auto: keep the picked kernel only if it gives the i16 kernel's numbers here (wasmUtil verifyKernel), one fixed window from a clean state
    if (opts.auto) {
      const x = fixedInput(WIN * MELS, 4), n = 8 * ex.tz_vocab();
      kernel = verifyKernel(kernel, (k) => {
        ex.tz_reset();
        new Float32Array(ex.memory.buffer, ex.tz_input(), x.length).set(x);
        ex.tz_step(KERNEL_ID[k]);
        return new Float32Array(ex.memory.buffer, ex.tz_logprobs(), n).slice();
      });
      ex.tz_reset();
    }
    return new ZipformerCore(ex, kernel);
  }

  /** Classes per row of the loaded head (its K, blank included), 0 without one. */
  get headK(): number {
    return this.ex.tz_head_k();
  }

  /**
   * The head on the last run()'s tap: log-probs [8 * headK] (a copy), 40 ms rows in time order like run()'s (2 slots per 80 ms row,
   * slot-major). Row-local: no state of its own beyond the encoder's.
   */
  head(): Float32Array {
    const p = this.ex.tz_head();
    if (!p) throw new Error('zipformer: no head loaded');
    return new Float32Array(this.ex.memory.buffer, p, this.ex.tz_head_rows() * this.ex.tz_head_k()).slice();
  }

  reset(): void {
    this.ex.tz_reset();
    this.gpu?.reset();
  }

  /** Whether the encoder runs on the GPU (setGpu). */
  get onGpu(): boolean {
    return this.gpu !== null;
  }

  /** The loaded model's GPU plan (native/recite-core/src/zipformer/gpu_plan.rs: weights, WGSL, dispatches) for ZipformerWebGpuCore.create, a copy (the module's is freed). */
  gpuPlan(): Uint32Array {
    const ex = this.ex;
    if (!ex.tz_gpu_plan || !ex.tz_gpu_plan_len || !ex.tz_gpu_plan_free) throw new Error('zipformer: this module has no GPU plan (scripts/build-zipformer.sh)');
    const p = ex.tz_gpu_plan(), n = ex.tz_gpu_plan_len();
    if (!n) throw new Error('zipformer: no model loaded');
    const plan = new Uint32Array(ex.memory.buffer, p, n).slice();
    ex.tz_gpu_plan_free();
    return plan;
  }

  /**
   * The encoder (the Zipformer stacks + the CTC head) on `gpu` from now on (null: back on the CPU); the front end and a head stay here (the
   * front end in this core's kernel). Checked first: one fixed window from a clean state must give the module's fp32 kernel's log-probs to
   * 1e-2 (the GPU runs those maths in another order; ~1e-4 on lavapipe), else this throws and the encoder stays on the CPU. Leaves the core reset.
   */
  async setGpu(gpu: ZipformerEncoderGpu | null): Promise<void> {
    if (gpu) {
      const ex = this.ex, x = fixedInput(WIN * MELS, 4), n = ROWS * this.vocab;
      if (!ex.tz_front || !ex.tz_gpu_pad) throw new Error('zipformer: this module has no tz_front (scripts/build-zipformer.sh)');
      ex.tz_reset();
      new Float32Array(ex.memory.buffer, ex.tz_input(), x.length).set(x);
      ex.tz_step(KERNEL_ID.f32);
      const want = new Float32Array(ex.memory.buffer, ex.tz_logprobs(), n).slice();
      ex.tz_reset();
      gpu.reset();
      new Float32Array(ex.memory.buffer, ex.tz_input(), x.length).set(x);
      const emb = ex.tz_front(KERNEL_ID.f32);
      const got = (await gpu.step(new Float32Array(ex.memory.buffer, emb, gpu.inLen), ex.tz_gpu_pad())).lp;
      ex.tz_reset();
      gpu.reset();
      let d = 0;
      for (let i = 0; i < n; i++) d = Math.max(d, Math.abs(got[i] - want[i]));
      if (!(d < 1e-2)) throw new Error(`zipformer: the GPU encoder's log-probs differ from the CPU's by ${d}`);
    }
    this.gpu = gpu;
  }

  /** One window: fbank [45 * 80] -> log-probs [8 * vocab] (a copy). */
  step(x: Float32Array): Float32Array {
    new Float32Array(this.ex.memory.buffer, this.ex.tz_input(), WIN * MELS).set(x);
    return this.run();
  }

  /** 16 kHz samples in [-1, 1] into the module's fbank; returns the stream's frame count so far. */
  feed(samples: Float32Array): number {
    const p = this.ex.tz_samples(samples.length);
    new Float32Array(this.ex.memory.buffer, p, samples.length).set(samples);
    return this.ex.tz_feed(samples.length);
  }

  /** Frames of `value` until the next window is full (end of stream); returns how many were added. */
  pad(value: number): number {
    return this.ex.tz_pad(value);
  }

  /** Loads the next 45-frame window from the module's frames (cursor + 32); false when fewer than 45 frames are waiting. */
  nextWindow(): boolean {
    return this.ex.tz_window() === 1;
  }

  /** Runs the loaded window: log-probs [8 * vocab] (a copy). */
  run(): Float32Array {
    this.ex.tz_step(KERNEL_ID[this.kernel]);
    return new Float32Array(this.ex.memory.buffer, this.ex.tz_logprobs(), ROWS * this.vocab).slice();
  }

  /** Runs the loaded window, its encoder on the GPU when setGpu gave one (else as run()): log-probs [8 * vocab]. With a head, its tap is
   * read back into the module, so head() works as after run(). */
  async runAsync(): Promise<Float32Array> {
    const g = this.gpu;
    if (!g) return this.run();
    const ex = this.ex;
    const emb = ex.tz_front!(KERNEL_ID[this.kernel]);
    const ti = ex.tz_head_tap?.() ?? -1;
    const r = await g.step(new Float32Array(ex.memory.buffer, emb, g.inLen), ex.tz_gpu_pad!(), ti >= 0 ? ti : undefined);
    if (r.tap) new Float32Array(ex.memory.buffer, ex.tz_tap(ti), r.tap.length).set(r.tap);
    return r.lp;
  }

  /** Debug taps of the last step (0 = front end [16 x d0], 1..ns = stack outputs [16 x d], ns + 1 = encoder output [8 x out_dim]). */
  tap(i: number, n: number): Float32Array {
    return new Float32Array(this.ex.memory.buffer, this.ex.tz_tap(i), n).slice();
  }

  get memoryBytes(): number {
    return this.ex.memory.buffer.byteLength;
  }
}
