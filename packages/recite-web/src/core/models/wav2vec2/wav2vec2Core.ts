/**
 * wav2vec2 letters (the Quranalign service's model, wav2vec2_combined.onnx) on the CPU without ONNX Runtime ('wav2vec2' runtime of the
 * catalog): native/recite-core/src/wav2vec2 (Rust -> wasm32, scripts/build-wav2vec2.sh) runs the whole model on one block of raw 16 kHz
 * audio (normalisation, conv feature extractor, positional conv, 24 transformer layers, CTC head) with our int8 kernels on 7-bit weights
 * (wav2vec2_q8.bin, scripts/export-wav2vec2.py --store q8; ~320 MB). Out: log-probs [frames x 39] (letters, '|' = 0, blank 38), 20 ms rows.
 * An offline model: each call is one block on its own (./wav2vec2Runner.ts blocks a stream as production does: 20 s).
 *
 * Kernels as the other cores (../wasmUtil.ts KERNEL_ID): 'r8' relaxed-SIMD 8-bit dot, 'r16' its x86-without-VNNI form (auto), 'i16'
 * plain SIMD128 (the integer reference: all three give the same rows), 'f32' fp32 throughout (an f32 weight file only: the parity
 * reference). Single-threaded in wasm (natively the core splits every GEMM over threads: recite_wav2vec2_create). Big: meant for Node /
 * servers (the module's memory holds the weights + ~150 MB of scratch for a 20 s block), not shipped to browsers.
 * Platform-free: the caller brings the module and weight bytes.
 */
import { kernelFromProbe } from '../ternaryCore.ts';
import { KERNEL_ID, allocCopy, loadWasm, type TernaryKernel, fixedInput, verifyKernel } from '../wasmUtil.ts';

/** Module per kernel (scripts/build-wav2vec2.sh). */
export const w2vModuleFile = (k: TernaryKernel): string => (k === 'i16' || k === 'tmac' ? 'wav2vec2_simd.wasm' : 'wav2vec2_relaxed.wasm');
/** The int8 weight file (export-wav2vec2.py --store q8). */
export const W2V_WEIGHTS_FILE = 'wav2vec2_q8.bin';
/** The units file (the service's processor vocab.json: 41 entries, the model outputs the first 39). */
export const W2V_VOCAB_FILE = 'vocab.json';
/** Production's blocking: 20 s blocks; a tail under 1 s is zero-padded to 1 s. Rows are 320 samples (20 ms) apart within a block. */
export const W2V_BLOCK = 20 * 16000;
export const W2V_MIN_BLOCK = 16000;
export const W2V_FRAME_SAMPLES = 320;

interface Exports {
  memory: WebAssembly.Memory;
  alloc(n: number): number;
  w2v_init(base: number, len: number): number;
  w2v_err(): number;
  w2v_vocab(): number;
  w2v_input(n: number): number;
  w2v_run(n: number, kernel: number): number;
  w2v_logprobs(): number;
  relaxed_dot_probe(): number;
  w2v_head_count(): number;
  w2v_head_name(i: number): number;
  w2v_set_head(i: number): number;
}

export class Wav2vec2Core {
  private ex: Exports;
  readonly kernel: TernaryKernel;
  /** Classes per row of the selected head (letters: 39). */
  readonly vocab: number;
  /** The selected output head ('letters', or 'bpe' / 'fplus' / 'qps' when the weight file carries them). */
  readonly head: string;

  private constructor(ex: Exports, kernel: TernaryKernel, head: string) {
    this.ex = ex;
    this.kernel = kernel;
    this.head = head;
    this.vocab = ex.w2v_vocab();
  }

  /** The output heads of a loaded module (letters first). */
  private static headNames(ex: Exports): string[] {
    const out: string[] = [];
    for (let i = 0; i < ex.w2v_head_count(); i++) {
      const p = ex.w2v_head_name(i), b = new Uint8Array(ex.memory.buffer, p, 32);
      out.push(new TextDecoder().decode(b.subarray(0, b.indexOf(0))));
    }
    return out;
  }

  /**
   * `auto`: with 'r8', run r16 where the probe shows x86 without VNNI, and keep the pick only if a short fixed input gives the i16 kernel's
   * rows bit for bit (wasmUtil verifyKernel). Throws if the module or the weights are rejected, or the kernel does not fit the file
   * ('f32' needs an f32 file; an f32 file runs only 'f32').
   */
  static async create(opts: { module: Uint8Array; weights: Uint8Array; kernel: TernaryKernel; auto?: boolean; head?: string }): Promise<Wav2vec2Core> {
    const ex = await loadWasm<Exports>(opts.module);
    const p = allocCopy(ex, opts.weights, 'wav2vec2');
    if (ex.w2v_init(p, opts.weights.length)) {
      const b = new Uint8Array(ex.memory.buffer, ex.w2v_err(), 256);
      throw new Error(`wav2vec2: weight file rejected (${new TextDecoder().decode(b.subarray(0, b.indexOf(0)))})`);
    }
    const head = opts.head ?? 'letters', names = Wav2vec2Core.headNames(ex), hi = names.indexOf(head);
    if (hi < 0 || ex.w2v_set_head(hi) !== 0) throw new Error(`wav2vec2: the weight file has no head '${head}' (it has ${names.join(', ')})`);
    let kernel: TernaryKernel = opts.kernel;
    if (opts.auto && kernel === 'r8') kernel = kernelFromProbe(ex.relaxed_dot_probe());
    const core = new Wav2vec2Core(ex, kernel, head);
    if (opts.auto) {
      // 0.1 s (5 frames): every layer, a few rows
      const x = fixedInput(1600, 0.5);
      kernel = verifyKernel(kernel, (k) => core.runWith(x, k));
      return new Wav2vec2Core(ex, kernel, head);
    }
    core.runWith(fixedInput(400, 0.5), kernel);
    return core;
  }

  private runWith(samples: Float32Array, k: TernaryKernel): Float32Array {
    const ex = this.ex;
    const p = ex.w2v_input(samples.length);                              // may grow the memory: the buffer is read after
    new Float32Array(ex.memory.buffer, p, samples.length).set(samples);
    const n = ex.w2v_run(samples.length, KERNEL_ID[k]);
    if (n < 0) throw new Error(`wav2vec2: kernel ${k} does not fit this weight file (f32 needs an f32 file; an f32 file runs only f32)`);
    return new Float32Array(ex.memory.buffer, ex.w2v_logprobs(), n * this.vocab).slice();
  }

  /** One block of 16 kHz samples in [-1, 1] (normalised inside): log-probs [frames * vocab] (a copy; empty under 400 samples). */
  run(samples: Float32Array): Float32Array {
    return this.runWith(samples, this.kernel);
  }

  /** Frames for a block of `n` samples (the feature extractor's strides; 0 under 400). */
  static framesFor(n: number): number {
    let t = n;
    for (const [k, s] of [[10, 5], [3, 2], [3, 2], [3, 2], [3, 2], [2, 2], [2, 2]]) {
      if (t < k) return 0;
      t = Math.floor((t - k) / s) + 1;
    }
    return t;
  }

  get memoryBytes(): number {
    return this.ex.memory.buffer.byteLength;
  }
}
