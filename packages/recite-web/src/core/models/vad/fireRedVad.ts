/**
 * The catalog's VAD ('firered-vad', runtime 'wasm-firered'), used by the FastConformer-family runners: FireRedStreamVad (github
 * FireRedTeam/FireRedVAD, Apache-2.0; the app's public/models/fastconformer/FireRedVAD-NOTICE.txt, ship it with the weights), run by our own
 * WebAssembly module (native/recite-core/src/firered: its Kaldi fbank + CMVN front end and
 * causal DFSMN in wasm SIMD, one thread, no ONNX Runtime), then its postprocessor's 5-frame moving average. One score per 10 ms window; the
 * segmenter (vad.ts vadStep) applies FireRedStreamVadConfig's threshold 0.5 and 8 speech frames to open a segment (asr-training
 * notes/vad_compare.md: best streaming recall on recitation, robust far-field; fires on any voice).
 *
 * Two weight files: the default fireredvad_stream_tern.bin (FRV2, 182 KB: every matrix and memory filter ternary {-1, 0, +1} + float
 * scales, distilled from the float model, units that never fire pruned; asr-training notes/ternary_firered_vad.md, firered_fixes.md) and
 * fireredvad_stream_fp16.bin (FRV1, FireRed's float weights rounded to fp16; the app builds with VITE_FIRERED_VAD=fp16 for it).
 * The module reads either format; `name` says which runs. Platform-free: the caller brings the module and weight bytes.
 *
 * Two module builds (scripts/build-firered.sh), like Naml Tajweed's CPU core: firered_vad_relaxed.wasm where relaxed SIMD validates (relaxed
 * madd in the float parts; ternary matrices on the r8 kernel, int8 activations x 2-bit codes with relaxed 8-bit dot products, where those
 * are ARM-like (sdot), else on the i16 kernel, which is faster on x86), else firered_vad_simd.wasm (SIMD128: the i16 kernel, i16
 * activations x trits with i32x4.dot_i16x8_s). fireRedVadModuleFile picks the build, the module the kernel (create's `kernel` overrides);
 * `kernel` says which runs.
 *
 * Window k (samples [160 k, 160 k + 160) since `reset`) scores the newest fbank frame complete by its end: frame k - 2 (25 ms window ending
 * at 160 k + 80); windows 0 and 1 have none yet and score 0. Each `process` call is one module call on all the frames it completes.
 */
import type { StreamingVad, VadSegParams } from './vad.ts';
import { allocCopy, fixedInput, loadWasm, sameBits } from '../wasmUtil.ts';
import { bestTernaryKernel } from '../ternaryCore.ts';

export const FIRERED = { smoothing: 5, threshold: 0.5, minSpeechFrames: 8, frameLength: 400, frameShift: 160, bins: 80 } as const;
/** The files (the catalog entry's; in the app: /models/fastconformer). */
export const FIRERED_FILES = {
  moduleRelaxed: 'firered_vad_relaxed.wasm', moduleSimd: 'firered_vad_simd.wasm', weights: 'fireredvad_stream_fp16.bin', ternaryWeights: 'fireredvad_stream_tern.bin',
} as const;
/** The module build for this runtime: the relaxed-SIMD one where it validates (r8 kernel), else SIMD128 only (i16). `relaxed` overrides. */
export function fireRedVadModuleFile(relaxed: boolean = bestTernaryKernel() === 'r8'): string {
  return relaxed ? FIRERED_FILES.moduleRelaxed : FIRERED_FILES.moduleSimd;
}
/** Logged in session recordings: detector + weight precision (fp16 file / ternary file, the default). */
export const FIRERED_NAME = 'firered-stream-fp16';
export const FIRERED_TERN_NAME = 'firered-stream-tern';


/** One fixed second of noise through an instance (raw probabilities), then a reset. */
function probe(ex: Exports): Float32Array {
  const x = fixedInput(16000, 0.3), nf = Math.floor(x.length / FIRERED.frameShift) + 3;
  const xp = ex.alloc(x.length * 4), pp = ex.alloc(nf * 4);
  new Float32Array(ex.memory.buffer, xp, x.length).set(x);
  const n = ex.fr_process(xp, x.length, 32768, pp, 0);
  const out = new Float32Array(ex.memory.buffer, pp, n).slice();
  ex.dealloc(xp, x.length * 4); ex.dealloc(pp, nf * 4); ex.fr_reset();
  return out;
}

const framesReady = (samples: number) => (samples >= FIRERED.frameLength ? Math.floor((samples - FIRERED.frameLength) / FIRERED.frameShift) + 1 : 0);

interface Exports {
  memory: WebAssembly.Memory;
  alloc(n: number): number;
  dealloc(p: number, n: number): void;
  fr_init(p: number, n: number): number;
  fr_reset(): void;
  fr_process(x: number, n: number, scale: number, probs: number, feats: number): number;
  fr_kernel?(): number;
  fr_set_kernel?(k: number): number;
}

export class FireRedVad implements StreamingVad {
  readonly kind = 'firered' as const;
  readonly name: string;
  /** The ternary kernel the module runs: 'r8' (relaxed build, ARM-like relaxed dot products) or 'i16'. */
  readonly kernel: 'r8' | 'i16';
  readonly window = FIRERED.frameShift;
  readonly seg: VadSegParams = { speechThreshold: FIRERED.threshold, silenceThreshold: FIRERED.threshold, minSpeechWindows: FIRERED.minSpeechFrames };
  /** Optional tap on each call's frames: raw probabilities, their smoothed values, and (when `wantFeatures`) the CMVN'd fbank [n, 80]. */
  onFrames: ((raw: Float32Array, smoothed: Float64Array, feats?: Float32Array) => void) | null = null;
  wantFeatures = false;
  private ex: Exports;
  /** Input / output buffers in the module's memory, grown on demand (in samples). */
  private cap = 0;
  private xp = 0;
  private pp = 0;
  private fp = 0;
  private seen = 0;
  private recent = new Float64Array(FIRERED.smoothing);
  private recentCount = 0;
  private recentIdx = 0;
  private recentSum = 0;
  private last = 0;

  private constructor(ex: Exports, ternary: boolean) {
    this.ex = ex;
    this.name = ternary ? FIRERED_TERN_NAME : FIRERED_NAME;
    this.kernel = ex.fr_kernel?.() === 0 ? 'r8' : 'i16';
  }

  /** `module`: fireRedVadModuleFile()'s bytes (firered_vad_relaxed.wasm needs relaxed SIMD, firered_vad_simd.wasm SIMD128); `kernel`: force
   * one (r8 needs the relaxed build; default: the module's choice); `weights`: an FRV1 (fp16 / f32) or FRV2 (ternary) weight file. Throws if either is rejected. */
  static async create(module: Uint8Array, weights: Uint8Array, kernel?: 'r8' | 'i16'): Promise<FireRedVad> {
    const load = async (k?: 'r8' | 'i16') => {
      const ex = await loadWasm<Exports>(module);
      if (k) ex.fr_set_kernel?.(k === 'r8' ? 0 : 1);
      const p = allocCopy(ex, weights, 'FireRed VAD');
      if (ex.fr_init(p, weights.length)) throw new Error('FireRed VAD: weight file rejected');
      ex.dealloc(p, weights.length);
      return ex;
    };
    let ex = await load(kernel);
    // the module's own pick (r8 where relaxed dot products are ARM-like): kept only if it gives the i16 kernel's probabilities on a fixed
    // second of noise (as wasmUtil verifyKernel; the kernel is fixed per instance here, so a second instance on i16 is the reference)
    if (!kernel && ex.fr_kernel?.() === 0) {
      const ref = await load('i16');
      if (!sameBits(probe(ex), probe(ref))) ex = await load('i16');
      else { ex.fr_reset(); }
    }
    return new FireRedVad(ex, weights[0] === 0x46 && weights[1] === 0x52 && weights[2] === 0x56 && weights[3] === 0x32);
  }

  reset(): void {
    this.ex.fr_reset();
    this.seen = 0;
    this.recentCount = 0;
    this.recentIdx = 0;
    this.recentSum = 0;
    this.last = 0;
  }

  private ensure(n: number): void {
    if (n <= this.cap) return;
    const ex = this.ex;
    if (this.cap) { ex.dealloc(this.xp, this.cap * 4); ex.dealloc(this.pp, this.frames(this.cap) * 4); ex.dealloc(this.fp, this.frames(this.cap) * FIRERED.bins * 4); }
    this.cap = Math.max(n, 4096);
    this.xp = ex.alloc(this.cap * 4);
    this.pp = ex.alloc(this.frames(this.cap) * 4);
    this.fp = ex.alloc(this.frames(this.cap) * FIRERED.bins * 4);
    if (!this.xp || !this.pp || !this.fp) throw new Error('FireRed VAD: WASM alloc failed');
  }
  private frames = (n: number) => Math.floor(n / FIRERED.frameShift) + 3;

  async process(samples: Float32Array): Promise<Float64Array> {
    const n = Math.floor(samples.length / this.window);
    const out = new Float64Array(n);
    if (!n) return out;
    const len = n * this.window;
    this.ensure(len);
    const ex = this.ex;
    new Float32Array(ex.memory.buffer, this.xp, len).set(samples.subarray(0, len));
    const nf = ex.fr_process(this.xp, len, 32768, this.pp, this.wantFeatures ? this.fp : 0);
    const f0 = framesReady(this.seen);
    const raw = new Float32Array(ex.memory.buffer, this.pp, nf);
    // StreamVadPostprocessor.smooth_prob: the mean of the last `smoothing` raw probabilities (fewer at the start), as a running sum
    const smoothed = new Float64Array(nf);
    for (let i = 0; i < nf; i++) {
      const v = raw[i];
      if (this.recentCount < FIRERED.smoothing) {
        this.recent[this.recentCount++] = v;
      } else {
        this.recentSum -= this.recent[this.recentIdx];
        this.recent[this.recentIdx] = v;
        this.recentIdx = (this.recentIdx + 1) % FIRERED.smoothing;
      }
      this.recentSum += v;
      smoothed[i] = this.recentSum / this.recentCount;
    }
    if (nf && this.onFrames) {
      this.onFrames(raw.slice(), smoothed, this.wantFeatures ? new Float32Array(ex.memory.buffer, this.fp, nf * FIRERED.bins).slice() : undefined);
    }
    for (let w = 0; w < n; w++) {
      const k = framesReady(this.seen + (w + 1) * this.window) - 1;   // the newest complete frame
      out[w] = k < 0 ? 0 : k >= f0 ? smoothed[k - f0] : this.last;
    }
    if (nf) this.last = smoothed[nf - 1];
    this.seen += len;
    return out;
  }
}
