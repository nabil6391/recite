/**
 * The ONNX runtime adapter: the S8 step cores on an INJECTED ONNX Runtime (onnxruntime-web / -node in JS, the platform's own on
 * Android / iOS), so core stays framework-free. The caller creates the sessions (its own loading, execution providers, WebGPU
 * output locations); these wrap them as S8WindowCores for the S8 window (./s8Window.ts).
 *
 * Graphs (asr-training export): front end `wav` [1, S8_WINDOW] -> `frames` [6, 512]; core `frames`, `k_cache` / `v_cache`
 * [layers, 8, 70, 64], `conv_cache` [layers, 4, 512], `filled` (int64 scalar) -> `ph<layers>` (or the letter head's) [2C, K],
 * `k_out`, `v_out`, `conv_out`.
 */
import { s8PhoneRunner, type S8PhoneRunner, type S8WindowCore } from './s8Window.ts';
import { ternaryWindowCore } from './s8WasmRunner.ts';
import type { TernaryCore, TernaryFront } from './ternaryCore.ts';
import type { S8PhoneUnits } from '../units.ts';

/** The part of an ONNX Runtime tensor the adapters use. `location` / `dispose`: GPU-resident outputs (WebGPU) are released. */
export interface OrtTensorLike {
  readonly data: unknown;
  /** The shape (read by the FastConformer adapter for its outputs). */
  readonly dims?: readonly number[];
  readonly location?: string;
  dispose?(): void;
}

/** An inference session: named inputs -> named outputs. `inputNames`: the graph's inputs (the FastConformer adapter probes optional ones). */
export interface OrtSessionLike {
  run(feeds: Record<string, OrtTensorLike>): Promise<Record<string, OrtTensorLike>>;
  readonly inputNames?: readonly string[];
}

/** The runtime's tensor constructor (`ort.Tensor`). */
export interface OrtLike {
  Tensor: new (type: 'float32' | 'int64', data: Float32Array | BigInt64Array, dims: readonly number[]) => OrtTensorLike;
}

/**
 * A whole ONNX Runtime: tensors and sessions (`onnxruntime-web` / `onnxruntime-node` as they are, cast once by the caller; a port wraps its
 * platform's runtime). Adapters that create their own sessions (the session options are part of the model's setup: execution providers,
 * GPU-resident caches) take this; `options` is passed through unchanged.
 */
export interface OrtRuntimeLike extends OrtLike {
  InferenceSession: { create(model: Uint8Array, options?: Record<string, unknown>): Promise<OrtSessionLike> };
}

/** A step core without a front end (the wasm core loaded without one, or the WebGPU core, ./fastConformerWebGpuCore.ts): frames [6, 512] in, log-probs out. */
export interface FramesStepCore {
  reset(): void;
  step(frames: Float32Array, filled: number): Float32Array | Promise<Float32Array>;
}

/** A step core in place of the ORT core: the wasm module (TernaryCore, with or without its front end) or a core without one (the WebGPU core). */
export type S8StepCore = TernaryCore | (FramesStepCore & { readonly hasFront: false });

const L = 70, H = 8, DH = 64, D = 512, PAD = 4;

/** The ONNX front end (`wav` -> `frames`) before a step core that has none. */
export function onnxFrontCore(ort: OrtLike, front: OrtSessionLike, core: FramesStepCore): S8WindowCore {
  return {
    reset: () => core.reset(),
    stepWindow: async (win, filled) => {
      const fr = (await front.run({ wav: new ort.Tensor('float32', win, [1, win.length]) })).frames;
      return core.step(fr.data as Float32Array, filled);
    },
  };
}

/** Our wasm front end (TernaryFront) before a step core that has none (the WebGPU core): no ONNX Runtime. */
export function wasmFrontCore(front: TernaryFront, core: FramesStepCore): S8WindowCore {
  return {
    reset: () => { front.reset(); core.reset(); },
    stepWindow: async (win, filled) => core.step(front.run(win), filled),
  };
}

/** Front end and core on ONNX Runtime; the k / v / conv caches as tensors (kept on the GPU between steps with WebGPU). `out`: the head's output name (default `ph<layers>`). */
export function onnxS8WindowCore(ort: OrtLike, front: OrtSessionLike, core: OrtSessionLike, layers: number, out = `ph${layers}`): S8WindowCore {
  const T = ort.Tensor;
  let k: OrtTensorLike | undefined, v: OrtTensorLike | undefined, cv: OrtTensorLike | undefined;
  return {
    reset: () => {
      for (const t of [k, v, cv]) if (t && t.location !== 'cpu') t.dispose!();
      k = new T('float32', new Float32Array(layers * H * L * DH), [layers, H, L, DH]);
      v = new T('float32', new Float32Array(layers * H * L * DH), [layers, H, L, DH]);
      cv = new T('float32', new Float32Array(layers * PAD * D), [layers, PAD, D]);
    },
    stepWindow: async (win, filled) => {
      const fr = (await front.run({ wav: new T('float32', win, [1, win.length]) })).frames;
      const r = await core.run({
        frames: fr, k_cache: k!, v_cache: v!, conv_cache: cv!,
        filled: new T('int64', BigInt64Array.of(BigInt(filled)), []),
      });
      for (const t of [k!, v!, cv!]) if (t.location !== 'cpu') t.dispose!();   // the previous step's GPU caches
      k = r.k_out; v = r.v_out; cv = r.conv_out;
      return r[out].data as Float32Array;
    },
  };
}

/**
 * Naml Tajweed's runner (s8PhoneRunner: CtcRunner on the S8 window) on the step core a platform has:
 *  - `cpu` with its front end (TernaryCore created with `front`): the wasm module alone, no ONNX Runtime;
 *  - `cpu` without one (the WebGPU core, or TernaryCore without `front`): our wasm front end `wasmFront` (TernaryFront) before it, else
 *    the ONNX front end `front` on wasm;
 *  - else ONNX Runtime for both, `front` + `core` (s8l10_P{l}_core_C4R2_L70*.onnx, output ph{layers}: [2C, K]). On WebGPU
 *    (executionProviders[0] = 'webgpu') the three caches stay on the GPU between steps (2.3 MB each way per 0.32 s step otherwise),
 *    only the log-probs come back. One session after the other: the WebGPU runtime throws on two concurrent first-time initialisations.
 * Layers 8 or 10 (the ORT path; the wasm / WebGPU cores read theirs from the weight file).
 */
export async function createS8Runner(opts: { ort?: OrtRuntimeLike; front?: Uint8Array; core?: Uint8Array; cpu?: S8StepCore; wasmFront?: TernaryFront; units: S8PhoneUnits; layers: number; executionProviders?: string[] }): Promise<S8PhoneRunner> {
  const eps = opts.executionProviders ?? ['wasm'];
  const so = { executionProviders: eps, graphOptimizationLevel: 'all' as const };
  const gpu = eps[0] === 'webgpu';
  if (opts.cpu) {
    if (opts.cpu.hasFront && 'stepWav' in opts.cpu) return s8PhoneRunner(ternaryWindowCore(opts.cpu), opts.units);
    if (opts.wasmFront) return s8PhoneRunner(wasmFrontCore(opts.wasmFront, opts.cpu), opts.units);
    if (!opts.ort || !opts.front) throw new Error('createS8Runner: no front end');
    const fe = await opts.ort.InferenceSession.create(opts.front, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    return s8PhoneRunner(onnxFrontCore(opts.ort, fe, opts.cpu), opts.units);
  }
  if (!opts.core || !opts.ort || !opts.front) throw new Error('createS8Runner: no core');
  const fe = await opts.ort.InferenceSession.create(opts.front, so);
  const core = await opts.ort.InferenceSession.create(opts.core, gpu
    ? { ...so, preferredOutputLocation: { k_out: 'gpu-buffer', v_out: 'gpu-buffer', conv_out: 'gpu-buffer', [`ph${opts.layers}`]: 'cpu' } }
    : so);
  return s8PhoneRunner(onnxS8WindowCore(opts.ort, fe, core, opts.layers), opts.units);
}
