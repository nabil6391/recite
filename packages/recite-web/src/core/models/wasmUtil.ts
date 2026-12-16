/** Shared WASM module instantiation, memory allocation, and kernel id mapping for ternary/VAD WASM cores. */
export const KERNEL_ID = { r8: 0, r16: 4, i16: 1, tmac: 5, f32: 2 } as const;
export type TernaryKernel = keyof typeof KERNEL_ID;

export interface WasmAllocExports {
  memory: WebAssembly.Memory;
  alloc(n: number): number;
}

export async function loadWasm<E>(module: Uint8Array): Promise<E> {
  const { instance } = await WebAssembly.instantiate(module as BufferSource, {});
  return instance.exports as unknown as E;
}

export function allocCopy(ex: WasmAllocExports, bytes: Uint8Array, label: string): number {
  const p = ex.alloc(bytes.length);
  if (!p && bytes.length) throw new Error(`${label}: WASM alloc failed`);
  new Uint8Array(ex.memory.buffer, p, bytes.length).set(bytes);
  return p;
}

/**
 * The kernel to run after a known-answer check: a relaxed-SIMD kernel (r8, r16) when one fixed input gives bit for bit the plain SIMD128
 * 'i16' kernel's output, else 'i16'. r8, r16 and i16 compute the same integer sums, so they agree exactly where the CPU and the engine
 * run them as specified; relaxed SIMD's 8-bit dot product is implementation-defined, and this catches a lowering that differs (or a
 * kernel bug on a CPU we have not tested) at load instead of as wrong log-probs. The other kernels use only fully specified SIMD128 / f32
 * (tmac is approximate by design, close to i16) and are returned as they are. `run(k)`: the fixed input through kernel k from a clean
 * state (the caller resets after). Costs two steps, once per load.
 */
export function verifyKernel(kernel: TernaryKernel, run: (k: TernaryKernel) => Float32Array): TernaryKernel {
  if (kernel !== 'r8' && kernel !== 'r16') return kernel;
  try {
    const a = run(kernel), b = run('i16');
    if (sameBits(a, b)) return kernel;
  } catch { /* the kernel failed outright: i16 */ }
  return 'i16';
}

export function sameBits(a: Float32Array | Float64Array, b: Float32Array | Float64Array): boolean {
  if (a.length !== b.length || a.constructor !== b.constructor) return false;
  const x = new Uint8Array(a.buffer, a.byteOffset, a.byteLength), y = new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false;
  return true;
}

/** A fixed pseudo-random input for verifyKernel (values in [-scale, scale]). */
export function fixedInput(n: number, scale: number, seed = 12345): Float32Array {
  const out = new Float32Array(n);
  let s = seed >>> 0;
  for (let i = 0; i < n; i++) { s = (Math.imul(s, 1103515245) + 12345) >>> 0; out[i] = (s / 2 ** 32 - 0.5) * 2 * scale; }
  return out;
}
