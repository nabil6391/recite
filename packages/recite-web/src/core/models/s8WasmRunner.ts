/**
 * The SDK's reference ModelRunner: CtcRunner on the S8 window (./s8Window.ts) on the wasm CPU core (./ternaryCore.ts, native/recite-core/src/fastconformer), front end
 * and step core in one module, no ONNX Runtime. Runs wherever WebAssembly with SIMD128 does (browsers, Node, Deno, Bun).
 */
import { s8PhoneRunner, type S8PhoneRunner, type S8WindowCore } from './s8Window.ts';
import type { S8PhoneUnits } from '../units.ts';
import { TernaryCore, type TernaryCoreName, type TernaryKernel } from './ternaryCore.ts';

/** The wasm core (with its front end loaded) as the S8 window's step core. */
export function ternaryWindowCore(core: TernaryCore): S8WindowCore {
  return {
    reset: () => core.reset(),
    stepWindow: async (win: Float32Array, filled: number) => core.stepWav(win, filled),
  };
}

export interface S8WasmRunnerFiles {
  /** Bytes of ternaryModuleFile(kernel): fastconformer_relaxed.wasm (r8 / r16 / f32) or fastconformer_simd.wasm (i16). */
  module: Uint8Array;
  /** Bytes of the core's weights (TERNARY_CORES[core].file, e.g. s8l10_P8_core_tern.bin). */
  weights: Uint8Array;
  /** Bytes of TERNARY_FRONT_FILE (s8l10_fe_C4R2_cpu.bin). */
  front: Uint8Array;
  /** 'P8' (Naml Tajweed). */
  core: TernaryCoreName;
  kernel: TernaryKernel;
  /** The model's units (s8l10_P8_units.json). */
  units: S8PhoneUnits;
  /** With kernel 'r8': run r16 where the module's probe shows it is faster (the app does). Same numbers either way. */
  auto?: boolean;
}

/** Load the wasm core and wrap it as a ModelRunner. */
export async function createS8WasmRunner(f: S8WasmRunnerFiles): Promise<{ runner: S8PhoneRunner; core: TernaryCore }> {
  const core = await TernaryCore.create({ module: f.module, core: f.core, weights: f.weights, front: f.front, kernel: f.kernel, auto: f.auto });
  return { runner: s8PhoneRunner(ternaryWindowCore(core), f.units), core };
}
