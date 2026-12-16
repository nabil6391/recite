/**
 * Tilawa v2's listener (our ternary Tilawa v2 Lite / Tiny, CC BY 4.0) as a ModelRunner (CtcRunner on tzSource): greedy CTC over its 38-way
 * `log_probs` (`tilawa-atomic-v3`), each token emitted in the S8 corpus's quran-transcript phoneme spelling (./v2Tokens.ts), so the
 * tracker (charDp on s8_quran.json) aligns it as it did the 1.x listener's phonemes. One runtime: our wasm ternary core ('zipformer',
 * ./zipformerCore.ts). v2's own other heads (inter1 CTC, the 20 ms aux heads) are not run. (The 1.x listeners, spliced-clean{,-lite}, were removed
 * 2026-12-02; the ONNX Runtime path and its JS fbank 2026-11-28.)
 *
 * Or our P8x2 phoneme heads on its taps (tilawaHeadRunner, catalog tilawa-v2-lite-tajweed / tilawa-v2-lite-p8; the head runs in the same
 * module, native/recite-core/src/zipformer/head.rs): the same window loop, but each window's rows are the head's 8 x 90 (2 slots per 80 ms, Quran Phonetic
 * Script run units as Naml Tajweed's, blank last) instead of v2's 38-way CTC, so the tajweed analysis and the Viterbi follower read them.
 *
 * Streaming as upstream's listener (./README.md, `src/runtime/listener.ts`): Kaldi fbank (in the module), windows of
 * `window` (45) frames advancing `shift` (32) with the encoder states carried, every output row kept (8 per window, 40 ms each); at the end,
 * windows of `padValue` frames until every frame of the audio has its output. Greedy CTC (blank 0, token id i = tokens[i - 1]).
 * Every batch also carries its frames' log-probs (TokenBatch lp / K, K = tokens + 1 = the core's vocab; the catalog's frames, script
 * 'chars': not the S8 phoneme units, so the tajweed analysis does not take them).
 * One stream per recitation (upstream never restarts it; the caches hold `leftContext` frames).
 */
import { CtcRunner, type RowBlock, type RowSource } from '../ctcRunner.ts';
import { AUDIO } from '../../audio.ts';
import type { TernaryKernel } from '../ternaryCore.ts';
import { ZipformerCore } from './zipformerCore.ts';
import type { GpuLike } from '../fastConformerWebGpuCore.ts';
import { V2_INVENTORY, v2TokenToQps } from './v2Tokens.ts';
import { expandUnit, type S8PhoneUnits } from '../../units.ts';

/** A tier's manifest (tilawa-v2-lite-c16-l128-int8-1.json: @tilawa/core 2.x src/models-v2.json, the tier's `manifest`); the fields used here. */
export interface TilawaManifest {
  /** 2 for the v2 tiers (multi-head graph). */
  schema?: number;
  id: string;
  /** The upstream ONNX file's name, next to the manifest (not used by the zipformer runtime). */
  file: string;
  /** The token inventory ('tilawa-atomic-v3' for v2). */
  vocab?: string;
  inventory?: string;
  /** Token id i = tokens[i - 1] (one character each); 0 is the blank. */
  tokens: string;
  blank: number;
  /** The '|' word-boundary id (1 in tilawa-atomic-v3). */
  wordBoundary?: number;
  frameMs: number;
  fbank: { mels: number; padValue: number };
  window: number;
  shift: number;
  states: { name: string; shape: number[]; dtype: 'float32' | 'int64' }[];
}

/** Output rows for `frames` fbank frames (the encoder's subsampling). */
const outputsFor = (frames: number) => Math.floor((Math.floor((frames - 7) / 2) + 1) / 2);

/** The listener's window on a ZipformerCore as a RowSource; `onLogProbs` (checks: scripts/check-zipformer.ts, compare-zipformer.ts) sees every window's kept rows (n rows x vocab), as decoded. */
export type TzSource = RowSource & { onLogProbs?: (lp: Float32Array, n: number) => void };

/**
 * Upstream's window loop: every window the fbank frames allow, all its rows kept; at the end, `padValue` frames until every frame has its rows.
 * `head`: the rows are the core's head (ZipformerCore.head(), K = headK) on each window's tap instead of v2's CTC log-probs (same 8 rows of 40 ms).
 */
export function tzSource(core: ZipformerCore, m: TilawaManifest, opts: { head?: boolean } = {}): TzSource {
  if (m.frameMs * AUDIO.sampleRate / 1000 !== AUDIO.frameSamples) throw new Error(`tzSource: ${m.frameMs} ms rows (CtcRunner times 40 ms rows)`);
  const V0 = [...m.tokens].length + 1;
  if (V0 !== core.vocab) throw new Error(`tzSource: the manifest has ${V0} classes, the weight file ${core.vocab}`);
  if (opts.head && !core.headK) throw new Error('tzSource: no head loaded (ZipformerCore.create head)');
  const V = opts.head ? core.headK : V0;
  /** One window: the CTC log-probs, or the head's rows on that window's tap. */
  const step = async (): Promise<Float32Array> => {
    const lp = await core.runAsync();
    return opts.head ? core.head() : lp;
  };
  let fbankFrames = 0, outFrames = 0;
  const src: TzSource = {
    reset() {
      fbankFrames = outFrames = 0;
      core.reset();
    },
    async push(samples) {
      const blocks: RowBlock[] = [];
      fbankFrames = core.feed(samples);
      while (core.nextWindow()) emit(await step(), Infinity, blocks);
      return blocks;
    },
    async flush() {
      const blocks: RowBlock[] = [];
      const total = outputsFor(fbankFrames);
      while (outFrames < total) {
        core.pad(m.fbank.padValue);
        core.nextWindow();
        emit(await step(), total - outFrames, blocks);
      }
      return blocks;
    },
    get frames() {
      return outFrames;
    },
  };
  /** The first `keep` rows of a window's log-probs. */
  const emit = (lp: Float32Array, keep: number, blocks: RowBlock[]): void => {
    const n = Math.min(keep, lp.length / V);
    if (n > 0) blocks.push({ lp: lp.slice(0, n * V), K: V, start: outFrames * AUDIO.frameSamples });
    src.onLogProbs?.(lp.subarray(0, n * V), n);
    outFrames += n;
  };
  return src;
}

/** The text each token id stands for (id 0 = blank = ''): a v2 manifest's tokens in the S8 corpus's spelling (./v2Tokens.ts). */
export function tilawaTokens(m: TilawaManifest): string[] {
  const inv = m.inventory ?? m.vocab;
  if (inv !== V2_INVENTORY) throw new Error(`tilawaRunner: token inventory ${inv ?? '(none)'} (only ${V2_INVENTORY}, Tilawa v2)`);
  return ['', ...[...m.tokens].map(v2TokenToQps)];
}

/** The listener as a ModelRunner (Tilawa v2 Lite / Tiny Ternary): CtcRunner on tzSource, blank 0, token id i = tokens[i - 1] as tilawaTokens. */
export type TilawaRunner = CtcRunner<TzSource>;

export function tilawaRunner(core: ZipformerCore, m: TilawaManifest): TilawaRunner {
  return new CtcRunner(tzSource(core, m), { tokens: tilawaTokens(m), blank: m.blank });
}

/**
 * Our P8x2 phoneme head on the listener's tap as a ModelRunner (Tilawa v2 Lite Tajweed: the inter1 head; Tilawa v2 Lite P8: the final one):
 * CtcRunner on tzSource(head), each unit expanded into the corpus's characters (expandUnit), blank = units.blank, as Naml Tajweed's.
 */
export function tilawaHeadRunner(core: ZipformerCore, m: TilawaManifest, units: S8PhoneUnits): TilawaRunner {
  if (units.units.length > core.headK || units.blank >= core.headK) throw new Error(`tilawaHeadRunner: ${units.units.length} units + blank ${units.blank} for a head of ${core.headK} classes`);
  return new CtcRunner(tzSource(core, m, { head: true }), { tokens: units.units.map(expandUnit), blank: units.blank });
}

/** The files of the 'zipformer' runtime (catalog: tilawa-v2-lite-ternary / tilawa-v2-tiny-ternary), as bytes. */
export interface TzRunnerFiles {
  /** Bytes of tzModuleFile(kernel): zipformer_relaxed.wasm (r8 / r16 / f32) or zipformer_simd.wasm (i16). */
  module: Uint8Array;
  /** Bytes of the weight file (tilawa_v2_lite_tern_tz.bin / tilawa_v2_tiny_tern_tz.bin). */
  weights: Uint8Array;
  /** The tier's manifest (tilawa-v2-lite-c16-l128-int8-1.json), parsed. */
  manifest: TilawaManifest;
  kernel: TernaryKernel;
  /** With kernel 'r8': run r16 where the module's probe shows it is faster (the app does). Same numbers either way. */
  auto?: boolean;
  /** A P8x2 head file (the runtime's `head`: tilawa_v2_lite_{i1,final}_P8x2_head.bin) and its units (the model's frames units file): the runner is tilawaHeadRunner. */
  head?: Uint8Array;
  units?: S8PhoneUnits;
  /** `navigator.gpu`: the encoder on WebGPU (./zipformerWebGpuCore.ts, after ZipformerCore.setGpu's check); the front end and a head stay on the wasm core. Throws if the GPU cannot run it (the caller falls back). */
  gpu?: GpuLike;
}

/** Load the zipformer module and wrap it as a ModelRunner (Tilawa v2 Lite / Tiny Ternary; with a head, Tilawa v2 Lite Tajweed / P8). */
export async function createTzRunner(f: TzRunnerFiles): Promise<{ runner: TilawaRunner; core: ZipformerCore }> {
  if (f.head && !f.units) throw new Error('createTzRunner: a head needs its units');
  const core = await ZipformerCore.create({ module: f.module, weights: f.weights, kernel: f.kernel, auto: f.auto, head: f.head });
  if (f.gpu) {
    const { ZipformerWebGpuCore } = await import('./zipformerWebGpuCore.ts');
    const g = await ZipformerWebGpuCore.create(core.gpuPlan(), f.gpu);
    try {
      await core.setGpu(g);
    } catch (e) {
      g.destroy();
      throw e;
    }
  }
  return { runner: f.head ? tilawaHeadRunner(core, f.manifest, f.units!) : tilawaRunner(core, f.manifest), core };
}
