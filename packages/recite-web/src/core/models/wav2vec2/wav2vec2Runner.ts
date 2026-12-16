/**
 * wav2vec2 letters (the Quranalign service's model) as a ModelRunner: CtcRunner on w2vSource, greedy CTC over its 39 letter classes
 * (vocab.json: '|' = 0, the 36 letters, [UNK] = 37, blank [PAD] = 38). Production's blocking (Qalign's transcriber, qalign fa_w2v): fixed
 * 20 s blocks of the stream, each run on its own, every row kept (rows 20 ms apart from the block's start); at the end the remaining
 * samples as one block, zero-padded to 1 s when shorter. An offline model: push() gives rows only when a 20 s block completes; for
 * alignment of recordings (align/: w2vVocab), not live tracking. Every batch carries its frames' log-probs (TokenBatch lp / K).
 */
import { CtcRunner, type RowBlock, type RowSource } from '../ctcRunner.ts';
import type { TernaryKernel } from '../ternaryCore.ts';
import { W2V_BLOCK, W2V_FRAME_SAMPLES, W2V_MIN_BLOCK, Wav2vec2Core } from './wav2vec2Core.ts';

/** The core's block loop as a RowSource; `onLogProbs` (checks) sees every block's rows (n rows x vocab). */
export type W2vSource = RowSource & { onLogProbs?: (lp: Float32Array, n: number) => void };

/** Anything that runs one block: the wasm core (Wav2vec2Core) or a native / ONNX stand-in with the same output. */
export interface W2vBlockCore {
  readonly vocab: number;
  run(samples: Float32Array): Float32Array | Promise<Float32Array>;
}

export function w2vSource(core: W2vBlockCore): W2vSource {
  let pending = new Float32Array(0), consumed = 0, rows = 0;
  const K = core.vocab;
  const block = async (x: Float32Array, start: number, out: RowBlock[]): Promise<void> => {
    const lp = await core.run(x);
    const n = lp.length / K;
    src.onLogProbs?.(lp, n);
    if (n > 0) out.push({ lp, K, start, frameSamples: W2V_FRAME_SAMPLES });
    rows += n;
  };
  const src: W2vSource = {
    reset() {
      pending = new Float32Array(0);
      consumed = rows = 0;
    },
    async push(samples) {
      const out: RowBlock[] = [];
      const all = new Float32Array(pending.length + samples.length);
      all.set(pending);
      all.set(samples, pending.length);
      let o = 0;
      while (all.length - o >= W2V_BLOCK) {
        await block(all.subarray(o, o + W2V_BLOCK), consumed, out);
        o += W2V_BLOCK;
        consumed += W2V_BLOCK;
      }
      pending = all.slice(o);
      return out;
    },
    async flush(more) {
      const out: RowBlock[] = [];
      if (more?.length) out.push(...(await src.push(more)));
      if (pending.length) {
        const x = new Float32Array(Math.max(pending.length, W2V_MIN_BLOCK));
        x.set(pending);
        await block(x, consumed, out);
        consumed += pending.length;
        pending = new Float32Array(0);
      }
      return out;
    },
    get frames() {
      return rows;
    },
  };
  return src;
}

/** The text of each class id from vocab.json's content ('|' kept as the word marker, [UNK] / [PAD] = ''), the first `K` ids. */
export function w2vTokens(vocabJson: string, K = 39): string[] {
  const ids = JSON.parse(vocabJson) as Record<string, number>, out: string[] = new Array(K).fill('');
  for (const [c, i] of Object.entries(ids)) if (i < K && !c.startsWith('[') && !c.startsWith('<')) out[i] = c;
  return out;
}

export type Wav2vec2Runner = CtcRunner<W2vSource>;

/** CtcRunner on w2vSource, blank = vocab.json's [PAD] (38). */
export function wav2vec2Runner(core: W2vBlockCore, vocabJson: string): Wav2vec2Runner {
  const blank = (JSON.parse(vocabJson) as Record<string, number>)['[PAD]'];
  return new CtcRunner(w2vSource(core), { tokens: w2vTokens(vocabJson, core.vocab), blank });
}

/** CtcRunner on w2vSource for an extra head (create's `head`: bpe / fplus / qps): `units` = the head's unit list (class i = units[i]; the
 * blank is the last class, units.length), as the trained file's heads JSON lists them. */
export function wav2vec2HeadRunner(core: W2vBlockCore, units: readonly string[]): Wav2vec2Runner {
  if (units.length + 1 !== core.vocab) throw new Error(`wav2vec2HeadRunner: ${units.length} units + blank for a head of ${core.vocab} classes`);
  return new CtcRunner(w2vSource(core), { tokens: [...units], blank: units.length });
}

/** The files of the 'wav2vec2' runtime (catalog 'wav2vec2'), as bytes. */
export interface W2vRunnerFiles {
  /** Bytes of w2vModuleFile(kernel): wav2vec2_relaxed.wasm (r8 / r16 / f32) or wav2vec2_simd.wasm (i16). */
  module: Uint8Array;
  /** Bytes of wav2vec2_q8.bin. */
  weights: Uint8Array;
  /** vocab.json's content. */
  vocab: string;
  kernel: TernaryKernel;
  /** With kernel 'r8': r16 where the probe shows it is faster, kept only if it gives i16's rows. Same numbers either way. */
  auto?: boolean;
}

/** Load the wav2vec2 module and wrap it as a ModelRunner. */
export async function createW2vRunner(f: W2vRunnerFiles): Promise<{ runner: Wav2vec2Runner; core: Wav2vec2Core }> {
  const core = await Wav2vec2Core.create({ module: f.module, weights: f.weights, kernel: f.kernel, auto: f.auto });
  return { runner: wav2vec2Runner(core, f.vocab), core };
}
