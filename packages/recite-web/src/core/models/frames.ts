/**
 * A ModelRunner's frames: the log-probs every decoded batch carries (TokenBatch.lp, frames x K), collected or streamed. Platform-free:
 * the caller brings the samples (16 kHz mono float) and the runner.
 */
import { AUDIO } from '../audio.ts';
import type { ModelRunner, TokenBatch } from './modelRunner.ts';
import { concatRows } from '../numeric.ts';

/** Frames x K log-probs, row-major float32. */
export interface FrameMatrix { lp: Float32Array; T: number; K: number }

/**
 * Run a recording through the runner as the app feeds it (reset, AUDIO.feedSamples pieces, finish) and concatenate the batches' frames.
 * `onFrames` sees each batch's frames as they come (e.g. a StreamAligner pushing every frame): the incremental use.
 */
export async function runFrames(runner: ModelRunner, samples: Float32Array, onFrames?: (lp: Float32Array, K: number) => void): Promise<FrameMatrix> {
  runner.reset();
  const rows: Float32Array[] = [];
  let K = 0;
  const take = (bs: TokenBatch[]): void => {
    for (const b of bs) if (b.lp) { rows.push(b.lp); K = b.K!; if (onFrames) onFrames(b.lp, b.K!); }
  };
  const F = AUDIO.feedSamples;
  for (let o = 0; o < samples.length; o += F) take(await runner.decode(samples.subarray(o, Math.min(o + F, samples.length))));
  take(await runner.finish());
  const out = concatRows(rows);
  return { lp: out, T: K ? out.length / K : 0, K };
}
