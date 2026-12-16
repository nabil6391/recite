/**
 * The one streaming CTC runner: a RowSource (a model's window over the audio: ./s8Window.ts, ./tilawa/tilawaRunner.ts) gives log-prob
 * rows, CtcRunner decodes them greedily into tokens. Every speech model of the SDK is `new CtcRunner(source, units)`:
 *  - Naml Tajweed: s8PhoneRunner(core, units) = CtcRunner(s8Window(core), the units expanded by expandUnit);
 *  - Tilawa v2 Lite / Tiny Ternary: tilawaRunner(core, manifest) = CtcRunner(tzSource(core, manifest), blank 0, tilawaTokens(manifest));
 *  - wav2vec2 letters: wav2vec2Runner(core, vocab) = CtcRunner(w2vSource(core), blank 38, w2vTokens(vocab)) (20 ms rows: RowBlock.frameSamples).
 *
 * Per decode / finish call: one TokenBatch with every token of the call's rows and the rows themselves (lp, K; absent when the call
 * decoded none). A VAD-segmented source (./vad/vadSegmented.ts) gives one batch per segment piece instead, each with its `seg`. A token is heard at its row's time: round2((block.start + t * AUDIO.frameSamples) / AUDIO.sampleRate), seconds since
 * reset (for row k of a stream that starts at 0 this is round2(k * 0.04), the same number for every k up to 24 h, test/models.test.ts).
 */
import type { ModelRunner, TokenBatch } from './modelRunner.ts';
import { AUDIO } from '../audio.ts';
import { concatRows, greedyCtc, greedyIds, round2 } from '../numeric.ts';
import type { SegmentedSource, VadEvent } from './vad/vadSegmented.ts';

/** The segment a block belongs to (a VAD-segmented source, ./vad/vadSegmented.ts); also TokenBatch.seg. */
export interface SegInfo {
  /** 0, 1, ... since reset. */
  id: number;
  /** The segment closed here (`sec`: its audio seconds; `conf`: a confidence of its last decode, when the model gives one). */
  final?: boolean;
  sec?: number;
  conf?: number;
  /** This block's tokens replace the segment's so far (a revising source re-decodes the open segment). */
  replace?: boolean;
}

/** Rows a source produced in one step: the kept log-probs, frames x K, row-major (float32), and where they start. A segment close has no rows. */
export interface RowBlock {
  lp?: Float32Array;
  K?: number;
  /** Or each row's best unit already (a revising source's re-decode: Gemma's reader). */
  ids?: number[];
  /** Sample (since reset) of the first row; rows are `frameSamples` apart. */
  start: number;
  /** Samples between rows (default AUDIO.frameSamples, 40 ms; wav2vec2: 320, 20 ms). */
  frameSamples?: number;
  seg?: SegInfo;
  /** Audio seconds this step decoded (FastConformerAsr's FcUpdate.decodedSec). */
  decodedSec?: number;
}

/** A model's window over the audio: samples in, log-prob rows out. It owns its framing and the model's caches. */
export interface RowSource {
  /** Forget all audio and the caches (new recitation). */
  reset(): void;
  /** New samples: the blocks of every step they complete. */
  push(samples: Float32Array): Promise<RowBlock[]>;
  /** End of input: the tail (model-specific padding). `more`: the input's last samples, taken without a step of their own; `end`: the input
   * ends there (samples since reset) when that is before the last of what was pushed (vadSegmented: a segment closes at the VAD's offset). */
  flush(more?: Float32Array, end?: number): Promise<RowBlock[]>;
  /** The runner's `frames` (the source's count: S8 counts the stepped slots, padded tail included; Tilawa the kept rows). */
  readonly frames: number;
}

/** The units of a CTC head: the token of each unit id (absent = '') and the blank. */
export interface CtcUnits {
  tokens: readonly string[];
  blank: number;
}

export class CtcRunner<S extends RowSource = RowSource> implements ModelRunner {
  readonly src: S;
  private readonly u: CtcUnits;
  /** The previous row's best unit (greedy CTC merges repeats), -1 = none; it restarts with each segment. */
  private prev = -1;
  private segId = -1;

  constructor(src: S, units: CtcUnits) {
    this.src = src;
    this.u = units;
    this.reset();
  }

  get frames(): number {
    return this.src.frames;
  }

  /** The VAD's segment boundaries of the last call, when the source is VAD-segmented (./vad/vadSegmented.ts). */
  get vadEvents(): readonly VadEvent[] | undefined {
    return (this.src as Partial<SegmentedSource>).call?.events;
  }

  reset(): void {
    this.prev = this.segId = -1;
    this.src.reset();
  }

  async decode(samples: Float32Array): Promise<TokenBatch[]> {
    return this.batches(await this.src.push(samples));
  }

  async finish(): Promise<TokenBatch[]> {
    return this.batches(await this.src.flush());
  }

  /** One batch for the call; a segmented source's blocks split it per segment (a close ends its batch). */
  private batches(blocks: RowBlock[]): TokenBatch[] {
    const { tokens, blank } = this.u, SR = AUDIO.sampleRate;
    const out: TokenBatch[] = [];
    let cur: TokenBatch | null = null, rows: Float32Array[] = [];
    const close = () => {
      if (cur && rows.length) { cur.lp = concatRows(rows); }
      rows = [];
    };
    for (const b of blocks) {
      const seg = b.seg;
      if (seg && (seg.id !== this.segId || seg.replace)) { this.prev = -1; this.segId = seg.id; }
      if (!cur || seg?.id !== cur.seg?.id || seg?.replace || cur.seg?.final) {
        close();
        cur = { syms: [], at: [] };
        if (seg) cur.seg = { ...seg };
        out.push(cur);
      } else if (seg?.final) Object.assign(cur.seg!, seg);
      const c: TokenBatch = cur;
      const F = b.frameSamples ?? AUDIO.frameSamples;
      if (b.lp) {
        this.prev = greedyCtc(b.lp, b.lp.length / b.K!, b.K!, blank, this.prev, (id, t) => {
          c.syms.push(tokens[id] ?? '');
          c.at.push(round2((b.start + t * F) / SR));
        });
        rows.push(b.lp);
        c.K = b.K;
      } else if (b.ids) {
        this.prev = greedyIds(b.ids, blank, this.prev, (id, t) => {
          c.syms.push(tokens[id] ?? '');
          c.at.push(round2((b.start + t * F) / SR));
        });
      }
    }
    close();
    return out.length ? out : [{ syms: [], at: [] }];
  }
}
