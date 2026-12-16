/**
 * The S8-L10 streaming window (Naml Tajweed; the letter cores of Naml Letters / Letters Plus, ../fastconformer/) as a RowSource for
 * CtcRunner (./ctcRunner.ts). The step core is pluggable (S8WindowCore): the SDK's reference is the wasm CPU core (./ternaryCore.ts,
 * front end + core in one module, no ONNX Runtime); ONNX Runtime (./onnx.ts) and WebGPU (./fastConformerWebGpuCore.ts) cores run on the same window.
 *
 * Model: asr-training dcc/runs/s8_l10 long2, encoder cut after layer 8 with the P8x2 phoneme CTC head inside the cached step core
 * (2 slots of 40 ms per 80 ms encoder frame, blank = last unit). Units are Quran Phonetic Script runs (quran-transcript 0.6.4): 'ا2' =
 * 'اا', 'ن4' = 'نننن', so each emitted unit is expanded into the corpus's characters and the tracker aligns it like any token.
 * Streaming: one step per C = 4 new encoder frames (320 ms) with R = 2 look-ahead frames (160 ms) and M = 2 margin frames each side for
 * the front end; the k/v/conv caches keep L = 70 frames of left context. 25 Hz output.
 *
 * The tail at the end of input: a last chunk is stepped while `tail` frames are left, tail >= `min`, counted rounded up ('ceil': a
 * partial frame counts) or down ('floor'). Naml Tajweed: min 1, ceil. The letter cores on their VAD segments: min 2, floor.
 */
import { CtcRunner, type RowBlock, type RowSource } from './ctcRunner.ts';
import { expandUnit, type S8PhoneUnits } from '../units.ts';
import { AUDIO } from '../audio.ts';
import { FloatBuf } from './floatBuf.ts';

/** 80 ms at 16 kHz: one encoder frame (= one feed, AUDIO.feedSamples). */
const FRAME_SAMPLES = AUDIO.feedSamples;
/** New encoder frames per step, look-ahead frames, front-end margin frames each side, left context frames (the caches). */
export const S8_C = 4, S8_R = 2, S8_M = 2, S8_L = 70;
/** Samples of one step's window: (C + R + 2M) encoder frames = 12800. */
export const S8_WINDOW = (S8_C + S8_R + 2 * S8_M) * FRAME_SAMPLES;

/**
 * One step of the model on a window. `win`: S8_WINDOW samples, M frames before the step's first new frame (zeros before the audio
 * and past its end); `filled` = min(encoder frames decoded so far, L). Returns log-probs [2C, K] (row-major; the caller copies what
 * it keeps). The core owns its caches: reset() clears them (new recitation).
 */
export interface S8WindowCore {
  reset(): void;
  stepWindow(win: Float32Array, filled: number): Promise<Float32Array>;
}

/** The last chunk at the end of input (see the header). */
export interface S8Tail {
  min: 1 | 2;
  round: 'ceil' | 'floor';
}

/** The S8 window as a RowSource; `steps` = core calls since reset. */
export type S8WindowSource = RowSource & { readonly steps: number };

/** The S8 window over a step core: 2 rows (40 ms slots) per encoder frame, C frames kept per step. Default tail: Naml Tajweed's. */
export function s8Window(core: S8WindowCore, tail: S8Tail = { min: 1, round: 'ceil' }): S8WindowSource {
  const C = S8_C, F = FRAME_SAMPLES;
  const buf = new FloatBuf(S8_WINDOW * 2);
  const win = new Float32Array(S8_WINDOW);
  /** Absolute sample index of buf[0]; samples received; encoder frames decoded; core calls. */
  let bufStart = 0, total = 0, done = 0, steps = 0;

  /** One core call for frames [done, done + C + R): the window is M frames before and after (zeros outside the audio). */
  const step = (): Promise<Float32Array> => {
    win.fill(0);
    const from = (done - S8_M) * F;
    const lo = Math.max(from, bufStart), hi = Math.min(from + win.length, total);
    if (hi > lo) win.set(buf.subarray(lo - bufStart, hi - bufStart), lo - from);
    return core.stepWindow(win, Math.min(done, S8_L));
  };

  /** Every chunk whose look-ahead (+ margin) has arrived; `flush` also the tail (zeros past the end). */
  const run = async (flush: boolean): Promise<RowBlock[]> => {
    const blocks: RowBlock[] = [];
    for (;;) {
      const full = total >= (done + C + S8_R + S8_M) * F;
      const tailFrames = (tail.round === 'ceil' ? Math.ceil(total / F) : Math.floor(total / F)) - done;
      if (!full && !(flush && tailFrames >= tail.min)) break;
      const lp = await step();
      const K = lp.length / (2 * C);
      const keepSlots = 2 * (full ? C : Math.min(C, tailFrames));
      blocks.push({ lp: lp.slice(0, keepSlots * K), K, start: done * F, decodedSec: (C * F) / AUDIO.sampleRate });
      done += C;
      steps++;
      // keep M frames before the next window
      const keepFrom = Math.max(0, (done - S8_M) * F);
      if (keepFrom > bufStart) {
        buf.dropFront(keepFrom - bufStart);
        bufStart = keepFrom;
      }
      if (!full && tailFrames <= C) break; // flush: decode every tail chunk, not just the first
    }
    return blocks;
  };

  const append = (samples: Float32Array) => {
    buf.append(samples);
    total += samples.length;
  };

  return {
    reset() {
      buf.clear();
      bufStart = total = done = steps = 0;
      core.reset();
    },
    async push(samples) {
      append(samples);
      return run(false);
    },
    flush(more, end) {
      if (more) append(more);
      if (end !== undefined && end < total) total = end;   // the input ends before what was pushed (a VAD segment closes at the VAD's offset)
      return run(true);
    },
    get frames() {
      return done * 2;
    },
    get steps() {
      return steps;
    },
  };
}

/** Naml Tajweed's runner: CtcRunner on the S8 window, each unit expanded into the corpus's characters (expandUnit). */
export type S8PhoneRunner = CtcRunner<S8WindowSource>;

export function s8PhoneRunner(core: S8WindowCore, units: S8PhoneUnits): S8PhoneRunner {
  return new CtcRunner(s8Window(core), { tokens: units.units.map(expandUnit), blank: units.blank });
}
