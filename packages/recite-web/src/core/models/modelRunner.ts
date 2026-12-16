/**
 * The speech-model half of the tracker: audio in, the model's frames out. The host (../../rustHost.ts RustReciteHost) calls it once
 * per feed; see PORTING.md "ModelRunner contract" for the exact numbers (16 kHz mono float PCM, 1280-sample feeds, 25 Hz frames).
 */
import type { SegInfo } from './ctcRunner.ts';
import type { VadEvent } from './vad/vadSegmented.ts';

/** One decoder output: the greedy CTC tokens and when each was heard, plus (S8 engines) every decoded frame's log-probs. */
export interface TokenBatch {
  /** Tokens (a unit expanded into the corpus's characters, see expandUnit), in order. */
  syms: string[];
  /** When each token was heard: seconds since reset, rounded to 0.01 (round2(slot * AUDIO.frameSec)). */
  at: number[];
  /** Every decoded frame's log-probs, frames x K, row-major (float32). Absent when the batch decoded no frame. */
  lp?: Float32Array;
  /** Units per frame (K, blank included). */
  K?: number;
  /** The speech segment these tokens belong to (VAD-segmented runners: the letter engines, Bayān); absent = one stream. */
  seg?: SegInfo;
}

/** audio in, frames out. `decode` and `finish` return one batch per decoder run (the S8 runner: always one). */
export interface ModelRunner {
  /** Start a new recitation: forget all audio and the model's caches. */
  reset(): void;
  /** Feed 16 kHz mono samples (the app feeds 1280 = 80 ms at a time). Returns what the new audio let the model decode. */
  decode(samples: Float32Array): Promise<TokenBatch[]>;
  /** End of input: decode the tail (zeros past the end). */
  finish(): Promise<TokenBatch[]>;
  /** Model frames (40 ms slots) decoded since reset. */
  readonly frames: number;
  /** VAD-segmented runners: the segment boundaries the VAD decided in the last call. */
  readonly vadEvents?: readonly VadEvent[];
}
