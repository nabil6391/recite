/**
 * The model layer's VAD interface: a streaming voice-activity detector (StreamingVad) and its segmenter (vadStep). A VAD is a catalog
 * model like any other (outputs.vad; VAD_NEEDS): vadSegmented (./vadSegmented.ts: the letter engines, Bayān) cuts their input
 * with it, and any other use case can take it. The one detector is FireRedStreamVad (./fireRedVad.ts, catalog 'firered-vad'; it replaced
 * Silero VAD, 2026-11-20): it scores fixed windows of the stream, `vadStep` turns the scores into speech segments with the detector's thresholds.
 */
import type { Requirement } from '../types.ts';

/** A use case that needs a VAD (speech / pause per window): modelsFor(VAD_NEEDS). */
export const VAD_NEEDS: Requirement = { anyOf: [{ vad: {} }] };

/** How the segmenter reads the scores: speech when p >= speechThreshold, silence when p < silenceThreshold (between: neither count moves). */
export interface VadSegParams {
  speechThreshold: number;
  silenceThreshold: number;
  /** Consecutive speech windows that open a segment. */
  minSpeechWindows: number;
}

export interface StreamingVad {
  /** Detector and weights, for logs and session recordings. */
  readonly name: string;
  /** Samples (16 kHz) per score. */
  readonly window: number;
  readonly seg: VadSegParams;
  /** Scores for consecutive windows of the stream: `samples.length` is a multiple of `window`, one score per window, in order. */
  process(samples: Float32Array): Promise<ArrayLike<number>>;
  /** A new stream. */
  reset(): void;
}

/** Segmenter counters (vadSegmented keeps one per stream). */
export interface VadCounts {
  speechWins: number;
  silenceWins: number;
}

/**
 * One window's score through the segmenter: 'start' when `minSpeechWindows` speech windows in a row are seen outside a segment, 'end'
 * when `minSilenceWindows` silence windows in a row are seen inside one (the caller resets the counters when it closes the segment).
 * With equal thresholds this is FireRed's StreamVadPostprocessor (consecutive frames over the threshold; test/fireRedVad.test.ts).
 */
export function vadStep(c: VadCounts, prob: number, p: VadSegParams, minSilenceWindows: number, inSpeech: boolean): 'start' | 'end' | null {
  if (prob >= p.speechThreshold) {
    c.speechWins++;
    c.silenceWins = 0;
  } else if (prob < p.silenceThreshold) {
    c.silenceWins++;
    c.speechWins = 0;
  }
  if (!inSpeech && c.speechWins >= p.minSpeechWindows) {
    c.silenceWins = 0;
    return 'start';
  }
  if (inSpeech && c.silenceWins >= minSilenceWindows) return 'end';
  return null;
}
