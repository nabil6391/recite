/** The audio contract every model runner shares: 16 kHz mono float PCM, fed 80 ms at a time, 25 Hz output frames (40 ms). */
export const AUDIO = Object.freeze({
  /** Samples per second. */
  sampleRate: 16000,
  /** Samples per feed (80 ms = one S8 encoder frame). */
  feedSamples: 1280,
  /** Seconds per output frame (one CTC slot of the S8 heads). */
  frameSec: 0.04,
  /** Samples per output frame (frameSec x sampleRate). */
  frameSamples: 640,
});
