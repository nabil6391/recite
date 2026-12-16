/**
 * VAD segmentation around a RowSource (../ctcRunner.ts): the letter cores (Naml Letters / Letters Plus, s8Window with the letter tail)
 * and Bayān decode speech only. A port of speech_quran_poc's segmenter (lib/convert/asr/nemo_asr_processor.dart + silero_vad.dart; Silero
 * there, FireRedStreamVad here, ./fireRedVad.ts).
 *
 * The VAD scores every whole window of the stream; `vadStep` opens a segment after its minimum speech windows (the segment starts
 * `paddingSec` before them) and closes it after `minSilenceSec` of silence or at `maxSec`. Inside a segment the inner source gets the
 * segment's audio only: all of it so far after each push, the rest with its flush, ending at the VAD's offset; it is reset when the segment
 * closes (the caches restart with every segment). Its blocks come out offset to the stream (`start` = samples since reset) and tagged with
 * the segment (`seg.id`); the close adds a block `seg.final` with the segment's seconds (no rows of its own).
 *
 * `frames` counts the kept rows (speech only). `call` describes the last push / flush: the VAD's segment boundaries ('on' at the first speech
 * window, before the padding; 'off' at the first window of the closing pause, or where an over-long segment was cut; audio seconds since
 * reset), the audio seconds the model decoded (the inner blocks' decodedSec, summed in order) and the model's wall time.
 */
import type { RowBlock, RowSource } from '../ctcRunner.ts';
import { vadStep, type StreamingVad, type VadCounts } from './vad.ts';
import { AUDIO } from '../../audio.ts';
import { nowMs } from '../../clock.ts';
import { FloatBuf } from '../floatBuf.ts';

/** A segment boundary: 'on' / 'off' and when, audio seconds since reset (rounded to 1 ms). */
export type VadEvent = [kind: 'on' | 'off', at: number];

export interface VadSegOpts {
  /** A pause this long ends a segment (default 0.25 s). */
  minSilenceSec: number;
  /** Longest segment (default 30 s). */
  maxSec: number;
  /** Audio kept before the first speech window (default 0.4 s). */
  paddingSec: number;
}

const VAD_SEG: VadSegOpts = { minSilenceSec: 0.25, maxSec: 30, paddingSec: 0.4 };

export interface SegmentedSource extends RowSource {
  /** Inside a segment. */
  readonly speech: boolean;
  /** The open segment's id (or the next one's): 0, 1, ... since reset. */
  readonly segment: number;
  /** The last push / flush (see the header). */
  readonly call: { events: VadEvent[]; decodedSec: number; decodeMs: number };
}

export function vadSegmented(inner: RowSource, vad: StreamingVad, o: Partial<VadSegOpts> = {}): SegmentedSource {
  const SR = AUDIO.sampleRate, W = vad.window;
  const opt = { ...VAD_SEG, ...o };
  const maxSamples = opt.maxSec * SR, padding = opt.paddingSec * SR;
  const minSilenceWins = Math.ceil((opt.minSilenceSec * SR) / W);
  const buf = new FloatBuf(4096);
  /** Samples dropped from the front of `buf` (the stream clock), the VAD's position in `buf`, and how far the inner source has the segment. */
  let dropped = 0, vadOffset = 0, fedTo = 0;
  let speech = false, speechStart = 0, segment = 0, frames = 0;
  const vc: VadCounts = { speechWins: 0, silenceWins: 0 };
  let call = { events: [] as VadEvent[], decodedSec: 0, decodeMs: 0 };

  const event = (kind: 'on' | 'off', at: number) => call.events.push([kind, Math.round(((dropped + at) / SR) * 1000) / 1000]);

  /** The inner source's blocks, on the stream's clock and tagged with the open segment. */
  const take = (bs: RowBlock[], out: RowBlock[]) => {
    for (const b of bs) {
      if (b.lp) frames += b.lp.length / b.K!;
      if (b.decodedSec !== undefined) call.decodedSec += b.decodedSec;
      out.push({ ...b, start: dropped + speechStart + b.start, seg: { ...b.seg, id: segment } });
    }
  };
  const feedInner = async (to: number, out: RowBlock[]) => {
    const t0 = nowMs();
    const bs = await inner.push(buf.subarray(fedTo, to));
    fedTo = to;
    call.decodeMs += nowMs() - t0;
    take(bs, out);
  };

  const endSegmentState = () => {
    speech = false;
    vc.speechWins = vc.silenceWins = 0;
    speechStart = 0;
    inner.reset();
  };

  /** Keep only what the VAD has not looked at, plus the start padding. */
  const dropConsumed = () => {
    const keepFrom = Math.max(0, vadOffset - padding - vad.seg.minSpeechWindows * W);
    if (keepFrom === 0) return;
    buf.dropFront(keepFrom);
    dropped += keepFrom;
    vadOffset -= keepFrom;
  };

  /** Close the open segment: the rest of its audio (up to the VAD's offset), the tail, the close. */
  const finalize = async (out: RowBlock[]) => {
    const end = Math.min(vadOffset, buf.length);
    const t0 = nowMs();
    // the segment's last audio, or (finish: the inner source has the VAD's last partial window too) where it ends
    const bs = await inner.flush(end > fedTo ? buf.subarray(fedTo, end).slice() : undefined, end - speechStart);
    fedTo = Math.max(fedTo, end);
    call.decodeMs += nowMs() - t0;
    take(bs, out);
    out.push({ start: dropped + end, seg: { id: segment, final: true, sec: (end - speechStart) / SR } });
    segment++;
    endSegmentState();
    dropConsumed();
  };

  const update = (prob: number): 'start' | 'end' | null => {
    const ev = vadStep(vc, prob, vad.seg, minSilenceWins, speech);
    if (ev === 'start') {
      speech = true;
      speechStart = Math.max(0, vadOffset - vc.speechWins * W - padding);
      fedTo = speechStart;
      event('on', vadOffset - vc.speechWins * W);
      return 'start';
    }
    if (speech) {
      if (vadOffset - speechStart >= maxSamples) {
        event('off', vadOffset);
        return 'end';
      }
      if (ev === 'end') {
        event('off', vadOffset - vc.silenceWins * W);
        return 'end';
      }
    }
    return null;
  };

  return {
    reset() {
      vad.reset();
      buf.clear();
      dropped = vadOffset = fedTo = 0;
      endSegmentState();
      segment = frames = 0;
    },
    async push(samples) {
      call = { events: [], decodedSec: 0, decodeMs: 0 };
      const out: RowBlock[] = [];
      buf.append(samples);
      // every complete VAD window in one call (FireRed: one model call per feed), then the segmenter window by window
      const probs = await vad.process(buf.subarray(vadOffset, vadOffset + Math.floor((buf.length - vadOffset) / W) * W));
      for (let i = 0; i < probs.length; i++) {
        vadOffset += W;
        if (update(probs[i]) === 'end') await finalize(out);
      }
      if (speech) await feedInner(buf.length, out);
      else dropConsumed();
      return out;
    },
    async flush() {
      call = { events: [], decodedSec: 0, decodeMs: 0 };
      const out: RowBlock[] = [];
      if (speech) {
        event('off', vadOffset);
        await finalize(out);
      }
      return out;
    },
    get frames() {
      return frames;
    },
    get speech() {
      return speech;
    },
    get segment() {
      return segment;
    },
    get call() {
      return call;
    },
  };
}
