/**
 * Bayān (EmbeddingGemma 4-layer tower, character CTC; asr-training egemma-ar/export/export_stream.py) as a revising RowSource for
 * vadSegmented (../vad/vadSegmented.ts): it gets one speech segment's audio at a time (reset between segments).
 *
 * The tower is causal (chunked local attention, causal conv), so it runs once per 12 frames (0.48 s) on 9,920 samples (1,440 before, 7,680
 * new, 800 after = 50 ms look-ahead) with its attention / conv state carried. The reader (trained with full context) is re-run on the open
 * segment's cached tower frames, so a partial costs the small reader, not the tower:
 *  - after a push that stepped the tower: the reader on the last 48 frames only; their first 24 are context, earlier frames keep the ids of
 *    the last read that covered them. The block carries every frame's id so far (`ids`) with `seg.replace`: the segment's text is revised;
 *  - at the flush: the tower steps to the segment's exact end and the reader reads all of it (equal to the whole-segment decode), again with
 *    `seg.replace`; with fewer than 2 frames nothing.
 * `seg.conf`: the mean probability of the read's non-blank frames. Tower frames are 40 ms (4 mel frames). ONNX Runtime only (web / node).
 */
import type { OrtRuntimeLike, OrtSessionLike, OrtTensorLike } from '../onnx.ts';
import type { RowBlock, RowSource } from '../ctcRunner.ts';
import { AUDIO } from '../../audio.ts';
import { rowArgmax } from '../../numeric.ts';
import { FloatBuf } from '../floatBuf.ts';

/** Gemma's blank (the token list's id 1024). */
export const GEMMA_BLANK = 1024;
const GSTEP = { C: 12, NEW: 7680, BEFORE: 1440, AFTER: 800, layers: 4, H: 1024, conv: 4, att: 12, readWin: 48, readCtx: 24 };

/** Per-frame argmax of CTC log-probs [frames × V], and the mean probability of the non-blank frames (0 if all blank). */
export function ctcArgmax(d: Float32Array, frames: number, V: number, blank = GEMMA_BLANK): { ids: number[]; conf: number } {
  const ids: number[] = [];
  let sum = 0;
  let voiced = 0;
  for (let t = 0; t < frames; t++) {
    const best = rowArgmax(d, t * V, V);
    ids.push(best);
    if (best !== blank) {
      sum += Math.exp(d[t * V + best]);
      voiced++;
    }
  }
  return { ids, conf: voiced ? sum / voiced : 0 };
}

const gemmaFrames = (samples: number): { nMel: number; frames: number } => {
  const nMel = Math.floor((samples + 160 - 321) / 160) + 1;
  return { nMel, frames: Math.ceil(nMel / 4) };
};

/** The tower step graph (`model`) and the reader on ONNX Runtime. `transcribe`: a whole clip, one reader pass (warm-up); call it between segments. */
export function gemmaSource(ort: OrtRuntimeLike, model: OrtSessionLike, reader: OrtSessionLike): RowSource & { transcribe(audio: Float32Array): Promise<{ ids: number[]; conf: number }> } {
  const T = ort.Tensor;
  const { layers, H } = GSTEP;
  /** Fresh caches; the GPU buffers of the current ones are freed unless `keep` (transcribe restores them afterwards). */
  const zero = (keep = false): { att: OrtTensorLike; conv: OrtTensorLike } => {
    if (g && !keep) for (const t of [g.att, g.conv]) if (t.location !== 'cpu') t.dispose!();
    return { att: new T('float32', new Float32Array(layers * GSTEP.att * H), [layers, GSTEP.att, H]), conv: new T('float32', new Float32Array(layers * GSTEP.conv * H), [layers, GSTEP.conv, H]) };
  };
  /** The caches, the steps done in the segment and their tower states ([layers+1, C, H] each), the partial ids per tower frame. */
  let g: { att: OrtTensorLike; conv: OrtTensorLike; k: number; states: Float32Array[]; ids: number[] } | null = null;
  g = { ...zero(), k: 0, states: [], ids: [] };
  const buf = new FloatBuf(16384);

  /** Tower step k of the segment `audio`; nMel = the segment's mel frame count at its end, else huge. */
  const step = async (audio: Float32Array, nMel: number): Promise<void> => {
    const s = g!;
    const win = new Float32Array(GSTEP.BEFORE + GSTEP.NEW + GSTEP.AFTER);
    const from = s.k * GSTEP.NEW - GSTEP.BEFORE;
    const lo = Math.max(0, from), hi = Math.min(audio.length, from + win.length);
    if (hi > lo) win.set(audio.subarray(lo, hi), lo - from);
    const r = await model.run({
      wav: new T('float32', win, [win.length]), k: new T('int64', BigInt64Array.of(BigInt(s.k)), []), att: s.att, conv: s.conv,
      n_mel: new T('int64', BigInt64Array.of(BigInt(nMel)), []),
      // graphs with a 'filled' input: how many cached frames are valid (all after the segment's first step, none at it)
      ...((model.inputNames ?? []).includes('filled') ? { filled: new T('int64', BigInt64Array.of(BigInt(s.k ? GSTEP.att : 0)), []) } : {}),
    });
    for (const t of [s.att, s.conv]) if (t.location !== 'cpu') t.dispose!();
    s.att = r.att_out; s.conv = r.conv_out;
    s.states.push((r.states.data as Float32Array).slice());
    s.k++;
  };

  /** Reader over cached tower frames [from, to) -> argmax ids. */
  const read = async (to: number, from = 0): Promise<{ ids: number[]; conf: number }> => {
    const s = g!, C = GSTEP.C;
    const L = layers + 1, n = to - from;
    const x = new Float32Array(L * n * H);
    for (let t = from; t < to; ) {
      const b = Math.floor(t / C), o = t - b * C, len = Math.min(C - o, to - t);
      for (let l = 0; l < L; l++) x.set(s.states[b].subarray((l * C + o) * H, (l * C + o + len) * H), (l * n + t - from) * H);
      t += len;
    }
    const r = await reader.run({ states: new T('float32', x, [L, n, H]) });
    return ctcArgmax(r.log_probs.data as Float32Array, n, r.log_probs.dims![2]);
  };

  const block = (ids: number[], conf: number, before: number): RowBlock => ({ ids, start: 0, seg: { id: 0, replace: true, conf }, decodedSec: ((g!.k - before) * GSTEP.NEW) / AUDIO.sampleRate });

  return {
    reset() {
      Object.assign(g!, zero(), { k: 0, states: [], ids: [] });
      buf.clear();
    },
    /** One tower step per full 0.48 s (+ 50 ms look-ahead), then the reader on the last frames. */
    async push(samples) {
      buf.append(samples);
      const s = g!, before = s.k;
      const view = buf.subarray();
      while (buf.length >= (s.k + 1) * GSTEP.NEW + GSTEP.AFTER) await step(view, 1e9);
      if (s.k === before) return [];
      // Partial: the reader on the last readWin frames only; its first readCtx frames are context, earlier frames keep their ids.
      const T = s.k * GSTEP.C, from = Math.max(0, T - GSTEP.readWin);
      const { ids, conf } = await read(T, from);
      const keep = from ? from + GSTEP.readCtx : 0;
      s.ids = [...s.ids.slice(0, keep), ...ids.slice(keep - from)];
      return [block(s.ids.slice(), conf, before)];
    },
    /** The tail exactly: the tower to the segment's end, the reader on all of it. */
    async flush(more, end) {
      if (more) buf.append(more);
      const seg = buf.subarray(0, end !== undefined && end < buf.length ? end : buf.length);
      const s = g!, before = s.k;
      const { nMel, frames } = gemmaFrames(seg.length);
      if (frames < 2) return [];
      while (s.k * GSTEP.C < frames) await step(seg, nMel);
      const { ids, conf } = await read(frames);
      return [block(ids, conf, before)];
    },
    get frames() {
      return 0;
    },
    async transcribe(audio) {
      const s = g!;
      const saved = { k: s.k, states: s.states, att: s.att, conv: s.conv };
      Object.assign(s, zero(true), { k: 0, states: [] });
      const { nMel, frames } = gemmaFrames(audio.length);
      let res = { ids: [] as number[], conf: 0 };
      if (frames >= 1) {
        while (s.k * GSTEP.C < frames) await step(audio, nMel);
        res = await read(frames);
      }
      for (const t of [s.att, s.conv]) if (t.location !== 'cpu') t.dispose!();
      Object.assign(s, saved);
      return res;
    },
  };
}
