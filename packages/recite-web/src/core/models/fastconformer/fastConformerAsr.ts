/**
 * The FastConformer-family engines on the VAD's speech segments: the S8-L10 letter cores (Naml Letters / Letters Plus) and Bayān
 * (Gemma). A port of speech_quran_poc's `NemoAsrProcessor` (lib/convert/asr/nemo_asr_processor.dart + silero_vad.dart; FireRedStreamVad,
 * ../vad, in place of Silero).
 *
 * The letter cores are `letterRunner` (below): CtcRunner (../ctcRunner.ts) over vadSegmented (../vad/vadSegmented.ts) over the S8 window
 * (../s8Window.ts) with the letter tail (a last chunk needs >= 2 whole frames). The VAD cuts speech into segments (at most 30 s; a 0.25 s
 * pause ends one), the window streams inside each one (C = 4 frames + R = 2 look-ahead per call, M = 2 margin frames each side, the caches
 * restart with every segment), greedy CTC per 40 ms slot (blank 37). The step core is ours (S8StepCore: the wasm module, or the WebGPU core
 * after an ONNX front end) or ONNX Runtime's (../onnx.ts onnxS8WindowCore on the head's output, let8 / let10).
 *
 * Bayān (`reader` given): gemmaRunner (below), CtcRunner over vadSegmented over gemmaSource (./gemmaSource.ts): the tower steps once per
 * 0.48 s with its state carried and the reader re-decodes the open segment for each partial; each decode replaces the segment's tokens
 * (TokenBatch.seg.replace). Blank 1024.
 *
 * The app's worker runs `FastConformerAsr.runner` on the host's letter profile (RustReciteHost) (`space: 'letters'`); FastConformerAsr itself sets the
 * model up (sessions, core, warmUp) and its feed / finish give the segment transcripts as FcUpdates (../segmentText.ts SegmentText: a
 * partial = the open segment's text after a feed, when it changed; a final = the closed segment's text, when it differs from the last
 * partial; '▁' -> ' '), with the feed's VAD events: what the pipeline's tapes record (scripts/fastconformer-tape.ts).
 */
import { onnxFrontCore, wasmFrontCore, onnxS8WindowCore, type OrtRuntimeLike, type S8StepCore } from '../onnx.ts';
import type { StreamingVad } from '../vad/vad.ts';
import { vadSegmented, type SegmentedSource, type VadEvent } from '../vad/vadSegmented.ts';
import { FireRedVad } from '../vad/fireRedVad.ts';
import { CtcRunner } from '../ctcRunner.ts';
import { s8Window, S8_C, S8_L, S8_R, type S8Tail, type S8WindowCore } from '../s8Window.ts';
import { ternaryWindowCore } from '../s8WasmRunner.ts';
import type { TernaryFront } from '../ternaryCore.ts';
import { nowMs } from '../../clock.ts';
import { greedyIds, rowArgmax } from '../../numeric.ts';
import type { TokenBatch } from '../modelRunner.ts';
import { pieceText, SegmentText, type SegmentTranscript } from '../segmentText.ts';
import { gemmaSource, GEMMA_BLANK } from './gemmaSource.ts';

export { ctcArgmax } from './gemmaSource.ts';

const SR = 16000;
const FRAME = 1280; // one encoder frame = 80 ms
/** The shortest audio worth transcribing (32 ms, one Silero window as in the Dart original). */
const MIN_CLIP = 512;

/** (left, chunk, right) attention window in encoder frames; chunk + right = latency. */
export interface StreamCtx {
  left: number;
  chunk: number;
  right: number;
}

/** The letter cores' step shape (the app's model.ts FC_STEP_SHAPE; S8-L10, asr-training dcc/runs/s8_l10): 4-frame chunks, the layers of
 * the core, and its letter CTC output (let8 / let10: [2C, K] log-probs, 2 slots of 40 ms per 80 ms frame, blank = `letterBlank`). */
export interface StepShape { chunk?: number; layers?: number; letterOut?: string; letterBlank?: number }

/** The letter cores' tail: a last chunk needs >= 2 whole frames (Naml Tajweed's window: >= 1, rounded up). */
export const LETTER_TAIL: S8Tail = { min: 2, round: 'floor' };

/** tokens.txt ("<piece> <id>" per line) as the token of each id. */
export function parseTokens(text: string): string[] {
  const vocab: string[] = [];
  for (const line of text.split('\n')) {
    const sp = line.lastIndexOf(' ');
    if (sp > 0) vocab[Number(line.slice(sp + 1))] = line.slice(0, sp);
  }
  return vocab;
}

/** A letter core on the VAD's segments as a ModelRunner: tokens are the vocab's pieces ('▁' kept), one batch per segment piece (TokenBatch.seg). */
export function letterRunner(core: S8WindowCore, vad: StreamingVad, vocab: readonly string[], blank: number): CtcRunner<SegmentedSource> {
  return new CtcRunner(vadSegmented(s8Window(core, LETTER_TAIL), vad), { tokens: vocab, blank });
}

/** Bayān on the VAD's segments as a ModelRunner: each batch's tokens replace the segment's so far (seg.replace), the character tokens as given. */
export function gemmaRunner(src: ReturnType<typeof gemmaSource>, vad: StreamingVad, vocab: readonly string[]): CtcRunner<SegmentedSource> {
  return new CtcRunner(vadSegmented(src, vad), { tokens: vocab, blank: GEMMA_BLANK });
}

/** A segment transcript (../segmentText.ts): conf = the mean probability of the decode's non-blank frames (Bayān; low on music, adhan, noise), 0 for the letter cores. */
export type FcTranscript = SegmentTranscript;

/** A segment boundary the VAD decided in this feed (../vad/vadSegmented.ts VadEvent). */
export type FcVadEvent = VadEvent;

export interface FcUpdate {
  transcripts: FcTranscript[];
  /** The VAD in use, and the segment boundaries it decided in this feed. */
  vad?: string;
  vadEvents?: FcVadEvent[];
  /** Audio seconds decoded and decode wall time, for RTF. */
  decodedSec: number;
  decodeMs: number;
  speech: boolean;
}

export class FastConformerAsr {
  private vad: StreamingVad;
  private vocab: string[];
  private blank: number;
  /** The streaming window (the step core's, or Gemma's). */
  private stream: StreamCtx;
  /** The model: a letter core (its window core) or Gemma's source; the runner on the VAD's segments. */
  private model: { core: S8WindowCore } | { gemma: ReturnType<typeof gemmaSource> };
  /** The runner on the VAD's segments (the host runs it directly; feed / finish view its batches as FcUpdates). */
  readonly runner: CtcRunner<SegmentedSource>;
  private text = new SegmentText();

  private constructor(vad: StreamingVad, vocab: string[], blank: number, stream: StreamCtx, model: FastConformerAsr['model'], runner: CtcRunner<SegmentedSource>) {
    this.vad = vad;
    this.vocab = vocab;
    this.blank = blank;
    this.stream = stream;
    this.model = model;
    this.runner = runner;
  }

  static async create(opts: {
    /** ONNX Runtime; not needed (not even loaded) for `cpu` with its own front end: the VAD is our wasm module too. */
    ort?: OrtRuntimeLike;
    /** The model file: the letter core graph (with `front`) or Gemma's tower step graph (with `reader`); with `cpu`: unused, may be omitted. */
    model?: Uint8Array;
    /** The letter core on our wasm module (../ternaryCore.ts TernaryCore, with its front end) or our WebGPU core (../fastConformerWebGpuCore.ts,
     * with `wasmFront`, else the ORT `front` on wasm) instead of ORT `front` + `model`; needs `stepShape`. */
    cpu?: S8StepCore;
    /** Our wasm front end (../ternaryCore.ts TernaryFront) for a `cpu` core without one (the WebGPU core): then no ONNX Runtime. */
    wasmFront?: TernaryFront;
    /** The VAD (catalog 'firered-vad'): FireRedStreamVad's module (fireRedVadModuleFile(): firered_vad_relaxed.wasm / firered_vad_simd.wasm) and weights
     * (fireredvad_stream_tern.bin by default, the app's fp16 build fireredvad_stream_fp16.bin); see ../vad/fireRedVad.ts. Or a StreamingVad of the caller's. */
    vad: { module: Uint8Array; weights: Uint8Array } | StreamingVad;
    /** tokens.txt: "<piece> <id>" per line. */
    tokens: string;
    /** Providers for the model, in order of preference (default wasm). The VAD runs in its own wasm module (fireRedVad.ts). */
    executionProviders?: string[];
    /** Front-end graph of the letter core (`model` is then its core graph, with the cache inputs). */
    front?: Uint8Array;
    /** Left context of the letter core (frames): 70, the S8 window's. */
    stepLeft?: number;
    /** Look-ahead frames of the letter core: 2, the S8 window's. */
    stepRight?: number;
    /** Reader graph of the Gemma step model (`model` is then the tower step graph). */
    reader?: Uint8Array;
    /** The letter core's shape (the app's model.ts FC_STEP_SHAPE). */
    stepShape?: StepShape;
  }): Promise<FastConformerAsr> {
    // One after the other: the WebGPU build of the runtime throws on two concurrent first-time initialisations.
    const eps = opts.executionProviders ?? ['wasm'];
    const vadOf = async () => ('process' in opts.vad ? opts.vad : FireRedVad.create(opts.vad.module, opts.vad.weights));
    const vocab = parseTokens(opts.tokens);
    if (opts.cpu || opts.front) {
      const sh = opts.stepShape;
      if (!sh?.letterOut || sh.letterBlank === undefined || !sh.layers) throw new Error('FastConformerAsr: a step core needs its letter step shape (the BPE step cores were removed)');
      if ((sh.chunk ?? S8_C) !== S8_C || (opts.stepLeft ?? S8_L) !== S8_L || (opts.stepRight ?? S8_R) !== S8_R) throw new Error('FastConformerAsr: the letter cores run the S8 window (C 4, L 70, R 2)');
      let core: S8WindowCore;
      if (opts.cpu) {
        if (opts.cpu.hasFront && 'stepWav' in opts.cpu) core = ternaryWindowCore(opts.cpu);
        else if (opts.wasmFront) core = wasmFrontCore(opts.wasmFront, opts.cpu);
        else {
          if (!opts.front) throw new Error('FastConformerAsr: the core has no front end and no ORT front end was given');
          if (!opts.ort) throw new Error('FastConformerAsr: the core has no front end and no ONNX Runtime was given');
          core = onnxFrontCore(opts.ort, await opts.ort.InferenceSession.create(opts.front, { executionProviders: ['wasm'] }), opts.cpu);
        }
      } else {
        if (!opts.model || !opts.ort) throw new Error('FastConformerAsr: no model or no ONNX Runtime');
        // Step core on WebGPU: the three caches stay on the GPU between calls (the log-probs come back to the CPU).
        const gpuState = eps[0] === 'webgpu';
        const model = await opts.ort.InferenceSession.create(opts.model, {
          executionProviders: eps,
          ...(gpuState ? { preferredOutputLocation: { ids: 'cpu', k_out: 'gpu-buffer', v_out: 'gpu-buffer', conv_out: 'gpu-buffer', [sh.letterOut]: 'cpu' } } : {}),
        });
        const fe = await opts.ort.InferenceSession.create(opts.front!, { executionProviders: eps });
        core = onnxS8WindowCore(opts.ort, fe, model, sh.layers, sh.letterOut);
      }
      const vad = await vadOf();
      return new FastConformerAsr(vad, vocab, sh.letterBlank, { left: S8_L, chunk: S8_C, right: 2 + S8_R }, { core }, letterRunner(core, vad, vocab, sh.letterBlank));
    }
    if (!opts.model || !opts.ort || !opts.reader) throw new Error('FastConformerAsr: give `front` / `cpu` (a letter core) or `reader` (Gemma)');
    const ort = opts.ort;
    const model = await ort.InferenceSession.create(opts.model, {
      executionProviders: eps,
      // Gemma tower step on WebGPU: its two caches stay on the GPU (the states come back for the reader).
      ...(eps[0] === 'webgpu' ? { preferredOutputLocation: { states: 'cpu', att_out: 'gpu-buffer', conv_out: 'gpu-buffer' } } : {}),
    });
    const reader = await ort.InferenceSession.create(opts.reader, { executionProviders: eps });
    const vad = await vadOf();
    const gemma = gemmaSource(ort, model, reader);
    // Gemma: chunk 6 x 80 ms = one 0.48 s tower step per feed
    return new FastConformerAsr(vad, vocab, GEMMA_BLANK, { left: 0, chunk: 6, right: 0 }, { gemma }, gemmaRunner(gemma, vad, vocab));
  }

  /** The VAD in use (detector + weights), for logs and recordings. */
  get vadName(): string {
    return this.vad.name;
  }

  /** The streaming window. */
  get streamCtx(): StreamCtx {
    return this.stream;
  }

  /**
   * Audio per feed that suits this ASR: one 80 ms frame, so each chunk (plus its look-ahead margin) is
   * decoded as soon as its audio is in. Feeds of a whole chunk left every chunk waiting most of a feed (its margin
   * spills past the feed boundary): ~0.3 s of lag. Streaming steps only when a full chunk is in, so small feeds cost VAD only.
   */
  get feedSamples(): number {
    return FRAME;
  }

  /** Run the model on silence: compiles GPU programs and throws if the provider cannot run it. Returns the best of 4 timings for 5 s of audio (diagnostic). */
  async warmUp(): Promise<number> {
    await this.transcribe(new Float32Array(SR));
    await this.transcribe(new Float32Array(5 * SR));   // first call at a new length can include one-off GPU compilation
    const ms: number[] = [];
    for (let i = 0; i < 4; i++) {
      const t0 = nowMs();
      await this.transcribe(new Float32Array(5 * SR));
      ms.push(nowMs() - t0);
    }
    return Math.min(...ms);
  }

  reset(): void {
    this.text.reset();
    this.runner.reset();
  }

  async feed(samples: Float32Array): Promise<FcUpdate> {
    return this.update(await this.runner.decode(samples));
  }

  /** End of audio: close the open segment. */
  async finish(): Promise<FcUpdate> {
    return this.update(await this.runner.finish());
  }

  /** The runner's batches as transcripts (./segmentText.ts SegmentText), with the call's VAD events, decoded seconds and model time. */
  private update(batches: TokenBatch[]): FcUpdate {
    const r = this.runner, c = r.src.call;
    return { transcripts: this.text.take(batches), decodedSec: c.decodedSec, decodeMs: c.decodeMs, speech: r.src.speech, vad: this.vad.name, vadEvents: c.events };
  }

  /** Decode a clip directly, no VAD (offline transcription, warmUp). Call it between segments: it uses and then clears the caches. */
  async transcribe(audio: Float32Array): Promise<string> {
    if (audio.length < MIN_CLIP) return '';
    if ('gemma' in this.model) return ctcText((await this.model.gemma.transcribe(audio)).ids, this.vocab, this.blank);
    const w = s8Window(this.model.core, { min: 1, round: 'floor' });
    w.reset();
    const ids: number[] = [];
    for (const b of [...(await w.push(audio)), ...(await w.flush())]) for (let o = 0; o < b.lp!.length; o += b.K!) ids.push(rowArgmax(b.lp!, o, b.K!));
    w.reset();
    return ctcText(ids, this.vocab, this.blank);
  }
}

/** Greedy CTC: merge repeats, drop blanks, SentencePiece '▁' → spaces. */
export function ctcText(ids: number[], vocab: string[], blank = GEMMA_BLANK): string {
  let text = '';
  greedyIds(ids, blank, -1, (id) => { text += vocab[id] ?? ''; });
  return pieceText(text).trim();
}
