/**
 * The host on the Rust core (core/ compiled to wasm: `recite_core.wasm`): the same streaming tracker the
 * Flutter / native builds run. The model runner stays here: each feed's decoder batches (tokens, times,
 * frames) go to the core; the letter profile's segment transcripts are made here (SegmentText) and queued in the core with the VAD's events.
 *
 *   const core = await ReciteCore.load(await (await fetch('recite_core.wasm')).arrayBuffer(), corpusJsonText);
 *   const host = new RustReciteHost(core, { runner, units, follower: 'chardp' });
 *
 * One ReciteCore per worker holds the module and the corpus; hosts on it are cheap (a Follow mode switch builds a new one: dispose() the old).
 */
import type { QuranCorpus } from './core/corpus.ts';
import type { ModelRunner, TokenBatch } from './core/models/modelRunner.ts';
import type { VadEvent } from './core/models/vad/vadSegmented.ts';
import { SegmentText } from './core/models/segmentText.ts';
import { nowMs } from './core/clock.ts';
import type { S8PhoneUnits } from './core/units.ts';
import type { PortableWord } from './core/words.ts';
import type { AyahRef, ChardpConfig, FeedResult, FollowerKind, ViterbiCfg } from './hostTypes.ts';

export interface Exports {
  memory: WebAssembly.Memory;
  recite_alloc(n: number): number;
  recite_dealloc(p: number, n: number): void;
  recite_corpus_from_json(p: number, n: number): number;
  recite_corpus_free(c: number): void;
  rw_out_ptr(): number;
  rw_out_len(): number;
  rw_host_new(corpus: number, p: number, n: number): number;
  rw_host_free(h: number): void;
  rw_word_of(corpus: number, surah: number, ayah: number, word: number): number;
  rw_set_page(h: number, p: number, n: number): number;
  rw_search(h: number, global: number): void;
  rw_state(h: number): number;
  rw_cursor(h: number): number;
  rw_reset(h: number, global: number): number;
  rw_set_prayer(h: number, on: number): void;
  rw_track(h: number, p: number, n: number): number;
  rw_feed(h: number, p: number, n: number, lp: number, lpLen: number, k: number, finish: number): number;
  rw_resume(h: number): number;
  // the charDp tracker on its own (./rustCharDp.ts)
  rw_dp_new(corpus: number, p: number, n: number): number;
  rw_dp_free(t: number): void;
  rw_dp_set_page(t: number, first: number, last: number, a0: number, a1: number): void;
  rw_dp_set_anchor(t: number, w: number): void;
  rw_dp_set_search_mode(t: number, on: number): void;
  rw_dp_transcript(t: number, p: number, n: number): number;
  rw_dp_info(t: number): number;
  rw_dp_space(corpus: number, letters: number): number;
  rw_sg_align(q: number, qn: number, r: number, rn: number): number;
}

const enc = new TextEncoder();
const dec = new TextDecoder();

/** The wasm module and the corpus in it, shared by the hosts of one worker. */
export class ReciteCore {
  readonly ex: Exports;
  readonly corpus: number;
  private buf = 0;
  private bufCap = 0;
  private fbuf = 0;
  private fbufCap = 0;

  private constructor(ex: Exports, corpus: number) {
    this.ex = ex;
    this.corpus = corpus;
  }

  /** `module`: recite_core.wasm (bytes or compiled); `corpusJson`: s8_quran.json's text (the same file as the TS QuranCorpus's). */
  static async load(module: BufferSource | WebAssembly.Module, corpusJson: string): Promise<ReciteCore> {
    const inst = module instanceof WebAssembly.Module ? await WebAssembly.instantiate(module, {}) : (await WebAssembly.instantiate(module, {})).instance;
    const ex = inst.exports as unknown as Exports;
    const core = new ReciteCore(ex, 0);
    const [p, n] = core.put(corpusJson);
    const c = ex.recite_corpus_from_json(p, n);
    if (!c) throw new Error('recite_core: the corpus JSON was rejected');
    (core as { corpus: number }).corpus = c;
    return core;
  }

  /** A string into the module's input buffer: [ptr, bytes]. Valid until the next put. */
  put(s: string): [number, number] {
    const b = enc.encode(s);
    if (b.length > this.bufCap) {
      if (this.buf) this.ex.recite_dealloc(this.buf, this.bufCap);
      this.bufCap = Math.max(b.length, 4096);
      this.buf = this.ex.recite_alloc(this.bufCap);
    }
    new Uint8Array(this.ex.memory.buffer, this.buf, b.length).set(b);
    return [this.buf, b.length];
  }

  /** Floats into the module's frame buffer: its ptr. Valid until the next putFloats. */
  putFloats(parts: readonly Float32Array[], total: number): number {
    if (total * 4 > this.fbufCap) {
      if (this.fbuf) this.ex.recite_dealloc(this.fbuf, this.fbufCap);
      this.fbufCap = Math.max(total * 4, 65536);
      this.fbuf = this.ex.recite_alloc(this.fbufCap);
    }
    const v = new Float32Array(this.ex.memory.buffer, this.fbuf, total);
    let o = 0;
    for (const p of parts) { v.set(p, o); o += p.length; }
    return this.fbuf;
  }

  /** The last answer (n bytes of JSON). */
  out(n: number): string {
    return dec.decode(new Uint8Array(this.ex.memory.buffer, this.ex.rw_out_ptr(), n));
  }
}

/** What a session runs on: the runner and its frame units (for follower 'viterbi'). */
export interface RustReciteConfig {
  /** Not needed (the core has its own copy, ReciteCore.load); kept as `corpus` when given, for callers that read it. */
  corpus?: QuranCorpus;
  runner: ModelRunner;
  units?: S8PhoneUnits;
  follower?: FollowerKind;
  space?: 'phonemes' | 'letters';
}

/** Tuning settings; the defaults (all absent) are what the app ships. */
export interface RustReciteTuning {
  /** charDp settings other than the core's defaults. */
  chardp?: Partial<ChardpConfig>;
  /** Phoneme characters of the recent transcript the tracker aligns (default 60). */
  chardpWindow?: number;
  /** Viterbi follower settings other than the core's defaults. */
  viterbi?: Partial<ViterbiCfg>;
  /** Record the tracker's observer events into every result (FeedResult.events). */
  events?: boolean;
}

/** Short names (the host has one implementation). */
export type ReciteConfig = RustReciteConfig;
export type ReciteTuning = RustReciteTuning;

const STATE = ['searching', 'tracking'] as const;
const freed = typeof FinalizationRegistry !== 'undefined' ? new FinalizationRegistry<() => void>((f) => f()) : null;

type Raw = Omit<FeedResult, 'frames' | 'decodeMs'>;

export class RustReciteHost {
  readonly corpus: QuranCorpus | undefined;
  private core: ReciteCore;
  private asr: ModelRunner;
  private h: number;
  private letters: SegmentText | null;

  constructor(core: ReciteCore, c: RustReciteConfig, tuning: RustReciteTuning = {}) {
    this.core = core;
    this.corpus = c.corpus;
    this.asr = c.runner;
    this.letters = c.space === 'letters' ? new SegmentText() : null;
    const cfg = {
      space: c.space ?? 'phonemes',
      ...(c.units ? { units: c.units.units, blank: c.units.blank } : {}),
      follower: c.follower ?? 'chardp',
      ...tuning,
    };
    const [p, n] = core.put(JSON.stringify(cfg));
    this.h = core.ex.rw_host_new(core.corpus, p, n);
    if (!this.h) throw new Error(`recite_core: ${core.out(core.ex.rw_out_len()) || 'host rejected'}`);
    const h = this.h, ex = core.ex;
    freed?.register(this, () => ex.rw_host_free(h), this);
  }

  /** Free the core's host now (a replaced host: HostSlot). The host is unusable after. */
  dispose(): void {
    if (!this.h) return;
    freed?.unregister(this);
    this.core.ex.rw_host_free(this.h);
    this.h = 0;
  }

  setPage(first: AyahRef, last?: AyahRef, around?: [AyahRef, AyahRef], anchor?: PortableWord | null): 'searching' | 'tracking' {
    const [p, n] = this.core.put(JSON.stringify({ first, last, around, anchor }));
    return STATE[this.core.ex.rw_set_page(this.h, p, n)]!;
  }

  search(global = false): void {
    this.core.ex.rw_search(this.h, global ? 1 : 0);
  }

  get state(): 'searching' | 'tracking' {
    return STATE[this.core.ex.rw_state(this.h)]!;
  }

  /** Corpus word of the last cursor reported since reset, -1 = none. */
  get cursor(): number {
    return this.core.ex.rw_cursor(this.h);
  }

  track(at: PortableWord): FeedResult {
    const [p, n] = this.core.put(JSON.stringify(at));
    return this.result(this.core.ex.rw_track(this.h, p, n), 0);
  }

  /** Following an imam in prayer (the Prayer view): Al-Fatiha expected at every rak'ah, the surah resumed after it (char_dp.rs). */
  setPrayer(on: boolean): void {
    this.core.ex.rw_set_prayer(this.h, on ? 1 : 0);
  }

  reset(global = false): 'searching' | 'tracking' {
    this.asr.reset();
    this.letters?.reset();
    return STATE[this.core.ex.rw_reset(this.h, global ? 1 : 0)]!;
  }

  async feed(samples: Float32Array): Promise<FeedResult> {
    const t0 = nowMs();
    return this.apply(await this.asr.decode(samples), t0, false);
  }

  resume(): FeedResult {
    return this.result(this.core.ex.rw_resume(this.h), nowMs());
  }

  async finish(): Promise<FeedResult> {
    const t0 = nowMs();
    return this.apply(await this.asr.finish(), t0, true);
  }

  /** Corpus word index of a portable word (TS core corpusWord: the word clamped to the ayah's last; -1 = no such ayah). */
  wordOf(at: PortableWord): number {
    return this.core.ex.rw_word_of(this.core.corpus, at.surah, at.ayah, at.word);
  }

  private apply(batches: TokenBatch[], t0: number, finish: boolean): FeedResult {
    const parts: Float32Array[] = [];
    let total = 0, K = 0;
    const lpOf = (b: TokenBatch): [number, number] | undefined => {
      if (!b.lp || !b.K) return undefined;
      K = b.K;
      parts.push(b.lp);
      total += b.lp.length;
      return [total - b.lp.length, b.lp.length];
    };
    let req: unknown;
    let vad: VadEvent[] | undefined;
    if (this.letters) {
      const transcripts = this.letters.take(batches).map((t) => [t.text, t.segment]);
      for (const b of batches) lpOf(b);
      vad = this.asr.vadEvents?.slice();
      req = { transcripts, vad: (vad ?? []).map(([k, at]) => [k === 'on', at]), ...(total ? { lp: [0, total] } : {}) };
    } else {
      req = batches.map((b) => ({ syms: b.syms, at: b.at, lp: lpOf(b) }));
    }
    const [p, n] = this.core.put(JSON.stringify(req));
    const lp = total ? this.core.putFloats(parts, total) : 0;
    const u = this.result(this.core.ex.rw_feed(this.h, p, n, lp, total, K, finish ? 1 : 0), t0);
    if (vad?.length) u.vadEvents = vad;
    return u;
  }

  private result(n: number, t0: number): FeedResult {
    const r = JSON.parse(this.core.out(n)) as Raw;
    return { ...r, frames: this.asr.frames, decodeMs: t0 ? nowMs() - t0 : 0 };
  }
}
