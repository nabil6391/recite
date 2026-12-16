/**
 * The Rust core's charDp tracker on its own (native/recite-core char_dp.rs, through recite_core.wasm's rw_dp_* calls): the tracker the
 * host runs, fed transcripts directly, no model. For tests (the owner's lock-on, prayer and follow cases on clean text) and tools.
 *
 *   const core = await ReciteCore.load(wasmBytes, corpusJson);
 *   const t = new RustCharDp(core, { space: 'letters' });
 *   t.setPage(first, last); t.setAnchor(first);
 *   const hit = t.onTranscript('الحمد لله رب العالمين');   // { word, confidence, via } | null
 */
import type { ReciteCore } from './rustHost.ts';
import type { ChardpConfig } from './hostTypes.ts';

export interface CharDpHit {
  /** Corpus word index. */
  word: number;
  confidence: number;
  /** 'local' (around the cursor), 'expanded' (a wider window), 'search' (the whole Quran, or an ayah opening on the page). */
  via: 'local' | 'expanded' | 'search';
}

export interface RustCharDpOptions {
  /** The tracking profile's space (default 'phonemes': the corpus's phoneme spelling; 'letters': its quran-simple words). */
  space?: 'phonemes' | 'letters';
  /** charDp settings other than the core's defaults. */
  config?: Partial<ChardpConfig>;
  /** false: never search the whole Quran by itself (someone else finds the reciter). Default true. */
  search?: boolean;
}

const freed = typeof FinalizationRegistry !== 'undefined' ? new FinalizationRegistry<() => void>((f) => f()) : null;

export class RustCharDp {
  private core: ReciteCore;
  private t: number;

  constructor(core: ReciteCore, opts: RustCharDpOptions = {}) {
    this.core = core;
    const [p, n] = core.put(JSON.stringify({ space: opts.space ?? 'phonemes', chardp: opts.config ?? {}, search: opts.search ?? true }));
    this.t = core.ex.rw_dp_new(core.corpus, p, n);
    if (!this.t) throw new Error('recite_core: rw_dp_new failed');
    const t = this.t, ex = core.ex;
    freed?.register(this, () => ex.rw_dp_free(t), this);
  }

  dispose(): void {
    if (!this.t) return;
    freed?.unregister(this);
    this.core.ex.rw_dp_free(this.t);
    this.t = 0;
  }

  /** The page shown, as its first and last corpus word (and the neighbour pages' ends). */
  setPage(first: number, last: number, around?: [number, number]): void {
    this.core.ex.rw_dp_set_page(this.t, first, last, around ? around[0] : -1, around ? around[1] : -1);
  }

  /** Put the anchor on a word and (re)enter tracking. */
  setAnchor(word: number): void {
    this.core.ex.rw_dp_set_anchor(this.t, word);
  }

  /** true = search the whole Quran from the next transcript on. */
  setSearchMode(enabled = true): void {
    this.core.ex.rw_dp_set_search_mode(this.t, enabled ? 1 : 0);
  }

  /** One transcript (raw text; the space normalises it): the hit, or null. */
  onTranscript(transcript: string): CharDpHit | null {
    const [p, n] = this.core.put(transcript);
    return JSON.parse(this.core.out(this.core.ex.rw_dp_transcript(this.t, p, n))) as CharDpHit | null;
  }

  private info(): { state: 'tracking' | 'searching'; anchor: number; found: number; tentative: { word: number; start: number } | null } {
    return JSON.parse(this.core.out(this.core.ex.rw_dp_info(this.t)));
  }

  get state(): 'tracking' | 'searching' {
    return this.info().state;
  }

  get anchorWord(): number {
    return this.info().anchor;
  }

  /** While finding the place: how many places in the Quran fit what was heard (0 once locked). */
  get found(): number {
    return this.info().found;
  }

  /** Before the first lock (ayahStartTentative): the word the eager ayah-start match reached and its ayah's first word; else null. */
  get tentative(): { word: number; start: number } | null {
    return this.info().tentative;
  }
}

/** The space a tracker of that profile reads: the stream (folded, normalised), each word's first character, the phrases. */
export interface RustCharSpace {
  stream: string;
  wordStart: number[];
  surahOf: number[];
  basmala: string;
  istiadha: string;
  istiadhaCore: string;
  prayer: string[];
}

export function rustCharSpace(core: ReciteCore, space: 'phonemes' | 'letters'): RustCharSpace {
  return JSON.parse(core.out(core.ex.rw_dp_space(core.corpus, space === 'letters' ? 1 : 0))) as RustCharSpace;
}

/** The tracker's semi-global alignment (+2 / -1 / gap 1, the query wholly, the reference's ends free) of two texts as they are. */
export function rustSgAlign(core: ReciteCore, query: string, ref: string): { similarity: number; endRef: number } {
  const [qp, qn] = core.put(query + ref);
  const qBytes = new TextEncoder().encode(query).length;
  return JSON.parse(core.out(core.ex.rw_sg_align(qp, qBytes, qp + qBytes, qn - qBytes)));
}
