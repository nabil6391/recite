/**
 * What the host (RustReciteHost: the tracker of core/ in recite_core.wasm on the web) takes and
 * returns. The tracker itself lives in the Rust core (core/src: char_dp.rs, tracker.rs, viterbi.rs, host.rs).
 */
import type { VadEvent } from './core/models/vad/vadSegmented.ts';
import type { PortableWord } from './core/words.ts';

export interface AyahRef {
  surah: number;
  ayah: number;
}

/** 'chardp' (default): charDp alone; 'viterbi': charDp finds the place, the Viterbi follower follows the frames (the app's "Follow mode"
 * setting); with `space: 'letters'` on the letter head's frames (experimental; Bayān has none). Models: TRACKER_VITERBI_NEEDS. */
export type FollowerKind = 'chardp' | 'viterbi';

/**
 * charDp settings (the Rust core's char_dp.rs ChardpConfig; its defaults are ChardpConfig::default and are what the app ships). Tuning
 * passes a Partial of this (the pipeline's CHARDP_OVERRIDE); the core reads the keys it knows (web.rs chardp_cfg).
 */
export interface ChardpConfig {
  aheadWords: number; backWords: number; spillWords: number; acceptScore: number; searchScore: number; clearMargin: number;
  strongScore: number; entryPageScore: number; minWords: number; shortWords: number; searchWords: number; largeJumpWords: number;
  missesToWiden: number; missesToSearch: number; confirmations: number; backPenalty: number; forwardSlackWords: number;
  forwardPenalty: number; ayahStartWords: number; ayahStartScore: number; recheckWords: number; recheckMisses: number;
  ayahStartEager: boolean; ayahStartTentative: boolean; commonOpenings: number; commonWords: number; eagerWords: number;
  eagerMinWords: number; eagerScore: number; eagerMargin: number;
  /** Following an imam in prayer (the Prayer view): Al-Fatiha expected at every rak'ah, the surah resumed after it (char_dp.rs). */
  prayer: boolean;
}

/** Viterbi follower settings (viterbi.rs ViterbiCfg; defaults ViterbiCfg::default). */
export interface ViterbiCfg {
  /** Frames (40 ms) the best path must stay behind the cursor before the cursor moves back (repeats); forward moves are immediate. */
  backHold: number;
  window: number;
  backWords: number;
  skip: number;
  jump: number;
  garb: number;
  garbEnter: number;
}

/** What the tracker reports on every feed. */
export interface TrackerUpdate {
  /** Latest cursor, if it moved during this feed. */
  cursor: PortableWord | null;
  /** The tracker (re)acquired a position by searching the whole Quran. */
  located: boolean;
  state: 'searching' | 'tracking';
  /** Tail of the phoneme transcript, for display. */
  transcript: string;
  /** Model frames decoded so far (25 Hz). */
  frames: number;
  decodeMs: number;
  /** Backend that ran the model (set by the worker on feed replies). */
  ep?: string;
  /**
   * Before the first lock, with ChardpConfig.ayahStartTentative: where the eager ayah-start match is (`at`, the word reached; `from`,
   * its ayah's first word), to show lightly; null when there is none (or once locked). Not a cursor: tracking is unchanged.
   */
  candidate?: { at: PortableWord; from: PortableWord } | null;
  /** While finding the place (before the first lock, or searching): how many places in the Quran fit what was heard, for an "N found"
   *  line (owner 2026-12-10); 0 once locked. */
  found?: number;
  /** Letters: more tracker inputs of this feed are waiting (call resume()); the needle the cursor came from ('' = a basmala). */
  pending?: boolean;
  needle?: string;
  /** Letters: the open segment (id, text) and the VAD's segment boundaries of this feed. */
  segment?: { id: number; text: string };
  vadEvents?: VadEvent[];
}

/** What one feed (or finish, or track) gives back. */
export interface FeedResult extends TrackerUpdate {
  /** Corpus word index of the latest cursor (this call's or an earlier one's); -1 = none yet (since reset). */
  cursorWord: number;
  /**
   * With tuning `events: true`: what the tracker's observer saw during this
   * call: [0, from, n] = frame rows from..from+n pushed, [1, w] = cursor on corpus word w, [2] = lost.
   */
  events?: ([0, number, number] | [1, number] | [2])[];
}
