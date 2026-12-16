/**
 * The model layer's vocabulary: what a model is (ModelSpec, one catalog entry) and what a use case needs (Requirement). Core knows
 * models, never use cases: a use case (tracker/, tajweed/, align/, or a new one) declares a Requirement next to its own code, and
 * modelsFor(requirement) lists the catalog entries that provide it. So adding a model needs no change in any use case whose
 * requirement it meets, and adding a use case needs no change here.
 */

/**
 * How a model runs. 'wasm-ternary': the S8 wasm core (ternaryCore.ts); 'onnx': an injected ONNX Runtime (onnx.ts); 'zipformer': Tilawa's
 * wasm ternary core (tilawa/zipformerCore.ts); 'webgpu': the S8 core in WebGPU (fastConformerWebGpuCore.ts, GPU injected; its front end on the fastconformer module, TernaryFront);
 * 'wasm-firered': the FireRed VAD's wasm module (vad/fireRedVad.ts); 'wav2vec2': the wav2vec2 letters model's wasm int8 core (wav2vec2/wav2vec2Core.ts).
 */
export type Runtime = 'wasm-ternary' | 'onnx' | 'zipformer' | 'webgpu' | 'wasm-firered' | 'wav2vec2';

/** Where a model is meant to run (a model can be offered where its files are allowed and small enough). */
export type Platform = 'web' | 'node' | 'mobile' | 'server';

/**
 * The script a model's units or tokens are written in; what a use case matches on.
 *  - 'quran-phonetic': Quran Phonetic Script runs (quran-transcript 0.6.4), the S8 corpus's phoneme spelling (s8_quran.json); fa.py
 *    --vocab phone aligns these units
 *  - 'letters': Arabic letters of Tanzil quran-simple with a word marker
 *  - 'bpe': sentencepiece pieces over quran-simple ('▁' starts a word)
 *  - 'chars': a character model's own token list (Bayān, Tilawa v2's tilawa-atomic-v3 frames)
 */
export type UnitScript = 'quran-phonetic' | 'letters' | 'bpe' | 'chars';

/**
 * How a unit set spells a run of one character (core/units.ts UnitLexicon reads it from the units themselves):
 *  - 'runs': a unit may be a run ('ا4' = 'اااا', the S8 phoneme heads): a run of k is the longest units that fit
 *  - 'chars': every unit is one character (Tilawa v2's atomic tokens): a run of k is that unit k times, the CTC way (a blank between)
 */
export type UnitForm = 'runs' | 'chars';

/** The units of a model's per-frame log-probs. */
export interface UnitSet {
  script: UnitScript;
  /** Default 'runs'. */
  form?: UnitForm;
  /** The units file (content parsed by the use case: units.ts S8PhoneUnits, align/vocab.ts, ...). */
  file: string;
  blank: number;
  /** Log-probs per frame (units incl. the blank and any pad class). */
  K: number;
  /** The word-marker unit, when the script has one. */
  sep?: string;
  /**
   * The Quran text spelling the units cover: 'lab' = quran-simple through the letter heads' normalisation (align labText), 'simple' =
   * quran-simple as is, 'phonetic' = per-ayah phoneme strings (fa.py phone_ayah.json).
   */
  text?: 'lab' | 'simple' | 'phonetic';
}

/** What a model gives per feed. */
export interface ModelOutputs {
  /** Per-frame log-probs (TokenBatch.lp, frames x K, float32). */
  frames?: { units: UnitSet; frameSec: number };
  /** Greedy tokens (TokenBatch.syms) in this script; `corpus`: the corpus file whose spelling they follow. */
  tokens?: { script: UnitScript; corpus?: string };
  /** Speech / pause: one score per `windowSec` of audio (a VAD, vad/vad.ts StreamingVad). */
  vad?: { windowSec: number };
}

/** The files a runtime needs (names only; weights are never in git: public/models/ or the server's model folder). */
export interface RuntimeFiles {
  runtime: Runtime;
  /** Weights / graph files. */
  weights: string[];
  /** A separate front-end file (S8: the log-mel + subsampling front end). */
  front?: string;
  /** An output head run on one of the core's taps, in the same module ('zipformer': our P8x2 phoneme heads on Tilawa v2 Lite, export-tz-head.py). */
  head?: string;
  /** The wasm module(s) (per kernel). */
  module?: string[];
  /** Where this runtime runs, when narrower than the model's platforms (WebGPU: 'web'). */
  platforms?: Platform[];
  /** 'onnx' files meant for one execution provider (e.g. 'webgpu': 8-bit MatMulNBits graphs; absent = any). */
  ep?: string;
}

/** One model of the catalog. */
export interface ModelSpec {
  id: string;
  /** Model family ('S8-L10', 'Tilawa', 'Bayān', 'wav2vec2', 'S8-xs'). */
  family: string;
  label: string;
  outputs: ModelOutputs;
  /** How it can run, each with its files, in order of preference. */
  runtimes: RuntimeFiles[];
  platforms: Platform[];
  /** The S8 wasm core's name (TERNARY_CORES) for 'wasm-ternary'. */
  core?: 'P8' | 'L8' | 'L10';
  /** The catalog VAD that cuts its input into speech segments (a whole-segment model: it decodes speech only). */
  vad?: string;
}

/**
 * One way to satisfy a use case: frames in one of these scripts (and unit forms; absent = 'runs' only, so a use case takes 'chars'
 * units only when it says so) and / or tokens in one of these scripts (absent = any), or a VAD.
 */
export interface Need {
  frames?: { scripts: UnitScript[]; forms?: UnitForm[] };
  tokens?: { scripts?: UnitScript[] };
  vad?: Record<string, never>;
}

/** A use case's requirement: any one of its needs. */
export interface Requirement {
  anyOf: Need[];
}
