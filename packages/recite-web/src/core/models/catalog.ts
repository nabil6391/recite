/**
 * THE model catalog: every model the three use cases (and future ones) can take, as plain data. File names only: weights are never
 * in git (public/models/ in the app, the server's model folder). A use case picks from here with modelsFor(its Requirement).
 * Adding a model = one entry (+ a runner adapter only for a new runtime).
 */
import type { ModelSpec } from './types.ts';
import { frozen } from '../frozen.ts';

const S8_FRAME = 0.04;
const S8_WASM = ['fastconformer_relaxed.wasm', 'fastconformer_simd.wasm'];
const S8_FRONT_CPU = 's8l10_fe_C4R2_cpu.bin', S8_FRONT_ONNX = 's8l10_fe_C4R2.onnx';
const S8_CORPUS = 's8_quran.json';
/** zipformer (tilawa/zipformerCore.ts): the module per kernel; weights = [weight file, the tier's manifest]; `head`: a P8x2 head file on a tap. The
 * same files run the encoder on WebGPU (tilawa/zipformerWebGpuCore.ts: the plan comes out of the module), so that is an option of this runtime, not a runtime of its own. */
const TZ_WASM = ['zipformer_relaxed.wasm', 'zipformer_simd.wasm'];
/** The FireRed VAD's module (vad/fireRedVad.ts): relaxed SIMD where it validates, else SIMD128. */
const FIRERED_WASM = ['firered_vad_relaxed.wasm', 'firered_vad_simd.wasm'];
/** The wav2vec2 core's module (wav2vec2/wav2vec2Core.ts, scripts/build-wav2vec2.sh): relaxed SIMD where it validates, else SIMD128. */
const W2V_WASM = ['wav2vec2_relaxed.wasm', 'wav2vec2_simd.wasm'];
/** The Tilawa v2 tier manifest (@tilawa/core 2.x src/models-v2.json, tier 'lite'): the units file of both v2 engines (Tiny too). */
const TZ_V2_MANIFEST = 'tilawa-v2-lite-c16-l128-int8-1.json';
/**
 * Tilawa v2's frames (TilawaRunner TokenBatch.lp): the 38 classes of tilawa-atomic-v3 (blank 0, '|', consonants, short / long vowels,
 * foreign), one character per unit (the manifest's `tokens`). Script 'chars' (the model's own inventory, not the S8 phoneme units), so
 * neither the tajweed analysis nor the aligner takes them; its greedy tokens are in the S8 corpus's spelling (tilawa/v2Tokens.ts).
 */
const tzV2Frames = { units: { script: 'chars', form: 'chars', file: TZ_V2_MANIFEST, blank: 0, K: 38, sep: '|' }, frameSec: S8_FRAME } as const;
/**
 * Our P8x2 phoneme heads on Tilawa v2 Lite Ternary's taps (trained by us on the frozen encoder, asr-training tajweed/tilawa_v2; the head
 * runs in zipformer: tilawa/zipformerCore.ts head()): Quran Phonetic Script run units as Naml Tajweed's (mix_wc's 88 + 'ء2', in their own order: their
 * own units file), blank 89, K 90, 2 slots per 80 ms row = 40 ms rows. Both heads have the same unit set (two files, one per head).
 */
const tzHeadFrames = (file: string) => ({ units: { script: 'quran-phonetic', file, blank: 89, K: 90, text: 'phonetic' }, frameSec: S8_FRAME } as const);
const L8_UNITS = { script: 'letters', file: 's8l10_letters.txt', blank: 37, K: 38, sep: '▁', text: 'lab' } as const;

export const MODELS: readonly ModelSpec[] = frozen([
  {
    id: 's8l10-P8', family: 'S8-L10', label: 'Naml Tajweed (S8-L10 layer 8, phoneme head)', core: 'P8',
    outputs: {
      // the mix_wc head since 2026-11-27: the stage-2 unit set (88 units + blank 88), padded to 90 per slot (scripts/pad-s8-head.py)
      frames: { units: { script: 'quran-phonetic', file: 's8l10_P8_units.json', blank: 88, K: 90, text: 'phonetic' }, frameSec: S8_FRAME },
      tokens: { script: 'quran-phonetic', corpus: S8_CORPUS },
    },
    runtimes: [
      { runtime: 'wasm-ternary', weights: ['s8l10_P8_core_tern.bin'], front: S8_FRONT_CPU, module: S8_WASM },
      { runtime: 'webgpu', weights: ['s8l10_P8_core_gpu.bin'], front: S8_FRONT_CPU, module: S8_WASM, platforms: ['web'] },
      { runtime: 'onnx', weights: ['s8l10_P8_core_C4R2_L70_nb8.onnx'], front: S8_FRONT_ONNX },
    ],
    platforms: ['web', 'node', 'mobile', 'server'],
  },
  {
    id: 's8l10-L8', family: 'S8-L10', label: 'Naml Letters (S8-L10 layer 8, letter head)', core: 'L8',
    outputs: { frames: { units: L8_UNITS, frameSec: S8_FRAME }, tokens: { script: 'letters' } },
    runtimes: [
      { runtime: 'wasm-ternary', weights: ['s8l10_L8_core_tern.bin'], front: S8_FRONT_CPU, module: S8_WASM },
      { runtime: 'webgpu', weights: ['s8l10_L8_core_gpu.bin'], front: S8_FRONT_CPU, module: S8_WASM, platforms: ['web'] },
      { runtime: 'onnx', weights: ['s8l10_L8_core_C4R2_L70_nb8.onnx'], front: S8_FRONT_ONNX },
    ],
    platforms: ['web', 'node', 'mobile', 'server'],
  },
  {
    id: 's8l10-L10', family: 'S8-L10', label: 'Naml Letters Plus (S8-L10 layer 10, letter head)', core: 'L10',
    outputs: { frames: { units: L8_UNITS, frameSec: S8_FRAME }, tokens: { script: 'letters' } },
    runtimes: [
      { runtime: 'wasm-ternary', weights: ['s8l10_L10_core_tern.bin'], front: S8_FRONT_CPU, module: S8_WASM },
      { runtime: 'webgpu', weights: ['s8l10_L10_core_gpu.bin'], front: S8_FRONT_CPU, module: S8_WASM, platforms: ['web'] },
      { runtime: 'onnx', weights: ['s8l10_L10_core_C4R2_L70_nb8.onnx'], front: S8_FRONT_ONNX },
    ],
    platforms: ['web', 'node', 'mobile', 'server'],
  },
  {
    id: 'tilawa-v2-lite-ternary', family: 'Tilawa', label: 'Tilawa v2 Lite Ternary (our ternary version of Tilawa v2 Lite, CC BY 4.0)',
    outputs: { frames: tzV2Frames, tokens: { script: 'quran-phonetic', corpus: S8_CORPUS } },
    runtimes: [{ runtime: 'zipformer', weights: ['tilawa_v2_lite_tern_tz.bin', TZ_V2_MANIFEST], module: TZ_WASM }],
    platforms: ['web', 'node'],
  },
  {
    // the inter1 head (stack 1's output, 50 Hz -> v2's inter1_downsample -> pairs): the tajweed contender (qdat_bench F1 0.822 vs mix_wc
    // 0.755; MDD v4+v5 det / FA 77.8 / 2.6 %; gate PER 16.53 vs 19.48)
    id: 'tilawa-v2-lite-tajweed', family: 'Tilawa', label: 'Tilawa v2 Lite Tajweed (our P8x2 phoneme head on inter1 of our ternary Tilawa v2 Lite, CC BY 4.0)',
    outputs: { frames: tzHeadFrames('tilawa_v2_lite_i1_P8x2_units.json'), tokens: { script: 'quran-phonetic', corpus: S8_CORPUS } },
    runtimes: [{ runtime: 'zipformer', weights: ['tilawa_v2_lite_tern_tz.bin', TZ_V2_MANIFEST], head: 'tilawa_v2_lite_i1_P8x2_head.bin', module: TZ_WASM }],
    platforms: ['web', 'node'],
  },
  {
    // the head on the encoder output (40 ms): recognition only (gate PER 9.55 vs mix_wc 19.48; reads the expected text: MDD detection ~44 %)
    id: 'tilawa-v2-lite-p8', family: 'Tilawa', label: 'Tilawa v2 Lite P8 (our P8x2 phoneme head on the output of our ternary Tilawa v2 Lite, CC BY 4.0)',
    outputs: { frames: tzHeadFrames('tilawa_v2_lite_final_P8x2_units.json'), tokens: { script: 'quran-phonetic', corpus: S8_CORPUS } },
    runtimes: [{ runtime: 'zipformer', weights: ['tilawa_v2_lite_tern_tz.bin', TZ_V2_MANIFEST], head: 'tilawa_v2_lite_final_P8x2_head.bin', module: TZ_WASM }],
    platforms: ['web', 'node'],
  },
  {
    id: 'tilawa-v2-tiny-ternary', family: 'Tilawa', label: 'Tilawa v2 Tiny Ternary (ours: a smaller v2 trained ternary, CC BY 4.0)',
    outputs: { frames: tzV2Frames, tokens: { script: 'quran-phonetic', corpus: S8_CORPUS } },
    runtimes: [{ runtime: 'zipformer', weights: ['tilawa_v2_tiny_tern_tz.bin', TZ_V2_MANIFEST], module: TZ_WASM }],
    platforms: ['web', 'node'],
  },
  {
    id: 'bayan-gemma4', family: 'Bayān', label: 'Bayān (EmbeddingGemma 4-layer tower, stepped, character CTC)',
    outputs: { tokens: { script: 'chars' } },
    // fastconformer/: the tower step + the reader, on the VAD's segments; ORT WebGPU takes the 8-bit MatMulNBits files (iOS keeps the int8 reader)
    runtimes: [
      { runtime: 'onnx', weights: ['gemma_step_int8.onnx', 'gemma_reader_int8.onnx', 'gemma_exit4_tokens.txt'] },
      { runtime: 'onnx', ep: 'webgpu', weights: ['gemma_step_nb8_acc4.onnx', 'gemma_reader_nb8_acc4.onnx', 'gemma_exit4_tokens.txt'], platforms: ['web'] },
    ],
    platforms: ['web', 'node'],
    vad: 'firered-vad',
  },
  {
    id: 'firered-vad', family: 'FireRedVAD', label: 'FireRedStreamVad (Apache-2.0): ternary weights by default, FireRed\'s own as fp16',
    outputs: { vad: { windowSec: 0.01 } },
    runtimes: [
      { runtime: 'wasm-firered', weights: ['fireredvad_stream_tern.bin'], module: FIRERED_WASM },
      { runtime: 'wasm-firered', weights: ['fireredvad_stream_fp16.bin'], module: FIRERED_WASM },
    ],
    platforms: ['web', 'node', 'mobile', 'server'],
  },
  {
    // the int8 core (wav2vec2/wav2vec2Core.ts, scripts/export-wav2vec2.py: 320 MB; natively recite_wav2vec2_*) or the service's fp32 ONNX.
    // Big and offline (20 s blocks): Node / servers only, never shipped to browsers or phones.
    id: 'wav2vec2', family: 'wav2vec2', label: 'wav2vec2 letters (the Quranalign service model: our int8 core, 320 MB, or the 1.2 GB fp32 ONNX; server only, not shipped)',
    outputs: { frames: { units: { script: 'letters', file: 'vocab.json', blank: 38, K: 39, sep: '|', text: 'simple' }, frameSec: 0.02 } },
    runtimes: [
      { runtime: 'wav2vec2', weights: ['wav2vec2_q8.bin', 'vocab.json'], module: W2V_WASM, platforms: ['node', 'server'] },
      { runtime: 'onnx', weights: ['wav2vec2_combined.onnx'] },
    ],
    platforms: ['node', 'server'],
  },
  {
    id: 's8xs-bpe', family: 'S8-xs', label: 'FastConformer S8-xs, 1024 sentencepiece pieces (qalign fa.py --vocab s8; not shipped)',
    outputs: { frames: { units: { script: 'bpe', file: 'tokens_ep19.txt', blank: 1024, K: 1025, sep: '▁', text: 'simple' }, frameSec: 0.08 } },
    runtimes: [{ runtime: 'onnx', weights: [] }],
    platforms: ['server'],
  },
  {
    id: 's8xs-phone', family: 'S8-xs', label: 'S8-xs phoneme CTC head (qalign fa.py --vocab phone; not shipped)',
    outputs: { frames: { units: { script: 'quran-phonetic', file: 'phone_units.json', blank: 77, K: 78, text: 'phonetic' }, frameSec: 0.04 } },
    runtimes: [{ runtime: 'onnx', weights: [] }],
    platforms: ['server'],
  },
]);
