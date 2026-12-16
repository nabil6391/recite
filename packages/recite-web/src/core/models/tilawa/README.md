# Tilawa v2 listener (subset) and Tilawa Ternary's core

Sources: `@tilawa/core` 2.0.2, [yazinsai/tilawa](https://github.com/yazinsai/tilawa) `packages/tilawa-core` on `main` at commit `9ac9e4a`
(2026-12-02; the repo has no `dev` branch, `main` carries 2.x), and, for the streaming loop first vendored, `@tilawa/core` 1.0.0-rc.0
`packages/core` at `7851b58` (the 2.x `src/runtime/listener.ts` keeps the same window loop and end padding). MIT, see `LICENSE`.
Runs our ternary versions of Tilawa v2 Lite (`tilawa-v2-lite-c16-l128-int8`, CC BY 4.0, the app's `public/models/tilawa/NOTICE.txt`) and of
our v2 Tiny for the "Tilawa v2" engines on our wasm core; tracking stays the SDK's own (charDp over the S8 phoneme corpus).

| File | Upstream | Changes |
|---|---|---|
| `tilawaRunner.ts` | `src/runtime/listener.ts` (streaming loop, end padding); `src/runtime/model.ts` (`ModelManifest`: schema 2 fields `vocab` / `inventory`, `wordBoundary`) | new: the SDK's `ModelRunner` interface (`TilawaRunner`) on a `ZipformerCore`; plain greedy CTC over `log_probs` only (no inter1 / 20 ms aux heads, no top-k evidence); `createTzRunner`; the manifest's class count checked against the weight file's vocab |
| `v2Tokens.ts` | `src/models-v2.json` (tier manifest `tokens` / `symbols` / `wordBoundary`: `tilawa-atomic-v3`, 38 classes) | the token table as upstream's; new: each token in the S8 corpus's quran-transcript spelling (as asr-training `tajweed/tilawa_v2/v2map.py` `v2_to_qps`, but a long vowel as the corpus's two-count madd) so charDp tracks it |
| (`public/models/tilawa/tilawa-v2-lite-c16-l128-int8-1.json`) | `src/models-v2.json`, tier `lite`, its `manifest` object | none (re-indented); the v2 Tiny engine reads it too (same tokens, fbank, windows) |
| (`native/recite-core/src/zipformer/fbank.rs`) | `src/runtime/fbank.ts` | ported to Rust in f64, same operation order; it runs in the zipformer module. The JS copy (`fbank.ts`, the ONNX path's) was removed 2026-11-28 with that path |
| `zipformerCore.ts` | none (ours) | `ZipformerCore`: the wasm module `native/recite-core/src/zipformer` (ternary SIMD kernels, fbank in the module, vocab from the weight file's config); module and weight bytes injected; optional head file (`head()`) |

The catalog entries are `tilawa-v2-lite-ternary` and `tilawa-v2-tiny-ternary` (runtime `zipformer`: the weight file + the v2 tier manifest).
Their frames are catalog script `chars` (v2's own tokens), so the tajweed analysis does not take them.

Ours on top (2026-12-02): `tilawa-v2-lite-tajweed` and `tilawa-v2-lite-p8`, our P8x2 phoneme heads trained on the frozen v2 Lite Ternary
encoder (asr-training `tajweed/tilawa_v2`, export_heads_v2.py -> the app's `scripts/export-tz-head.py`), run in the same module
(`native/recite-core/src/zipformer/head.rs`, runtime `head` file) on one of its taps each window: the inter1 head on stack 1's output (50 Hz) through v2's
`inter1_downsample` weights, the final head on the encoder output (40 ms); then pairs of 40 ms rows -> LayerNorm -> Linear 512->768 -> GELU
-> Linear 768->180 -> log_softmax per slot: 8 rows x 90 per window (89 Quran Phonetic Script run units + blank 89, `*_P8x2_units.json`),
the same 40 ms rows as the CTC's. `tilawaHeadRunner` = CtcRunner(tzSource(core, manifest, { head: true }), the units expanded as Naml
Tajweed's). Their frames meet TAJWEED_NEEDS and TRACKER_VITERBI_NEEDS. Parity against the export's torch references: `scripts/check-tz-heads.ts`. Not vendored: Tilawa's tracker,
checker, reference (`src/engine/`), the inter1 / aux heads and the 1.x `models-v1.json` tiers (the 1.x engines were removed 2026-12-02).
Keep `LICENSE` with this folder in a port.
