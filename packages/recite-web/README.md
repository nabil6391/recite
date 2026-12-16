# @nabilmh/recite

TypeScript + WebAssembly SDK for real-time, on-device Quran recitation tracking, powered by the shared Rust `recite-core` engine.

Live demo & reference: **[recite.nabilmh.com](https://recite.nabilmh.com)**

## Building WebAssembly Modules

```sh
./tool/build_wasm.sh
```

Produces `wasm/recite_core.wasm`, `wasm/zipformer_simd.wasm`, and `wasm/zipformer_relaxed.wasm` from `../../core`.

## References & Attributions

- **Recite Web App & Engine:** [recite.nabilmh.com](https://recite.nabilmh.com)
- **Tilawa v2 Lite / Tiny Ternary Models:** Modified ternary versions of [Tilawa](https://tilawa.dev) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Tilawa v2 is trained on tlog (Tarteel); the streaming Zipformer front end is adapted from [@tilawa/core](https://github.com/yazinsai/tilawa) (MIT).
- **Quran Text & S8 Phoneme Corpus:** Built using [quran-transcript](https://github.com/obadx/quran-transcript) (MIT) from the [Tanzil Project](https://tanzil.net) Quran Text (Simple Clean, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)).

## License

MIT — see [LICENSE](LICENSE).
