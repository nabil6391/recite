# Recite

On-device, real-time Quran recitation tracking SDK for **Web (WebAssembly)** and **Flutter / Dart (FFI)**, powered by a single shared Rust engine (`core/`).

Live demo & reference: **[recite.nabilmh.com](https://recite.nabilmh.com)**

## Monorepo Layout

| Path | Package | Target |
|---|---|---|
| [`core/`](core/) | `recite-core` (Rust) | Shared streaming tracker + ternary Zipformer SIMD kernels (`wasm32`, `aarch64`, `armv7`, `x86_64`) |
| [`packages/recite-flutter/`](packages/recite-flutter/) | `recite_flutter` (`pub.dev`) | Flutter FFI plugin for Android, iOS (`ReciteCore.xcframework`), macOS, Linux, and Windows |
| [`packages/recite-web/`](packages/recite-web/) | `@nabilmh/recite` (`npm`) | TypeScript / WebAssembly SDK for browsers and Web Workers |

## Building from Source

```sh
# Rust core tests
cd core && cargo test --lib

# WebAssembly modules (recite_core.wasm, zipformer_simd.wasm, zipformer_relaxed.wasm)
./packages/recite-web/tool/build_wasm.sh

# Flutter native libraries
./packages/recite-flutter/tool/build_native.sh host      # macOS / Linux / Windows
./packages/recite-flutter/tool/build_native.sh ios       # iOS device + simulator xcframework
./packages/recite-flutter/tool/build_native.sh android   # Android arm64-v8a / armeabi-v7a / x86_64 (16 KB aligned)
```

## References & Attributions

- **Recite Web App & Engine:** [recite.nabilmh.com](https://recite.nabilmh.com)
- **Tilawa v2 Lite / Tiny Ternary Models:** Modified ternary versions of [Tilawa](https://tilawa.dev) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Tilawa v2 is trained on tlog (Tarteel); the streaming Zipformer front end is adapted from [@tilawa/core](https://github.com/yazinsai/tilawa) (MIT).
- **Quran Text & S8 Phoneme Corpus:** Built using [quran-transcript](https://github.com/obadx/quran-transcript) (MIT) from the [Tanzil Project](https://tanzil.net) Quran Text (Simple Clean, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)).

## License

MIT — see [LICENSE](LICENSE).
