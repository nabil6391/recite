# Recite

On-device, real-time Quran recitation tracking SDK for **Web (WebAssembly)** and **Flutter / Dart (FFI)**, powered by a single shared Rust engine (`core/`).

Live demo & reference: **[recite.nabilmh.com](https://recite.nabilmh.com)**

## Monorepo Layout

| Path | Package | Target |
|---|---|---|
| [`core/`](core/) | `recite-core` (Rust) | Shared streaming tracker + Zipformer, FastConformer, FireRed VAD & Wav2vec2 SIMD kernels (`wasm32`, `aarch64`, `armv7`, `x86_64`) |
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

## Releasing & Publishing

Prebuilt native libraries and `.wasm` modules are `.gitignore`d in git and built automatically for all platforms by [`.github/workflows/release.yml`](.github/workflows/release.yml).

### 1. Bump versions & tag a release

Update versions in:
- `packages/recite-flutter/pubspec.yaml` & `packages/recite-flutter/CHANGELOG.md`
- `packages/recite-web/package.json`

Then commit, tag, and push to trigger the 3-OS release build (macOS/iOS, Android/Linux/WASM, Windows):

```sh
git tag v0.1.0
git push origin main --tags
```

### 2. Download CI-built binaries

Once the **Release Native & Web Artifacts** workflow finishes, download the artifacts into the package directories:

```sh
RUN_ID=$(gh run list --repo nabil6391/recite --workflow release.yml --limit 1 --json databaseId --jq '.[0].databaseId')
rm -rf /tmp/recite-release && mkdir -p /tmp/recite-release
gh run download "$RUN_ID" --repo nabil6391/recite --dir /tmp/recite-release

# Apple (macOS + iOS)
cp /tmp/recite-release/apple-binaries/macos/librecite_core.dylib packages/recite-flutter/macos/
rm -rf packages/recite-flutter/ios/ReciteCore.xcframework
cp -R /tmp/recite-release/apple-binaries/ios/ReciteCore.xcframework packages/recite-flutter/ios/

# Android + Linux + WebAssembly
mkdir -p packages/recite-flutter/android/src/main/jniLibs packages/recite-web/wasm
cp -R /tmp/recite-release/android-linux-wasm-binaries/recite-flutter/android/src/main/jniLibs/* packages/recite-flutter/android/src/main/jniLibs/
cp /tmp/recite-release/android-linux-wasm-binaries/recite-flutter/linux/librecite_core.so packages/recite-flutter/linux/
cp /tmp/recite-release/android-linux-wasm-binaries/recite-web/wasm/*.wasm packages/recite-web/wasm/

# Windows
cp /tmp/recite-release/windows-binaries/recite_core.dll packages/recite-flutter/windows/
```

### 3. Publish `recite_flutter` to pub.dev

```sh
cd packages/recite-flutter
flutter pub publish --dry-run   # verify all 5 platforms are included (~17 MB, 0 warnings)
flutter pub publish
```

*(For the first release, transfer the package to verified publisher `nabilmh.com` in the pub.dev **Admin** tab.)*

### 4. Publish `@nabilmh/recite` to npm

```sh
cd packages/recite-web
npm login
npm publish --access public
```

## References & Attributions

- **Recite Web App & Engine:** [recite.nabilmh.com](https://recite.nabilmh.com)
- **Tilawa v2 Lite / Tiny Ternary Models:** Modified ternary versions of [Tilawa](https://tilawa.dev) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Tilawa v2 is trained on tlog (Tarteel); the streaming Zipformer front end is adapted from [@tilawa/core](https://github.com/yazinsai/tilawa) (MIT).
- **Quran Text & S8 Phoneme Corpus:** Built using [quran-transcript](https://github.com/obadx/quran-transcript) (MIT) from the [Tanzil Project](https://tanzil.net) Quran Text (Simple Clean, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)).

## License

MIT — see [LICENSE](LICENSE).
