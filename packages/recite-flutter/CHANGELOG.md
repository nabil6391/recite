## 0.1.1

* First release from the public `recite` repository: `repository` and `issue_tracker` now point to `nabil6391/recite`.
* Bundles the Linux and Windows libraries alongside Android, iOS and macOS.

## 0.1.0

* Initial release of `recite_flutter` — Flutter FFI plugin for real-time on-device Quran recitation tracking powered by `recite-core` (Rust).
* Background isolate audio worker (`ReciteWorker`) with zero-copy `TransferableTypedData`, worker-side PCM16 decoding (`feedPcm16`), and gzipped corpus loading (`corpusBytes`).
* Tilawa v2 Zipformer ternary streaming engine (`ZipformerListener` / `ZipformerEngineConfig`) and pace-adaptive `LeadCursor`.
* Cross-platform FFI plugin support for Android (`arm64-v8a`, `armeabi-v7a`, `x86_64`), iOS (`ReciteCore.xcframework` for device + simulator), macOS, Linux, and Windows.
