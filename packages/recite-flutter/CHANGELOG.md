## 0.1.5

* Add `CtcWordAligner` and `AlignedWord` for offline CTC Viterbi forced word alignment (`alignAyahFrames`, `alignSurah`, `extractSurahWordPhonemes`, `encodeWordPhonemes`, `formatQuranFlutterWords`), computing exact per-word `startMs` and `endMs` boundaries from `AudioListener` log-probability frames and S8 Quran word phonemes.

## 0.1.4

* Add `VoiceAyahIndex` for fast multi-ayah phonetic search over an S8 corpus (`fromAsset`, `fromBytes`, `fromJsonMap`, `normalizeArabic`, `search`), enabling real-time "Find Ayah by Voice" suggestions across shared openings.

## 0.1.3

* Expose eager `candidate` ayah match and live `transcript` on `ReciteUpdate` so voice search UIs can show live heard text and instant suggestions before full tracker lock.

## 0.1.2

* Fix iOS Release builds with static framework linkage (`use_frameworks! :linkage => :static`): mark `kReciteCoreKeep` and `recite_flutter_symbols` with `__attribute__((visibility("default"))) __attribute__((used))` and a file-scope volatile sink so `ld -dead_strip` cannot strip `recite_*` FFI symbols, and set `STRIP_STYLE = non-global` in `user_target_xcconfig`.

## 0.1.1

* First release from the public `recite` repository: `repository` and `issue_tracker` now point to `nabil6391/recite`.
* Bundles the Linux and Windows libraries alongside Android, iOS and macOS.

## 0.1.0

* Initial release of `recite_flutter` — Flutter FFI plugin for real-time on-device Quran recitation tracking powered by `recite-core` (Rust).
* Background isolate audio worker (`ReciteWorker`) with zero-copy `TransferableTypedData`, worker-side PCM16 decoding (`feedPcm16`), and gzipped corpus loading (`corpusBytes`).
* Tilawa v2 Zipformer ternary streaming engine (`ZipformerListener` / `ZipformerEngineConfig`) and pace-adaptive `LeadCursor`.
* Cross-platform FFI plugin support for Android (`arm64-v8a`, `armeabi-v7a`, `x86_64`), iOS (`ReciteCore.xcframework` for device + simulator), macOS, Linux, and Windows.
