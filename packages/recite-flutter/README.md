# recite_flutter

Cross-platform Flutter FFI plugin for real-time, on-device Quran recitation tracking powered by the native Rust `recite-core` engine.

Live web demo & reference: **[recite.nabilmh.com](https://recite.nabilmh.com)**

## Features

- **100% on-device streaming tracking** — no cloud API or ONNX Runtime required (uses native NEON / `dotprod` / `i8mm` SIMD kernels).
- **Background isolate worker (`ReciteWorker`)** — keeps inference and PCM16 audio decoding off the Flutter UI thread, with automatic backlog catch-up on low-end devices.
- **Zero-copy asset & audio transfer** — supports `feedPcm16` and gzip-compressed `s8_quran.json.gz` corpus loading (`corpusBytes`).
- **Leading cursor (`LeadCursor`)** — optionally highlights one word ahead at the reciter's own pace to compensate for streaming window latency.
- **Cross-platform FFI plugin** — Android (`arm64-v8a`, `armeabi-v7a`, `x86_64`, 16 KB page-aligned), iOS (`ReciteCore.xcframework` for device + simulator), macOS, Linux, and Windows.

## Quick Start

```dart
import 'dart:convert';
import 'package:flutter/services.dart' show rootBundle;
import 'package:recite_flutter/recite_flutter.dart';

// 1. Load model weights, manifest, and gzipped S8 corpus
final weights = (await rootBundle.load('assets/quran/tilawa/tilawa_v2_tiny_tern_tz.bin'))
    .buffer
    .asUint8List();
final manifest = jsonDecode(
  await rootBundle.loadString('assets/quran/tilawa/tilawa-v2-lite-c16-l128-int8-1.json'),
) as Map<String, dynamic>;
final corpusBytes = (await rootBundle.load('assets/quran/s8_quran.json.gz'))
    .buffer
    .asUint8List();

// 2. Spawn the background worker isolate
final worker = await ReciteWorker.spawn(
  engine: ZipformerEngineConfig(weights: weights, manifest: manifest),
  corpusBytes: corpusBytes,
);

// 3. Anchor to the current mushaf page and listen for word updates
worker.setPage(1, 1, lastSurah: 1, lastAyah: 7);
worker.updates.listen((update) {
  final c = update.cursor;
  if (c != null) {
    print('Tracking ${c.surah}:${c.ayah} word ${c.word}');
  }
});

// 4. Stream 16 kHz mono PCM16 bytes from the microphone
// worker.feedPcm16(pcm16Bytes);
```

## Building Native Libraries

```sh
./tool/build_native.sh host     # macOS / Linux / Windows host build
./tool/build_native.sh ios      # iOS device + simulator -> ios/ReciteCore.xcframework
./tool/build_native.sh android  # Android arm64-v8a, armeabi-v7a, x86_64 -> android/src/main/jniLibs
./tool/build_native.sh linux    # Linux x86_64 -> linux/librecite_core.so
./tool/build_native.sh windows  # Windows x86_64 -> windows/recite_core.dll
```

## References & Attributions

- **Recite Web App & Engine:** [recite.nabilmh.com](https://recite.nabilmh.com)
- **Tilawa v2 Lite / Tiny Ternary Models:** Modified ternary versions of [Tilawa](https://tilawa.dev) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Tilawa v2 is trained on tlog (Tarteel); the streaming Zipformer front end is adapted from [@tilawa/core](https://github.com/yazinsai/tilawa) (MIT).
- **Quran Text & S8 Phoneme Corpus:** Built using [quran-transcript](https://github.com/obadx/quran-transcript) (MIT) from the [Tanzil Project](https://tanzil.net) Quran Text (Simple Clean, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)).

## License

MIT — see [LICENSE](LICENSE).
