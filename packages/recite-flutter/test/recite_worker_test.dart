// The worker isolate (lib/recite_worker.dart) on the host library: the real Tilawa v2 Tiny model and a real recitation (Surahs 112 and 113,
// read while the mushaf shows another page) through the worker, the way the app drives it. Skipped without the built host library or the
// model files.
import 'dart:async';
import 'dart:convert';
import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:recite_flutter/recite_flutter.dart';

import 'support/audio.dart';

/// 100 ms of 16 kHz audio, about what the mic delivers per chunk.
const int _chunk = 1600;

void main() {
  final root = Directory.current.parent.parent.path;
  final lib = '$root/core/target/release/librecite_core.dylib';
  final model = '$root/public/models/tilawa/tilawa_v2_tiny_tern_tz.bin';
  final manifest =
      '$root/public/models/tilawa/tilawa-v2-lite-c16-l128-int8-1.json';
  final corpus = '$root/public/models/fastconformer/s8_quran.json';
  final wav = '$root/test/recitations/open-ikhlas.wav';
  final missing = [lib, model, manifest, corpus, wav]
      .where((p) => !File(p).existsSync())
      .toList();

  // The worker's isolate finds the library the way a device does (openReciteCore); on the host that is the one loaded into the process.
  setUpAll(() {
    if (missing.isEmpty) {
      DynamicLibrary.open(lib);
    }
  });

  Future<ReciteWorker> spawn({double maxBacklogSec = 3, double keepSec = 1}) =>
      ReciteWorker.spawn(
        engine: ZipformerEngineConfig(
          weights: File(model).readAsBytesSync(),
          manifest: jsonDecode(File(manifest).readAsStringSync())
              as Map<String, dynamic>,
        ),
        corpusJson: File(corpus).readAsStringSync(),
        maxBacklogSec: maxBacklogSec,
        keepSec: keepSec,
      );

  /// Feeds the whole recording (not paced) and returns the updates, up to the one that has heard it all.
  Future<List<ReciteUpdate>> run(ReciteWorker worker) async {
    final audio = readWavPcm16(wav);
    final heardAll = audio.length / 16000;
    final updates = <ReciteUpdate>[];
    final done = Completer<void>();
    final sub = worker.updates.listen((u) {
      updates.add(u);
      if (u.heardSec >= heardAll - 1e-6 && !done.isCompleted) {
        done.complete();
      }
    });
    // the reader is on another page: the tracker must find Surah 112 itself
    worker
      ..setPage(2, 50, lastSurah: 2, lastAyah: 60)
      ..reset();
    for (var i = 0; i < audio.length; i += _chunk) {
      final end = i + _chunk > audio.length ? audio.length : i + _chunk;
      worker.feed(Float32List.sublistView(audio, i, end));
    }
    worker.feed(Float32List(0), finish: true);
    await done.future.timeout(const Duration(seconds: 60));
    await sub.cancel();

    return updates;
  }

  test('follows Surahs 112-113 from a wrong page, off the calling isolate',
      () async {
    final worker = await spawn();
    expect(worker.mode, isIn([0, 6, 7, 4, 1, 2]));

    final updates = await run(worker);
    await worker.dispose();

    final cursors = updates.where((u) => u.cursor != null).toList();
    expect(cursors.first.cursor!.surah, 112,
        reason: 'the tracker found Surah 112 from another page');
    expect(cursors.any((u) => u.cursor!.surah == 112 && u.cursor!.ayah == 4),
        isTrue,
        reason: 'it followed Surah 112 to its last ayah');
    final last = updates.last.cursor!;
    expect((last.surah, last.ayah), (113, 5),
        reason: 'and on to the last ayah of 113, where the recording ends');
    expect(updates.last.ayahWords, 5, reason: '113:5 has five words');
    expect(updates.last.droppedChunks, 0, reason: 'nothing waited long');
    expect(updates.map((u) => u.level).reduce((a, b) => a > b ? a : b),
        greaterThan(0.2),
        reason: 'the level meter saw the speech');
  }, skip: missing.isEmpty ? false : 'missing: ${missing.join(', ')}');

  test('skips audio that waited too long once the tracker is tracking',
      () async {
    // Zero tolerance: every chunk that waited at all counts as backlog.
    final worker = await spawn(maxBacklogSec: 0, keepSec: 0);

    final updates = await run(worker);
    await worker.dispose();

    expect(updates.last.droppedChunks, greaterThan(0));
    expect(
        updates.last.heardSec, closeTo(readWavPcm16(wav).length / 16000, 1e-3),
        reason: 'the clock still follows the audio that was skipped');
  }, skip: missing.isEmpty ? false : 'missing: ${missing.join(', ')}');

  test('sends about ten updates a second when nothing changes', () async {
    final worker = await spawn();
    final updates = <ReciteUpdate>[];
    final sub = worker.updates.listen(updates.add);
    worker.reset();
    // 5 s of silence in 40 ms chunks (what the Android mic delivers): 125 chunks, and the tracker has nothing to report.
    for (var i = 0; i < 125; i++) {
      worker.feed(Float32List(640));
    }
    worker.feed(Float32List(0), finish: true);
    await Future<void>.delayed(const Duration(seconds: 2));
    await sub.cancel();
    await worker.dispose();

    expect(updates.length, lessThan(70),
        reason: '${updates.length} updates for 125 chunks');
    expect(updates.last.heardSec, closeTo(5, 1e-3),
        reason: 'the last one has the whole clock');
  }, skip: missing.isEmpty ? false : 'missing: ${missing.join(', ')}');

  test('loads gzipped corpusBytes and decodes odd-length feedPcm16 chunks',
      () async {
    final gzCorpus = Uint8List.fromList(gzip.encode(File(corpus).readAsBytesSync()));
    final worker = await ReciteWorker.spawn(
      engine: ZipformerEngineConfig(
        weights: File(model).readAsBytesSync(),
        manifest: jsonDecode(File(manifest).readAsStringSync())
            as Map<String, dynamic>,
      ),
      corpusBytes: gzCorpus,
    );
    final updates = <ReciteUpdate>[];
    final sub = worker.updates.listen(updates.add);

    worker.setPage(1, 1);
    // 16000 samples = 32000 bytes = 1.0 s, split on an odd byte boundary (16001 + 15999).
    worker.feedPcm16(Uint8List(16001));
    worker.feedPcm16(Uint8List(15999), finish: true);
    await Future<void>.delayed(const Duration(seconds: 1));
    await sub.cancel();
    await worker.dispose();

    expect(updates, isNotEmpty);
    expect(updates.last.heardSec, closeTo(1.0, 1e-3));
  }, skip: missing.isEmpty ? false : 'missing: ${missing.join(', ')}');
}
