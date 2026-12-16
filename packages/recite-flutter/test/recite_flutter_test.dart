import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:recite_flutter/recite_flutter.dart';

void main() {
  test('CtcGreedyDecoder collapses repeats and skips blank', () {
    final dec = CtcGreedyDecoder(
      units: const ['<blk>', 'b', 'i', 's'],
      blank: 0,
      frameSec: 0.04,
    );
    // Frames: [blk, b, b, blk, i, s]
    final lp = Float32List.fromList([
      0,
      -5,
      -5,
      -5,
      -5,
      0,
      -5,
      -5,
      -5,
      0,
      -5,
      -5,
      0,
      -5,
      -5,
      -5,
      -5,
      -5,
      0,
      -5,
      -5,
      -5,
      -5,
      0,
    ]);
    final out = dec.decode(lp, 4);
    expect(out.syms, equals(const ['b', 'i', 's']));
    expect(out.at.length, equals(3));
    expect(out.at[0], closeTo(0.04, 1e-6));
    expect(out.at[1], closeTo(0.16, 1e-6));
    expect(out.at[2], closeTo(0.20, 1e-6));
  });

  test('ReciteHost phoneme and letter smoke test with native library', () {
    final repoRoot = Directory.current.parent.parent;
    final libPath =
        '${repoRoot.path}/core/target/release/librecite_core.dylib';
    final corpusPath = '${repoRoot.path}/s8_quran.json';
    if (!File(libPath).existsSync() || !File(corpusPath).existsSync()) {
      return;
    }
    final bindings = ReciteCoreBindings(DynamicLibrary.open(libPath));
    final json = File(corpusPath).readAsStringSync();
    final corpus = QuranCorpus.fromJsonString(json, bindings: bindings);
    try {
      final host = ReciteHost.createWithConfig(
        corpus,
        space: TrackerSpace.letters,
      );
      try {
        host.setPage(112, 1, lastSurah: 114, lastAyah: 6);
        host.reset();
        host.vadEvent(isOn: true, atSec: 0.2);
        final res = host.feedLetterSegment(
            text: 'قل هو الله احد الله الصمد', segment: 0);
        expect(res.tracker.cursorWord, greaterThanOrEqualTo(0));
      } finally {
        host.dispose();
      }
    } finally {
      corpus.dispose();
    }
  });
}
