import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:recite_flutter/recite_flutter.dart';

void main() {
  const manifestTokens = '|ءبتثجحخدذرزسشصضطظعغفقكلمنهويںaiuAIU~';
  final tokens = tilawaV2Tokens(manifestTokens);
  const blank = 0;
  final k = tokens.length;

  Float32List makeSyntheticLogProbs(List<int> frameTokens) {
    final lp = Float32List(frameTokens.length * k);
    for (var t = 0; t < frameTokens.length; t++) {
      final base = t * k;
      for (var c = 0; c < k; c++) {
        lp[base + c] = -8.0;
      }
      lp[base + frameTokens[t]] = -0.05;
    }
    return lp;
  }

  group('CtcWordAligner', () {
    test('encodeWordPhonemes maps S8 consonants, short & long vowels', () {
      final ids = CtcWordAligner.encodeWordPhonemes('بِسمِ', tokens, blank: blank);
      expect(ids.map((i) => tokens[i]).toList(), ['ب', '\u0650', 'س', 'م', '\u0650']);

      final longV = CtcWordAligner.encodeWordPhonemes('ررَحِۦۦۦۦم', tokens, blank: blank);
      expect(
        longV.map((i) => tokens[i]).toList(),
        ['ر', 'ر', '\u064E', 'ح', '\u0650\u06E6\u06E6', 'م'],
      );
    });

    test('alignAyahFrames recovers exact word start/end ms with leading/trailing silence', () {
      // Word 0: بِس  (ب, i, س) at frames 2..4
      // Word 1: مِ   (م, i)    at frames 6..7
      // Leading silence frames 0..1, trailing silence frames 8..9
      final w0 = CtcWordAligner.encodeWordPhonemes('بِس', tokens);
      final w1 = CtcWordAligner.encodeWordPhonemes('مِ', tokens);
      final frames = [
        blank, blank,
        w0[0], w0[1], w0[2],
        blank,
        w1[0], w1[1],
        blank, blank,
      ];
      final aligned = CtcWordAligner.alignAyahFrames(
        logProbs: makeSyntheticLogProbs(frames),
        kVocab: k,
        blank: blank,
        tokens: tokens,
        wordPhonemes: const ['بِس', 'مِ'],
        frameMs: 40.0,
        offsetMs: 1000,
        surah: 1,
        ayah: 1,
      );

      expect(aligned, hasLength(2));
      expect(aligned[0].word, 0);
      expect(aligned[0].startMs, 1080); // 1000 + 2*40
      expect(aligned[0].endMs, 1240);   // contiguous with word 1 start (1000 + 6*40)
      expect(aligned[1].word, 1);
      expect(aligned[1].startMs, 1240); // 1000 + 6*40
      expect(aligned[1].endMs, 1320);   // 1000 + 8*40

      expect(
        CtcWordAligner.formatQuranFlutterWords(aligned),
        '1:1080:1240,2:1240:1320',
      );
    });

    test('extractSurahWordPhonemes extracts per-ayah word lists from S8 JSON', () {
      final jsonBytes = utf8.encode(jsonEncode({
        'surahs': [
          {
            'n': 1,
            'ayahs': [
              {
                'n': 1,
                'w': [
                  ['', 'بِسمِ', 'بسم'],
                  ['', 'للَااهِ', 'الله'],
                ],
              },
            ],
          },
        ],
      }));
      final surahWords = CtcWordAligner.extractSurahWordPhonemes(jsonBytes, 1);
      expect(surahWords, {1: ['بِسمِ', 'للَااهِ']});
    });
  });
}
