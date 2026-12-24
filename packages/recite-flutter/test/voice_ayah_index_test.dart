import 'package:flutter_test/flutter_test.dart';
import 'package:recite_flutter/recite_flutter.dart';

void main() {
  group('VoiceAyahIndex', () {
    final index = VoiceAyahIndex.fromJsonMap({
      'surahs': [
        {
          'n': 2,
          'ayahs': [
            {
              'n': 104,
              'w': [
                ['', 'يَاأَيُّهَا', 'ياأيها'],
                ['', 'الَّذِينَ', 'الذين'],
                ['', 'ءَامَنُوا', 'آمنوا'],
                ['', 'لَا', 'لا'],
                ['', 'تَقُولُوا', 'تقولوا'],
              ],
            },
            {
              'n': 153,
              'w': [
                ['', 'يَاأَيُّهَا', 'ياأيها'],
                ['', 'الَّذِينَ', 'الذين'],
                ['', 'ءَامَنُوا', 'آمنوا'],
                ['', 'استَعِينُوا', 'استعينوا'],
              ],
            },
            {
              'n': 183,
              'w': [
                ['', 'يَاأَيُّهَا', 'ياأيها'],
                ['', 'الَّذِينَ', 'الذين'],
                ['', 'ءَامَنُوا', 'آمنوا'],
                ['', 'كُتِبَ', 'كتب'],
                ['', 'عَلَيكُمُ', 'عليكم'],
              ],
            },
          ],
        },
      ],
    });

    test('returns multiple matching ayahs for shared openings', () {
      final hits = index.search('يَاأَيُّهَا الَّذِينَ ءَامَنُوا');
      expect(hits.length, 3);
      expect(hits.map((h) => h.ayah), containsAll([104, 153, 183]));
    });

    test('narrows suggestions as the user keeps reciting', () {
      final hits = index.search('يَاأَيُّهَا الَّذِينَ ءَامَنُوا كُتِبَ');
      expect(hits.first, (surah: 2, ayah: 183));
    });
  });
}
