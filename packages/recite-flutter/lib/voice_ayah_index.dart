import 'dart:convert';
import 'dart:io' show gzip;
import 'dart:isolate';

import 'package:flutter/services.dart' show AssetBundle, rootBundle;

/// Lightweight in-memory phonetic index over all 6,236 ayahs built from an
/// S8 Quran corpus (`s8_quran.json` or `s8_quran.json.gz`), enabling
/// multi-match "Find Ayah by Voice" suggestions (e.g. listing all ayahs
/// starting with "Ya ayyuhalladhina amanu" and narrowing live as the user
/// keeps reciting).
class VoiceAyahIndex {
  VoiceAyahIndex._(this._entries);

  final List<_AyahEntry> _entries;

  static final Map<String, Future<VoiceAyahIndex>> _assetCache = {};

  /// Loads and caches an index from a Flutter asset (`s8_quran.json` or
  /// `s8_quran.json.gz`), decompressing and indexing on a background isolate.
  static Future<VoiceAyahIndex> fromAsset(
    String assetPath, {
    AssetBundle? bundle,
  }) =>
      _assetCache[assetPath] ??= _loadAsset(assetPath, bundle ?? rootBundle);

  static Future<VoiceAyahIndex> _loadAsset(
    String assetPath,
    AssetBundle bundle,
  ) async {
    final data = await bundle.load(assetPath);
    final bytes = data.buffer.asUint8List(
      data.offsetInBytes,
      data.lengthInBytes,
    );
    return fromBytes(bytes);
  }

  /// Builds an index from raw UTF-8 JSON or gzip-compressed `s8_quran.json.gz`
  /// bytes on a background isolate.
  static Future<VoiceAyahIndex> fromBytes(List<int> bytes) async {
    final entries = await Isolate.run(() => _parseEntries(bytes));
    return VoiceAyahIndex._(entries);
  }

  /// Builds an index directly from a decoded S8 corpus JSON map.
  static VoiceAyahIndex fromJsonMap(Map<String, dynamic> json) =>
      VoiceAyahIndex._(_extractEntries(json));

  static List<_AyahEntry> _parseEntries(List<int> gzBytes) {
    final jsonBytes = gzBytes.length >= 2 &&
            gzBytes[0] == 0x1f &&
            gzBytes[1] == 0x8b
        ? gzip.decode(gzBytes)
        : gzBytes;
    final map = jsonDecode(utf8.decode(jsonBytes)) as Map<String, dynamic>;
    return _extractEntries(map);
  }

  static List<_AyahEntry> _extractEntries(Map<String, dynamic> map) {
    final entries = <_AyahEntry>[];
    final surahs = map['surahs'] as List<dynamic>? ?? const [];
    for (final s in surahs) {
      final sm = s as Map<String, dynamic>;
      final surahNum = sm['n'] as int;
      final ayahs = sm['ayahs'] as List<dynamic>? ?? const [];
      for (final a in ayahs) {
        final am = a as Map<String, dynamic>;
        final ayahNum = am['n'] as int;
        final words = am['w'] as List<dynamic>? ?? const [];
        final phonBuf = StringBuffer();
        final plainBuf = StringBuffer();
        for (final w in words) {
          final wl = w as List<dynamic>;
          if (wl.length > 1 && wl[1] is String) {
            phonBuf.write(wl[1] as String);
          }
          if (wl.length > 2 && wl[2] is String) {
            plainBuf.write(wl[2] as String);
          }
        }
        entries.add(
          _AyahEntry(
            surah: surahNum,
            ayah: ayahNum,
            phonetic: normalizeArabic(phonBuf.toString()),
            plain: normalizeArabic(plainBuf.toString()),
          ),
        );
      }
    }
    return entries;
  }

  /// Strips Arabic harakat/diacritics, spaces, and madd elongations, and folds
  /// hamza/alif/ya variants so Tilawa v2 transcripts match the corpus cleanly.
  static String normalizeArabic(String input) {
    final buf = StringBuffer();
    var prev = -1;
    for (final code in input.runes) {
      int? mapped;
      switch (code) {
        case 0x0621: // ء
        case 0x0622: // آ
        case 0x0623: // أ
        case 0x0625: // إ
        case 0x0627: // ا
        case 0x0670: // dagger alif ٰ
        case 0x0671: // alif wasla ٱ
          mapped = 0x0627;
        case 0x0626: // ئ
        case 0x0649: // ى
        case 0x064A: // ي
        case 0x06E6: // ۦ
          mapped = 0x064A;
        case 0x0624: // ؤ
        case 0x0648: // و
        case 0x06E5: // ۥ
          mapped = 0x0648;
        case 0x0629: // ة
        case 0x0647: // ه
          mapped = 0x0647;
        default:
          if (code >= 0x0628 && code <= 0x064A) {
            mapped = code;
          }
      }
      if (mapped != null && mapped != prev) {
        buf.writeCharCode(mapped);
        prev = mapped;
      }
    }
    return buf.toString();
  }

  /// Searches all indexed ayahs for [rawTranscript] and returns up to [limit]
  /// ranked `(surah, ayah)` matches.
  ///
  /// Prefix matches come first, then substring matches, then a trigram fuzzy
  /// fallback when exact substring yields fewer than 5 hits.
  List<({int surah, int ayah})> search(String rawTranscript, {int limit = 15}) {
    final q = normalizeArabic(rawTranscript);
    if (q.length < 5) {
      return const [];
    }

    final prefixMatches = <({int surah, int ayah})>[];
    final containsMatches = <({int surah, int ayah})>[];

    for (final e in _entries) {
      if (e.phonetic.startsWith(q) || e.plain.startsWith(q)) {
        prefixMatches.add((surah: e.surah, ayah: e.ayah));
      } else if (e.phonetic.contains(q) || e.plain.contains(q)) {
        containsMatches.add((surah: e.surah, ayah: e.ayah));
      }
    }

    final results = <({int surah, int ayah})>[
      ...prefixMatches,
      ...containsMatches,
    ];
    if (results.length >= limit) {
      return results.sublist(0, limit);
    }

    if (results.length < 5 && q.length >= 6) {
      final qGrams = _trigrams(q);
      if (qGrams.isNotEmpty) {
        final seen = {for (final r in results) r.surah * 1000 + r.ayah};
        final scored = <({int surah, int ayah, double score})>[];
        final minHits = (qGrams.length * 0.55).ceil();

        for (final e in _entries) {
          if (seen.contains(e.surah * 1000 + e.ayah)) {
            continue;
          }
          var hits = 0;
          for (final g in qGrams) {
            if (e.phonetic.contains(g)) {
              hits++;
            }
          }
          if (hits >= minHits) {
            scored.add(
              (
                surah: e.surah,
                ayah: e.ayah,
                score: hits / qGrams.length,
              ),
            );
          }
        }
        scored.sort((a, b) => b.score.compareTo(a.score));
        for (final s in scored) {
          if (results.length >= limit) {
            break;
          }
          results.add((surah: s.surah, ayah: s.ayah));
        }
      }
    }

    return results.length > limit ? results.sublist(0, limit) : results;
  }

  static List<String> _trigrams(String s) {
    final seen = <String>{};
    for (var i = 0; i <= s.length - 3; i++) {
      seen.add(s.substring(i, i + 3));
    }
    return seen.toList();
  }
}

class _AyahEntry {
  const _AyahEntry({
    required this.surah,
    required this.ayah,
    required this.phonetic,
    required this.plain,
  });

  final int surah;
  final int ayah;
  final String phonetic;
  final String plain;
}
