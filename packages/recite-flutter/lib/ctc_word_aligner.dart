import 'dart:convert';
import 'dart:io' show gzip;
import 'dart:math' as math;
import 'dart:typed_data';

import 'recite_flutter.dart' show AudioListener;

/// One word aligned to an audio recording via CTC Viterbi forced alignment.
class AlignedWord {
  /// 1-based surah number (0 if aligning arbitrary words without a surah).
  final int surah;

  /// 1-based ayah number (0 if aligning arbitrary words without an ayah).
  final int ayah;

  /// 0-based word index within the ayah.
  final int word;

  /// Word start timestamp in milliseconds relative to the start of the audio.
  final int startMs;

  /// Word end timestamp in milliseconds relative to the start of the audio.
  final int endMs;

  /// Mean per-frame log-probability across the word's aligned frames.
  final double avgLogProb;

  const AlignedWord({
    required this.word,
    required this.startMs,
    required this.endMs,
    this.surah = 0,
    this.ayah = 0,
    this.avgLogProb = 0.0,
  });

  @override
  bool operator ==(Object other) =>
      other is AlignedWord &&
      other.surah == surah &&
      other.ayah == ayah &&
      other.word == word &&
      other.startMs == startMs &&
      other.endMs == endMs;

  @override
  int get hashCode => Object.hash(surah, ayah, word, startMs, endMs);

  @override
  String toString() =>
      'AlignedWord($surah:$ayah#$word ${startMs}ms..${endMs}ms)';
}

/// CTC Viterbi forced word aligner (Needleman-Wunsch / Viterbi over frame
/// log-probabilities with leading & trailing garbage states).
///
/// Uses an [AudioListener]'s `[T, K]` log-probability frames (e.g. Tilawa v2
/// via [ZipformerListener]) and the S8 Quran corpus's per-word phonetic
/// spellings to compute exact millisecond `startMs` / `endMs` boundaries for
/// every word in an ayah or surah.
class CtcWordAligner {
  const CtcWordAligner._();

  static const double _negInf = -1e18;

  /// Extracts 0-based word phonetic strings (`wl[1]`) keyed by 1-based ayah
  /// number for [surah] from raw UTF-8 JSON or gzip-compressed
  /// `s8_quran.json.gz` bytes.
  static Map<int, List<String>> extractSurahWordPhonemes(
    List<int> corpusBytes,
    int surah,
  ) {
    final jsonBytes = corpusBytes.length >= 2 &&
            corpusBytes[0] == 0x1f &&
            corpusBytes[1] == 0x8b
        ? gzip.decode(corpusBytes)
        : corpusBytes;
    final map = jsonDecode(utf8.decode(jsonBytes)) as Map<String, dynamic>;
    final surahs = map['surahs'] as List<dynamic>? ?? const [];
    for (final s in surahs) {
      final sm = s as Map<String, dynamic>;
      if (sm['n'] == surah) {
        final result = <int, List<String>>{};
        final ayahs = sm['ayahs'] as List<dynamic>? ?? const [];
        for (final a in ayahs) {
          final am = a as Map<String, dynamic>;
          final ayahNum = am['n'] as int;
          final rawWords = am['w'] as List<dynamic>? ?? const [];
          final words = <String>[];
          for (final w in rawWords) {
            final wl = w as List<dynamic>;
            final phon = (wl.length > 1 && wl[1] is String)
                ? wl[1] as String
                : (wl.length > 2 && wl[2] is String ? wl[2] as String : '');
            words.add(phon);
          }
          result[ayahNum] = words;
        }
        return result;
      }
    }
    return const {};
  }

  /// Formats an ayah's aligned words into the `quran_flutter` SQLite
  /// `timings.words` string format (`"1:startMs:endMs,2:startMs:endMs,..."`,
  /// 1-based word index).
  static String formatQuranFlutterWords(List<AlignedWord> words) =>
      words.map((w) => '${w.word + 1}:${w.startMs}:${w.endMs}').join(',');

  /// Converts an S8 phonetic word string (e.g. `"ررَحِۦۦۦۦم"`) into CTC token
  /// IDs for [tokens] (excluding [blank]).
  static List<int> encodeWordPhonemes(
    String phoneticWord,
    List<String> tokens, {
    int blank = 0,
  }) {
    final tokenToId = <String, int>{};
    for (var i = 0; i < tokens.length; i++) {
      if (i == blank) continue;
      final t = tokens[i];
      if (t.isNotEmpty) {
        tokenToId.putIfAbsent(t, () => i);
      }
    }
    return _encodeWithMap(phoneticWord, tokenToId);
  }

  static List<int> _encodeWithMap(
    String phoneticWord,
    Map<String, int> tokenToId,
  ) {
    final ids = <int>[];
    final units = phoneticWord.codeUnits;
    var i = 0;
    while (i < units.length) {
      final c = units[i];
      // Long vowels in S8 corpus: fatha+alif+, kasra+small_ya+, damma+small_waw+
      if (c == 0x064E && i + 1 < units.length && units[i + 1] == 0x0627) {
        i++;
        while (i < units.length && units[i] == 0x0627) {
          i++;
        }
        final id = tokenToId['\u064E\u0627\u0627'] ?? tokenToId['\u064E'];
        if (id != null) ids.add(id);
        continue;
      }
      if (c == 0x0650 && i + 1 < units.length && units[i + 1] == 0x06E6) {
        i++;
        while (i < units.length && units[i] == 0x06E6) {
          i++;
        }
        final id = tokenToId['\u0650\u06E6\u06E6'] ?? tokenToId['\u0650'];
        if (id != null) ids.add(id);
        continue;
      }
      if (c == 0x064F && i + 1 < units.length && units[i + 1] == 0x06E5) {
        i++;
        while (i < units.length && units[i] == 0x06E5) {
          i++;
        }
        final id = tokenToId['\u064F\u06E5\u06E5'] ?? tokenToId['\u064F'];
        if (id != null) ids.add(id);
        continue;
      }

      final ch = String.fromCharCode(c);
      var id = tokenToId[ch];
      if (id == null) {
        // Fold occasional orthographic variants to their phonetic equivalents.
        switch (c) {
          case 0x0622: // آ
          case 0x0623: // أ
          case 0x0625: // إ
          case 0x0671: // ٱ
            id = tokenToId['ء'];
          case 0x0624: // ؤ
            id = tokenToId['و'];
          case 0x0626: // ئ
          case 0x0649: // ى
            id = tokenToId['ي'];
          case 0x0629: // ة
            id = tokenToId['ت'];
        }
      }
      if (id != null) {
        ids.add(id);
      }
      i++;
    }
    return ids;
  }

  /// Runs CTC Viterbi forced alignment over a single ayah's `[T, kVocab]`
  /// log-probability frames, returning one [AlignedWord] per entry in
  /// [wordPhonemes] in strictly non-decreasing millisecond order.
  ///
  /// Leading and trailing garbage states absorb silence, basmallah, or breaths
  /// outside the target words (costing [garbagePenalty] nats below each frame's
  /// maximum log-probability).
  static List<AlignedWord> alignAyahFrames({
    required Float32List logProbs,
    required int kVocab,
    required int blank,
    required List<String> tokens,
    required List<String> wordPhonemes,
    double frameMs = 40.0,
    int offsetMs = 0,
    int surah = 0,
    int ayah = 0,
    double garbagePenalty = 1.0,
  }) {
    final wordCount = wordPhonemes.length;
    if (wordCount == 0 || kVocab <= 0 || logProbs.length < kVocab) {
      return const [];
    }
    final tFrames = logProbs.length ~/ kVocab;
    if (tFrames == 0) {
      return const [];
    }

    final tokenToId = <String, int>{};
    for (var i = 0; i < tokens.length; i++) {
      if (i == blank) continue;
      final t = tokens[i];
      if (t.isNotEmpty) {
        tokenToId.putIfAbsent(t, () => i);
      }
    }

    // Build CTC state sequence:
    //   [garbage(-1), blank, tok0, blank, tok1, blank, ..., tokN, blank, garbage(-1)]
    final lab = <int>[-1, blank];
    final owner = <int>[-1, -1];
    for (var wi = 0; wi < wordCount; wi++) {
      final ids = _encodeWithMap(wordPhonemes[wi], tokenToId);
      for (final id in ids) {
        lab
          ..add(id)
          ..add(blank);
        owner
          ..add(wi)
          ..add(-1);
      }
    }
    lab.add(-1);
    owner.add(-1);

    final lStates = lab.length;
    if (lStates <= 3) {
      // No mappable tokens; distribute evenly across the slice.
      return _distributeEvenly(
        wordCount: wordCount,
        startMs: offsetMs,
        endMs: offsetMs + (tFrames * frameMs).round(),
        surah: surah,
        ayah: ayah,
      );
    }

    final skip = Uint8List(lStates);
    for (var s = 2; s < lStates; s++) {
      if (s == lStates - 1) {
        // Allow jumping from the final token straight into trailing garbage.
        skip[s] = 1;
      } else if (lab[s] != blank && lab[s] >= 0 && lab[s] != lab[s - 2]) {
        skip[s] = 1;
      }
    }

    var d = Float32List(lStates)..fillRange(0, lStates, _negInf);
    var nd = Float32List(lStates);
    final bp = Uint8List(tFrames * lStates);

    for (var t = 0; t < tFrames; t++) {
      final row = t * kVocab;
      var mx = -double.infinity;
      for (var k = 0; k < kVocab; k++) {
        final v = logProbs[row + k];
        if (v > mx) mx = v;
      }
      final garb = mx - garbagePenalty;
      final bpRow = t * lStates;

      if (t == 0) {
        for (var s = 0; s < lStates; s++) {
          if (s <= 2) {
            final em = lab[s] < 0 ? garb : logProbs[row + lab[s]];
            nd[s] = em;
          } else {
            nd[s] = _negInf;
          }
          bp[bpRow + s] = 0;
        }
      } else {
        for (var s = 0; s < lStates; s++) {
          var best = d[s];
          var step = 0;
          if (s > 0 && d[s - 1] > best) {
            best = d[s - 1];
            step = 1;
          }
          if (skip[s] != 0 && d[s - 2] > best) {
            best = d[s - 2];
            step = 2;
          }
          bp[bpRow + s] = step;
          final em = lab[s] < 0 ? garb : logProbs[row + lab[s]];
          nd[s] = best <= _negInf * 0.5 ? _negInf : best + em;
        }
      }
      final tmp = d;
      d = nd;
      nd = tmp;
    }

    // Pick best ending state among final token, trailing blank, trailing garbage.
    var bestS = lStates - 3;
    for (var s = lStates - 2; s < lStates; s++) {
      if (d[s] > d[bestS]) {
        bestS = s;
      }
    }
    if (d[bestS] <= _negInf * 0.5) {
      return _distributeEvenly(
        wordCount: wordCount,
        startMs: offsetMs,
        endMs: offsetMs + (tFrames * frameMs).round(),
        surah: surah,
        ayah: ayah,
      );
    }

    // Backtrack to collect [minFrame, maxFrame] and log-prob stats per word.
    final minF = List<int>.filled(wordCount, tFrames);
    final maxF = List<int>.filled(wordCount, -1);
    final lpSum = List<double>.filled(wordCount, 0.0);
    final lpCnt = List<int>.filled(wordCount, 0);

    var s = bestS;
    for (var t = tFrames - 1; t >= 0; t--) {
      final w = owner[s];
      if (w >= 0) {
        if (t < minF[w]) minF[w] = t;
        if (t > maxF[w]) maxF[w] = t;
        lpSum[w] += logProbs[t * kVocab + lab[s]];
        lpCnt[w]++;
      }
      s -= bp[t * lStates + s];
      if (s < 0) s = 0;
    }

    final totalEndMs = offsetMs + (tFrames * frameMs).round();
    final starts = List<int>.filled(wordCount, -1);
    final ends = List<int>.filled(wordCount, -1);
    for (var w = 0; w < wordCount; w++) {
      if (maxF[w] >= 0) {
        starts[w] = offsetMs + (minF[w] * frameMs).round();
        ends[w] = offsetMs + ((maxF[w] + 1) * frameMs).round();
      }
    }

    // Fill any unvisited words monotonically between their nearest aligned
    // neighbors so every word in the ayah gets a valid non-empty span.
    var w = 0;
    while (w < wordCount) {
      if (starts[w] >= 0) {
        w++;
        continue;
      }
      final runStart = w;
      while (w < wordCount && starts[w] < 0) {
        w++;
      }
      final runEnd = w; // exclusive
      final leftMs = runStart > 0 ? ends[runStart - 1] : offsetMs;
      final rightMs = runEnd < wordCount ? starts[runEnd] : totalEndMs;
      final span = math.max(rightMs - leftMs, runEnd - runStart);
      final count = runEnd - runStart;
      for (var i = 0; i < count; i++) {
        starts[runStart + i] = leftMs + (span * i ~/ count);
        ends[runStart + i] = leftMs + (span * (i + 1) ~/ count);
      }
    }

    // Make adjacent word spans contiguous (no dead gaps between words) and
    // guarantee non-zero duration.
    final out = <AlignedWord>[];
    for (var i = 0; i < wordCount; i++) {
      final start = starts[i];
      final rawEnd = (i + 1 < wordCount && starts[i + 1] > start)
          ? starts[i + 1]
          : ends[i];
      final end = math.max(rawEnd, start + 1);
      out.add(
        AlignedWord(
          surah: surah,
          ayah: ayah,
          word: i,
          startMs: start,
          endMs: end,
          avgLogProb: lpCnt[i] > 0 ? lpSum[i] / lpCnt[i] : 0.0,
        ),
      );
    }
    return out;
  }

  static List<AlignedWord> _distributeEvenly({
    required int wordCount,
    required int startMs,
    required int endMs,
    required int surah,
    required int ayah,
  }) {
    final span = math.max(endMs - startMs, wordCount);
    return [
      for (var i = 0; i < wordCount; i++)
        AlignedWord(
          surah: surah,
          ayah: ayah,
          word: i,
          startMs: startMs + (span * i ~/ wordCount),
          endMs: startMs + (span * (i + 1) ~/ wordCount),
        ),
    ];
  }

  /// Runs [listener] once over [pcm16k] (16 kHz mono float32 in `[-1, 1]`),
  /// slices the resulting `[T, K]` log-probs per ayah using [ayahStartMs], and
  /// performs CTC Viterbi forced word alignment for every ayah in [surah].
  ///
  /// [ayahStartMs] maps 1-based ayah numbers to their start timestamp in ms
  /// (and may include a sentinel key like `999` for the surah end timestamp).
  static Map<int, List<AlignedWord>> alignSurah({
    required AudioListener listener,
    required Float32List pcm16k,
    required int surah,
    required Map<int, List<String>> ayahWordPhonemes,
    required Map<int, int> ayahStartMs,
    double frameMs = 40.0,
    int pushChunkSamples = 16000,
    double garbagePenalty = 1.0,
  }) {
    if (pcm16k.isEmpty || ayahWordPhonemes.isEmpty) {
      return const {};
    }

    listener.reset();
    final chunks = <Float32List>[];
    var totalFloats = 0;
    for (var offset = 0; offset < pcm16k.length; offset += pushChunkSamples) {
      final end = math.min(offset + pushChunkSamples, pcm16k.length);
      final slice = Float32List.sublistView(pcm16k, offset, end);
      final rows = listener.push(slice);
      if (rows.isNotEmpty) {
        chunks.add(rows);
        totalFloats += rows.length;
      }
    }
    final tail = listener.flush();
    if (tail.isNotEmpty) {
      chunks.add(tail);
      totalFloats += tail.length;
    }

    final k = listener.k;
    if (k <= 0 || totalFloats < k) {
      return const {};
    }

    final allLp = Float32List(totalFloats);
    var pos = 0;
    for (final c in chunks) {
      allLp.setAll(pos, c);
      pos += c.length;
    }
    final totalFrames = totalFloats ~/ k;
    final totalDurationMs = (pcm16k.length / 16.0).round();

    final sortedAyahs = ayahWordPhonemes.keys.toList()..sort();
    final endSentinelMs = ayahStartMs[999];
    final result = <int, List<AlignedWord>>{};

    for (var i = 0; i < sortedAyahs.length; i++) {
      final ayah = sortedAyahs[i];
      final words = ayahWordPhonemes[ayah];
      if (words == null || words.isEmpty) continue;

      final startMs = ayahStartMs[ayah] ?? 0;
      int endMs;
      if (i + 1 < sortedAyahs.length &&
          ayahStartMs.containsKey(sortedAyahs[i + 1])) {
        endMs = ayahStartMs[sortedAyahs[i + 1]]!;
      } else if (endSentinelMs != null && endSentinelMs > startMs) {
        endMs = endSentinelMs;
      } else {
        endMs = totalDurationMs;
      }

      final startFrame = (startMs / frameMs).floor().clamp(0, totalFrames - 1);
      final endFrame = (endMs / frameMs).ceil().clamp(startFrame + 1, totalFrames);
      final sliceLp = Float32List.sublistView(
        allLp,
        startFrame * k,
        endFrame * k,
      );

      result[ayah] = alignAyahFrames(
        logProbs: sliceLp,
        kVocab: k,
        blank: listener.blank,
        tokens: listener.tokens,
        wordPhonemes: words,
        frameMs: frameMs,
        offsetMs: (startFrame * frameMs).round(),
        surah: surah,
        ayah: ayah,
        garbagePenalty: garbagePenalty,
      );
    }
    return result;
  }
}
