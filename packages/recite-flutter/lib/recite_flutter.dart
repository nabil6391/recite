/// High-level Flutter / Dart wrapper around native `recite-core` (Rust).
///
/// Errors: a call the native side rejects (wrong profile, invalid value) or that hit a Rust panic throws [ReciteException]. After a
/// panic the native handle is poisoned: every later call on it throws too; dispose it and create a new one.
library recite_flutter;

export 'ctc_word_aligner.dart';
export 'lead_cursor.dart';
export 'recite_tracker_controller.dart';
export 'recite_worker.dart';
export 'voice_ayah_index.dart';

import 'dart:convert';
import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';
import 'package:ffi/ffi.dart';

import 'recite_core_bindings.dart' as n;

export 'recite_core_bindings.dart' show ReciteCoreBindings, ReciteHostConfig;

/// recite-core rejected a call, or it failed (a poisoned handle after a native panic).
class ReciteException implements Exception {
  final String message;
  const ReciteException(this.message);
  @override
  String toString() => 'ReciteException: $message';
}

DynamicLibrary openReciteCore() {
  if (Platform.isIOS) {
    try {
      return DynamicLibrary.open('recite_flutter.framework/recite_flutter');
    } catch (_) {
      return DynamicLibrary.process();
    }
  }
  if (Platform.isMacOS) {
    try {
      return DynamicLibrary.open('librecite_core.dylib');
    } catch (_) {
      return DynamicLibrary.process();
    }
  }
  if (Platform.isAndroid || Platform.isLinux) {
    return DynamicLibrary.open('librecite_core.so');
  }
  if (Platform.isWindows) {
    return DynamicLibrary.open('recite_core.dll');
  }
  throw UnsupportedError('Unsupported platform: ${Platform.operatingSystem}');
}

const int _stateError = 255;

class PortableWord {
  final int surah;
  final int ayah;
  final int word;
  final int count;
  final double frac;

  const PortableWord({
    required this.surah,
    required this.ayah,
    required this.word,
    required this.count,
    required this.frac,
  });

  factory PortableWord._fromNative(n.RecitePortableWord w) => PortableWord(
        surah: w.surah,
        ayah: w.ayah,
        word: w.word,
        count: w.count,
        frac: w.frac,
      );

  /// A native copy (free with calloc.free).
  Pointer<n.RecitePortableWord> _toNative() {
    final p = calloc<n.RecitePortableWord>();
    p.ref
      ..surah = surah
      ..ayah = ayah
      ..word = word
      ..count = count
      ..frac = frac;
    return p;
  }
}

enum TrackerState { tracking, searching }

TrackerState _state(int s, String what) {
  if (s == _stateError) throw ReciteException('$what failed');
  return s == 1 ? TrackerState.searching : TrackerState.tracking;
}

void _status(int s, String what) {
  if (s != 0) throw ReciteException('$what failed');
}

/// Reads a native text getter (`f(buf, cap)` returns the full length in bytes).
String _text(int Function(Pointer<Char>, int) f) {
  final len = f(nullptr, 0);
  if (len == 0) return '';
  final buf = calloc<Uint8>(len + 1);
  try {
    f(buf.cast<Char>(), len + 1);
    return utf8.decode(buf.asTypedList(len), allowMalformed: true);
  } finally {
    calloc.free(buf);
  }
}

/// A tracker update (TS TrackerUpdate): the cursor if it moved, the eager ayah-start `candidate` (`at` the word it reached,
/// `candidateFrom` its ayah's first word), and for letters `pending` (call [ReciteHost.resume]) and the `needle`.
class TrackerUpdate {
  final PortableWord? cursor;
  final PortableWord? candidate;
  final PortableWord? candidateFrom;
  final int cursorWord;
  final TrackerState state;
  final bool located;
  final bool pending;
  final String? needle;

  /// While finding the place: how many places in the Quran fit what was heard ("N found"; 0 once locked).
  final int found;

  const TrackerUpdate({
    required this.cursor,
    this.candidate,
    this.candidateFrom,
    required this.cursorWord,
    required this.state,
    required this.located,
    this.pending = false,
    this.needle,
    this.found = 0,
  });

  factory TrackerUpdate._fromNative(n.ReciteTrackerUpdate u, String what, {String? needle}) {
    if (u.error != 0) throw ReciteException('$what failed (rejected, or the handle is poisoned)');
    return TrackerUpdate(
      cursor: u.has_cursor != 0 ? PortableWord._fromNative(u.cursor) : null,
      candidate: u.has_candidate != 0 ? PortableWord._fromNative(u.candidate) : null,
      candidateFrom: u.has_candidate != 0 ? PortableWord._fromNative(u.candidate_from) : null,
      cursorWord: u.cursor_word,
      state: u.state == 1 ? TrackerState.searching : TrackerState.tracking,
      located: u.located != 0,
      pending: u.pending != 0,
      needle: needle,
      found: u.found,
    );
  }
}

/// Native strings in, freed after the call.
class _Strings {
  final Pointer<Pointer<Char>> ptr;
  final List<Pointer<Utf8>> _allocs;
  final int length;

  _Strings._(this.ptr, this._allocs, this.length);

  factory _Strings(List<String>? xs) {
    if (xs == null || xs.isEmpty) return _Strings._(nullptr, const [], 0);
    final p = calloc<Pointer<Char>>(xs.length);
    final allocs = <Pointer<Utf8>>[];
    for (var i = 0; i < xs.length; i++) {
      final s = xs[i].toNativeUtf8();
      allocs.add(s);
      p[i] = s.cast<Char>();
    }
    return _Strings._(p, allocs, xs.length);
  }

  void free() {
    for (final s in _allocs) {
      calloc.free(s);
    }
    if (ptr != nullptr) calloc.free(ptr);
  }
}

/// A token batch in native memory (syms, their times, frames), freed after the call.
class _Batch {
  final _Strings syms;
  final Pointer<Double> at;
  final Pointer<Float> lp;
  final int tFrames;

  _Batch._(this.syms, this.at, this.lp, this.tFrames);

  factory _Batch(List<String> syms, Float64List at, Float32List? lp, int kVocab) {
    if (at.length != syms.length) {
      throw ArgumentError('at.length (${at.length}) must equal syms.length (${syms.length})');
    }
    final atPtr = at.isEmpty ? nullptr : calloc<Double>(at.length);
    if (atPtr != nullptr) atPtr.asTypedList(at.length).setAll(0, at);
    final lpPtr = _frames(lp);
    final tFrames = (lp != null && kVocab > 0) ? lp.length ~/ kVocab : 0;
    return _Batch._(_Strings(syms), atPtr, lpPtr, tFrames);
  }

  void free() {
    syms.free();
    if (at != nullptr) calloc.free(at);
    if (lp != nullptr) calloc.free(lp);
  }
}

Pointer<Float> _frames(Float32List? lp) {
  if (lp == null || lp.isEmpty) return nullptr;
  final p = calloc<Float>(lp.length);
  p.asTypedList(lp.length).setAll(0, lp);
  return p;
}

class QuranCorpus implements Finalizable {
  static final _finalizers = <n.ReciteCoreBindings, NativeFinalizer>{};
  final n.ReciteCoreBindings _b;
  final Pointer<n.ReciteCorpus> _ptr;
  bool _disposed = false;

  QuranCorpus._(this._b, this._ptr) {
    _finalizers.putIfAbsent(_b, () => NativeFinalizer(_b.addresses.recite_corpus_free.cast())).attach(this, _ptr.cast(), detach: this);
  }

  factory QuranCorpus.fromJsonString(String json, {n.ReciteCoreBindings? bindings}) =>
      QuranCorpus.fromJsonBytes(utf8.encode(json), bindings: bindings);

  /// Parses raw UTF-8 bytes of `s8_quran.json` v2 directly into native memory
  /// without round-tripping through a multi-megabyte Dart [String].
  factory QuranCorpus.fromJsonBytes(List<int> utf8Bytes, {n.ReciteCoreBindings? bindings}) {
    final b = bindings ?? n.ReciteCoreBindings(openReciteCore());
    final ptr = calloc<Uint8>(utf8Bytes.length);
    try {
      ptr.asTypedList(utf8Bytes.length).setAll(0, utf8Bytes);
      final corpus = b.recite_corpus_from_json(ptr, utf8Bytes.length);
      if (corpus == nullptr) {
        throw FormatException('Failed to parse s8_quran.json v2');
      }
      return QuranCorpus._(b, corpus);
    } finally {
      calloc.free(ptr);
    }
  }

  void _checkAlive() {
    if (_disposed) throw StateError('QuranCorpus has been disposed');
  }

  int get wordCount { _checkAlive(); return _b.recite_corpus_word_count(_ptr); }
  bool hasAyah(int surah, int ayah) { _checkAlive(); return _b.recite_corpus_has_ayah(_ptr, surah, ayah) != 0; }
  int ayahFirstWord(int surah, int ayah) { _checkAlive(); return _b.recite_corpus_ayah_first_word(_ptr, surah, ayah); }
  int ayahWordCount(int surah, int ayah) { _checkAlive(); return _b.recite_corpus_ayah_word_count(_ptr, surah, ayah); }
  int wordIndex(int surah, int ayah, int word) { _checkAlive(); return _b.recite_corpus_word_index(_ptr, surah, ayah, word); }
  PortableWord portableWord(int wordIndex) { _checkAlive(); return PortableWord._fromNative(_b.recite_corpus_portable_word(_ptr, wordIndex)); }

  /// Corpus word index of a portable word (the word clamped to the ayah's last; -1 = no such ayah).
  int wordOf(PortableWord at) {
    _checkAlive();
    final p = at._toNative();
    try {
      return _b.recite_corpus_word_of(_ptr, p.ref);
    } finally {
      calloc.free(p);
    }
  }

  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _finalizers[_b]?.detach(this);
    _b.recite_corpus_free(_ptr);
  }
}

/// TS setHint / setPage page arguments in native form; [free] after the call.
class _Page {
  final Pointer<n.RecitePortableWord> anchor;
  _Page(PortableWord? a) : anchor = a == null ? nullptr : a._toNative();
  void free() {
    if (anchor != nullptr) calloc.free(anchor);
  }
}

/// The phoneme-profile tracker (charDp, optionally with the Viterbi follower).
class ReciteTracker implements Finalizable {
  static final _finalizers = <n.ReciteCoreBindings, NativeFinalizer>{};
  final n.ReciteCoreBindings _b;
  final Pointer<n.ReciteTracker> _ptr;
  bool _disposed = false;

  ReciteTracker._(this._b, this._ptr) {
    _finalizers.putIfAbsent(_b, () => NativeFinalizer(_b.addresses.recite_tracker_free.cast())).attach(this, _ptr.cast(), detach: this);
  }

  factory ReciteTracker.create(
    QuranCorpus corpus, {
    List<String>? viterbiUnits,
    int blank = 0,
  }) {
    corpus._checkAlive();
    final b = corpus._b;
    final units = _Strings(viterbiUnits);
    try {
      final ptr = b.recite_tracker_new(corpus._ptr, units.ptr, units.length, blank);
      if (ptr == nullptr) throw ReciteException('recite_tracker_new failed');
      return ReciteTracker._(b, ptr);
    } finally {
      units.free();
    }
  }

  void _checkAlive() {
    if (_disposed) throw StateError('ReciteTracker has been disposed');
  }

  /// TS setHint(surah, ayah, last, around, anchor).
  TrackerState setHint(
    int surah,
    int ayah, {
    int? lastSurah,
    int? lastAyah,
    int? around0Surah,
    int? around0Ayah,
    int? around1Surah,
    int? around1Ayah,
    PortableWord? anchor,
  }) {
    _checkAlive();
    final pg = _Page(anchor);
    try {
      return _state(
        _b.recite_tracker_set_hint(_ptr, surah, ayah, lastSurah ?? -1, lastAyah ?? -1, around0Surah ?? -1,
            around0Ayah ?? -1, around1Surah ?? -1, around1Ayah ?? -1, pg.anchor),
        'setHint',
      );
    } finally {
      pg.free();
    }
  }

  void reset({bool global = false}) {
    _checkAlive();
    _status(_b.recite_tracker_reset(_ptr, global ? 1 : 0), 'reset');
  }

  /// Put the tracker on a word (manual seek).
  TrackerUpdate track(PortableWord at) {
    _checkAlive();
    final p = at._toNative();
    try {
      return TrackerUpdate._fromNative(_b.recite_tracker_track(_ptr, p.ref), 'track');
    } finally {
      calloc.free(p);
    }
  }

  TrackerUpdate consumeBatch({
    required List<String> syms,
    required Float64List at,
    Float32List? lp,
    int kVocab = 0,
  }) {
    _checkAlive();
    final batch = _Batch(syms, at, lp, kVocab);
    try {
      return TrackerUpdate._fromNative(
        _b.recite_tracker_consume_batch(_ptr, batch.syms.ptr, batch.at, batch.syms.length, batch.lp, batch.tFrames, kVocab),
        'consumeBatch',
      );
    } finally {
      batch.free();
    }
  }

  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _finalizers[_b]?.detach(this);
    _b.recite_tracker_free(_ptr);
  }
}

/// The tracking profile (TS ReciteConfig.space).
enum TrackerSpace { phonemes, letters }

/// Streaming CTC greedy decoder turning frame log-probs (`T x K`) into `(syms, at)` for [ReciteHost.feed].
class CtcGreedyDecoder {
  final List<String> units;
  final int blank;
  final double frameSec;
  int _prev = -1;
  int _frameOffset = 0;

  CtcGreedyDecoder({
    required this.units,
    this.blank = 0,
    this.frameSec = 0.04,
  });

  void reset() {
    _prev = -1;
    _frameOffset = 0;
  }

  /// Decodes `lp` (`tFrames * kVocab` row-major) into collapsed non-blank symbols and timestamps (seconds).
  ({List<String> syms, Float64List at}) decode(Float32List lp, int kVocab) {
    if (kVocab <= 0 || lp.length < kVocab) {
      return (syms: const [], at: Float64List(0));
    }
    final tFrames = lp.length ~/ kVocab;
    final syms = <String>[];
    final times = <double>[];
    for (var t = 0; t < tFrames; t++) {
      final base = t * kVocab;
      var bestId = 0;
      var bestVal = lp[base];
      for (var k = 1; k < kVocab; k++) {
        final v = lp[base + k];
        if (v > bestVal) {
          bestVal = v;
          bestId = k;
        }
      }
      if (bestId != blank && bestId != _prev && bestId < units.length) {
        syms.add(units[bestId]);
        times.add((_frameOffset + t) * frameSec);
      }
      _prev = bestId;
    }
    _frameOffset += tFrames;
    return (syms: syms, at: Float64List.fromList(times));
  }
}

class HostFeedResult {
  final TrackerUpdate tracker;
  final String transcript;

  const HostFeedResult({
    required this.tracker,
    this.transcript = '',
  });
}

class ReciteHost implements Finalizable {
  static final _finalizers = <n.ReciteCoreBindings, NativeFinalizer>{};
  final n.ReciteCoreBindings _b;
  final Pointer<n.ReciteHost> _ptr;
  bool _disposed = false;

  ReciteHost._(this._b, this._ptr) {
    _finalizers.putIfAbsent(_b, () => NativeFinalizer(_b.addresses.recite_host_free.cast())).attach(this, _ptr.cast(), detach: this);
  }

  factory ReciteHost.create(
    QuranCorpus corpus, {
    List<String>? units,
    int blank = 0,
    bool viterbi = false,
  }) {
    corpus._checkAlive();
    final b = corpus._b;
    final us = _Strings(units);
    try {
      final ptr = b.recite_host_new(corpus._ptr, us.ptr, us.length, blank, viterbi ? 1 : 0);
      if (ptr == nullptr) throw ReciteException('recite_host_new failed');
      return ReciteHost._(b, ptr);
    } finally {
      us.free();
    }
  }

  /// The defaults (CHARDP_CONFIG, VITERBI_DEFAULTS, DEFAULT_WINDOW) as a native config to edit.
  static n.ReciteHostConfig defaultConfig(QuranCorpus corpus) => corpus._b.recite_host_config_default();

  /// A host with the full native configuration: starts from [defaultConfig], applies [space],
  /// [viterbi], [viterbiSep], then [configure] (any tuning field, 0 included).
  factory ReciteHost.createWithConfig(
    QuranCorpus corpus, {
    List<String>? units,
    int blank = 0,
    TrackerSpace space = TrackerSpace.phonemes,
    bool viterbi = false,
    String? viterbiSep,
    void Function(n.ReciteHostConfig cfg)? configure,
  }) {
    corpus._checkAlive();
    final b = corpus._b;
    final cfg = b.recite_host_config_default();
    cfg.space = space.index;
    cfg.viterbi = viterbi ? 1 : 0;
    final sepPtr = viterbiSep == null ? nullptr : viterbiSep.toNativeUtf8();
    cfg.viterbi_sep = sepPtr.cast<Char>();
    configure?.call(cfg);
    final us = _Strings(units);
    try {
      final ptr = b.recite_host_new_with_config(corpus._ptr, us.ptr, us.length, blank, cfg);
      if (ptr == nullptr) throw ReciteException('recite_host_new_with_config failed (invalid config)');
      return ReciteHost._(b, ptr);
    } finally {
      us.free();
      if (sepPtr != nullptr) calloc.free(sepPtr);
    }
  }

  void _checkAlive() {
    if (_disposed) throw StateError('ReciteHost has been disposed');
  }

  /// TS setPage(first, last, around, anchor). Letters: the anchor goes to [anchor], else the page's top, every time.
  TrackerState setPage(
    int surah,
    int ayah, {
    int? lastSurah,
    int? lastAyah,
    int? around0Surah,
    int? around0Ayah,
    int? around1Surah,
    int? around1Ayah,
    PortableWord? anchor,
  }) {
    _checkAlive();
    final pg = _Page(anchor);
    try {
      return _state(
        _b.recite_host_set_page(_ptr, surah, ayah, lastSurah ?? -1, lastAyah ?? -1, around0Surah ?? -1, around0Ayah ?? -1,
            around1Surah ?? -1, around1Ayah ?? -1, pg.anchor),
        'setPage',
      );
    } finally {
      pg.free();
    }
  }

  TrackerState reset({bool global = false}) {
    _checkAlive();
    return _state(_b.recite_host_reset(_ptr, global ? 1 : 0), 'reset');
  }

  void search({bool global = false}) {
    _checkAlive();
    _status(_b.recite_host_search(_ptr, global ? 1 : 0), 'search');
  }

  /// Put the cursor on a word (manual seek).
  HostFeedResult track(PortableWord at) {
    _checkAlive();
    final p = at._toNative();
    try {
      return _result(_b.recite_host_track(_ptr, p.ref), 'track');
    } finally {
      calloc.free(p);
    }
  }

  /// Following an imam in prayer (a prayer view): Al-Fatiha expected every rak'ah, the surah resumed after it.
  void setPrayer(bool on) {
    _checkAlive();
    _status(_b.recite_host_set_prayer(_ptr, on ? 1 : 0), 'setPrayer');
  }

  void vadEvent({required bool isOn, required double atSec}) {
    _checkAlive();
    _status(_b.recite_host_vad_event(_ptr, isOn ? 1 : 0, atSec), 'vadEvent');
  }

  /// Letters: one feed, the open segment's transcript ([text] null = none new) and the batch's frames. When the result's
  /// tracker update says `pending`, call [resume] (after any page turn) until it does not.
  HostFeedResult feedLetterSegment({
    String? text,
    required int segment,
    Float32List? lp,
    int kVocab = 0,
    bool isFinish = false,
  }) {
    _checkAlive();
    final tPtr = text == null ? nullptr : text.toNativeUtf8();
    final lpPtr = _frames(lp);
    final tFrames = (lp != null && kVocab > 0) ? lp.length ~/ kVocab : 0;
    try {
      return _result(
        _b.recite_host_feed_letter_segment(_ptr, tPtr.cast<Char>(), segment, lpPtr, tFrames, kVocab, isFinish ? 1 : 0),
        'feedLetterSegment',
      );
    } finally {
      if (tPtr != nullptr) calloc.free(tPtr);
      if (lpPtr != nullptr) calloc.free(lpPtr);
    }
  }

  /// TS resume: letters, the rest of the last feed's tracker inputs.
  HostFeedResult resume() {
    _checkAlive();
    return _result(_b.recite_host_resume(_ptr), 'resume');
  }

  HostFeedResult feed({
    required List<String> syms,
    required Float64List at,
    Float32List? lp,
    int kVocab = 0,
    bool isFinish = false,
  }) {
    _checkAlive();
    final batch = _Batch(syms, at, lp, kVocab);
    try {
      return _result(
        _b.recite_host_feed(_ptr, batch.syms.ptr, batch.at, batch.syms.length, batch.lp, batch.tFrames, kVocab, isFinish ? 1 : 0),
        'feed',
      );
    } finally {
      batch.free();
    }
  }

  HostFeedResult _result(n.ReciteTrackerUpdate u, String what) {
    final needle = (u.error == 0 && u.has_needle != 0)
        ? _text((buf, cap) => _b.recite_host_last_text(_ptr, 1, buf, cap))
        : null;
    final upd = TrackerUpdate._fromNative(u, what, needle: needle);
    final transcript = _text((buf, cap) => _b.recite_host_last_text(_ptr, 0, buf, cap));
    return HostFeedResult(tracker: upd, transcript: transcript);
  }

  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _finalizers[_b]?.detach(this);
    _b.recite_host_free(_ptr);
  }
}

/// 'ا2' -> 'اا', 'ل' -> 'ل': a unit's trailing run length repeats its text (TS expandUnit); a P8x2 head's units decode to these.
String expandUnit(String u) {
  final m = RegExp(r'^(.+?)(\d+)$').firstMatch(u);
  return m == null ? u : m.group(1)! * int.parse(m.group(2)!);
}

/// Tilawa v2's tokens (inventory 'tilawa-atomic-v3') in the S8 corpus's phoneme spelling (TS v2Tokens.ts): index i = token id i, 0 = blank ('').
List<String> tilawaV2Tokens(String manifestTokens) {
  const fatha = '\u064E', kasra = '\u0650', damma = '\u064F';
  const toQps = {
    'a': fatha, 'i': kasra, 'u': damma,
    'A': '$fatha\u0627\u0627', 'I': '$kasra\u06E6\u06E6', 'U': '$damma\u06E5\u06E5',
    '|': ' ', '~': '',
  };
  return ['', for (final r in manifestTokens.runes) toQps[String.fromCharCode(r)] ?? String.fromCharCode(r)];
}

/// Tilawa's listener on the device (our ternary Tilawa v2 Lite / Tiny, CC BY 4.0, and our P8x2 phoneme heads): the Rust core with its own
/// front end on the CPU's SIMD (NEON on phones), no ONNX Runtime; the same rows as the web app. [push] 16 kHz audio, get rows of log-probs
/// (40 ms each), decode them with a [CtcGreedyDecoder] on [tokens] / [blank] and feed the [ReciteHost] (lp = the rows, kVocab = [k]).
/// One listener at a time per process.
///
/// ```dart
/// final man = jsonDecode(manifestJson);            // tilawa-v2-lite-c16-l128-int8-1.json
/// final tz = ZipformerListener.create(weights: liteBytes, manifest: man);   // or head: i1HeadBytes, units: i1Units (Tilawa v2 Lite Tajweed)
/// final dec = CtcGreedyDecoder(units: tz.tokens, blank: tz.blank);
/// final lp = tz.push(samples);
/// final b = dec.decode(lp, tz.k);
/// host.feed(syms: b.syms, at: b.at, lp: lp, kVocab: tz.k);
/// ```
/// Seconds per Tilawa row (40 ms).
const double _tzFrameSec = 0.04;

/// What [ReciteTrackerController.feedAudio] needs of a native audio listener: [ZipformerListener] and [FastConformerListener].
abstract class AudioListener {
  /// Classes per row (the CTC vocab with its blank, or the head's K).
  int get k;
  /// What each row index decodes to ('' for the blank).
  List<String> get tokens;
  int get blank;
  /// The kernel running: 0 r8 (8-bit dot product), 6 r8mm (8-bit matrix multiply, aarch64 i8mm), 4 r16, 1 i16, 2 f32.
  int get mode;
  /// Rows emitted since the last [reset] (40 ms each).
  int get frames;
  /// The smoothed mic input level, 0..1, as of the last [feed].
  double get level;
  /// The input stayed near zero for the last 3 s of audio fed (the "can't hear you" hint).
  bool get isSilent;
  /// A new recitation.
  void reset();
  /// 16 kHz mono samples in [-1, 1]: the rows of every step they complete ([rows * k] log-probs, possibly empty).
  Float32List push(Float32List samples);
  /// End of the recitation: the remaining rows.
  Float32List flush();
  /// [push], greedy-decode and feed [host] in one native call; see [ZipformerListener.feed].
  HostFeedResult feed(ReciteHost host, Float32List samples, {bool withLp = false, bool finish = false});
  void dispose();
}

class ZipformerListener implements Finalizable, AudioListener {
  static final _finalizers = <n.ReciteCoreBindings, NativeFinalizer>{};
  final n.ReciteCoreBindings _b;
  final Pointer<n.ReciteZipformer> _ptr;
  bool _disposed = false;
  Pointer<Float> _buf = nullptr;
  int _cap = 0;

  /// Classes per row (the CTC vocab with its blank, or the head's K).
  @override
  final int k;
  /// What each row index decodes to ('' for the blank): the v2 tokens, or the head's units expanded.
  @override
  final List<String> tokens;
  @override
  final int blank;

  ZipformerListener._(this._b, this._ptr, this.k, this.tokens, this.blank) {
    _finalizers.putIfAbsent(_b, () => NativeFinalizer(_b.addresses.recite_zipformer_free.cast())).attach(this, _ptr.cast(), detach: this);
  }

  /// [weights]: tilawa_v2_lite_tern_tz.bin or tilawa_v2_tiny_tern_tz.bin; [manifest]: the tier manifest, parsed (tokens, blank,
  /// fbank.padValue); [head] + [units]: a P8x2 head file and its units JSON, parsed ({units, blank}): the rows are then the head's
  /// (Tilawa v2 Lite Tajweed: the i1 head; P8: the final one). [mode]: null = the fastest kernel for this CPU. [gpu]: the encoder on the
  /// GPU (Vulkan / Metal; a library built with cargo feature `gpu`), the front end ([mode]) and a head on the CPU; [mode] reads 10.
  factory ZipformerListener.create({
    required Uint8List weights,
    required Map<String, dynamic> manifest,
    Uint8List? head,
    Map<String, dynamic>? units,
    int? mode,
    bool gpu = false,
    n.ReciteCoreBindings? bindings,
  }) {
    if ((head == null) != (units == null)) throw ArgumentError('a head needs its units, and units a head');
    final b = bindings ?? n.ReciteCoreBindings(openReciteCore());
    final pad = ((manifest['fbank'] as Map)['padValue'] as num).toDouble();
    final w = calloc<Uint8>(weights.length);
    final h = head == null ? nullptr : calloc<Uint8>(head.length);
    try {
      w.asTypedList(weights.length).setAll(0, weights);
      if (head != null) h.asTypedList(head.length).setAll(0, head);
      final p = (gpu ? b.recite_zipformer_create_gpu : b.recite_zipformer_create)(w, weights.length, h, head?.length ?? 0, mode ?? -1, pad);
      if (p == nullptr) {
        throw ReciteException(_text((buf, cap) => b.recite_zipformer_last_error(buf, cap)));
      }
      final k = b.recite_zipformer_k(p);
      final List<String> tokens;
      final int blank;
      if (units != null) {
        tokens = [for (final u in units['units'] as List) expandUnit(u as String)];
        blank = units['blank'] as int;
      } else {
        tokens = tilawaV2Tokens(manifest['tokens'] as String);
        blank = manifest['blank'] as int;
      }
      if (units == null && tokens.length != k) {
        b.recite_zipformer_free(p);
        throw ReciteException('the manifest has ${tokens.length} classes, the weight file $k');
      }
      // the greedy decoder `feed` runs: what each class decodes to, the blank, 40 ms a row
      final syms = _Strings(tokens);
      try {
        if (b.recite_zipformer_set_decoder(p, syms.ptr, tokens.length, blank, _tzFrameSec) != 1) {
          b.recite_zipformer_free(p);
          throw ReciteException('the decoder was rejected');
        }
      } finally {
        syms.free();
      }
      return ZipformerListener._(b, p, k, tokens, blank);
    } finally {
      calloc.free(w);
      if (h != nullptr) calloc.free(h);
    }
  }

  void _checkAlive() {
    if (_disposed) throw StateError('ZipformerListener has been disposed');
  }

  /// The kernel running: 0 r8 (8-bit dot product), 6 r8mm (8-bit matrix multiply, aarch64 i8mm), 4 r16, 1 i16, 2 f32.
  @override
  int get mode { _checkAlive(); return _b.recite_zipformer_mode(_ptr); }

  /// Rows emitted since the last [reset] (40 ms each).
  @override
  int get frames { _checkAlive(); return _b.recite_zipformer_frames(_ptr); }

  /// A new recitation.
  @override
  void reset() { _checkAlive(); _b.recite_zipformer_reset(_ptr); }

  /// 16 kHz mono samples in [-1, 1]: the rows of every window they complete ([rows * k] log-probs, possibly empty).
  @override
  Float32List push(Float32List samples) {
    _checkAlive();
    if (samples.length > _cap) {
      if (_buf != nullptr) calloc.free(_buf);
      _cap = samples.length;
      _buf = calloc<Float>(_cap);
    }
    if (samples.isNotEmpty) _buf.asTypedList(samples.length).setAll(0, samples);
    return _rows(_b.recite_zipformer_push(_ptr, _buf, samples.length), 'push');
  }

  /// The whole step for a chunk of audio in one native call: [push], greedy-decode the rows and feed [host] (a phoneme host).
  /// Replaces `push` + [CtcGreedyDecoder] + `host.feed`. [withLp] also hands the rows to the host (the P8x2 heads' phoneme frames;
  /// leave it off for Tilawa v2's own char frames). [finish]: after the samples, flush this listener and finish the recitation.
  /// [level] and [isSilent] read the samples fed here.
  @override
  HostFeedResult feed(ReciteHost host, Float32List samples, {bool withLp = false, bool finish = false}) {
    _checkAlive();
    host._checkAlive();
    if (samples.length > _cap) {
      if (_buf != nullptr) calloc.free(_buf);
      _cap = samples.length;
      _buf = calloc<Float>(_cap);
    }
    if (samples.isNotEmpty) _buf.asTypedList(samples.length).setAll(0, samples);
    return host._result(_b.recite_zipformer_feed(_ptr, host._ptr, _buf, samples.length, withLp ? 1 : 0, finish ? 1 : 0), 'feed');
  }

  /// The smoothed mic input level, 0..1, as of the last [feed].
  @override
  double get level { _checkAlive(); return _b.recite_zipformer_input_level(_ptr); }

  /// The input stayed near zero for the last 3 s of audio fed (the "can't hear you" hint).
  @override
  bool get isSilent { _checkAlive(); return _b.recite_zipformer_input_silent(_ptr) != 0; }

  /// End of the recitation: the remaining rows.
  @override
  Float32List flush() { _checkAlive(); return _rows(_b.recite_zipformer_flush(_ptr), 'flush'); }

  Float32List _rows(int n, String what) {
    if (n < 0) throw ReciteException('ZipformerListener.$what failed (native handle poisoned)');
    if (n == 0) return Float32List(0);
    return Float32List.fromList(_b.recite_zipformer_rows(_ptr).asTypedList(n * k));
  }

  @override
  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _finalizers[_b]?.detach(this);
    _b.recite_zipformer_free(_ptr);
    if (_buf != nullptr) calloc.free(_buf);
    _buf = nullptr;
  }
}

/// wav2vec2 letters on the device (the Quranalign service's model, ~320 MB int8 weights, scripts/export-wav2vec2.py): an offline model,
/// production's blocking (20 s blocks; [push] returns rows only when a block completes, [flush] runs the rest). Rows: log-probs [rows * k]
/// (k = 39: letters, '|' = 0, blank 38), 20 ms each. For alignment / transcription of recordings (desktop, server; large for phones). Not an
/// [AudioListener] (letters: no phoneme host feed). [threads]: 0 = min(cores, 4). Needs a library built with cargo feature `wav2vec2`: the
/// plugin's tool/build_native.sh leaves it out of the app builds (RECITE_FEATURES=wav2vec2 puts it back), and [create] then throws.
class Wav2vec2Listener implements Finalizable {
  static final _finalizers = <n.ReciteCoreBindings, NativeFinalizer>{};
  final n.ReciteCoreBindings _b;
  final Pointer<n.ReciteWav2vec2> _ptr;
  bool _disposed = false;
  Pointer<Float> _buf = nullptr;
  int _cap = 0;
  /// Classes per row (39).
  final int k;
  /// Seconds per row.
  static const double frameSec = 0.02;
  /// The CTC blank (vocab.json's [PAD]).
  static const int blank = 38;

  Wav2vec2Listener._(this._b, this._ptr, this.k) {
    _finalizers.putIfAbsent(_b, () => NativeFinalizer(_b.addresses.recite_wav2vec2_free.cast())).attach(this, _ptr.cast(), detach: this);
  }

  /// [weights]: wav2vec2_q8.bin; [mode]: null = the fastest int8 kernel for this CPU (else 0 r8, 6 r8mm, 4 r16, 1 i16; 2 f32 with an f32 file);
  /// [head]: the output head, 'letters' (default) or 'bpe' / 'fplus' / 'qps' when the weight file carries them ([k] is that head's classes).
  factory Wav2vec2Listener.create({required Uint8List weights, int? mode, int threads = 0, String head = 'letters', n.ReciteCoreBindings? bindings}) {
    final b = bindings ?? n.ReciteCoreBindings(openReciteCore());
    final w = calloc<Uint8>(weights.length);
    final hn = head.toNativeUtf8();
    try {
      w.asTypedList(weights.length).setAll(0, weights);
      final p = b.recite_wav2vec2_create_head(w, weights.length, mode ?? -1, threads, hn.cast());
      if (p == nullptr) throw ReciteException(_text((buf, cap) => b.recite_wav2vec2_last_error(buf, cap)));
      return Wav2vec2Listener._(b, p, b.recite_wav2vec2_k(p));
    } finally {
      calloc.free(w);
      calloc.free(hn);
    }
  }

  void _checkAlive() {
    if (_disposed) throw StateError('Wav2vec2Listener has been disposed');
  }

  /// The kernel running: 0 r8, 6 r8mm, 4 r16, 1 i16, 2 f32.
  int get mode { _checkAlive(); return _b.recite_wav2vec2_mode(_ptr); }

  /// Rows emitted since the last [reset] (20 ms each).
  int get frames { _checkAlive(); return _b.recite_wav2vec2_frames(_ptr); }

  /// A new recording.
  void reset() { _checkAlive(); _b.recite_wav2vec2_reset(_ptr); }

  /// 16 kHz mono samples in [-1, 1]: the rows of every 20 s block they complete ([rows * k] log-probs, possibly empty).
  Float32List push(Float32List samples) {
    _checkAlive();
    if (samples.length > _cap) {
      if (_buf != nullptr) calloc.free(_buf);
      _cap = samples.length;
      _buf = calloc<Float>(_cap);
    }
    if (samples.isNotEmpty) _buf.asTypedList(samples.length).setAll(0, samples);
    return _rows(_b.recite_wav2vec2_push(_ptr, _buf, samples.length), 'push');
  }

  /// End of the recording: the last block's rows.
  Float32List flush() { _checkAlive(); return _rows(_b.recite_wav2vec2_flush(_ptr), 'flush'); }

  Float32List _rows(int n, String what) {
    if (n < 0) throw ReciteException('Wav2vec2Listener.$what failed (native handle poisoned)');
    if (n == 0) return Float32List(0);
    return Float32List.fromList(_b.recite_wav2vec2_rows(_ptr).asTypedList(n * k));
  }

  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _finalizers[_b]?.detach(this);
    _b.recite_wav2vec2_free(_ptr);
    if (_buf != nullptr) calloc.free(_buf);
    _buf = nullptr;
  }
}

/// FastConformer on the device (our ternary S8-L10 cores, P8 phonemes and L8 / L10 letters, with their
/// front end, CC BY 4.0): the Rust core on the CPU's SIMD (NEON on phones; the 8-bit matrix multiply where the CPU has i8mm, else the 8-bit
/// dot product), no ONNX Runtime, the same rows as the web app's wasm module. [push] 16 kHz audio, get rows of log-probs (40 ms each, [k] =
/// 90 classes for P8: 88 units, the blank, a dead pad class; 38 for the letter cores), or [feed] a phoneme [ReciteHost] in one native call.
/// One listener at a time per process.
///
/// ```dart
/// final fc = FastConformerListener.create(core: core, front: front, layers: 8, headOut: 180, units: jsonDecode(unitsJson));
/// await ctl.initialize(corpusJson: corpusJson, units: fc.units, blank: fc.blank);
/// ctl.feedAudio(fc, samples, withLp: true);
/// ```
class FastConformerListener implements Finalizable, AudioListener {
  static final _finalizers = <n.ReciteCoreBindings, NativeFinalizer>{};
  final n.ReciteCoreBindings _b;
  final Pointer<n.ReciteFastConformer> _ptr;
  bool _disposed = false;
  Pointer<Float> _buf = nullptr;
  int _cap = 0;

  @override
  final int k;
  /// The model's units as in its units file ('ا2'): what the [ReciteHost] takes (`units`, with [blank]) for the Viterbi follower.
  final List<String> units;
  /// The units expanded ('ا2' -> 'اا'), index = class; classes past them (the pad class) decode to nothing.
  @override
  final List<String> tokens;
  @override
  final int blank;

  FastConformerListener._(this._b, this._ptr, this.k, this.units, this.tokens, this.blank) {
    _finalizers.putIfAbsent(_b, () => NativeFinalizer(_b.addresses.recite_fastconformer_free.cast())).attach(this, _ptr.cast(), detach: this);
  }

  /// [core]: s8l10_P8_core_tern.bin (layers 8, headOut 180), s8l10_L8_core_tern.bin (8, 76) or s8l10_L10_core_tern.bin (10, 76);
  /// [front]: s8l10_fe_C4R2_cpu.bin (either compact or not); [units]: {units, blank} (P8: s8l10_P8_units.json, each unit expanded as the web
  /// app; letters: the letters and their blank, with [expandUnits] false). [mode]: null = the fastest kernel for this CPU (0 r8, 6 r8mm,
  /// 7 sme (opt-in, SME CPUs), 4 r16, 1 i16, 2 f32 pin one). [int8Front]: the front end's GEMMs in int8 (default; false = the web's fp32).
  factory FastConformerListener.create({
    required Uint8List core,
    required Uint8List front,
    required Map<String, dynamic> units,
    int layers = 8,
    int headOut = 180,
    bool expandUnits = true,
    int? mode,
    bool int8Front = true,
    n.ReciteCoreBindings? bindings,
  }) {
    final b = bindings ?? n.ReciteCoreBindings(openReciteCore());
    // the front end's three GEMMs in int8 (faster; rows ~5e-2 from the web app's), false = the web app's fp32 rows bit for bit
    b.recite_fastconformer_set_front_int8(int8Front ? 1 : 0);
    final c = calloc<Uint8>(core.length);
    final f = calloc<Uint8>(front.length);
    try {
      c.asTypedList(core.length).setAll(0, core);
      f.asTypedList(front.length).setAll(0, front);
      final p = b.recite_fastconformer_create(c, core.length, f, front.length, layers, headOut, mode ?? -1);
      if (p == nullptr) {
        throw ReciteException(_text((buf, cap) => b.recite_fastconformer_last_error(buf, cap)));
      }
      final raw = [for (final u in units['units'] as List) u as String];
      final tokens = [for (final u in raw) expandUnits ? expandUnit(u) : u];
      final blank = units['blank'] as int;
      // the greedy decoder `feed` runs: what each class decodes to, the blank, 40 ms a row
      final syms = _Strings(tokens);
      try {
        if (b.recite_fastconformer_set_decoder(p, syms.ptr, tokens.length, blank, _tzFrameSec) != 1) {
          b.recite_fastconformer_free(p);
          throw ReciteException('the decoder was rejected');
        }
      } finally {
        syms.free();
      }
      return FastConformerListener._(b, p, b.recite_fastconformer_k(p), raw, tokens, blank);
    } finally {
      calloc.free(c);
      calloc.free(f);
    }
  }

  void _checkAlive() {
    if (_disposed) throw StateError('FastConformerListener has been disposed');
  }

  Pointer<Float> _stage(Float32List samples) {
    if (samples.length > _cap) {
      if (_buf != nullptr) calloc.free(_buf);
      _cap = samples.length;
      _buf = calloc<Float>(_cap);
    }
    if (samples.isNotEmpty) _buf.asTypedList(samples.length).setAll(0, samples);
    return _buf;
  }

  /// The kernel running: 0 r8 (8-bit dot product), 6 r8mm (8-bit matrix multiply, aarch64 i8mm), 4 r16, 1 i16, 2 f32.
  @override
  int get mode { _checkAlive(); return _b.recite_fastconformer_mode(_ptr); }

  /// Rows emitted since the last [reset] (40 ms each).
  @override
  int get frames { _checkAlive(); return _b.recite_fastconformer_frames(_ptr); }

  /// A new recitation: the audio window, the step cursor and every cache of the core and the front end.
  @override
  void reset() { _checkAlive(); _b.recite_fastconformer_reset(_ptr); }

  /// 16 kHz mono samples in [-1, 1]: the rows of every step they complete ([rows * k] log-probs, 8 per 320 ms, possibly empty).
  @override
  Float32List push(Float32List samples) {
    _checkAlive();
    return _rows(_b.recite_fastconformer_push(_ptr, _stage(samples), samples.length), 'push');
  }

  /// The whole step for a chunk of audio in one native call: [push], greedy-decode the rows and feed [host] (a phoneme host).
  /// [withLp] hands the rows to the host (needed for the Viterbi follower).
  /// [finish]: after the samples, flush this listener and finish the recitation. [level] and [isSilent] read the samples fed here.
  @override
  HostFeedResult feed(ReciteHost host, Float32List samples, {bool withLp = false, bool finish = false}) {
    _checkAlive();
    host._checkAlive();
    return host._result(_b.recite_fastconformer_feed(_ptr, host._ptr, _stage(samples), samples.length, withLp ? 1 : 0, finish ? 1 : 0), 'feed');
  }

  /// The smoothed mic input level, 0..1, as of the last [feed].
  @override
  double get level { _checkAlive(); return _b.recite_fastconformer_input_level(_ptr); }

  /// The input stayed near zero for the last 3 s of audio fed (the "can't hear you" hint).
  @override
  bool get isSilent { _checkAlive(); return _b.recite_fastconformer_input_silent(_ptr) != 0; }

  /// End of the recitation: the tail steps' rows (zeros past the end).
  @override
  Float32List flush() { _checkAlive(); return _rows(_b.recite_fastconformer_flush(_ptr), 'flush'); }

  Float32List _rows(int n, String what) {
    if (n < 0) throw ReciteException('FastConformerListener.$what failed (native handle poisoned)');
    if (n == 0) return Float32List(0);
    return Float32List.fromList(_b.recite_fastconformer_rows(_ptr).asTypedList(n * k));
  }

  @override
  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _finalizers[_b]?.detach(this);
    _b.recite_fastconformer_free(_ptr);
    if (_buf != nullptr) calloc.free(_buf);
    _buf = nullptr;
  }
}
