import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show rootBundle;

import 'recite_flutter.dart';

/// Manages a live Quran recitation tracking session backed by `recite_flutter`.
class ReciteTrackerController extends ChangeNotifier {
  static const String defaultCorpusAssetPath = 'assets/quran/s8_quran.json';

  QuranCorpus? _corpus;
  ReciteHost? _host;
  CtcGreedyDecoder? _decoder;
  int _kVocab = 0;

  bool _isInitialized = false;
  bool get isInitialized => _isInitialized;

  TrackerState _state = TrackerState.tracking;
  TrackerState get state => _state;

  PortableWord? _cursor;
  PortableWord? get cursor => _cursor;

  PortableWord? _candidate;
  PortableWord? get candidate => _candidate;

  PortableWord? _candidateFrom;
  PortableWord? get candidateFrom => _candidateFrom;

  int _cursorWord = -1;
  int get cursorWord => _cursorWord;

  bool _located = false;
  bool get located => _located;

  String _transcript = '';
  String get transcript => _transcript;

  /// Loads [corpusAssetPath] (or uses [corpusBytes] / [corpusJson]) and initializes the native [ReciteHost].
  Future<void> initialize({
    String corpusAssetPath = defaultCorpusAssetPath,
    String? corpusJson,
    List<int>? corpusBytes,
    List<String>? units,
    int blank = 0,
    double frameSec = 0.04,
    TrackerSpace space = TrackerSpace.phonemes,
    bool viterbi = false,
    String? viterbiSep,
    void Function(ReciteHostConfig cfg)? configure,
  }) async {
    disposeNative();
    final QuranCorpus corpus;
    if (corpusBytes != null) {
      corpus = QuranCorpus.fromJsonBytes(corpusBytes);
    } else {
      final json = corpusJson ?? await rootBundle.loadString(corpusAssetPath);
      corpus = QuranCorpus.fromJsonString(json);
    }
    try {
      final host = ReciteHost.createWithConfig(
        corpus,
        units: units,
        blank: blank,
        space: space,
        viterbi: viterbi,
        viterbiSep: viterbiSep,
        configure: configure,
      );
      _corpus = corpus;
      _host = host;
      _kVocab = units?.length ?? 0;
      _decoder = (units != null && units.isNotEmpty)
          ? CtcGreedyDecoder(units: units, blank: blank, frameSec: frameSec)
          : null;
      _isInitialized = true;
      notifyListeners();
    } catch (_) {
      corpus.dispose();
      rethrow;
    }
  }

  /// The number of words in [surah]:[ayah] (for [LeadCursor]).
  int ayahWordCount(int surah, int ayah) =>
      _corpus?.ayahWordCount(surah, ayah) ?? 0;

  /// Sets the visible Mushaf page range (first..last ayah, optional surrounding ayahs and anchor).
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
    final host = _requireHost();
    _state = host.setPage(
      surah,
      ayah,
      lastSurah: lastSurah,
      lastAyah: lastAyah,
      around0Surah: around0Surah,
      around0Ayah: around0Ayah,
      around1Surah: around1Surah,
      around1Ayah: around1Ayah,
      anchor: anchor,
    );
    notifyListeners();
    return _state;
  }

  /// Phoneme mode: decodes raw frame log-probs (`T x K`) with [CtcGreedyDecoder] and feeds [ReciteHost].
  HostFeedResult feedFrames(
    Float32List logits, {
    int? kVocab,
    bool isFinish = false,
  }) {
    final host = _requireHost();
    final dec = _decoder;
    final k = kVocab ?? _kVocab;
    if (dec == null || k <= 0) {
      throw StateError(
        'Units must be provided in initialize() before calling feedFrames()',
      );
    }
    final batch = dec.decode(logits, k);
    final res = host.feed(
      syms: batch.syms,
      at: batch.at,
      lp: logits,
      kVocab: k,
      isFinish: isFinish,
    );
    _applyResult(res);
    return res;
  }

  /// Audio in, tracker update out, in one native call: [tz] (a [ZipformerListener] or an [FastConformerListener]) runs the model on [samples]
  /// (16 kHz mono, [-1, 1]), greedy-decodes the rows and feeds the host ([AudioListener.feed]). [initialize] the controller first
  /// (with [tz]'s tokens as `units`).
  HostFeedResult feedAudio(AudioListener tz, Float32List samples,
      {bool withLp = false, bool finish = false}) {
    final res =
        tz.feed(_requireHost(), samples, withLp: withLp, finish: finish);
    _applyResult(res);
    return res;
  }

  /// A new recitation on [tz] and the tracker (the cursor, marks and transcript cleared; the decoder restarts with [tz]).
  void resetWith(AudioListener tz, {bool global = false}) {
    tz.reset();
    reset(global: global);
  }

  /// Phoneme mode: feeds pre-decoded tokens `(syms, at)` and optional frame log-probs.
  HostFeedResult feedTokens({
    required List<String> syms,
    required Float64List at,
    Float32List? lp,
    int kVocab = 0,
    bool isFinish = false,
  }) {
    final res = _requireHost().feed(
      syms: syms,
      at: at,
      lp: lp,
      kVocab: kVocab,
      isFinish: isFinish,
    );
    _applyResult(res);
    return res;
  }

  /// Letter mode: forwards a VAD boundary before the next segment feed.
  void vadEvent({required bool isOn, required double atSec}) {
    _requireHost().vadEvent(isOn: isOn, atSec: atSec);
  }

  /// Letter mode: feeds a segment transcript and drains any queued `pending` updates via `resume()`.
  HostFeedResult feedLetterSegment({
    required int segment,
    String? text,
    Float32List? lp,
    int kVocab = 0,
    bool isFinish = false,
    void Function(HostFeedResult step)? onStep,
  }) {
    final host = _requireHost();
    var res = host.feedLetterSegment(
      text: text,
      segment: segment,
      lp: lp,
      kVocab: kVocab,
      isFinish: isFinish,
    );
    _applyResult(res);
    onStep?.call(res);
    while (res.tracker.pending) {
      res = host.resume();
      _applyResult(res);
      onStep?.call(res);
    }
    return res;
  }

  HostFeedResult track(PortableWord at) {
    final res = _requireHost().track(at);
    _applyResult(res);
    return res;
  }

  void search({bool global = false}) {
    _requireHost().search(global: global);
    _state = TrackerState.searching;
    notifyListeners();
  }

  void reset({bool global = false}) {
    final host = _requireHost();
    _decoder?.reset();
    _state = host.reset(global: global);
    _cursor = null;
    _candidate = null;
    _candidateFrom = null;
    _cursorWord = -1;
    _located = false;
    _transcript = '';
    notifyListeners();
  }

  void _applyResult(HostFeedResult res) {
    final u = res.tracker;
    if (u.cursor != null) {
      _cursor = u.cursor;
    }
    _candidate = u.candidate;
    _candidateFrom = u.candidateFrom;
    _cursorWord = u.cursorWord;
    _state = u.state;
    _located = u.located;
    if (res.transcript.isNotEmpty) {
      _transcript = res.transcript;
    }
    notifyListeners();
  }

  ReciteHost _requireHost() {
    final h = _host;
    if (h == null || !_isInitialized) {
      throw StateError('ReciteTrackerController has not been initialized');
    }
    return h;
  }

  void disposeNative() {
    _isInitialized = false;
    _decoder = null;
    _host?.dispose();
    _host = null;
    _corpus?.dispose();
    _corpus = null;
  }

  @override
  void dispose() {
    disposeNative();
    super.dispose();
  }
}
