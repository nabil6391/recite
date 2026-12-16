// The leading cursor, ported from the web app (src/session/leadCursor.ts, same defaults and rules).
//
// The highlight runs ahead of the tracker's confirmed word at the reciter's own pace, so it moves with the voice instead of a word behind
// it. The tracker only confirms a word after the model has heard it (about 0.4 s of model window plus the evidence it needs), and the
// model's windows make it move in jumps; this fills the gap.
//
// The confirmed cursor stays the tracker's (it is what tracking continues from); only what is shown leads. Pace = the median seconds per
// word of recent forward steps inside an ayah. The lead never passes the end of the confirmed word's ayah (reciters pause there), never
// goes back unless the confirmed cursor does, and waits for a few steps of pace after a jump, a backtrack or a new session.

class LeadCursor {
  /// [latency]: seconds the confirmed cursor is assumed to trail the voice (model and tracker); [maxLead]: most words shown ahead of
  /// the confirmed one; [minSteps]: forward steps measured before leading.
  LeadCursor({
    this.latency = 0.6,
    this.maxLead = 1,
    this.minSteps = 3,
  });

  final double latency;
  final int maxLead;
  final int minSteps;

  /// Forward steps older than this much audio are not pace, but a pause.
  static const double _maxStepSec = 3;
  static const int _maxSteps = 10;

  /// The longest forward move that still counts as following the reader word by word.
  static const int _maxFollowWords = 3;
  static const double _minPaceSec = 0.15;

  int _surah = -1;
  int _ayah = -1;
  int _word = -1;
  int _lastWord = -1;
  double _t0 = 0;
  int _shown = -1;
  final List<double> _steps = [];

  bool get _hasWord => _word >= 0;

  /// Forget the pace (a new session, or a manual seek).
  void reset() {
    _surah = _ayah = _word = _lastWord = _shown = -1;
    _steps.clear();
  }

  /// The tracker confirmed [word] (0-based) of [surah]:[ayah], which has [ayahWords] words, at audio time [t] seconds. [followed]: it
  /// walked there (not a search or a seek).
  void confirm(
    double t,
    int surah,
    int ayah,
    int word,
    int ayahWords, {
    bool followed = true,
  }) {
    if (surah == _surah && ayah == _ayah && word == _word) {
      return;
    }
    final isSameAyah = surah == _surah && ayah == _ayah;
    final n = _hasWord ? _distance(surah, ayah, word) : null;
    if (followed &&
        n != null &&
        n > 0 &&
        n <= _maxFollowWords &&
        isSameAyah &&
        t - _t0 < _maxStepSec) {
      for (var i = 0; i < n; i++) {
        _steps.add((t - _t0) / n);
      }
      if (_steps.length > _maxSteps) {
        _steps.removeRange(0, _steps.length - _maxSteps);
      }
    } else if (!followed || n == null || n < 0 || n > _maxFollowWords) {
      _steps.clear();
    }
    // Keep what is shown unless the confirmed word went back or left its ayah.
    if ((n != null && n < 0) || !isSameAyah || _shown < word) {
      _shown = word;
    }
    _surah = surah;
    _ayah = ayah;
    _word = word;
    _lastWord = ayahWords - 1;
    _t0 = t;
  }

  /// The word (0-based, in the confirmed word's ayah) to show at audio time [t], or null before any confirmed word.
  int? at(double t) {
    if (!_hasWord) {
      return null;
    }
    if (_steps.length >= minSteps) {
      final sorted = [..._steps]..sort();
      final pace = sorted[sorted.length >> 1] < _minPaceSec
          ? _minPaceSec
          : sorted[sorted.length >> 1];
      final lead = ((t - _t0 + latency) / pace).floor();
      final ahead = _word + (lead < 0 ? 0 : (lead > maxLead ? maxLead : lead));
      final target = ahead > _lastWord ? _lastWord : ahead;
      if (target > _shown) {
        _shown = target;
      }
    }

    return _shown;
  }

  /// Words from the confirmed word to [word] of [surah]:[ayah]: negative backwards; null when they are not in the same ayah or the
  /// start of the next one (a jump).
  int? _distance(int surah, int ayah, int word) {
    if (surah == _surah && ayah == _ayah) {
      return word - _word;
    }
    if (surah == _surah && ayah == _ayah + 1) {
      return (_lastWord - _word) + word + 1;
    }

    return null;
  }
}
