// The model and the tracker on a background isolate, so the audio feed never takes a frame from the UI: the Dart counterpart of the web
// app's recitation worker. The UI isolate sends mic chunks and page changes, and gets the tracker's state back after every chunk.
//
// Catch-up (as the web's FeedQueue): audio that waited longer than `maxBacklogSec` for the worker (a phone slower than real time, a
// long stall) is not decoded; only audio that waited less than `keepSec` is, so the cursor stays near the reciter instead of drifting
// further behind. The skipped words are not tracked; the tracker re-finds the place as after a skip. Only while the tracker is
// tracking, or has searched for more than [_kSkipWhileSearchingAfterSec] without finding the reader: a search needs unbroken audio, but
// not forever, as a slow phone would fall further behind for as long as it lasts.
import 'dart:async';
import 'dart:io' show gzip;
import 'dart:isolate';
import 'dart:typed_data';

import 'recite_flutter.dart';

/// Audio per second, for the clock the updates carry.
const int _kSampleRate = 16000;

/// The most often an update is sent when the tracker has nothing new to say (the lead cursor still needs the clock to move).
const double _kUpdateEverySec = 0.1;

/// How long the tracker may search without finding the reader before audio that waited too long is skipped anyway.
const double _kSkipWhileSearchingAfterSec = 6;

/// Which model the worker runs, and its bytes: built on the worker's isolate, since a listener holds native memory.
sealed class ReciteEngineConfig {
  const ReciteEngineConfig();

  AudioListener _create();

  /// The units the tracker host reads: the listener's tokens, or for FastConformer its raw units.
  List<String> _hostUnits(AudioListener listener);
}

/// Tilawa v2 (Tiny or Lite): the `tilawa_v2_*_tern_tz.bin` weights and the tier manifest, parsed.
class ZipformerEngineConfig extends ReciteEngineConfig {
  const ZipformerEngineConfig({required this.weights, required this.manifest});

  final Uint8List weights;
  final Map<String, dynamic> manifest;

  @override
  AudioListener _create() =>
      ZipformerListener.create(weights: weights, manifest: manifest);

  @override
  List<String> _hostUnits(AudioListener listener) => listener.tokens;
}

/// FastConformer (S8-L10 on native/recite-core/src/fastconformer): the core and front-end weights and the units JSON, parsed. Defaults are the P8 core
/// (layers 8, headOut 180).
class FastConformerEngineConfig extends ReciteEngineConfig {
  const FastConformerEngineConfig({
    required this.core,
    required this.front,
    required this.units,
    this.layers = 8,
    this.headOut = 180,
  });

  final Uint8List core;
  final Uint8List front;
  final Map<String, dynamic> units;
  final int layers;
  final int headOut;

  @override
  AudioListener _create() => FastConformerListener.create(
        core: core,
        front: front,
        units: units,
        layers: layers,
        headOut: headOut,
      );

  @override
  List<String> _hostUnits(AudioListener listener) =>
      (listener as FastConformerListener).units;
}

/// The tracker's state after a chunk of audio.
class ReciteUpdate {
  const ReciteUpdate({
    required this.cursor,
    required this.state,
    required this.isLocated,
    required this.ayahWords,
    required this.heardSec,
    required this.level,
    required this.isSilent,
    required this.droppedChunks,
    this.candidate,
    this.transcript = '',
  });

  /// The confirmed word, null until the tracker locks on.
  final ({int surah, int ayah, int word})? cursor;

  /// Early eager ayah-start candidate while searching, before full lock.
  final ({int surah, int ayah, int word})? candidate;

  /// Live decoded transcript of what the speech engine has heard so far.
  final String transcript;
  final TrackerState state;
  final bool isLocated;

  /// The number of words in the cursor's ayah (0 without a cursor), for [LeadCursor.confirm].
  final int ayahWords;

  /// Seconds of audio the worker has been given this session, including any it skipped: the clock of [LeadCursor].
  final double heardSec;

  /// The smoothed mic level, 0..1, and whether the mic has been near zero for a few seconds.
  final double level;
  final bool isSilent;

  /// Chunks skipped by the catch-up so far this session.
  final int droppedChunks;

  static const int _noCursor = -1;

  List<Object?> _toMessage() => [
        'update',
        cursor?.surah ?? _noCursor,
        cursor?.ayah ?? _noCursor,
        cursor?.word ?? _noCursor,
        state.index,
        isLocated,
        ayahWords,
        heardSec,
        level,
        isSilent,
        droppedChunks,
        candidate?.surah ?? _noCursor,
        candidate?.ayah ?? _noCursor,
        candidate?.word ?? _noCursor,
        transcript,
      ];

  factory ReciteUpdate._fromMessage(List<Object?> m) => ReciteUpdate(
        cursor: (m[1] as int) == _noCursor
            ? null
            : (surah: m[1] as int, ayah: m[2] as int, word: m[3] as int),
        state: TrackerState.values[m[4] as int],
        isLocated: m[5] as bool,
        ayahWords: m[6] as int,
        heardSec: m[7] as double,
        level: m[8] as double,
        isSilent: m[9] as bool,
        droppedChunks: m[10] as int,
        candidate: m.length > 13 && (m[11] as int) != _noCursor
            ? (surah: m[11] as int, ayah: m[12] as int, word: m[13] as int)
            : null,
        transcript: m.length > 14 ? m[14] as String : '',
      );
}

/// Runs a recitation session's model and tracker on its own isolate.
class ReciteWorker {
  ReciteWorker._(this._isolate, this._send, this._replies, this.mode);

  final Isolate _isolate;
  final SendPort _send;
  final ReceivePort _replies;

  /// The kernel the model runs on this device: 0 r8 (8-bit dot product), 6 r8mm (8-bit matrix multiply, aarch64 i8mm), 4 r16, 1 i16, 2 f32.
  final int mode;

  final StreamController<ReciteUpdate> _updates = StreamController.broadcast();
  Completer<void>? _disposed;

  /// The tracker's state after every chunk fed.
  Stream<ReciteUpdate> get updates => _updates.stream;

  /// Loads the model and the corpus on a new isolate. Give either [corpusJson] or raw UTF-8 [corpusBytes] (the S8 corpus, `s8_quran.json` or `s8_quran.json.gz`;
  /// [corpusBytes] avoids decoding 3 MB of UTF-8 on the UI isolate).
  static Future<ReciteWorker> spawn({
    required ReciteEngineConfig engine,
    String? corpusJson,
    Uint8List? corpusBytes,
    double maxBacklogSec = 3,
    double keepSec = 1,
  }) async {
    if (corpusJson == null && corpusBytes == null) {
      throw ArgumentError('Either corpusJson or corpusBytes must be provided');
    }
    final hello = ReceivePort();
    final isolate = await Isolate.spawn(
      _workerMain,
      hello.sendPort,
      debugName: 'recite',
    );
    final send = await hello.first as SendPort;
    final replies = ReceivePort();
    final ready = Completer<int>();
    late final ReciteWorker worker;
    replies.listen((Object? raw) {
      final m = raw as List<Object?>;
      switch (m[0]) {
        case 'ready':
          ready.complete(m[1] as int);
        case 'error':
          final error = ReciteException(m[1] as String);
          if (ready.isCompleted) {
            worker._updates.addError(error);
          } else {
            ready.completeError(error);
          }
        case 'update':
          worker._updates.add(ReciteUpdate._fromMessage(m));
        case 'disposed':
          worker._disposed?.complete();
      }
    });
    final Object enginePayload = switch (engine) {
      ZipformerEngineConfig(:final weights, :final manifest) => [
          'zipformer',
          TransferableTypedData.fromList([weights]),
          manifest,
        ],
      FastConformerEngineConfig(
        :final core,
        :final front,
        :final units,
        :final layers,
        :final headOut,
      ) =>
        [
          'fastconformer',
          TransferableTypedData.fromList([core]),
          TransferableTypedData.fromList([front]),
          units,
          layers,
          headOut,
        ],
    };
    final Object corpusPayload = corpusBytes != null
        ? TransferableTypedData.fromList([corpusBytes])
        : corpusJson!;
    send.send([
      'init',
      replies.sendPort,
      enginePayload,
      corpusPayload,
      maxBacklogSec,
      keepSec,
    ]);
    try {
      worker = ReciteWorker._(isolate, send, replies, await ready.future);
    } on Object {
      replies.close();
      isolate.kill(priority: Isolate.immediate);
      rethrow;
    }

    return worker;
  }

  /// The page the reader is on: where the tracker starts looking (see [ReciteTrackerController.setPage]).
  void setPage(int surah, int ayah, {int? lastSurah, int? lastAyah}) =>
      _send.send(['page', surah, ayah, lastSurah, lastAyah]);

  /// A new recitation: the tracker's cursor and the model's state are cleared.
  void reset({bool global = false}) => _send.send(['reset', global]);

  /// 16 kHz mono samples in [-1, 1] from the mic. [finish]: the recitation ended, drain the model's last rows.
  void feed(Float32List samples, {bool finish = false}) => _send.send([
        'feed',
        samples,
        finish,
        DateTime.now().microsecondsSinceEpoch,
      ]);

  /// Raw 16 kHz mono PCM16 little-endian bytes from the mic: converted to [-1, 1] floats on the worker isolate so the UI isolate
  /// does no audio math or per-chunk Float32List allocations.
  void feedPcm16(Uint8List bytes, {bool finish = false}) => _send.send([
        'feed_pcm16',
        TransferableTypedData.fromList([bytes]),
        finish,
        DateTime.now().microsecondsSinceEpoch,
      ]);

  /// Frees the model and the tracker and ends the isolate.
  Future<void> dispose() async {
    if (_disposed != null) {
      return _disposed!.future;
    }
    final done = _disposed = Completer<void>();
    _send.send(['dispose']);
    // A worker that does not answer in time (stuck in a long native call) is killed below anyway: nothing to do on a timeout.
    await done.future.timeout(const Duration(seconds: 2), onTimeout: () {});
    _replies.close();
    _isolate.kill(priority: Isolate.immediate);
    await _updates.close();
  }
}

/// The worker isolate: owns the listener and the controller, answers the UI isolate's messages in order.
Future<void> _workerMain(SendPort hello) async {
  final inbox = ReceivePort();
  hello.send(inbox.sendPort);

  AudioListener? listener;
  ReciteTrackerController? controller;
  SendPort? out;
  var maxBacklogSec = 3.0, keepSec = 1.0;
  var heardSamples = 0, dropped = 0;
  var isCatchingUp = false;
  var searchedSamples = 0;
  ReciteUpdate? lastSent;
  int? pcmCarryByte;
  var pcmScratch = Float32List(0);
  var cachedAyahSurah = -1, cachedAyahNum = -1, cachedAyahWords = 0;

  Float32List decodePcm16(Uint8List bytes) {
    final carry = pcmCarryByte;
    final totalBytes = bytes.length + (carry == null ? 0 : 1);
    final sampleCount = totalBytes >> 1;
    if (sampleCount == 0) {
      if (bytes.isNotEmpty) {
        pcmCarryByte = bytes[0];
      }
      return Float32List(0);
    }
    if (pcmScratch.length < sampleCount) {
      pcmScratch = Float32List(sampleCount);
    }
    final out = Float32List.sublistView(pcmScratch, 0, sampleCount);
    var src = 0;
    var dst = 0;
    if (carry != null) {
      var s = (carry & 0xFF) | ((bytes[0] & 0xFF) << 8);
      if (s >= 0x8000) s -= 0x10000;
      out[dst++] = s / 32768.0;
      src = 1;
    }
    final remainingPairs = (bytes.length - src) >> 1;
    if (remainingPairs > 0) {
      final view = ByteData.sublistView(bytes, src, src + remainingPairs * 2);
      for (var i = 0; i < remainingPairs; i++) {
        out[dst++] = view.getInt16(i * 2, Endian.little) / 32768.0;
      }
      src += remainingPairs * 2;
    }
    pcmCarryByte = src < bytes.length ? bytes[src] : null;
    return out;
  }

  /// Sends the tracker's state: always when [force]d or when it differs from the last one in more than the clock and the mic level,
  /// else at most every [_kUpdateEverySec].
  void sendUpdate({bool force = false}) {
    final ctl = controller, l = listener;
    if (ctl == null || l == null) {
      return;
    }
    final c = ctl.cursor;
    int ayahWords = 0;
    if (c != null) {
      if (c.surah != cachedAyahSurah || c.ayah != cachedAyahNum) {
        cachedAyahSurah = c.surah;
        cachedAyahNum = c.ayah;
        cachedAyahWords = ctl.ayahWordCount(c.surah, c.ayah);
      }
      ayahWords = cachedAyahWords;
    }
    final cand = ctl.candidate;
    final update = ReciteUpdate(
      cursor: c == null ? null : (surah: c.surah, ayah: c.ayah, word: c.word),
      candidate: cand == null
          ? null
          : (surah: cand.surah, ayah: cand.ayah, word: cand.word),
      transcript: ctl.transcript,
      state: ctl.state,
      isLocated: ctl.located,
      ayahWords: ayahWords,
      heardSec: heardSamples / _kSampleRate,
      level: l.level,
      isSilent: l.isSilent,
      droppedChunks: dropped,
    );
    final last = lastSent;
    final isNews = last == null ||
        update.cursor != last.cursor ||
        update.candidate != last.candidate ||
        update.transcript != last.transcript ||
        update.state != last.state ||
        update.isLocated != last.isLocated ||
        update.isSilent != last.isSilent ||
        update.droppedChunks != last.droppedChunks;
    if (!force &&
        !isNews &&
        update.heardSec - last.heardSec < _kUpdateEverySec) {
      return;
    }
    lastSent = update;
    out?.send(update._toMessage());
  }

  await for (final raw in inbox) {
    final m = raw as List<Object?>;
    try {
      switch (m[0]) {
        case 'init':
          out = m[1] as SendPort;
          final engineRaw = m[2] as List<Object?>;
          final ReciteEngineConfig engine = switch (engineRaw[0]) {
            'zipformer' => ZipformerEngineConfig(
                weights: (engineRaw[1] as TransferableTypedData)
                    .materialize()
                    .asUint8List(),
                manifest: engineRaw[2] as Map<String, dynamic>,
              ),
            'fastconformer' => FastConformerEngineConfig(
                core: (engineRaw[1] as TransferableTypedData)
                    .materialize()
                    .asUint8List(),
                front: (engineRaw[2] as TransferableTypedData)
                    .materialize()
                    .asUint8List(),
                units: engineRaw[3] as Map<String, dynamic>,
                layers: engineRaw[4] as int,
                headOut: engineRaw[5] as int,
              ),
            _ => throw StateError('Unknown engine payload: ${engineRaw[0]}'),
          };
          final corpusRaw = m[3];
          List<int>? corpusBytes;
          String? corpusStr;
          if (corpusRaw is TransferableTypedData) {
            final rawBytes = corpusRaw.materialize().asUint8List();
            // Auto-decompress gzip-compressed s8_quran.json.gz on the worker isolate.
            corpusBytes = rawBytes.length >= 2 &&
                    rawBytes[0] == 0x1f &&
                    rawBytes[1] == 0x8b
                ? gzip.decode(rawBytes)
                : rawBytes;
          } else {
            corpusStr = corpusRaw as String;
          }
          maxBacklogSec = m[4] as double;
          keepSec = m[5] as double;
          final l = listener = engine._create();
          final ctl = controller = ReciteTrackerController();
          await ctl.initialize(
            corpusJson: corpusStr,
            corpusBytes: corpusBytes,
            units: engine._hostUnits(l),
            blank: l.blank,
          );
          out.send(['ready', l.mode]);
        case 'page':
          controller?.setPage(
            m[1] as int,
            m[2] as int,
            lastSurah: m[3] as int?,
            lastAyah: m[4] as int?,
          );
        case 'reset':
          final l = listener;
          if (l != null) {
            controller?.resetWith(l, global: m[1] as bool);
          }
          heardSamples = 0;
          dropped = 0;
          searchedSamples = 0;
          isCatchingUp = false;
          pcmCarryByte = null;
          cachedAyahSurah = -1;
          cachedAyahNum = -1;
          cachedAyahWords = 0;
          sendUpdate(force: true);
        case 'feed' || 'feed_pcm16':
          final samples = m[0] == 'feed_pcm16'
              ? decodePcm16(
                  (m[1] as TransferableTypedData).materialize().asUint8List(),
                )
              : m[1] as Float32List;
          final isFinish = m[2] as bool;
          final waitedSec =
              (DateTime.now().microsecondsSinceEpoch - (m[3] as int)) / 1e6;
          if (waitedSec > maxBacklogSec) {
            isCatchingUp = true;
          } else if (waitedSec <= keepSec) {
            isCatchingUp = false;
          }
          heardSamples += samples.length;
          final l = listener, ctl = controller;
          if (l == null || ctl == null) {
            break;
          }
          final isTracking = ctl.state == TrackerState.tracking;
          final isLostForLong =
              searchedSamples > _kSkipWhileSearchingAfterSec * _kSampleRate;
          if (isCatchingUp && !isFinish && (isTracking || isLostForLong)) {
            dropped++;
          } else {
            ctl.feedAudio(l, samples, finish: isFinish);
          }
          searchedSamples = ctl.state == TrackerState.tracking
              ? 0
              : searchedSamples + samples.length;
          sendUpdate(force: isFinish);
        case 'dispose':
          controller?.dispose();
          listener?.dispose();
          controller = null;
          listener = null;
          out?.send(['disposed']);
          inbox.close();
      }
    } on Object catch (e) {
      out?.send(['error', e.toString()]);
    }
  }
}
