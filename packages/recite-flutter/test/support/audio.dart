// Shared by the host-library tests: reading the test recordings.
import 'dart:io';
import 'dart:typed_data';

/// The samples of a 16 kHz mono PCM16 WAV file as floats in [-1, 1].
Float32List readWavPcm16(String path) {
  final b = File(path).readAsBytesSync();
  final d = ByteData.sublistView(b);
  var o = 12;
  while (o + 8 <= b.length) {
    final id = String.fromCharCodes(b.sublist(o, o + 4));
    final size = d.getUint32(o + 4, Endian.little);
    if (id == 'data') {
      return Float32List.fromList([
        for (var i = 0; i < size ~/ 2; i++)
          d.getInt16(o + 8 + 2 * i, Endian.little) / 32768.0
      ]);
    }
    o += 8 + size + (size & 1);
  }
  throw StateError('no data chunk in $path');
}
