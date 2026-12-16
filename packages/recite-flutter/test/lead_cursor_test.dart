// The leading cursor (lib/lead_cursor.dart), ported with the web app's tests (test/leadCursor.test.ts): pace from confirmed steps, a capped
// lead, the ayah end, resets.
import 'package:flutter_test/flutter_test.dart';
import 'package:recite_flutter/recite_flutter.dart';

/// Every ayah has 20 words here, except 2:255 (50).
int _words(int surah, int ayah) => surah == 2 && ayah == 255 ? 50 : 20;

LeadCursor _lead({double latency = 0.6, int maxLead = 1, int minSteps = 3}) =>
    LeadCursor(latency: latency, maxLead: maxLead, minSteps: minSteps);

/// `confirm` with the ayah's length looked up.
extension on LeadCursor {
  void sure(double t, int surah, int ayah, int word, {bool followed = true}) =>
      confirm(t, surah, ayah, word, _words(surah, ayah), followed: followed);
}

void main() {
  test('shows the confirmed word until it has a pace', () {
    final lc = _lead()
      ..sure(1, 2, 255, 0)
      ..sure(1.5, 2, 255, 1);

    expect(lc.at(3), 1);
  });

  test('is null before any confirmed word', () {
    expect(_lead().at(1), isNull);
  });

  test('runs at most maxLead words ahead at the measured pace', () {
    final lc = _lead();
    for (var i = 0; i <= 3; i++) {
      lc.sure(i * 0.5, 2, 255, i); // 0.5 s per word
    }

    expect(lc.at(1.5), 4, reason: '0.6 s of latency is more than a word');
    expect(lc.at(5), 4, reason: 'never more than one ahead');
    // The confirmed word catching up keeps the shown one (no flicker back).
    lc.sure(5.1, 2, 255, 4);
    expect(lc.at(5.1), 5);
  });

  test('stops at the end of the ayah', () {
    final lc = _lead(latency: 2, maxLead: 3, minSteps: 1)
      ..sure(0, 2, 255, 47)
      ..sure(0.4, 2, 255, 48);

    expect(lc.at(1), 49);
  });

  test('goes back with the confirmed cursor', () {
    final lc = _lead();
    for (var i = 0; i <= 3; i++) {
      lc.sure(i * 0.5, 2, 255, i);
    }
    expect(lc.at(1.5), 4);

    lc.sure(2, 2, 255, 1);

    expect(lc.at(2), 1, reason: 'it waits for a new pace after a backtrack');
  });

  test('a jump to another ayah drops the lead and the pace', () {
    final lc = _lead();
    for (var i = 0; i <= 3; i++) {
      lc.sure(i * 0.5, 2, 255, i);
    }
    lc.sure(2, 3, 7, 5, followed: false);

    expect(lc.at(2.1), 5);
  });

  test('a search is not a step', () {
    final lc = _lead()
      ..sure(0, 2, 255, 0)
      ..sure(0.5, 2, 255, 1, followed: false)
      ..sure(1, 2, 255, 2)
      ..sure(1.5, 2, 255, 3);

    expect(lc.at(1.6), 3, reason: 'two steps are not enough pace');
  });

  test('reset forgets everything', () {
    final lc = _lead();
    for (var i = 0; i <= 3; i++) {
      lc.sure(i * 0.5, 2, 255, i);
    }

    lc.reset();

    expect(lc.at(2), isNull);
  });

  test('crossing into the next ayah keeps the pace', () {
    final lc = _lead();
    for (var i = 16; i <= 19; i++) {
      lc.sure((i - 16) * 0.5, 3, 7, i);
    }
    lc.sure(2, 3, 8, 0);

    // 0.6 s of latency is more than a word at 0.5 s a word: the first word is already behind the voice.
    expect(lc.at(2), 1);
    expect(lc.at(2.6), 1, reason: 'but never more than one ahead');
  });
}
