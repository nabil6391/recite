//! The tracker's pieces on their own, ported from the TypeScript tests when the TS tracker was removed (2026-12-10, owner: "keep rust
//! only"): the semi-global alignment's numbers, the confusion folding, the ayah-start tail score, the lock-on defaults, the letter
//! profile's basmala stripping, and the Viterbi followers (phoneme units on toy words; the letter head on synthetic frames). The
//! tracker's clean-text behaviour (lock-on, prayer phrases, following) is tested through recite_core.wasm in test/*.test.ts (RustCharDp).
use std::path::PathBuf;

use recite_core::char_dp::{fold_confusions, sg_align_u16, tail_from_start_u16, ChardpConfig};
use recite_core::corpus::QuranCorpus;
use recite_core::letters::{fold_sep, strip_basmala, LetterLexicon};
use recite_core::units::WordUnits;
use recite_core::viterbi::{ViterbiCfg, ViterbiFollower};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

fn corpus() -> QuranCorpus {
    let json = std::fs::read_to_string(repo_root().join("public/models/fastconformer/s8_quran.json")).unwrap();
    QuranCorpus::from_json_str(&json).unwrap()
}

fn u(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

fn sg(q: &str, r: &str) -> (f64, isize) {
    sg_align_u16(&u(q), &u(r))
}

#[test]
fn sg_align_finds_an_exact_substring_ending_on_its_last_char() {
    assert_eq!(sg("cde", "abcdefg"), (1.0, 4));
}

#[test]
fn sg_align_scores_mismatches_and_gaps_like_parasail() {
    // one substitution in 5 chars: (4*2 - 1) / (2*5) = 0.7; one deletion: the same (a gap costs 1)
    assert!((sg("abxde", "zzabcdezz").0 - 0.7).abs() < 1e-9);
    assert!((sg("abcde", "abde").0 - 0.7).abs() < 1e-9);
}

#[test]
fn sg_align_lets_the_query_run_past_either_end_for_free() {
    assert!((sg("xxabc", "abc").0 - 0.6).abs() < 1e-9);
    assert_eq!(sg("", "abc").0, 0.0);
}

#[test]
fn confusion_groups_fold_to_their_first_letter() {
    assert_eq!(fold_confusions("ثسظ"), "فصظ");
    assert_eq!(fold_confusions("إأآا"), "اااا");
    assert_eq!(fold_confusions("ضدذ حهخ عغ زر قك"), "ضضض ححح عع زز قق");
}

#[test]
fn tail_from_start_scores_the_needle_tail_that_starts_at_the_place() {
    let r = u("xxabcdefgh");
    assert_eq!(tail_from_start_u16(&u("abcd"), &r, 2, r.len(), 3), Some((4, 1.0)));
    // junk before the opening (a false start) is skipped: the 4-letter tail matches
    assert_eq!(tail_from_start_u16(&u("zzzabcd"), &r, 2, r.len(), 3), Some((4, 1.0)));
    // speech from further on, not the opening: a weak score
    let long = u("xxabcdefghijkl");
    assert!(tail_from_start_u16(&u("ijkl"), &long, 2, long.len(), 3).unwrap().1 < 0.5);
    assert_eq!(tail_from_start_u16(&u("ab"), &r, 2, r.len(), 3), None);
}

#[test]
fn the_lock_on_priors_are_on_by_default() {
    let c = ChardpConfig::default();
    assert!(c.ayah_start_words > 0.0);
    assert!(c.recheck_words > 0.0);
    assert!(c.ayah_start_tentative);
    assert!(c.ayah_start_eager);
    assert_eq!(c.eager_min_words, 1.0);
    assert_eq!(c.recheck_misses, 1);
}

#[test]
fn strip_basmala_removes_whole_noisy_and_truncated_basmalas_but_keeps_content() {
    assert_eq!(strip_basmala("بسم الله الرحمن الرحيم الم ذلك الكتاب"), "الم ذلك الكتاب");
    assert_eq!(strip_basmala("الرحمن الرحيم يا سين والقرن"), "يا سين والقرن");
    assert_eq!(strip_basmala("تبارك الذي بسم الله الرحمن الرحيم انا اعطيناك"), "تبارك الذي انا اعطيناك");
    assert_eq!(strip_basmala("الحمد لله رب العالمين"), "الحمد لله رب العالمين");
}

/// Toy words over toy units (test/viterbi.test.ts's): word w's unit ids, whatever the corpus says.
struct Toy(Vec<Vec<i32>>);
impl WordUnits for Toy {
    fn word(&self, _: &QuranCorpus, w: usize) -> Vec<i32> {
        self.0.get(w).cloned().unwrap_or_default()
    }
}

#[test]
fn viterbi_follows_frames_word_by_word_and_comes_back_on_a_repeat() {
    // units ب ا2 ا4 ل ل2 ي ي3 َ ِ م, blank 10; the words بَ لِ مَ بِ
    let units = ["ب", "ا2", "ا4", "ل", "ل2", "ي", "ي3", "َ", "ِ", "م"];
    let id = |s: &str| units.iter().position(|&x| x == s).unwrap() as i32;
    let blank = units.len();
    let lex = Toy(vec![vec![id("ب"), id("َ")], vec![id("ل"), id("ِ")], vec![id("م"), id("َ")], vec![id("ب"), id("ِ")]]);
    let c = corpus();
    let cfg = ViterbiCfg { window: 4, back_words: 3, back_hold: 3, ..ViterbiCfg::default() };
    let mut f = ViterbiFollower::new(blank, cfg);
    assert!(f.build(&c, &lex, 0, 0, 0));
    let mut say = |us: &[Option<&str>]| {
        let mut w = None;
        for &x in us {
            let mut lp = vec![-10.0f32; units.len() + 1];
            lp[x.map(|s| id(s) as usize).unwrap_or(blank)] = -0.01;
            w = f.step(&c, &lex, &lp, 0, 0).word;
        }
        w
    };
    assert_eq!(say(&[Some("ب"), Some("َ"), None]), Some(0));
    assert_eq!(say(&[Some("ل"), Some("ِ"), None]), Some(1));
    assert_eq!(say(&[Some("م"), Some("َ"), None]), Some(2));
    assert_eq!(say(&[None, Some("ل")]), Some(2), "one frame that looks like word 1: the cursor does not move back yet");
    assert_eq!(say(&[Some("ل"), Some("ِ"), None, None]), Some(1), "word 1 said again: back after back_hold frames");
}

fn letter_units() -> (Vec<String>, usize) {
    let txt = std::fs::read_to_string(repo_root().join("public/models/fastconformer/s8l10_letters.txt")).unwrap();
    let mut units: Vec<String> = Vec::new();
    for l in txt.lines() {
        if let Some((s, n)) = l.rsplit_once(' ') {
            let n: usize = n.parse().unwrap();
            if units.len() <= n {
                units.resize(n + 1, String::new());
            }
            units[n] = s.to_string();
        }
    }
    let blank = units.iter().position(|x| x == "<blk>").unwrap();
    (units, blank)
}

#[test]
fn letter_viterbi_spells_words_folds_the_marker_and_follows_synthetic_frames() {
    let c = corpus();
    let (units, blank) = letter_units();
    assert!(units.len() > 30);
    let lex = LetterLexicon::new(&units);
    // الحمد لله: word 1 of 1:2 = لله, in the letter units (no marker, no blank)
    let w = c.ayah_first_word(1, 2) + 1;
    let spelled: String = lex.word(&c, w).iter().map(|&i| units[i as usize].as_str()).collect();
    assert_eq!(spelled, "لله");
    for i in 0..200 {
        for x in lex.word(&c, i) {
            assert!(x != blank as i32 && x != 0);
        }
    }
    // the word marker (unit 0) folds into the blank: log(1/38 + 1/38)
    let lp = vec![(1.0f32 / 38.0).ln(); 38];
    let mut out = Vec::new();
    fold_sep(&lp, blank, 0, &mut out);
    assert!((out[blank] - (2.0f32 / 38.0).ln()).abs() < 1e-5);
    assert_eq!(out[5], lp[5]);
    // synthetic frames of 1:2's first six words, each unit then a blank
    let a = c.ayah_first_word(1, 2);
    let mut f = ViterbiFollower::new(blank, ViterbiCfg::default());
    assert!(f.build(&c, &lex, a, 0, 0));
    let frame = |k: usize| (0..38).map(|j| if j == k { -0.05f32 } else { -6.0 }).collect::<Vec<f32>>();
    let mut last = None;
    for i in 0..6 {
        for x in lex.word(&c, a + i) {
            f.step(&c, &lex, &frame(x as usize), 0, 0);
            last = f.step(&c, &lex, &frame(blank), 0, 0).word;
        }
    }
    assert_eq!(last, Some(a + 5));
}

/// The phonemes of words [from, to) as the tracker's transcript would hold them.
fn phonemes(c: &QuranCorpus, from: usize, to: usize) -> String {
    (from..to).map(|w| c.word_phonemes(w)).collect::<Vec<_>>().join("")
}

#[test]
fn prayer_following_jumps_to_al_fatiha_and_resumes_the_surah_after_it() {
    use recite_core::char_dp::{CharDpTracker, CharSpace};
    let c = corpus();
    let mut cfg = ChardpConfig::default();
    cfg.prayer = true;
    let mut t = CharDpTracker::new(CharSpace::phoneme_space(&c), cfg);
    let (s130, s131) = (c.ayah_first_word(6, 130), c.ayah_first_word(6, 131));
    t.set_page(c.ayah_first_word(6, 127), c.ayah_first_word(6, 133), None);
    t.set_anchor(s130);
    // following 6:130 on its page
    let mut heard = phonemes(&c, s130, s130 + 8);
    let hit = t.on_transcript(&heard).expect("follows 6:130");
    assert_eq!((c.word_surah[hit.word], c.word_ayah[hit.word]), (6, 130));
    // the next rak'ah: Al-Fatiha (1:2 on), far from the cursor, caught by the prayer check
    let fatiha = c.ayah_first_word(1, 2);
    let mut in_fatiha = false;
    for w in fatiha..fatiha + 6 {
        heard.push_str(c.word_phonemes(w));
        if let Some(h) = t.on_transcript(&heard) {
            in_fatiha = c.word_surah[h.word] == 1;
        }
    }
    assert!(in_fatiha, "Al-Fatiha caught within its first words");
    t.set_page(0, c.ayah_first_word(2, 1) - 1, None); // the app turns to page 1
    // the rest of Al-Fatiha, then the imam goes on from where he was: the cursor comes back to the surah
    let end = c.ayah_first_word(2, 1);
    for w in fatiha + 6..end {
        heard.push_str(c.word_phonemes(w));
        t.on_transcript(&heard);
    }
    let mut back = None;
    for w in s131..s131 + 8 {
        heard.push_str(c.word_phonemes(w));
        if let Some(h) = t.on_transcript(&heard) {
            if c.word_surah[h.word] == 6 {
                back = Some(h.word);
                break;
            }
        }
    }
    let w = back.expect("resumed in Al-An'am");
    assert!((s131..s131 + 8).contains(&w), "resumed at 6:131, got word {w}");
}
