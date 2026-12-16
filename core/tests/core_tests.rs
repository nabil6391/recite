use std::ffi::CString;
use std::path::PathBuf;

use recite_core::corpus::{word_at_fraction, word_midpoints, QuranCorpus};
use recite_core::normalize::{levenshtein, normalize_text, word_count};
use recite_core::numeric::{greedy_ids, py_round, round2, row_argmax, row_max};
use recite_core::units::{char_units, expand_unit, parse_unit, UnitLexicon};
use recite_core::viterbi::{ViterbiCfg, ViterbiFollower};
use recite_core::{
    recite_corpus_ayah_first_word, recite_corpus_ayah_word_count, recite_corpus_free,
    recite_corpus_from_json, recite_corpus_has_ayah, recite_corpus_portable_word,
    recite_corpus_word_at, recite_corpus_word_count, recite_corpus_word_index,
    recite_corpus_word_of, recite_follower_active, recite_follower_build, recite_follower_free,
    recite_follower_new, recite_follower_step, recite_follower_word, recite_greedy_ids,
    recite_lexicon_free, recite_lexicon_new,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn test_numeric_and_greedy_ctc() {
    assert_eq!(round2(1.235), 1.24);
    assert_eq!(py_round(2.5), 2);
    assert_eq!(py_round(3.5), 4);
    assert_eq!(row_argmax(&[-1.0, -0.5, -0.5, -2.0]), 1); // strict '>'
    assert!((row_max(&[-1.0, -0.5, -2.0]) - (-0.5)).abs() < 1e-6);

    // 4 frames, 3 classes, blank = 2: [0, 0, 2, 1] -> [0, 1]
    let rows = [
        0.0f32, -5.0, -5.0, // argmax 0
        0.0, -5.0, -5.0, // argmax 0 (repeat)
        -5.0, -5.0, 0.0, // argmax 2 (blank)
        -5.0, 0.0, -5.0, // argmax 1
    ];
    let mut prev = -1;
    let ids = greedy_ids(&rows, 3, 2, &mut prev);
    assert_eq!(ids, vec![0, 1]);
    assert_eq!(prev, 1);

    // Next batch starts with 1 (carried repeat), then 0 -> [0]
    let rows2 = [-5.0f32, 0.0, -5.0, 0.0, -5.0, -5.0];
    let ids2 = greedy_ids(&rows2, 3, 2, &mut prev);
    assert_eq!(ids2, vec![0]);
}

#[test]
fn test_normalize_and_levenshtein() {
    let raw = "بِسْمِ ٱللَّهِ ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ!";
    let norm = normalize_text(raw);
    assert_eq!(norm, "بسم الله الرحمن الرحيم");
    assert_eq!(word_count(raw), 4);

    assert_eq!(normalize_text("يَـٰٓأَيُّهَا"), "يايها");
    assert_eq!(normalize_text("مُؤْمِنُونَ"), "مومنون");
    assert_eq!(normalize_text("شَيْءٌ"), "شي");
    assert_eq!(normalize_text("رَحْمَةٌ"), "رحمه");

    assert_eq!(levenshtein("abcdef", "abcf", Some(3)), 2);
    assert_eq!(levenshtein("abcdef", "xyz", Some(2)), 3); // capped at cap + 1
    assert_eq!(levenshtein("بسم", "بسم", Some(1)), 0);
}

#[test]
fn test_units_and_word_map() {
    assert_eq!(parse_unit("ا4"), ("ا", 4));
    assert_eq!(parse_unit("ل"), ("ل", 1));
    assert_eq!(expand_unit("ا3"), "ااا");
    let cu = char_units("اب", 0);
    assert_eq!(cu.blank, 0);
    assert_eq!(cu.units, vec!["", "ا", "ب"]);

    let words = vec!["يايها".to_string(), "الناس".to_string()];
    let mids = word_midpoints(&words);
    assert_eq!(mids.len(), 2);
    assert_eq!(word_at_fraction(&words, mids[0]), 0);
    assert_eq!(word_at_fraction(&words, mids[1]), 1);
}

#[test]
fn test_real_corpus_viterbi_and_c_ffi() {
    let corpus_path = repo_root().join("public/models/fastconformer/s8_quran.json");
    let json = std::fs::read_to_string(&corpus_path).expect("read s8_quran.json");
    let corpus = QuranCorpus::from_json_str(&json).expect("parse s8_quran.json");

    assert_eq!(corpus.surahs.len(), 114);
    assert!(corpus.has_ayah(1, 1));
    assert!(corpus.has_ayah(114, 6));
    assert!(!corpus.has_ayah(1, 8));

    let ikhlas_first = corpus.ayah_first_word(112, 1);
    let ikhlas_count = corpus.ayah_word_count(112, 1);
    assert_eq!(ikhlas_count, 4); // قُلْ هُوَ اللَّهُ أَحَدٌ

    let pw = corpus.portable_word(ikhlas_first);
    assert_eq!(pw.surah, 112);
    assert_eq!(pw.ayah, 1);
    assert_eq!(pw.word, 0);
    assert_eq!(corpus.corpus_word(pw), Some(ikhlas_first));

    // Binary search word_at matches word_char_start
    let ch_off = corpus.word_char_start[ikhlas_first + 2] as isize;
    assert_eq!(corpus.word_at(ch_off), ikhlas_first + 2);

    // Test UnitLexicon + ViterbiFollower with char_units
    let cu = char_units("قلهواحد", 0);
    let lex = UnitLexicon::new(&cu.units);
    let mut vf = ViterbiFollower::new(cu.blank, ViterbiCfg::default());
    assert!(vf.build(&corpus, &lex, ikhlas_first, ikhlas_first, ikhlas_first + 4));
    assert!(vf.active());
    let blank_row = vec![0.0f32, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0];
    let step = vf.step(&corpus, &lex, &blank_row, ikhlas_first, ikhlas_first + 4);
    assert_eq!(step.frame, 1);

    // Test C ABI FFI round-trip
    unsafe {
        let bytes = json.as_bytes();
        let c_corpus = recite_corpus_from_json(bytes.as_ptr(), bytes.len());
        assert!(!c_corpus.is_null());
        assert_eq!(recite_corpus_word_count(c_corpus), corpus.word_count as i32);
        assert_eq!(recite_corpus_has_ayah(c_corpus, 112, 1), 1);
        assert_eq!(
            recite_corpus_ayah_first_word(c_corpus, 112, 1),
            ikhlas_first as i32
        );
        assert_eq!(recite_corpus_ayah_word_count(c_corpus, 112, 1), 4);
        assert_eq!(
            recite_corpus_word_index(c_corpus, 112, 1, 2),
            (ikhlas_first + 2) as i32
        );
        assert_eq!(
            recite_corpus_word_at(c_corpus, ch_off as i32),
            (ikhlas_first + 2) as i32
        );
        let c_pw = recite_corpus_portable_word(c_corpus, ikhlas_first as i32);
        assert_eq!(recite_corpus_word_of(c_corpus, c_pw), ikhlas_first as i32);

        let c_units: Vec<CString> = cu
            .units
            .iter()
            .map(|s| CString::new(s.as_str()).unwrap())
            .collect();
        let c_unit_ptrs: Vec<*const std::os::raw::c_char> = c_units.iter().map(|s| s.as_ptr()).collect();
        let c_lex = recite_lexicon_new(c_corpus, c_unit_ptrs.as_ptr(), c_unit_ptrs.len());
        assert!(!c_lex.is_null());

        let c_vf = recite_follower_new(c_corpus, c_lex, cu.blank as i32);
        assert!(!c_vf.is_null());
        assert_eq!(
            recite_follower_build(
                c_vf,
                ikhlas_first as i32,
                ikhlas_first as i32,
                (ikhlas_first + 4) as i32
            ),
            1
        );
        assert_eq!(recite_follower_active(c_vf), 1);
        let c_step = recite_follower_step(
            c_vf,
            blank_row.as_ptr(),
            blank_row.len(),
            ikhlas_first as i32,
            (ikhlas_first + 4) as i32,
        );
        assert_eq!(c_step.frame, 1);
        assert_eq!(recite_follower_word(c_vf), ikhlas_first as i32);

        let mut prev = -1i32;
        let mut out_ids = [0i32; 4];
        let g_rows = [0.0f32, -5.0, -5.0, -5.0, 0.0, -5.0];
        let n_ids = recite_greedy_ids(
            g_rows.as_ptr(),
            2,
            3,
            0,
            &mut prev,
            out_ids.as_mut_ptr(),
            4,
        );
        assert_eq!(n_ids, 1);
        assert_eq!(out_ids[0], 1);

        recite_follower_free(c_vf);
        recite_lexicon_free(c_lex);
        recite_corpus_free(c_corpus);
    }
}

#[test]
fn test_letter_profile_and_tuning_ffi() {
    use recite_core::letters::{strip_basmala, LetterNeedle};
    use recite_core::{
        recite_host_config_default, recite_host_feed_letter_segment, recite_host_free,
        recite_host_new_with_config, recite_host_reset, recite_host_set_page,
        recite_host_vad_event,
    };
    use std::ffi::CString;

    assert_eq!(
        strip_basmala("بسم الله الرحمن الرحيم قل هو الله احد"),
        "قل هو الله احد"
    );
    assert_eq!(strip_basmala("الرحمن الرحيم قل هو الله احد"), "قل هو الله احد");

    let mut ln = LetterNeedle::new();
    let inp = ln.take("بسم الله الرحمن الرحيم قل هو الله احد", 0);
    assert!(inp.basmala);
    assert_eq!(inp.needle, "قل هو الله احد");

    let corpus_path = repo_root().join("public/models/fastconformer/s8_quran.json");
    let json = std::fs::read_to_string(&corpus_path).expect("read s8_quran.json");
    unsafe {
        let c_corpus = recite_corpus_from_json(json.as_ptr(), json.len());
        assert!(!c_corpus.is_null());
        let mut cfg = recite_host_config_default();
        cfg.space = 1; // letters
        let host = recite_host_new_with_config(c_corpus, std::ptr::null(), 0, 0, cfg);
        assert!(!host.is_null());
        recite_host_set_page(host, 112, 1, 114, 6, -1, -1, -1, -1, std::ptr::null());
        recite_host_reset(host, 0);
        recite_host_vad_event(host, 1, 0.2);
        let seg = CString::new("قل هو الله احد الله الصمد").unwrap();
        let upd = recite_host_feed_letter_segment(host, seg.as_ptr(), 0, std::ptr::null(), 0, 0, 0);
        assert_eq!(upd.error, 0);
        assert!(upd.cursor_word >= 0);
        recite_host_free(host);
        recite_corpus_free(c_corpus);
    }
}

fn c_units(units: &[&str]) -> (Vec<CString>, Vec<*const std::os::raw::c_char>) {
    let cs: Vec<CString> = units.iter().map(|s| CString::new(*s).unwrap()).collect();
    let ps = cs.iter().map(|s| s.as_ptr()).collect();
    (cs, ps)
}

#[test]
fn test_ffi_profiles_policy_and_panic_poisoning() {
    use recite_core::*;
    let json = std::fs::read_to_string(repo_root().join("public/models/fastconformer/s8_quran.json")).unwrap();
    unsafe {
        let corpus = recite_corpus_from_json(json.as_ptr(), json.len());
        assert!(!corpus.is_null());

        // The defaults are TS's (CHARDP_CONFIG, VITERBI_DEFAULTS, DEFAULT_WINDOW).
        let d = recite_host_config_default();
        assert_eq!((d.chardp_window, d.misses_to_widen, d.misses_to_search, d.ahead_words), (60, 3, 6, 40));
        assert_eq!((d.viterbi_back_hold, d.viterbi_window, d.viterbi_back_words), (20, 40, 8));
        assert!(d.viterbi_sep.is_null());

        // Invalid values: NULL (unknown space; negative counts; Viterbi without units).
        for f in [
            (|c: &mut ReciteHostConfig| c.space = 2) as fn(&mut ReciteHostConfig),
            |c| c.misses_to_widen = -1,
            |c| c.viterbi = 1,
        ] {
            let mut c = recite_host_config_default();
            f(&mut c);
            assert!(recite_host_new_with_config(corpus, std::ptr::null(), 0, 0, c).is_null());
        }
        // 0 is a value, not "the default".
        let mut c = recite_host_config_default();
        c.misses_to_widen = 0;
        c.chardp_window = 0;
        let h0 = recite_host_new_with_config(corpus, std::ptr::null(), 0, 0, c);
        assert!(!h0.is_null());
        recite_host_free(h0);

        // Letters + Viterbi: the units need the word marker (TS throws), else a letter lexicon follower.
        let (_a, no_sep) = c_units(&["ا", "ب", "<b>"]);
        let mut lc = recite_host_config_default();
        lc.space = 1;
        lc.viterbi = 1;
        assert!(recite_host_new_with_config(corpus, no_sep.as_ptr(), no_sep.len(), 2, lc).is_null());
        let (_b, with_sep) = c_units(&["\u{2581}", "ا", "ب", "<b>"]);
        let lv = recite_host_new_with_config(corpus, with_sep.as_ptr(), with_sep.len(), 3, lc);
        assert!(!lv.is_null());
        recite_host_free(lv);

        // A letter host rejects phoneme feeds; a phoneme host rejects letter feeds.
        lc.viterbi = 0;
        let letters = recite_host_new_with_config(corpus, std::ptr::null(), 0, 0, lc);
        let phon = recite_host_new(corpus, std::ptr::null(), 0, 0, 0);
        assert!(!letters.is_null() && !phon.is_null());
        let sym = CString::new("ق").unwrap();
        let syms = [sym.as_ptr()];
        let at = [0.0f64];
        assert_eq!(recite_host_feed(letters, syms.as_ptr(), at.as_ptr(), 1, std::ptr::null(), 0, 0, 0).error, 1);
        let text = CString::new("قل هو الله احد").unwrap();
        assert_eq!(
            recite_host_feed_letter_segment(phon, text.as_ptr(), 0, std::ptr::null(), 0, 0, 0).error,
            1
        );

        // Letters: setPage puts the anchor on the given word, else the page's top (TS letter setHint).
        let a = recite_corpus_ayah_first_word(corpus, 112, 3);
        let pw = recite_corpus_portable_word(corpus, a);
        assert_ne!(recite_host_set_page(letters, 112, 1, 114, 6, -1, -1, -1, -1, &pw), RECITE_STATE_ERROR);
        recite_host_reset(letters, 0);
        let u = recite_host_feed_letter_segment(letters, text.as_ptr(), 0, std::ptr::null(), 0, 0, 0);
        assert_eq!(u.error, 0);
        let mut seen = vec![u];
        while seen.last().unwrap().pending != 0 {
            seen.push(recite_host_resume(letters));
        }
        assert!(seen.iter().any(|x| x.has_cursor != 0));

        recite_host_free(letters);
        recite_host_free(phon);

        // A panic inside a call is caught and poisons the host: a letter + Viterbi host anchored by two agreeing hits, then fed
        // frames narrower than its units (the word-marker fold indexes past the row).
        let mut vc = recite_host_config_default();
        vc.space = 1;
        vc.viterbi = 1;
        let vh = recite_host_new_with_config(corpus, with_sep.as_ptr(), with_sep.len(), 3, vc);
        assert!(!vh.is_null());
        recite_host_set_page(vh, 112, 1, 114, 6, -1, -1, -1, -1, std::ptr::null());
        recite_host_reset(vh, 0);
        for t in ["قل هو الله احد", "قل هو الله احد الله الصمد", "قل هو الله احد الله الصمد لم يلد ولم يولد"] {
            let ct = CString::new(t).unwrap();
            let mut u = recite_host_feed_letter_segment(vh, ct.as_ptr(), 0, std::ptr::null(), 0, 0, 0);
            while u.pending != 0 {
                u = recite_host_resume(vh);
            }
            assert_eq!(u.error, 0);
        }
        let narrow = [0.0f32, -1.0];
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let u = recite_host_feed_letter_segment(vh, std::ptr::null(), 0, narrow.as_ptr(), 1, 2, 0);
        std::panic::set_hook(prev);
        assert_eq!(u.error, 1, "the panic is caught");
        assert_eq!(recite_host_search(vh, 0), RECITE_ERR, "poisoned after a panic");
        assert_eq!(recite_host_set_page(vh, 112, 1, 114, 6, -1, -1, -1, -1, std::ptr::null()), RECITE_STATE_ERROR);
        assert_eq!(recite_host_resume(vh).error, 1);
        recite_host_free(vh);
        recite_corpus_free(corpus);
    }
}
