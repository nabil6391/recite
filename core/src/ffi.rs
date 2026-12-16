//! Cross-platform Rust core and C ABI FFI for `recite-sdk`.
//!
//! Panic safety (native builds, `panic = "unwind"`): every `extern "C"` entry point runs its body under `catch_unwind`, so a panic
//! never unwinds into C / Dart. A panic inside a call on a stateful handle (`ReciteHost`, `ReciteTracker`, `ReciteFollower`)
//! poisons the handle: its state may be half-updated, so every later call on it returns the error value (only `*_free` still
//! works). On wasm32 panics cannot unwind (the target aborts): a panic traps the module instead.

// The modules are declared in lib.rs (they are crate-level, as the standalone web modules leave this file out).
#[allow(unused_imports)]
use crate::{char_dp, corpus, host, letters, normalize, numeric, tracker, units, viterbi, web};

use std::ffi::CStr;
use std::os::raw::c_char;
use std::slice;
use std::sync::Arc;

use crate::char_dp::{CharDpState, ChardpConfig, SpaceModeKind};
use crate::corpus::{PortableWord, QuranCorpus};
use crate::host::{FeedResult, ReciteHost as RustReciteHost};
use crate::tracker::{TrackerConfig, TrackerEngine, TrackerUpdate};
use crate::units::UnitLexicon;
use crate::viterbi::{ViterbiCfg, ViterbiFollower};

/// A `u8` state result that is not a state: invalid handle, poisoned handle, rejected call (`RECITE_STATE_ERROR` in the header).
pub const RECITE_STATE_ERROR: u8 = 255;
/// Status results: 0 = ok, -1 = error (`RECITE_OK` / `RECITE_ERR`).
pub const RECITE_OK: i32 = 0;
pub const RECITE_ERR: i32 = -1;

/// Run a body under `catch_unwind`; a panic gives `$err`.
macro_rules! guard {
    ($err:expr, $body:block) => {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| $body)) {
            Ok(v) => v,
            Err(_) => $err,
        }
    };
}

/// A call on a stateful handle (`*mut T` with a `poisoned` field): null or poisoned gives `$err` at once; a panic in the body
/// poisons the handle and gives `$err`.
macro_rules! with_mut {
    ($ptr:expr, $err:expr, |$h:ident| $body:block) => {{
        let p = $ptr;
        if p.is_null() || (*p).poisoned {
            return $err;
        }
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let $h = &mut *p;
            $body
        })) {
            Ok(v) => v,
            Err(_) => {
                (*p).poisoned = true;
                $err
            }
        }
    }};
}

/// A read-only call on a stateful handle (`*const T`): as `with_mut`.
macro_rules! with_ref {
    ($ptr:expr, $err:expr, |$h:ident| $body:block) => {{
        let p = $ptr;
        if p.is_null() || (*p).poisoned {
            return $err;
        }
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let $h = &*p;
            $body
        })) {
            Ok(v) => v,
            Err(_) => {
                (*p.cast_mut()).poisoned = true;
                $err
            }
        }
    }};
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RecitePortableWord {
    pub surah: i32,
    pub ayah: i32,
    pub word: i32,
    pub count: i32,
    pub frac: f64,
}

impl From<PortableWord> for RecitePortableWord {
    fn from(w: PortableWord) -> Self {
        Self {
            surah: w.surah,
            ayah: w.ayah,
            word: w.word as i32,
            count: w.count as i32,
            frac: w.frac,
        }
    }
}

fn portable_of(at: RecitePortableWord) -> Option<PortableWord> {
    if at.word < 0 {
        return None;
    }
    Some(PortableWord {
        surah: at.surah,
        ayah: at.ayah,
        word: at.word as usize,
        count: at.count.max(0) as usize,
        frac: at.frac,
    })
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ReciteViterbiStep {
    pub word: i32,
    pub frame: i32,
    pub margin: f64,
    pub has_word: u8,
}

unsafe fn c_strings(ptr: *const *const c_char, n: usize) -> Vec<String> {
    if ptr.is_null() || n == 0 {
        return Vec::new();
    }
    slice::from_raw_parts(ptr, n)
        .iter()
        .map(|&p| {
            if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        })
        .collect()
}

/// Copy `s` into `buf` (at most `cap - 1` bytes and a NUL); returns `s`'s length in bytes (call again with a bigger buffer when
/// it is >= `cap`).
unsafe fn copy_text(s: &str, buf: *mut c_char, cap: usize) -> usize {
    if !buf.is_null() && cap > 0 {
        let n = s.len().min(cap - 1);
        std::ptr::copy_nonoverlapping(s.as_ptr() as *const c_char, buf, n);
        *buf.add(n) = 0;
    }
    s.len()
}

fn state_code(s: CharDpState) -> u8 {
    match s {
        CharDpState::Tracking => 0,
        CharDpState::Searching => 1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn recite_alloc(bytes: usize) -> *mut u8 {
    guard!(std::ptr::null_mut(), {
        if bytes == 0 {
            return std::ptr::null_mut();
        }
        let mut buf = Vec::<u8>::with_capacity(bytes);
        let ptr = buf.as_mut_ptr();
        std::mem::forget(buf);
        ptr
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_dealloc(ptr: *mut u8, bytes: usize) {
    guard!((), {
        if !ptr.is_null() && bytes > 0 {
            drop(Vec::from_raw_parts(ptr, 0, bytes));
        }
    })
}

// --- Corpus FFI ---

#[no_mangle]
pub unsafe extern "C" fn recite_corpus_from_json(json_utf8: *const u8, len: usize) -> *mut QuranCorpus {
    guard!(std::ptr::null_mut(), {
        if json_utf8.is_null() || len == 0 {
            return std::ptr::null_mut();
        }
        let bytes = slice::from_raw_parts(json_utf8, len);
        let Ok(s) = std::str::from_utf8(bytes) else {
            return std::ptr::null_mut();
        };
        match QuranCorpus::from_json_str(s) {
            Ok(c) => Arc::into_raw(Arc::new(c)) as *mut QuranCorpus,
            Err(_) => std::ptr::null_mut(),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_corpus_free(corpus: *mut QuranCorpus) {
    guard!((), {
        if !corpus.is_null() {
            drop(Arc::from_raw(corpus as *const QuranCorpus));
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_corpus_word_count(corpus: *const QuranCorpus) -> i32 {
    guard!(0, {
        if corpus.is_null() {
            return 0;
        }
        (*corpus).word_count as i32
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_corpus_has_ayah(
    corpus: *const QuranCorpus,
    surah: i32,
    ayah: i32,
) -> u8 {
    guard!(0, {
        if corpus.is_null() {
            return 0;
        }
        u8::from((*corpus).has_ayah(surah, ayah))
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_corpus_word_index(
    corpus: *const QuranCorpus,
    surah: i32,
    ayah: i32,
    word: i32,
) -> i32 {
    guard!(-1, {
        if corpus.is_null() || word < 0 {
            return -1;
        }
        (*corpus)
            .word_index(surah, ayah, word as usize)
            .map(|w| w as i32)
            .unwrap_or(-1)
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_corpus_ayah_first_word(
    corpus: *const QuranCorpus,
    surah: i32,
    ayah: i32,
) -> i32 {
    guard!(-1, {
        if corpus.is_null() || !(*corpus).has_ayah(surah, ayah) {
            return -1;
        }
        (*corpus).ayah_first_word(surah, ayah) as i32
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_corpus_ayah_word_count(
    corpus: *const QuranCorpus,
    surah: i32,
    ayah: i32,
) -> i32 {
    guard!(0, {
        if corpus.is_null() || !(*corpus).has_ayah(surah, ayah) {
            return 0;
        }
        (*corpus).ayah_word_count(surah, ayah) as i32
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_corpus_word_at(
    corpus: *const QuranCorpus,
    char_offset: i32,
) -> i32 {
    guard!(-1, {
        if corpus.is_null() {
            return -1;
        }
        (*corpus).word_at(char_offset as isize) as i32
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_corpus_portable_word(
    corpus: *const QuranCorpus,
    word_index: i32,
) -> RecitePortableWord {
    guard!(empty_portable_word(), {
        if corpus.is_null() || word_index < 0 || (word_index as usize) >= (*corpus).word_count {
            return empty_portable_word();
        }
        (*corpus).portable_word(word_index as usize).into()
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_corpus_word_of(
    corpus: *const QuranCorpus,
    at: RecitePortableWord,
) -> i32 {
    guard!(-1, {
        let Some(pw) = portable_of(at) else {
            return -1;
        };
        if corpus.is_null() {
            return -1;
        }
        (*corpus).corpus_word(pw).map(|w| w as i32).unwrap_or(-1)
    })
}

// --- Lexicon FFI ---

#[no_mangle]
pub unsafe extern "C" fn recite_lexicon_new(
    _corpus: *const QuranCorpus,
    units: *const *const c_char,
    unit_count: usize,
) -> *mut UnitLexicon {
    guard!(std::ptr::null_mut(), {
        if units.is_null() || unit_count == 0 {
            return std::ptr::null_mut();
        }
        let vec = c_strings(units, unit_count);
        Arc::into_raw(Arc::new(UnitLexicon::new(&vec))) as *mut UnitLexicon
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_lexicon_free(lexicon: *mut UnitLexicon) {
    guard!((), {
        if !lexicon.is_null() {
            drop(Arc::from_raw(lexicon as *const UnitLexicon));
        }
    })
}

// --- Numeric / CTC FFI ---

#[no_mangle]
pub unsafe extern "C" fn recite_row_argmax(row: *const f32, len: usize) -> i32 {
    guard!(0, {
        if row.is_null() || len == 0 {
            return 0;
        }
        numeric::row_argmax(slice::from_raw_parts(row, len)) as i32
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_row_max(row: *const f32, len: usize) -> f32 {
    guard!(f32::NEG_INFINITY, {
        if row.is_null() || len == 0 {
            return f32::NEG_INFINITY;
        }
        numeric::row_max(slice::from_raw_parts(row, len))
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_greedy_ids(
    rows: *const f32,
    n_rows: usize,
    n_cols: usize,
    blank: i32,
    prev_io: *mut i32,
    out_ids: *mut i32,
    out_cap: usize,
) -> usize {
    guard!(0, {
        if rows.is_null() || n_rows == 0 || n_cols == 0 {
            return 0;
        }
        let mut prev = if prev_io.is_null() { -1 } else { *prev_io };
        let data = slice::from_raw_parts(rows, n_rows * n_cols);
        let ids = numeric::greedy_ids(data, n_cols, blank, &mut prev);
        if !prev_io.is_null() {
            *prev_io = prev;
        }
        if out_ids.is_null() || out_cap == 0 {
            return ids.len();
        }
        let n = ids.len().min(out_cap);
        slice::from_raw_parts_mut(out_ids, n).copy_from_slice(&ids[..n]);
        ids.len()
    })
}

// --- Viterbi Follower FFI ---

#[repr(C)]
pub struct ReciteFollower {
    poisoned: bool,
    corpus: Arc<QuranCorpus>,
    lexicon: Arc<UnitLexicon>,
    inner: ViterbiFollower,
}

#[no_mangle]
pub unsafe extern "C" fn recite_follower_new(
    corpus: *const QuranCorpus,
    lexicon: *const UnitLexicon,
    blank: i32,
) -> *mut ReciteFollower {
    guard!(std::ptr::null_mut(), {
        if corpus.is_null() || lexicon.is_null() || blank < 0 {
            return std::ptr::null_mut();
        }
        Arc::increment_strong_count(corpus);
        Arc::increment_strong_count(lexicon);
        Box::into_raw(Box::new(ReciteFollower {
            poisoned: false,
            corpus: Arc::from_raw(corpus),
            lexicon: Arc::from_raw(lexicon),
            inner: ViterbiFollower::new(blank as usize, ViterbiCfg::default()),
        }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_follower_free(follower: *mut ReciteFollower) {
    guard!((), {
        if !follower.is_null() {
            drop(Box::from_raw(follower));
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_follower_reset(follower: *mut ReciteFollower) -> i32 {
    with_mut!(follower, RECITE_ERR, |f| {
        f.inner.reset();
        RECITE_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_follower_active(follower: *const ReciteFollower) -> u8 {
    with_ref!(follower, 0, |f| { u8::from(f.inner.active()) })
}

#[no_mangle]
pub unsafe extern "C" fn recite_follower_word(follower: *const ReciteFollower) -> i32 {
    with_ref!(follower, -1, |f| {
        f.inner.current_word().map(|w| w as i32).unwrap_or(-1)
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_follower_build(
    follower: *mut ReciteFollower,
    anchor: i32,
    page_first: i32,
    page_end: i32,
) -> u8 {
    if anchor < 0 || page_first < 0 || page_end < 0 {
        return 0;
    }
    with_mut!(follower, 0, |f| {
        u8::from(f.inner.build(
            &f.corpus,
            &*f.lexicon,
            anchor as usize,
            page_first as usize,
            page_end as usize,
        ))
    })
}

fn empty_step() -> ReciteViterbiStep {
    ReciteViterbiStep {
        word: -1,
        frame: 0,
        margin: 0.0,
        has_word: 0,
    }
}

#[no_mangle]
pub unsafe extern "C" fn recite_follower_step(
    follower: *mut ReciteFollower,
    row: *const f32,
    v_vocab: usize,
    page_first: i32,
    page_end: i32,
) -> ReciteViterbiStep {
    if row.is_null() || page_first < 0 || page_end < 0 {
        return empty_step();
    }
    with_mut!(follower, empty_step(), |f| {
        let res = f.inner.step(
            &f.corpus,
            &*f.lexicon,
            slice::from_raw_parts(row, v_vocab),
            page_first as usize,
            page_end as usize,
        );
        ReciteViterbiStep {
            word: res.word.map(|w| w as i32).unwrap_or(-1),
            frame: res.frame as i32,
            margin: res.margin,
            has_word: u8::from(res.word.is_some()),
        }
    })
}

// --- Streaming Tracker FFI ---

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ReciteTrackerUpdate {
    pub cursor: RecitePortableWord,
    /// TS `candidate.at`: the word the eager ayah-start match reached.
    pub candidate: RecitePortableWord,
    /// TS `candidate.from`: that ayah's first word.
    pub candidate_from: RecitePortableWord,
    pub cursor_word: i32,
    pub has_cursor: u8,
    pub has_candidate: u8,
    pub state: u8,
    pub located: u8,
    /// Letters: more tracker inputs of this feed are waiting (call `recite_host_resume`).
    pub pending: u8,
    /// Letters: the update carries the needle the cursor came from (`recite_host_last_text`).
    pub has_needle: u8,
    /// 1 = the call was rejected or failed (null / poisoned handle, wrong profile, panic): nothing else is meaningful.
    pub error: u8,
    /// While finding the place: how many places in the Quran fit what was heard ("N found"; 0 = locked / not counted).
    pub found: i32,
}

fn empty_portable_word() -> RecitePortableWord {
    RecitePortableWord {
        surah: 0,
        ayah: 0,
        word: 0,
        count: 0,
        frac: 0.0,
    }
}

fn error_update() -> ReciteTrackerUpdate {
    ReciteTrackerUpdate {
        cursor: empty_portable_word(),
        candidate: empty_portable_word(),
        candidate_from: empty_portable_word(),
        cursor_word: -1,
        has_cursor: 0,
        has_candidate: 0,
        state: RECITE_STATE_ERROR,
        located: 0,
        pending: 0,
        has_needle: 0,
        error: 1,
        found: 0,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_update(
    corpus: &QuranCorpus,
    cursor: Option<PortableWord>,
    cursor_word: i32,
    state: CharDpState,
    located: bool,
    tentative: Option<(usize, usize)>,
    pending: bool,
    has_needle: bool,
    found: usize,
) -> ReciteTrackerUpdate {
    let cand = tentative.map(|(w, start)| (corpus.portable_word(w), corpus.portable_word(start)));
    ReciteTrackerUpdate {
        cursor: cursor.map(Into::into).unwrap_or_else(empty_portable_word),
        candidate: cand.map(|c| c.0.into()).unwrap_or_else(empty_portable_word),
        candidate_from: cand.map(|c| c.1.into()).unwrap_or_else(empty_portable_word),
        cursor_word,
        has_cursor: u8::from(cursor.is_some()),
        has_candidate: u8::from(cand.is_some()),
        state: state_code(state),
        located: u8::from(located),
        pending: u8::from(pending),
        has_needle: u8::from(has_needle),
        error: 0,
        found: found as i32,
    }
}

fn update_of_tracker(corpus: &QuranCorpus, u: &TrackerUpdate) -> ReciteTrackerUpdate {
    make_update(
        corpus,
        u.cursor,
        u.cursor_word,
        u.state,
        u.located,
        u.tentative,
        u.pending,
        u.needle.is_some(),
        u.found,
    )
}

fn update_of_feed(corpus: &QuranCorpus, r: &FeedResult) -> ReciteTrackerUpdate {
    make_update(
        corpus,
        r.cursor,
        r.cursor_word,
        r.state,
        r.located,
        r.tentative,
        r.pending,
        r.needle.is_some(),
        r.found,
    )
}

/// The `ReciteTracker` handle: a phoneme-profile `TrackerEngine`.
#[repr(C)]
pub struct ReciteTracker {
    poisoned: bool,
    inner: TrackerEngine,
}

#[no_mangle]
pub unsafe extern "C" fn recite_tracker_new(
    corpus: *const QuranCorpus,
    viterbi_units: *const *const c_char,
    unit_count: usize,
    blank: i32,
) -> *mut ReciteTracker {
    guard!(std::ptr::null_mut(), {
        if corpus.is_null() {
            return std::ptr::null_mut();
        }
        Arc::increment_strong_count(corpus);
        let arc_corpus = Arc::from_raw(corpus);
        let units_vec = if !viterbi_units.is_null() && unit_count > 0 && blank >= 0 {
            Some(c_strings(viterbi_units, unit_count))
        } else {
            None
        };
        let engine = TrackerEngine::new(
            arc_corpus,
            units_vec.as_deref().map(|v| (v, blank as usize)),
            ChardpConfig::default(),
            None,
        );
        Box::into_raw(Box::new(ReciteTracker {
            poisoned: false,
            inner: engine,
        }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_tracker_free(tracker: *mut ReciteTracker) {
    guard!((), {
        if !tracker.is_null() {
            drop(Box::from_raw(tracker));
        }
    })
}

fn page_args(
    last_surah: i32,
    last_ayah: i32,
    around0_surah: i32,
    around0_ayah: i32,
    around1_surah: i32,
    around1_ayah: i32,
) -> (Option<(i32, i32)>, Option<((i32, i32), (i32, i32))>) {
    let last = if last_surah > 0 && last_ayah > 0 {
        Some((last_surah, last_ayah))
    } else {
        None
    };
    let around = if around0_surah > 0 && around0_ayah > 0 && around1_surah > 0 && around1_ayah > 0 {
        Some(((around0_surah, around0_ayah), (around1_surah, around1_ayah)))
    } else {
        None
    };
    (last, around)
}

unsafe fn anchor_arg(anchor: *const RecitePortableWord) -> Option<PortableWord> {
    if anchor.is_null() {
        None
    } else {
        portable_of(*anchor)
    }
}

#[no_mangle]
pub unsafe extern "C" fn recite_tracker_set_hint(
    tracker: *mut ReciteTracker,
    surah: i32,
    ayah: i32,
    last_surah: i32,
    last_ayah: i32,
    around0_surah: i32,
    around0_ayah: i32,
    around1_surah: i32,
    around1_ayah: i32,
    anchor: *const RecitePortableWord,
) -> u8 {
    with_mut!(tracker, RECITE_STATE_ERROR, |t| {
        let (last, around) = page_args(
            last_surah,
            last_ayah,
            around0_surah,
            around0_ayah,
            around1_surah,
            around1_ayah,
        );
        state_code(t.inner.set_hint(surah, ayah, last, around, anchor_arg(anchor)))
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_tracker_reset(tracker: *mut ReciteTracker, global: u8) -> i32 {
    with_mut!(tracker, RECITE_ERR, |t| {
        t.inner.reset(global != 0);
        RECITE_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_tracker_track(
    tracker: *mut ReciteTracker,
    at: RecitePortableWord,
) -> ReciteTrackerUpdate {
    let Some(pw) = portable_of(at) else {
        return error_update();
    };
    with_mut!(tracker, error_update(), |t| {
        let u = t.inner.track(pw);
        update_of_tracker(&t.inner.corpus, &u)
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_tracker_consume_batch(
    tracker: *mut ReciteTracker,
    syms: *const *const c_char,
    at: *const f64,
    n_syms: usize,
    lp: *const f32,
    t_frames: usize,
    k_vocab: usize,
) -> ReciteTrackerUpdate {
    with_mut!(tracker, error_update(), |t| {
        let syms_owned = c_strings(syms, n_syms);
        let sym_refs: Vec<&str> = syms_owned.iter().map(|s| s.as_str()).collect();
        let at_slice: &[f64] = if !at.is_null() && n_syms > 0 {
            slice::from_raw_parts(at, n_syms)
        } else {
            &[]
        };
        let lp_opt = if !lp.is_null() && t_frames > 0 && k_vocab > 0 {
            Some(slice::from_raw_parts(lp, t_frames * k_vocab))
        } else {
            None
        };
        let u = t.inner.consume_batch(&sym_refs, at_slice, lp_opt, k_vocab);
        update_of_tracker(&t.inner.corpus, &u)
    })
}

// --- Unified ReciteHost FFI (Tracker) ---

#[repr(C)]
pub struct ReciteHost {
    poisoned: bool,
    inner: RustReciteHost,
    last_transcript: String,
    last_needle: Option<String>,
    last_update: Option<ReciteTrackerUpdate>,
}

impl ReciteHost {
    fn new(inner: RustReciteHost) -> Self {
        Self {
            poisoned: false,
            inner,
            last_transcript: String::new(),
            last_needle: None,
            last_update: None,
        }
    }

    fn record(&mut self, res: FeedResult) -> ReciteTrackerUpdate {
        let upd = update_of_feed(&self.inner.corpus, &res);
        self.last_transcript = res.transcript;
        self.last_needle = res.needle;
        self.last_update = Some(upd);
        upd
    }
}

/// Native tracker tuning (`recite_host_config_default` fills defaults).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ReciteHostConfig {
    pub space: u8,
    pub viterbi: u8,
    pub search_enabled: u8,
    pub chardp_window: i32,
    pub misses_to_widen: i32,
    pub misses_to_search: i32,
    pub viterbi_back_hold: i32,
    pub viterbi_window: i32,
    // ChardpConfig (the rest)
    pub ahead_words: i32,
    pub back_words: i32,
    pub spill_words: i32,
    pub accept_score: f64,
    pub search_score: f64,
    pub clear_margin: f64,
    pub strong_score: f64,
    pub entry_page_score: f64,
    pub min_words: f64,
    pub short_words: f64,
    pub search_words: f64,
    pub large_jump_words: i32,
    pub confirmations: i32,
    pub back_penalty: i32,
    pub forward_slack_words: f64,
    pub forward_penalty: i32,
    pub ayah_start_words: f64,
    pub ayah_start_score: f64,
    pub recheck_words: f64,
    pub recheck_misses: i32,
    pub ayah_start_eager: u8,
    pub ayah_start_tentative: u8,
    pub common_openings: i32,
    pub common_words: i32,
    pub eager_words: f64,
    pub eager_min_words: f64,
    pub eager_score: f64,
    pub eager_margin: f64,
    // ViterbiCfg (the rest)
    pub viterbi_back_words: i32,
    pub viterbi_skip: f64,
    pub viterbi_jump: f64,
    pub viterbi_garb: f64,
    pub viterbi_garb_enter: f64,
    /// Letters + Viterbi: the word marker unit (TS `ViterbiOpts.sep`); NULL = "\u{2581}".
    pub viterbi_sep: *const c_char,
}

fn default_host_config() -> ReciteHostConfig {
    let c = ChardpConfig::default();
    let v = ViterbiCfg::default();
    ReciteHostConfig {
        space: 0,
        viterbi: 0,
        search_enabled: 1,
        chardp_window: tracker::DEFAULT_WINDOW as i32,
        misses_to_widen: c.misses_to_widen as i32,
        misses_to_search: c.misses_to_search as i32,
        viterbi_back_hold: v.back_hold as i32,
        viterbi_window: v.window as i32,
        ahead_words: c.ahead_words as i32,
        back_words: c.back_words as i32,
        spill_words: c.spill_words as i32,
        accept_score: c.accept_score,
        search_score: c.search_score,
        clear_margin: c.clear_margin,
        strong_score: c.strong_score,
        entry_page_score: c.entry_page_score,
        min_words: c.min_words,
        short_words: c.short_words,
        search_words: c.search_words,
        large_jump_words: c.large_jump_words as i32,
        confirmations: c.confirmations as i32,
        back_penalty: c.back_penalty,
        forward_slack_words: c.forward_slack_words,
        forward_penalty: c.forward_penalty,
        ayah_start_words: c.ayah_start_words,
        ayah_start_score: c.ayah_start_score,
        recheck_words: c.recheck_words,
        recheck_misses: c.recheck_misses as i32,
        ayah_start_eager: u8::from(c.ayah_start_eager),
        ayah_start_tentative: u8::from(c.ayah_start_tentative),
        common_openings: c.common_openings,
        common_words: c.common_words,
        eager_words: c.eager_words,
        eager_min_words: c.eager_min_words,
        eager_score: c.eager_score,
        eager_margin: c.eager_margin,
        viterbi_back_words: v.back_words as i32,
        viterbi_skip: v.skip,
        viterbi_jump: v.jump,
        viterbi_garb: v.garb,
        viterbi_garb_enter: v.garb_enter,
        viterbi_sep: std::ptr::null(),
    }
}

#[no_mangle]
pub extern "C" fn recite_host_config_default() -> ReciteHostConfig {
    default_host_config()
}

fn count_of(x: i32) -> Result<usize, ()> {
    usize::try_from(x).map_err(|_| ())
}

unsafe fn host_parts(cfg: &ReciteHostConfig) -> Result<TrackerConfig, ()> {
    let space = match cfg.space {
        0 => SpaceModeKind::Phonemes,
        1 => SpaceModeKind::Letters,
        _ => return Err(()),
    };
    let chardp = ChardpConfig {
        ahead_words: count_of(cfg.ahead_words)?,
        back_words: count_of(cfg.back_words)?,
        spill_words: count_of(cfg.spill_words)?,
        accept_score: cfg.accept_score,
        search_score: cfg.search_score,
        clear_margin: cfg.clear_margin,
        strong_score: cfg.strong_score,
        entry_page_score: cfg.entry_page_score,
        min_words: cfg.min_words,
        short_words: cfg.short_words,
        search_words: cfg.search_words,
        large_jump_words: count_of(cfg.large_jump_words)?,
        misses_to_widen: count_of(cfg.misses_to_widen)?,
        misses_to_search: count_of(cfg.misses_to_search)?,
        confirmations: count_of(cfg.confirmations)?,
        back_penalty: cfg.back_penalty,
        forward_slack_words: cfg.forward_slack_words,
        forward_penalty: cfg.forward_penalty,
        ayah_start_words: cfg.ayah_start_words,
        ayah_start_score: cfg.ayah_start_score,
        recheck_words: cfg.recheck_words,
        recheck_misses: count_of(cfg.recheck_misses)?,
        ayah_start_eager: cfg.ayah_start_eager != 0,
        ayah_start_tentative: cfg.ayah_start_tentative != 0,
        common_openings: cfg.common_openings,
        common_words: cfg.common_words,
        eager_words: cfg.eager_words,
        eager_min_words: cfg.eager_min_words,
        eager_score: cfg.eager_score,
        eager_margin: cfg.eager_margin,
        ..ChardpConfig::default()
    };
    let viterbi = ViterbiCfg {
        back_hold: count_of(cfg.viterbi_back_hold)?,
        window: count_of(cfg.viterbi_window)?,
        back_words: count_of(cfg.viterbi_back_words)?,
        skip: cfg.viterbi_skip,
        jump: cfg.viterbi_jump,
        garb: cfg.viterbi_garb,
        garb_enter: cfg.viterbi_garb_enter,
    };
    let viterbi_sep = if cfg.viterbi_sep.is_null() {
        tracker::DEFAULT_SEP.to_string()
    } else {
        CStr::from_ptr(cfg.viterbi_sep)
            .to_str()
            .map_err(|_| ())?
            .to_string()
    };
    Ok(TrackerConfig {
        space,
        chardp,
        chardp_window: count_of(cfg.chardp_window)?,
        viterbi,
        search_enabled: cfg.search_enabled != 0,
        viterbi_sep,
    })
}

unsafe fn new_host(
    corpus: *const QuranCorpus,
    units: *const *const c_char,
    unit_count: usize,
    blank: i32,
    cfg: &ReciteHostConfig,
) -> *mut ReciteHost {
    if corpus.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(t_cfg) = host_parts(cfg) else {
        return std::ptr::null_mut();
    };
    let units_vec = if !units.is_null() && unit_count > 0 && blank >= 0 {
        Some(c_strings(units, unit_count))
    } else {
        None
    };
    Arc::increment_strong_count(corpus);
    let arc_corpus = Arc::from_raw(corpus);
    match RustReciteHost::try_new_with_config(
        arc_corpus,
        units_vec.as_deref().map(|v| (v, blank as usize)),
        cfg.viterbi != 0,
        t_cfg,
    ) {
        Ok(inner) => Box::into_raw(Box::new(ReciteHost::new(inner))),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn recite_host_new_with_config(
    corpus: *const QuranCorpus,
    units: *const *const c_char,
    unit_count: usize,
    blank: i32,
    cfg: ReciteHostConfig,
) -> *mut ReciteHost {
    guard!(std::ptr::null_mut(), {
        new_host(corpus, units, unit_count, blank, &cfg)
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_host_new(
    corpus: *const QuranCorpus,
    units: *const *const c_char,
    unit_count: usize,
    blank: i32,
    viterbi: u8,
) -> *mut ReciteHost {
    guard!(std::ptr::null_mut(), {
        let mut cfg = default_host_config();
        cfg.viterbi = viterbi;
        new_host(corpus, units, unit_count, blank, &cfg)
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_host_free(host: *mut ReciteHost) {
    guard!((), {
        if !host.is_null() {
            drop(Box::from_raw(host));
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_host_vad_event(host: *mut ReciteHost, is_on: u8, at_sec: f64) -> i32 {
    with_mut!(host, RECITE_ERR, |h| {
        h.inner.vad_event(is_on != 0, at_sec);
        RECITE_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_host_feed_letter_segment(
    host: *mut ReciteHost,
    text: *const c_char,
    segment: usize,
    lp: *const f32,
    t_frames: usize,
    k_vocab: usize,
    is_finish: u8,
) -> ReciteTrackerUpdate {
    with_mut!(host, error_update(), |h| {
        if !h.inner.is_letters() {
            return error_update();
        }
        let s = if text.is_null() {
            None
        } else {
            Some(CStr::from_ptr(text).to_string_lossy())
        };
        let lp_opt = if !lp.is_null() && t_frames > 0 && k_vocab > 0 {
            Some(slice::from_raw_parts(lp, t_frames * k_vocab))
        } else {
            None
        };
        let res = h.inner.feed_letter_segment(s.as_deref(), segment, lp_opt, k_vocab, is_finish != 0);
        h.record(res)
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_host_resume(host: *mut ReciteHost) -> ReciteTrackerUpdate {
    with_mut!(host, error_update(), |h| {
        let res = h.inner.resume();
        h.record(res)
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_host_set_page(
    host: *mut ReciteHost,
    surah: i32,
    ayah: i32,
    last_surah: i32,
    last_ayah: i32,
    around0_surah: i32,
    around0_ayah: i32,
    around1_surah: i32,
    around1_ayah: i32,
    anchor: *const RecitePortableWord,
) -> u8 {
    with_mut!(host, RECITE_STATE_ERROR, |h| {
        let (last, around) = page_args(
            last_surah,
            last_ayah,
            around0_surah,
            around0_ayah,
            around1_surah,
            around1_ayah,
        );
        h.last_update = None;
        state_code(h.inner.set_page((surah, ayah), last, around, anchor_arg(anchor)))
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_host_reset(host: *mut ReciteHost, global: u8) -> u8 {
    with_mut!(host, RECITE_STATE_ERROR, |h| {
        h.last_transcript.clear();
        h.last_needle = None;
        h.last_update = None;
        state_code(h.inner.reset(global != 0))
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_host_search(host: *mut ReciteHost, global: u8) -> i32 {
    with_mut!(host, RECITE_ERR, |h| {
        h.last_update = None;
        h.inner.search(global != 0);
        RECITE_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_host_track(
    host: *mut ReciteHost,
    at: RecitePortableWord,
) -> ReciteTrackerUpdate {
    let Some(pw) = portable_of(at) else {
        return error_update();
    };
    with_mut!(host, error_update(), |h| {
        let res = h.inner.track(pw);
        h.record(res)
    })
}

/// Following an imam in prayer (the Prayer view: Al-Fatiha every rak'ah, the surah resumed after it) on (non-zero) / off.
#[no_mangle]
pub unsafe extern "C" fn recite_host_set_prayer(host: *mut ReciteHost, on: u8) -> i32 {
    with_mut!(host, RECITE_ERR, |h| {
        h.inner.set_prayer(on != 0);
        RECITE_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn recite_host_feed(
    host: *mut ReciteHost,
    syms: *const *const c_char,
    at: *const f64,
    n_syms: usize,
    lp: *const f32,
    t_frames: usize,
    k_vocab: usize,
    is_finish: u8,
) -> ReciteTrackerUpdate {
    with_mut!(host, error_update(), |h| {
        if h.inner.is_letters() {
            return error_update();
        }
        let syms_owned = c_strings(syms, n_syms);
        let sym_refs: Vec<&str> = syms_owned.iter().map(|s| s.as_str()).collect();
        let at_slice: &[f64] = if !at.is_null() && n_syms > 0 {
            slice::from_raw_parts(at, n_syms)
        } else {
            &[]
        };
        let lp_opt = if !lp.is_null() && t_frames > 0 && k_vocab > 0 {
            Some(slice::from_raw_parts(lp, t_frames * k_vocab))
        } else {
            None
        };
        feed_phonemes(h, &sym_refs, at_slice, lp_opt, k_vocab, is_finish != 0)
    })
}

/// One phoneme decoder batch into the host (the body of `recite_host_feed`, shared with `recite_zipformer_feed`). A letter host is rejected.
fn feed_phonemes(h: &mut ReciteHost, syms: &[&str], at: &[f64], lp: Option<&[f32]>, k_vocab: usize, is_finish: bool) -> ReciteTrackerUpdate {
    if h.inner.is_letters() {
        return error_update();
    }
    let res = if is_finish { h.inner.finish(syms, at, lp, k_vocab) } else { h.inner.feed(syms, at, lp, k_vocab) };
    h.record(res)
}

#[no_mangle]
pub unsafe extern "C" fn recite_host_last_text(
    host: *const ReciteHost,
    which: i32,
    buf: *mut c_char,
    cap: usize,
) -> usize {
    with_ref!(host, 0, |h| {
        let s = match which {
            0 => h.last_transcript.as_str(),
            1 => h.last_needle.as_deref().unwrap_or(""),
            _ => "",
        };
        copy_text(s, buf, cap)
    })
}

/// Tilawa's listener natively (C API `recite_zipformer_*`): our ternary Tilawa v2 Lite / Tiny (and its P8x2 phoneme heads) on native/recite-core/src/zipformer built for
/// the device: Kaldi fbank, the streaming Zipformer2 window and the CTC head, with the same rows as the web app's wasm module (bit for bit;
/// the window loop of the SDK's tzSource). push() audio, read the rows, greedy-decode them (CtcGreedyDecoder in Dart) and feed the host.
/// One listener at a time per process (the core keeps its model in static state).
#[cfg(not(target_arch = "wasm32"))]
pub mod tilawa_ffi {
    use super::*;
    use std::cell::RefCell;

    /// What the native listeners give the FFI: the tz Listener (Tilawa) and fastconformer's (Naml Tajweed) push audio, get log-prob rows.
    pub trait RowListener {
        fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) -> usize;
        fn flush(&mut self, out: &mut Vec<f32>) -> usize;
        fn reset(&mut self);
        fn k(&self) -> usize;
        fn mode(&self) -> i32;
        fn frames(&self) -> i64;
    }
    macro_rules! row_listener {
        ($t:ty) => {
            impl RowListener for $t {
                fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) -> usize { <$t>::push(self, samples, out) }
                fn flush(&mut self, out: &mut Vec<f32>) -> usize { <$t>::flush(self, out) }
                fn reset(&mut self) { <$t>::reset(self) }
                fn k(&self) -> usize { <$t>::k(self) }
                fn mode(&self) -> i32 { <$t>::mode(self) }
                fn frames(&self) -> i64 { <$t>::frames(self) }
            }
        };
    }
    row_listener!(crate::zipformer::native::Listener);
    row_listener!(crate::fastconformer::native::Naml);
    #[cfg(feature = "wav2vec2")]
    row_listener!(crate::wav2vec2::native::Listener);

    /// Mic level meter: the input's RMS in dB mapped onto 0..1 (-50 dB reads 0, -10 dB reads 1), rising fast and falling slowly.
    const LEVEL_FLOOR_DB: f32 = -50.0;
    const LEVEL_SPAN_DB: f32 = 40.0;
    const LEVEL_RISE: f32 = 0.5;
    const LEVEL_FALL: f32 = 0.12;
    /// A target level under this counts as not heard; `SILENT_AFTER_SAMPLES` (3 s at 16 kHz) of it is "can't hear you".
    const SILENT_LEVEL: f32 = 0.04;
    const SILENT_AFTER_SAMPLES: u64 = 3 * 16_000;

    #[derive(Default)]
    pub struct LevelMeter {
        level: f32,
        unheard_samples: u64,
    }

    impl LevelMeter {
        pub fn push(&mut self, samples: &[f32]) {
            if samples.is_empty() {
                return;
            }
            let ms = samples.iter().map(|x| x * x).sum::<f32>() / samples.len() as f32;
            let db = if ms > 0.0 { 10.0 * ms.log10() } else { LEVEL_FLOOR_DB };
            let target = ((db - LEVEL_FLOOR_DB) / LEVEL_SPAN_DB).clamp(0.0, 1.0);
            self.level += (target - self.level) * if target > self.level { LEVEL_RISE } else { LEVEL_FALL };
            if target > SILENT_LEVEL {
                self.unheard_samples = 0;
            } else {
                self.unheard_samples += samples.len() as u64;
            }
        }

        pub fn level(&self) -> f32 {
            self.level
        }

        pub fn is_silent(&self) -> bool {
            self.unheard_samples >= SILENT_AFTER_SAMPLES
        }
    }

    /// Greedy CTC over `rows` (`[t][k]` log-probs): the collapsed non-blank symbols and their times in seconds. `prev` (the last class) and
    /// `frame_offset` (rows already decoded) carry the stream across calls; a class past `tokens` is skipped.
    pub fn greedy_decode(rows: &[f32], k: usize, tokens: &[String], blank: usize, frame_sec: f64, prev: &mut i64, frame_offset: &mut u64) -> (Vec<String>, Vec<f64>) {
        let (mut syms, mut at) = (Vec::new(), Vec::new());
        if k == 0 || rows.len() < k {
            return (syms, at);
        }
        let t_frames = rows.len() / k;
        for t in 0..t_frames {
            let row = &rows[t * k..(t + 1) * k];
            let mut best = 0usize;
            for (i, v) in row.iter().enumerate().skip(1) {
                if *v > row[best] {
                    best = i;
                }
            }
            if best != blank && best as i64 != *prev && best < tokens.len() {
                syms.push(tokens[best].clone());
                at.push((*frame_offset + t as u64) as f64 * frame_sec);
            }
            *prev = best as i64;
        }
        *frame_offset += t_frames as u64;
        (syms, at)
    }

    pub struct ReciteZipformer {
        poisoned: bool,
        inner: Box<dyn RowListener>,
        rows: Vec<f32>,
        /// The greedy CTC decoder (`recite_zipformer_set_decoder`): what each row class decodes to, the blank, the seconds per row.
        tokens: Vec<String>,
        blank: usize,
        frame_sec: f64,
        prev: i64,
        frame_offset: u64,
        meter: LevelMeter,
    }

    impl ReciteZipformer {
        pub(super) fn new(inner: Box<dyn RowListener>) -> Self {
            ReciteZipformer { poisoned: false, inner, rows: Vec::new(), tokens: Vec::new(), blank: 0, frame_sec: 0.04, prev: -1, frame_offset: 0, meter: LevelMeter::default() }
        }

        fn reset_stream(&mut self) {
            self.rows.clear();
            self.prev = -1;
            self.frame_offset = 0;
            self.meter = LevelMeter::default();
        }
    }

    /// Why the last create failed, for `recite_zipformer_last_error` (shared with `recite_fastconformer_create`).
    pub(super) fn set_last_error(msg: String) {
        LAST_ERR.with(|e| *e.borrow_mut() = msg);
    }

    thread_local! {
        static LAST_ERR: RefCell<String> = const { RefCell::new(String::new()) };
    }

    /// `weights`: a tz weight file (tilawa_v2_lite_tern_tz.bin / tilawa_v2_tiny_tern_tz.bin); `head` (may be null): a P8x2 head file whose rows
    /// replace the CTC log-probs; `mode`: -1 = the fastest kernel this CPU has, else 0 r8, 6 r8mm (aarch64 i8mm), 4 r16, 1 i16, 2 f32 (all the same rows);
    /// `pad_value`: the manifest's fbank.padValue. The bytes are copied. Null on error (recite_zipformer_last_error says why, e.g. another
    /// listener is alive or a file was rejected).
    #[no_mangle]
    pub unsafe extern "C" fn recite_zipformer_create(weights: *const u8, weights_len: usize, head: *const u8, head_len: usize, mode: i32, pad_value: f32) -> *mut ReciteZipformer {
        guard!(std::ptr::null_mut(), {
            if weights.is_null() || weights_len == 0 {
                LAST_ERR.with(|e| *e.borrow_mut() = "zipformer: no weights".into());
                return std::ptr::null_mut();
            }
            let w = slice::from_raw_parts(weights, weights_len);
            let h = if head.is_null() || head_len == 0 { None } else { Some(slice::from_raw_parts(head, head_len)) };
            match crate::zipformer::native::Listener::new(w, h, if mode < 0 { None } else { Some(mode) }, pad_value) {
                Ok(inner) => Box::into_raw(Box::new(ReciteZipformer::new(Box::new(inner)))),
                Err(msg) => {
                    LAST_ERR.with(|e| *e.borrow_mut() = msg);
                    std::ptr::null_mut()
                }
            }
        })
    }

    /// Builds with cargo feature `gpu` only (wgpu: Vulkan / Metal): as recite_zipformer_create, but the encoder (the Zipformer stacks + the CTC
    /// head) runs on the GPU (zipformer/gpu_plan.rs, the plan the web's WebGPU core runs); the front end (in `front_mode`: -1 = fastest) and
    /// a head stay on the CPU. Same weight files. recite_zipformer_mode gives 10. Rows within ~1e-4 of the CPU's fp32 kernel, not bit for bit.
    /// Null on error (recite_zipformer_last_error: e.g. no Vulkan / Metal adapter).
    #[cfg(feature = "gpu")]
    #[no_mangle]
    pub unsafe extern "C" fn recite_zipformer_create_gpu(weights: *const u8, weights_len: usize, head: *const u8, head_len: usize, front_mode: i32, pad_value: f32) -> *mut ReciteZipformer {
        guard!(std::ptr::null_mut(), {
            if weights.is_null() || weights_len == 0 {
                LAST_ERR.with(|e| *e.borrow_mut() = "zipformer: no weights".into());
                return std::ptr::null_mut();
            }
            let w = slice::from_raw_parts(weights, weights_len);
            let h = if head.is_null() || head_len == 0 { None } else { Some(slice::from_raw_parts(head, head_len)) };
            match crate::zipformer::native::Listener::new_gpu(w, h, if front_mode < 0 { None } else { Some(front_mode) }, pad_value) {
                Ok(inner) => Box::into_raw(Box::new(ReciteZipformer::new(Box::new(inner)))),
                Err(msg) => {
                    LAST_ERR.with(|e| *e.borrow_mut() = msg);
                    std::ptr::null_mut()
                }
            }
        })
    }

    /// Why the last recite_zipformer_create on this thread returned null (copy_text contract: returns the length; retry with a bigger buffer).
    #[no_mangle]
    pub unsafe extern "C" fn recite_zipformer_last_error(buf: *mut c_char, cap: usize) -> usize {
        guard!(0, { LAST_ERR.with(|e| copy_text(&e.borrow(), buf, cap)) })
    }

    #[no_mangle]
    pub unsafe extern "C" fn recite_zipformer_free(tz: *mut ReciteZipformer) {
        guard!((), {
            if !tz.is_null() {
                drop(Box::from_raw(tz));
            }
        })
    }

    /// A new recitation: the fbank, the window cursor and every encoder cache.
    #[no_mangle]
    pub unsafe extern "C" fn recite_zipformer_reset(tz: *mut ReciteZipformer) {
        with_mut!(tz, (), |t| {
            t.inner.reset();
            t.reset_stream();
        })
    }

    /// Classes per row (the CTC vocab with its blank, or the head's K).
    #[no_mangle]
    pub unsafe extern "C" fn recite_zipformer_k(tz: *const ReciteZipformer) -> usize {
        with_ref!(tz, 0, |t| { t.inner.k() })
    }

    /// The kernel running (0 r8, 6 r8mm, 4 r16, 1 i16, 2 f32, 7 sme; 10 = the encoder on the GPU); -1 on a null or poisoned handle.
    #[no_mangle]
    pub unsafe extern "C" fn recite_zipformer_mode(tz: *const ReciteZipformer) -> i32 {
        with_ref!(tz, -1, |t| { t.inner.mode() })
    }

    /// Rows (40 ms each) emitted since the last reset.
    #[no_mangle]
    pub unsafe extern "C" fn recite_zipformer_frames(tz: *const ReciteZipformer) -> i64 {
        with_ref!(tz, -1, |t| { t.inner.frames() })
    }

    /// `n` samples, 16 kHz mono in [-1, 1]: runs every window they complete; returns the rows they gave (0 or more, 8 per window), read
    /// with recite_zipformer_rows (valid until the next push / flush / reset). -1 on a null or poisoned handle.
    #[no_mangle]
    pub unsafe extern "C" fn recite_zipformer_push(tz: *mut ReciteZipformer, samples: *const f32, n: usize) -> i64 {
        with_mut!(tz, -1, |t| {
            t.rows.clear();
            let s = if samples.is_null() || n == 0 { &[][..] } else { slice::from_raw_parts(samples, n) };
            t.inner.push(s, &mut t.rows) as i64
        })
    }

    /// End of the recitation: the remaining rows (windows padded with the pad value), read with recite_zipformer_rows.
    #[no_mangle]
    pub unsafe extern "C" fn recite_zipformer_flush(tz: *mut ReciteZipformer) -> i64 {
        with_mut!(tz, -1, |t| {
            t.rows.clear();
            t.inner.flush(&mut t.rows) as i64
        })
    }

    /// The last push / flush's rows: [rows][k] log-probs, row-major (null when there were none).
    #[no_mangle]
    pub unsafe extern "C" fn recite_zipformer_rows(tz: *const ReciteZipformer) -> *const f32 {
        with_ref!(tz, std::ptr::null(), |t| { if t.rows.is_empty() { std::ptr::null() } else { t.rows.as_ptr() } })
    }

    /// What each row class decodes to (`syms[i]` for class i, "" for the blank), the blank class and the seconds per row (0.04 for v2):
    /// the greedy decoder `recite_zipformer_feed` runs. Call once after create. 1 when set, 0 when rejected.
    #[no_mangle]
    pub unsafe extern "C" fn recite_zipformer_set_decoder(tz: *mut ReciteZipformer, syms: *const *const c_char, n: usize, blank: i32, frame_sec: f64) -> i32 {
        with_mut!(tz, 0, |t| {
            if blank < 0 || frame_sec <= 0.0 || n == 0 {
                return 0;
            }
            t.tokens = c_strings(syms, n);
            t.blank = blank as usize;
            t.frame_sec = frame_sec;
            t.prev = -1;
            t.frame_offset = 0;
            1
        })
    }

    /// The whole step for a chunk of audio: `recite_zipformer_push`, greedy-decode the rows and feed the (phoneme) `host`; the update is what
    /// `recite_host_feed` returns (read findings / marks from the host as after that call). `with_lp` != 0 also hands the rows to the
    /// host (the P8x2 heads' phoneme frames; leave 0 for Tilawa v2's own char frames). `finish` != 0: after the samples, flush the
    /// listener and finish the recitation (the analysis of the words up to the cursor). Error update on a null / poisoned handle, no
    /// decoder set, or a letter host. The level / silence meter reads the samples too.
    #[no_mangle]
    pub unsafe extern "C" fn recite_zipformer_feed(tz: *mut ReciteZipformer, host: *mut ReciteHost, samples: *const f32, n: usize, with_lp: u8, finish: u8) -> ReciteTrackerUpdate {
        if host.is_null() || (*host).poisoned {
            return error_update();
        }
        with_mut!(tz, error_update(), |t| {
            if t.tokens.is_empty() {
                return error_update();
            }
            let s = if samples.is_null() || n == 0 { &[][..] } else { slice::from_raw_parts(samples, n) };
            t.meter.push(s);
            t.rows.clear();
            t.inner.push(s, &mut t.rows);
            if finish != 0 {
                t.inner.flush(&mut t.rows);
            }
            let h = &mut *host;
            if t.rows.is_empty() && finish == 0 {
                if h.inner.is_letters() {
                    return error_update();
                }
                if let Some(u) = h.last_update {
                    h.last_transcript.clear();
                    return u;
                }
            }
            let k = t.inner.k();
            let (syms, at) = greedy_decode(&t.rows, k, &t.tokens, t.blank, t.frame_sec, &mut t.prev, &mut t.frame_offset);
            let sym_refs: Vec<&str> = syms.iter().map(|x| x.as_str()).collect();
            let lp = if with_lp != 0 && !t.rows.is_empty() { Some(&t.rows[..]) } else { None };
            // the host is a separate handle: panics in the feed poison it, as in recite_host_feed
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| feed_phonemes(h, &sym_refs, &at, lp, k, finish != 0))) {
                Ok(u) => u,
                Err(_) => {
                    h.poisoned = true;
                    error_update()
                }
            }
        })
    }

    /// The smoothed mic input level, 0..1, as of the last `recite_zipformer_feed` (0 on a null / poisoned handle or after a reset).
    #[no_mangle]
    pub unsafe extern "C" fn recite_zipformer_input_level(tz: *const ReciteZipformer) -> f32 {
        with_ref!(tz, 0.0, |t| { t.meter.level() })
    }

    /// 1 when the input stayed near zero for the last 3 s of audio fed (the "can't hear you" hint), else 0.
    #[no_mangle]
    pub unsafe extern "C" fn recite_zipformer_input_silent(tz: *const ReciteZipformer) -> i32 {
        with_ref!(tz, 0, |t| { t.meter.is_silent() as i32 })
    }
}

/// Naml natively (C API `recite_fastconformer_*`): the web's default engine, our ternary S8-L10 cores (P8 phonemes: 90 classes; L8 / L10 letters:
/// 38) and their front end on native/recite-core/src/fastconformer built for the device (NEON on aarch64: i8mm smmla or dotprod sdot where the CPU
/// has it), with the same rows as the web app's wasm module (bit for bit; the window loop of the SDK's s8Window). Same shape as
/// `recite_zipformer_*`, and the same handle (`ReciteZipformer`, `ReciteFastConformer` in the header): push() audio, read the rows (8 per 320 ms step),
/// greedy-decode them and feed the host with `recite_fastconformer_feed`. One listener at a time per
/// process (the core keeps its model in static state); it does not exclude a Tilawa listener.
#[cfg(not(target_arch = "wasm32"))]
pub mod naml_ffi {
    use super::tilawa_ffi::{self as tz, ReciteZipformer};
    use super::*;

    pub type ReciteFastConformer = ReciteZipformer;

    /// `core`: s8l10_P8_core_tern.bin (layers 8, head_out 180), s8l10_L8_core_tern.bin (8, 76) or s8l10_L10_core_tern.bin (10, 76) and
    /// `front`: s8l10_fe_C4R2_cpu.bin (compact or not; the bytes are copied); `mode`: -1 = the fastest kernel this CPU has (checked against
    /// i16 once), else 0 r8, 6 r8mm (aarch64 i8mm), 4 r16, 1 i16, 2 f32 (all the same rows; the front end per
    /// recite_fastconformer_set_front_int8). Null on error (`recite_fastconformer_last_error`
    /// says why, e.g. another Naml is alive or a file was rejected). Then `recite_fastconformer_set_decoder`.
    #[no_mangle]
    pub unsafe extern "C" fn recite_fastconformer_create(core: *const u8, core_len: usize, front: *const u8, front_len: usize, layers: usize, head_out: usize, mode: i32) -> *mut ReciteFastConformer {
        guard!(std::ptr::null_mut(), {
            if core.is_null() || core_len == 0 || front.is_null() || front_len == 0 {
                tz::set_last_error("fastconformer: no weights".into());
                return std::ptr::null_mut();
            }
            let (c, f) = (slice::from_raw_parts(core, core_len), slice::from_raw_parts(front, front_len));
            match crate::fastconformer::native::Naml::new(c, f, layers, head_out, if mode < 0 { None } else { Some(mode) }) {
                Ok(inner) => Box::into_raw(Box::new(ReciteFastConformer::new(Box::new(inner)))),
                Err(msg) => {
                    tz::set_last_error(msg);
                    std::ptr::null_mut()
                }
            }
        })
    }

    /// For the Naml listeners created after this call: 1 (the default) = the front end's three GEMMs in int8 (sdot / smmla: faster;
    /// the frames move ~5e-2 from the fp32 ones, so the rows are no longer the web app's bit for bit), 0 = fp32 as the web app. Mode 2
    /// (f32) always keeps fp32. Process-wide.
    #[no_mangle]
    pub extern "C" fn recite_fastconformer_set_front_int8(on: i32) {
        crate::fastconformer::native::set_front_int8(on != 0)
    }

    /// Builds with cargo feature `gpu` only: Naml with its core on the GPU (Vulkan on Android / Linux, Metal on Apple; src/gpu.rs), the
    /// front end on the CPU. `gpu_core`: s8l10_{P8,L8,L10}_core_gpu.bin; `front`: as recite_fastconformer_create; f16 = 1 to cache activations in
    /// f16 where the GPU has shader-f16 (the web's choice). recite_fastconformer_mode gives 10. Rows within ~1e-3 of the CPU's fp32 kernel, not bit
    /// for bit. Null on error (recite_fastconformer_last_error: e.g. no Vulkan / Metal adapter). Then as any Naml handle.
    #[cfg(feature = "gpu")]
    #[no_mangle]
    pub unsafe extern "C" fn recite_fastconformer_create_gpu(gpu_core: *const u8, gpu_core_len: usize, front: *const u8, front_len: usize, f16: i32) -> *mut ReciteFastConformer {
        guard!(std::ptr::null_mut(), {
            if gpu_core.is_null() || gpu_core_len == 0 || front.is_null() || front_len == 0 {
                tz::set_last_error("fastconformer: no weights".into());
                return std::ptr::null_mut();
            }
            let (c, f) = (slice::from_raw_parts(gpu_core, gpu_core_len), slice::from_raw_parts(front, front_len));
            match crate::fastconformer::native::Naml::new_gpu(c, f, crate::gpu::GpuOptions { f16: f16 != 0, subgroups: false }) {
                Ok(inner) => Box::into_raw(Box::new(ReciteFastConformer::new(Box::new(inner)))),
                Err(msg) => {
                    tz::set_last_error(msg);
                    std::ptr::null_mut()
                }
            }
        })
    }

    /// Why the last recite_fastconformer_create on this thread returned null (copy_text contract: returns the length; retry with a bigger buffer).
    #[no_mangle]
    pub unsafe extern "C" fn recite_fastconformer_last_error(buf: *mut c_char, cap: usize) -> usize {
        tz::recite_zipformer_last_error(buf, cap)
    }

    #[no_mangle]
    pub unsafe extern "C" fn recite_fastconformer_free(naml: *mut ReciteFastConformer) {
        tz::recite_zipformer_free(naml)
    }

    /// A new recitation: the audio window, the step cursor and every cache of the core and the front end.
    #[no_mangle]
    pub unsafe extern "C" fn recite_fastconformer_reset(naml: *mut ReciteFastConformer) {
        tz::recite_zipformer_reset(naml)
    }

    /// Classes per row (the head's K: P8 90).
    #[no_mangle]
    pub unsafe extern "C" fn recite_fastconformer_k(naml: *const ReciteFastConformer) -> usize {
        tz::recite_zipformer_k(naml)
    }

    /// The kernel running (0 r8, 6 r8mm, 4 r16, 1 i16, 2 f32, 7 sme; 10 = the encoder on the GPU); -1 on a null or poisoned handle.
    #[no_mangle]
    pub unsafe extern "C" fn recite_fastconformer_mode(naml: *const ReciteFastConformer) -> i32 {
        tz::recite_zipformer_mode(naml)
    }

    /// Rows (40 ms each) emitted since the last reset.
    #[no_mangle]
    pub unsafe extern "C" fn recite_fastconformer_frames(naml: *const ReciteFastConformer) -> i64 {
        tz::recite_zipformer_frames(naml)
    }

    /// `n` samples, 16 kHz mono in [-1, 1]: runs every step they complete; returns the rows they gave (0 or more, 8 per step), read with
    /// recite_fastconformer_rows (valid until the next push / flush / reset). -1 on a null or poisoned handle.
    #[no_mangle]
    pub unsafe extern "C" fn recite_fastconformer_push(naml: *mut ReciteFastConformer, samples: *const f32, n: usize) -> i64 {
        tz::recite_zipformer_push(naml, samples, n)
    }

    /// End of the recitation: the tail steps' rows (zeros past the end), read with recite_fastconformer_rows.
    #[no_mangle]
    pub unsafe extern "C" fn recite_fastconformer_flush(naml: *mut ReciteFastConformer) -> i64 {
        tz::recite_zipformer_flush(naml)
    }

    /// The last push / flush's rows: [rows][k] log-probs, row-major (null when there were none).
    #[no_mangle]
    pub unsafe extern "C" fn recite_fastconformer_rows(naml: *const ReciteFastConformer) -> *const f32 {
        tz::recite_zipformer_rows(naml)
    }

    /// What each row class decodes to (`syms[i]` for class i: the model's units expanded, 's8l10_P8_units.json'), the blank class (88) and
    /// the seconds per row (0.04): the greedy decoder `recite_fastconformer_feed` runs. A class past `n` (P8's dead pad class 89) is skipped. Call once
    /// after create. 1 when set, 0 when rejected.
    #[no_mangle]
    pub unsafe extern "C" fn recite_fastconformer_set_decoder(naml: *mut ReciteFastConformer, syms: *const *const c_char, n: usize, blank: i32, frame_sec: f64) -> i32 {
        tz::recite_zipformer_set_decoder(naml, syms, n, blank, frame_sec)
    }

    /// The whole step for a chunk of audio: `recite_fastconformer_push`, greedy-decode the rows and feed the (phoneme) `host`; the update is what
    /// `recite_host_feed` returns. `with_lp` != 0 hands the rows to the host (needed for the Viterbi follower:
    /// pass 1 for Naml Tajweed). `finish` != 0: after the samples, flush the listener and finish the recitation. Error update on a null /
    /// poisoned handle, no decoder set, or a letter host. The level / silence meter reads the samples too.
    #[no_mangle]
    pub unsafe extern "C" fn recite_fastconformer_feed(naml: *mut ReciteFastConformer, host: *mut ReciteHost, samples: *const f32, n: usize, with_lp: u8, finish: u8) -> ReciteTrackerUpdate {
        tz::recite_zipformer_feed(naml, host, samples, n, with_lp, finish)
    }

    /// The smoothed mic input level, 0..1, as of the last `recite_fastconformer_feed`.
    #[no_mangle]
    pub unsafe extern "C" fn recite_fastconformer_input_level(naml: *const ReciteFastConformer) -> f32 {
        tz::recite_zipformer_input_level(naml)
    }

    /// 1 when the input stayed near zero for the last 3 s of audio fed (the "can't hear you" hint), else 0.
    #[no_mangle]
    pub unsafe extern "C" fn recite_fastconformer_input_silent(naml: *const ReciteFastConformer) -> i32 {
        tz::recite_zipformer_input_silent(naml)
    }
}

/// wav2vec2 natively (C API `recite_wav2vec2_*`): the Quranalign service's letters model (wav2vec2_combined.onnx exported by
/// scripts/export-wav2vec2.py: W2V1, int8) on native/recite-core/src/wav2vec2, production's blocking (20 s blocks, every row kept; the tail
/// at flush, zero-padded to 1 s). Rows: log-probs [n][39] (letters, '|' = 0, blank 38), 20 ms each; push() returns rows only when a 20 s
/// block completes (an offline model: no streaming context). Same handle type and calls as recite_zipformer_* (push / flush / rows / k /
/// mode / frames / reset / free; recite_wav2vec2_last_error is recite_zipformer_last_error); not wired to the phoneme host (letters).
/// Any number of listeners per process (the model is an owned value), each running `threads` worker threads.
/// Cargo feature `wav2vec2` (on by default; the Flutter plugin's build leaves it out).
#[cfg(all(not(target_arch = "wasm32"), feature = "wav2vec2"))]
pub mod wav2vec2_ffi {
    use super::tilawa_ffi::{self as tz, ReciteZipformer};
    use super::*;

    pub type ReciteWav2vec2 = ReciteZipformer;

    /// `weights`: a W2V1 file (wav2vec2_q8.bin; copied); `mode`: -1 = the fastest int8 kernel this CPU has (checked against i16 once),
    /// else 0 r8, 6 r8mm (aarch64 i8mm), 4 r16, 1 i16 (all the same rows), 2 f32 (an f32 weight file only); `threads`: 0 = min(cores, 4).
    /// Null on error (recite_wav2vec2_last_error).
    #[no_mangle]
    pub unsafe extern "C" fn recite_wav2vec2_create(weights: *const u8, weights_len: usize, mode: i32, threads: usize) -> *mut ReciteWav2vec2 {
        guard!(std::ptr::null_mut(), {
            if weights.is_null() || weights_len == 0 {
                tz::set_last_error("wav2vec2: no weights".into());
                return std::ptr::null_mut();
            }
            let w = slice::from_raw_parts(weights, weights_len);
            match crate::wav2vec2::native::Listener::new(w, if mode < 0 { None } else { Some(mode) }, threads) {
                Ok(inner) => Box::into_raw(Box::new(ReciteWav2vec2::new(Box::new(inner)))),
                Err(msg) => {
                    tz::set_last_error(msg);
                    std::ptr::null_mut()
                }
            }
        })
    }

    /// As recite_wav2vec2_create, with the output head selected by name (`head`: "letters", or "bpe" / "fplus" / "qps" when the weight
    /// file carries them; null = letters). recite_wav2vec2_k then gives that head's classes. Null on error (also: no such head).
    #[no_mangle]
    pub unsafe extern "C" fn recite_wav2vec2_create_head(weights: *const u8, weights_len: usize, mode: i32, threads: usize, head: *const c_char) -> *mut ReciteWav2vec2 {
        guard!(std::ptr::null_mut(), {
            if weights.is_null() || weights_len == 0 {
                tz::set_last_error("wav2vec2: no weights".into());
                return std::ptr::null_mut();
            }
            let name = if head.is_null() { "letters".to_string() } else { std::ffi::CStr::from_ptr(head).to_string_lossy().into_owned() };
            let w = slice::from_raw_parts(weights, weights_len);
            match crate::wav2vec2::native::Listener::new(w, if mode < 0 { None } else { Some(mode) }, threads) {
                Ok(mut inner) => {
                    if !inner.set_head(&name) {
                        tz::set_last_error(format!("wav2vec2: the weight file has no head {name:?} (it has {:?})", inner.head_names()));
                        return std::ptr::null_mut();
                    }
                    Box::into_raw(Box::new(ReciteWav2vec2::new(Box::new(inner))))
                }
                Err(msg) => {
                    tz::set_last_error(msg);
                    std::ptr::null_mut()
                }
            }
        })
    }

    #[no_mangle]
    pub unsafe extern "C" fn recite_wav2vec2_last_error(buf: *mut c_char, cap: usize) -> usize {
        tz::recite_zipformer_last_error(buf, cap)
    }

    #[no_mangle]
    pub unsafe extern "C" fn recite_wav2vec2_free(w: *mut ReciteWav2vec2) {
        tz::recite_zipformer_free(w)
    }

    /// A new recording: the pending samples and the row count.
    #[no_mangle]
    pub unsafe extern "C" fn recite_wav2vec2_reset(w: *mut ReciteWav2vec2) {
        tz::recite_zipformer_reset(w)
    }

    /// Classes per row (39).
    #[no_mangle]
    pub unsafe extern "C" fn recite_wav2vec2_k(w: *const ReciteWav2vec2) -> usize {
        tz::recite_zipformer_k(w)
    }

    /// The kernel running (0 r8, 6 r8mm, 4 r16, 1 i16, 2 f32); -1 on a null or poisoned handle.
    #[no_mangle]
    pub unsafe extern "C" fn recite_wav2vec2_mode(w: *const ReciteWav2vec2) -> i32 {
        tz::recite_zipformer_mode(w)
    }

    /// Rows (20 ms each) emitted since the last reset.
    #[no_mangle]
    pub unsafe extern "C" fn recite_wav2vec2_frames(w: *const ReciteWav2vec2) -> i64 {
        tz::recite_zipformer_frames(w)
    }

    /// `n` samples, 16 kHz mono in [-1, 1]: runs every 20 s block they complete; returns the rows they gave (read with
    /// recite_wav2vec2_rows, valid until the next push / flush / reset). -1 on a null or poisoned handle.
    #[no_mangle]
    pub unsafe extern "C" fn recite_wav2vec2_push(w: *mut ReciteWav2vec2, samples: *const f32, n: usize) -> i64 {
        tz::recite_zipformer_push(w, samples, n)
    }

    /// End of the recording: the last (partial) block's rows.
    #[no_mangle]
    pub unsafe extern "C" fn recite_wav2vec2_flush(w: *mut ReciteWav2vec2) -> i64 {
        tz::recite_zipformer_flush(w)
    }

    /// The last push / flush's rows: [rows][k] log-probs, row-major (null when there were none).
    #[no_mangle]
    pub unsafe extern "C" fn recite_wav2vec2_rows(w: *const ReciteWav2vec2) -> *const f32 {
        tz::recite_zipformer_rows(w)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tilawa_feed_tests {
    use super::tilawa_ffi::{greedy_decode, LevelMeter};

    fn toks() -> Vec<String> {
        ["", "b", "i", "s"].iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn greedy_decode_collapses_repeats_and_skips_blank() {
        // frames: [blk, b, b, blk, i, s] (the Dart CtcGreedyDecoder's test)
        let one = |c: usize| (0..4).map(|i| if i == c { 0.0 } else { -5.0 }).collect::<Vec<f32>>();
        let rows: Vec<f32> = [0, 1, 1, 0, 2, 3].iter().flat_map(|&c| one(c)).collect();
        let (mut prev, mut off) = (-1i64, 0u64);
        let (syms, at) = greedy_decode(&rows, 4, &toks(), 0, 0.04, &mut prev, &mut off);
        assert_eq!(syms, ["b", "i", "s"]);
        assert!((at[0] - 0.04).abs() < 1e-9 && (at[1] - 0.16).abs() < 1e-9 && (at[2] - 0.20).abs() < 1e-9);
        assert_eq!(off, 6);
    }

    #[test]
    fn greedy_decode_carries_the_stream_across_calls() {
        let one = |c: usize| (0..4).map(|i| if i == c { 0.0 } else { -5.0 }).collect::<Vec<f32>>();
        let (mut prev, mut off) = (-1i64, 0u64);
        let a: Vec<f32> = [1, 1].iter().flat_map(|&c| one(c)).collect();
        let b: Vec<f32> = [1, 2].iter().flat_map(|&c| one(c)).collect();
        let (s1, _) = greedy_decode(&a, 4, &toks(), 0, 0.04, &mut prev, &mut off);
        let (s2, at2) = greedy_decode(&b, 4, &toks(), 0, 0.04, &mut prev, &mut off);
        assert_eq!(s1, ["b"]);
        // the b that continues across the chunk boundary is not emitted twice; the i is at row 3
        assert_eq!(s2, ["i"]);
        assert!((at2[0] - 0.12).abs() < 1e-9);
    }

    #[test]
    fn level_meter_rises_with_signal_and_flags_silence_after_three_seconds() {
        let mut m = LevelMeter::default();
        m.push(&vec![0.3f32; 1600]);
        assert!(m.level() > 0.3 && !m.is_silent());
        let mut q = LevelMeter::default();
        for _ in 0..29 {
            q.push(&vec![0.0f32; 1600]);
        }
        assert!(!q.is_silent());
        q.push(&vec![0.0f32; 1600]);
        q.push(&vec![0.0f32; 1600]);
        assert!(q.is_silent() && q.level() == 0.0);
        q.push(&vec![0.3f32; 1600]);
        assert!(!q.is_silent());
    }
}
