//! The host as the web app runs it (`recite_core.wasm`, packages/recite-sdk/src/rustHost.ts): JSON in, JSON out, so the TypeScript side
//! is a thin wrapper with the same API as the old TS `ReciteHost` (its model runner stays in TypeScript and hands over the decoder
//! batches). Strings in are UTF-8 at (ptr, len) in this module's memory (`recite_alloc`); every call that answers writes its JSON to
//! one output buffer and returns its length (`rw_out_ptr` gives where). Field names are the TS ones (FeedResult, TajweedHit, ...).
use std::fmt::Write as _;
use std::sync::Arc;

use crate::char_dp::{CharDpState, ChardpConfig, SpaceModeKind};
use crate::corpus::{JsonVal, PortableWord, QuranCorpus};
use crate::host::{FeedResult, ReciteHost};
use crate::tracker::{TrackerConfig, DEFAULT_SEP};
use crate::viterbi::ViterbiCfg;

static mut OUT: String = String::new();

fn out(s: String) -> usize {
    unsafe {
        let o = &mut *core::ptr::addr_of_mut!(OUT);
        *o = s;
        o.len()
    }
}

/// Where the last answer is (UTF-8, the length the call returned).
#[no_mangle]
pub extern "C" fn rw_out_ptr() -> *const u8 {
    unsafe { (&*core::ptr::addr_of!(OUT)).as_ptr() }
}

/// The last answer's length (an error message after a call that returned null).
#[no_mangle]
pub extern "C" fn rw_out_len() -> usize {
    unsafe { (&*core::ptr::addr_of!(OUT)).len() }
}

unsafe fn text<'a>(p: *const u8, n: usize) -> &'a str {
    if p.is_null() || n == 0 {
        return "";
    }
    std::str::from_utf8(std::slice::from_raw_parts(p, n)).unwrap_or("")
}

unsafe fn json(p: *const u8, n: usize) -> JsonVal {
    JsonVal::parse(text(p, n)).unwrap_or(JsonVal::Null)
}

// ---- JSON in ----

trait FromJson: Sized {
    fn from_json(v: &JsonVal) -> Option<Self>;
}
impl FromJson for f64 {
    fn from_json(v: &JsonVal) -> Option<Self> {
        v.as_f64()
    }
}
impl FromJson for usize {
    fn from_json(v: &JsonVal) -> Option<Self> {
        v.as_f64().filter(|x| *x >= 0.0).map(|x| x as usize)
    }
}
impl FromJson for i32 {
    fn from_json(v: &JsonVal) -> Option<Self> {
        v.as_f64().map(|x| x as i32)
    }
}
impl FromJson for bool {
    fn from_json(v: &JsonVal) -> Option<Self> {
        match v {
            JsonVal::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

/// Override the fields of `$dst` named (camelCase, as TS) in the JSON object `$src`.
macro_rules! overrides {
    ($src:expr, $dst:expr, { $($key:literal => $field:ident),* $(,)? }) => {
        if let Some(o) = $src {
            $( if let Some(x) = o.field($key).and_then(FromJson::from_json) { $dst.$field = x; } )*
        }
    };
}

fn chardp_cfg(v: Option<&JsonVal>) -> ChardpConfig {
    let mut c = ChardpConfig::default();
    overrides!(v, c, {
        "aheadWords" => ahead_words, "backWords" => back_words, "spillWords" => spill_words, "acceptScore" => accept_score,
        "searchScore" => search_score, "clearMargin" => clear_margin, "strongScore" => strong_score, "entryPageScore" => entry_page_score,
        "minWords" => min_words, "shortWords" => short_words, "searchWords" => search_words, "largeJumpWords" => large_jump_words,
        "missesToWiden" => misses_to_widen, "missesToSearch" => misses_to_search, "confirmations" => confirmations,
        "backPenalty" => back_penalty, "forwardSlackWords" => forward_slack_words, "forwardPenalty" => forward_penalty,
        "ayahStartWords" => ayah_start_words, "ayahStartScore" => ayah_start_score, "recheckWords" => recheck_words,
        "recheckMisses" => recheck_misses, "ayahStartEager" => ayah_start_eager, "ayahStartTentative" => ayah_start_tentative,
        "commonOpenings" => common_openings, "commonWords" => common_words, "eagerWords" => eager_words,
        "eagerMinWords" => eager_min_words, "eagerScore" => eager_score, "eagerMargin" => eager_margin,
        "prayer" => prayer, "prayerTailWords" => prayer_tail_words, "prayerFatihaScore" => prayer_fatiha_score,
        "prayerResumeScore" => prayer_resume_score, "prayerResumeWords" => prayer_resume_words,
    });
    c
}

fn viterbi_cfg(v: Option<&JsonVal>) -> ViterbiCfg {
    let mut c = ViterbiCfg::default();
    overrides!(v, c, {
        "backHold" => back_hold, "window" => window, "backWords" => back_words, "skip" => skip, "jump" => jump, "garb" => garb,
        "garbEnter" => garb_enter,
    });
    c
}

fn ayah_ref(v: Option<&JsonVal>) -> Option<(i32, i32)> {
    let v = v?;
    Some((v.field("surah")?.as_f64()? as i32, v.field("ayah")?.as_f64()? as i32))
}

fn portable(v: Option<&JsonVal>) -> Option<PortableWord> {
    let v = v?;
    let n = |k: &str| v.field(k).and_then(|x| x.as_f64());
    Some(PortableWord {
        surah: n("surah")? as i32,
        ayah: n("ayah")? as i32,
        word: n("word")?.max(0.0) as usize,
        count: n("count").unwrap_or(0.0).max(0.0) as usize,
        frac: n("frac").unwrap_or(0.0),
    })
}

fn f32_slice<'a>(p: *const f32, n: usize) -> Option<&'a [f32]> {
    if p.is_null() || n == 0 {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(p, n) })
    }
}

// ---- JSON out ----

fn num(s: &mut String, x: f64) {
    if x.is_nan() {
        s.push_str("null");
    } else if x.is_infinite() {
        s.push_str(if x > 0.0 { "1e999" } else { "-1e999" });
    } else if x == x.trunc() && x.abs() < 1e15 {
        let _ = write!(s, "{}", x as i64);
    } else {
        let _ = write!(s, "{x}");
    }
}

fn string(s: &mut String, t: &str) {
    s.push('"');
    for c in t.chars() {
        match c {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\n' => s.push_str("\\n"),
            '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(s, "\\u{:04x}", c as u32);
            }
            c => s.push(c),
        }
    }
    s.push('"');
}

fn pw(s: &mut String, w: &PortableWord) {
    let _ = write!(s, "{{\"surah\":{},\"ayah\":{},\"word\":{},\"count\":{},\"frac\":", w.surah, w.ayah, w.word, w.count);
    num(s, w.frac);
    s.push('}');
}

fn state(st: CharDpState) -> &'static str {
    match st {
        CharDpState::Tracking => "tracking",
        CharDpState::Searching => "searching",
    }
}

/// A key and a number, as `,"key":x`.
fn kn(s: &mut String, k: &str, x: f64) {
    let _ = write!(s, ",\"{k}\":");
    num(s, x);
}
fn ks(s: &mut String, k: &str, t: &str) {
    let _ = write!(s, ",\"{k}\":");
    string(s, t);
}

/// `result`, plus the observer events since the last answer (`"events": [[0, from, n] | [1, w] | [2]]`) when the host records them.
fn answer(h: &mut ReciteHost, r: &FeedResult) -> usize {
    let mut s = result(h, r);
    if h.recording_events() {
        s.pop();
        s.push_str(",\"events\":[");
        for (i, e) in h.take_events().iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = match e[0] {
                0 => write!(s, "[0,{},{}]", e[1], e[2]),
                1 => write!(s, "[1,{}]", e[1]),
                _ => write!(s, "[2]"),
            };
        }
        s.push_str("]}");
    }
    out(s)
}

fn result(h: &ReciteHost, r: &FeedResult) -> String {
    let mut s = String::with_capacity(256);
    s.push_str("{\"cursor\":");
    match &r.cursor {
        Some(w) => pw(&mut s, w),
        None => s.push_str("null"),
    }
    let _ = write!(s, ",\"located\":{},\"state\":\"{}\"", r.located, state(r.state));
    ks(&mut s, "transcript", &r.transcript);
    kn(&mut s, "cursorWord", r.cursor_word as f64);
    kn(&mut s, "found", r.found as f64);
    s.push_str(",\"candidate\":");
    match r.tentative {
        Some((at, from)) => {
            s.push_str("{\"at\":");
            pw(&mut s, &h.corpus.portable_word(at));
            s.push_str(",\"from\":");
            pw(&mut s, &h.corpus.portable_word(from));
            s.push('}');
        }
        None => s.push_str("null"),
    }
    if r.pending {
        s.push_str(",\"pending\":true");
    }
    // TS keeps the needle of a charDp hit even when the letter Viterbi follower then drops the cursor
    if let Some(n) = &r.needle {
        ks(&mut s, "needle", n);
    }
    if let Some((id, t)) = &r.segment {
        let _ = write!(s, ",\"segment\":{{\"id\":{id},\"text\":");
        string(&mut s, t);
        s.push('}');
    }
    s.push('}');
    s
}

// ---- the calls ----

/// A host on a corpus (`recite_corpus_from_json`; the host keeps its own reference). `cfg`: JSON
/// `{space?: 'phonemes'|'letters', units?: string[], blank?: number, follower?: 'chardp'|'viterbi', sep?: string,
///   chardp?: {...}, chardpWindow?: number, viterbi?: {...}}`
/// (the TS ReciteConfig / ReciteTuning). Null on an error; the message is the output (`rw_out_ptr`).
#[no_mangle]
pub unsafe extern "C" fn rw_host_new(corpus: *const QuranCorpus, cfg: *const u8, cfg_len: usize) -> *mut ReciteHost {
    if corpus.is_null() {
        out("no corpus".into());
        return std::ptr::null_mut();
    }
    let c = json(cfg, cfg_len);
    let letters = c.field("space").and_then(|x| x.as_str()) == Some("letters");
    let units: Option<Vec<String>> = c
        .field("units")
        .and_then(|u| u.as_array())
        .map(|a| a.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect());
    let blank = c.field("blank").and_then(|x| x.as_f64()).unwrap_or(-1.0);
    let viterbi = c.field("follower").and_then(|x| x.as_str()) == Some("viterbi");
    let t_cfg = TrackerConfig {
        space: if letters { SpaceModeKind::Letters } else { SpaceModeKind::Phonemes },
        chardp: chardp_cfg(c.field("chardp")),
        chardp_window: c.field("chardpWindow").and_then(|x| x.as_f64()).map(|x| x as usize).unwrap_or(crate::tracker::DEFAULT_WINDOW),
        viterbi: viterbi_cfg(c.field("viterbi")),
        search_enabled: true,
        viterbi_sep: c.field("sep").and_then(|x| x.as_str()).unwrap_or(DEFAULT_SEP).to_string(),
    };
    Arc::increment_strong_count(corpus);
    let corpus = Arc::from_raw(corpus);
    let u = match (&units, blank >= 0.0) {
        (Some(u), true) => Some((u.as_slice(), blank as usize)),
        _ => None,
    };
    match ReciteHost::try_new_with_config(corpus, u, viterbi, t_cfg) {
        Ok(mut h) => {
            if matches!(c.field("events"), Some(JsonVal::Bool(true))) {
                h.record_events();
            }
            Box::into_raw(Box::new(h))
        }
        Err(m) => {
            out(m);
            std::ptr::null_mut()
        }
    }
}

/// TS `corpusWord`: the corpus word of (surah, ayah, word), the word clamped to the ayah's last; -1 = no such ayah.
#[no_mangle]
pub unsafe extern "C" fn rw_word_of(corpus: *const QuranCorpus, surah: i32, ayah: i32, word: i32) -> i32 {
    if corpus.is_null() || word < 0 {
        return -1;
    }
    let at = PortableWord { surah, ayah, word: word as usize, count: 0, frac: 0.0 };
    (*corpus).corpus_word(at).map(|w| w as i32).unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn rw_host_free(h: *mut ReciteHost) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

/// 0 searching, 1 tracking.
fn code(st: CharDpState) -> u32 {
    u32::from(st == CharDpState::Tracking)
}

/// TS `setPage(first, last?, around?, anchor?)`: JSON `{first, last?, around?: [ref, ref], anchor?: PortableWord|null}`. Returns the state.
#[no_mangle]
pub unsafe extern "C" fn rw_set_page(h: *mut ReciteHost, p: *const u8, n: usize) -> u32 {
    let h = &mut *h;
    let v = json(p, n);
    let Some(first) = ayah_ref(v.field("first")) else {
        return code(h.tracker.tracker.state());
    };
    let around = v.field("around").and_then(|a| a.as_array()).and_then(|a| Some((ayah_ref(a.first())?, ayah_ref(a.get(1))?)));
    code(h.set_page(first, ayah_ref(v.field("last")), around, portable(v.field("anchor"))))
}

#[no_mangle]
pub unsafe extern "C" fn rw_search(h: *mut ReciteHost, global: u32) {
    (*h).search(global != 0);
}

#[no_mangle]
pub unsafe extern "C" fn rw_state(h: *const ReciteHost) -> u32 {
    code((*h).tracker.tracker.state())
}

/// Corpus word of the last cursor reported since reset (-1 = none).
#[no_mangle]
pub unsafe extern "C" fn rw_cursor(h: *const ReciteHost) -> i32 {
    (*h).tracker.cursor()
}

#[no_mangle]
pub unsafe extern "C" fn rw_reset(h: *mut ReciteHost, global: u32) -> u32 {
    code((*h).reset(global != 0))
}

/// TS `setPrayer`: following an imam in prayer on (1) / off (0).
#[no_mangle]
pub unsafe extern "C" fn rw_set_prayer(h: *mut ReciteHost, on: u32) {
    (*h).set_prayer(on != 0);
}

/// TS `track(at)`: JSON PortableWord. Answers a FeedResult.
#[no_mangle]
pub unsafe extern "C" fn rw_track(h: *mut ReciteHost, p: *const u8, n: usize) -> usize {
    let h = &mut *h;
    let v = json(p, n);
    let Some(at) = portable(Some(&v)) else {
        let r = h.status();
        return answer(h, &r);
    };
    let r = h.track(at);
    answer(h, &r)
}

/// One feed (or `finish` != 0, the end of input) on the runner's output. `batches` JSON:
///  - phonemes: `[{syms: string[], at: number[], lp?: [offset, length]}]` (offsets in floats into `lp`, rows of `k`);
///  - letters: `{transcripts: [[text, segment]], vad: [[on, seconds]], lp?: [offset, length]}` (every batch's rows in order).
/// Answers a FeedResult.
#[no_mangle]
pub unsafe extern "C" fn rw_feed(h: *mut ReciteHost, p: *const u8, n: usize, lp: *const f32, lp_len: usize, k: usize, finish: u32) -> usize {
    let h = &mut *h;
    let v = json(p, n);
    let all = f32_slice(lp, lp_len);
    let part = |x: Option<&JsonVal>| -> Option<&[f32]> {
        let a = x?.as_array()?;
        let (o, l) = (a.first()?.as_f64()? as usize, a.get(1)?.as_f64()? as usize);
        all.and_then(|s| s.get(o..o + l))
    };
    let r = if h.is_letters() {
        let ts: Vec<(String, usize)> = v
            .field("transcripts")
            .and_then(|a| a.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|t| {
                        let t = t.as_array()?;
                        Some((t.first()?.as_str()?.to_string(), t.get(1)?.as_f64()? as usize))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let vad: Vec<(bool, f64)> = v
            .field("vad")
            .and_then(|a| a.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|e| {
                        let e = e.as_array()?;
                        Some((matches!(e.first()?, JsonVal::Bool(true)), e.get(1)?.as_f64()?))
                    })
                    .collect()
            })
            .unwrap_or_default();
        h.feed_letters(&ts, &vad, part(v.field("lp")), k, finish != 0)
    } else {
        let empty: [JsonVal; 0] = [];
        let arr = v.as_array().unwrap_or(&empty);
        let batches: Vec<(Vec<&str>, Vec<f64>, Option<&[f32]>)> = arr
            .iter()
            .map(|b| {
                let syms = b.field("syms").and_then(|x| x.as_array()).map(|a| a.iter().map(|s| s.as_str().unwrap_or("")).collect()).unwrap_or_default();
                let at = b.field("at").and_then(|x| x.as_array()).map(|a| a.iter().map(|t| t.as_f64().unwrap_or(0.0)).collect()).unwrap_or_default();
                (syms, at, part(b.field("lp")))
            })
            .collect();
        h.feed_batches(&batches, k, finish != 0)
    };
    answer(h, &r)
}

/// TS `resume` (letters: the rest of the last feed's tracker inputs). Answers a FeedResult.
#[no_mangle]
pub unsafe extern "C" fn rw_resume(h: *mut ReciteHost) -> usize {
    let h = &mut *h;
    let r = h.resume();
    answer(h, &r)
}

// ---- The charDp tracker on its own (tests and tools: packages/recite-sdk/src/rustCharDp.ts) ----
//
// The tracker's clean-text behaviour (the owner's lock-on, prayer and follow cases in test/*.test.ts) is checked on this, the same
// CharDpTracker the host runs, fed transcripts directly (no model): JSON in, JSON out, as the host's calls.

use crate::char_dp::{CharDpTracker, CharSpace, HitVia};

fn space_of(c: &QuranCorpus, letters: bool) -> CharSpace {
    if letters { CharSpace::letter_space(c) } else { CharSpace::phoneme_space(c) }
}

/// A tracker over the corpus's phoneme (default) or letter space. `cfg`: {space: 'letters' | 'phonemes', chardp: {...overrides},
/// search: false = never search the whole Quran by itself}.
#[no_mangle]
pub unsafe extern "C" fn rw_dp_new(corpus: *const QuranCorpus, cfg: *const u8, cfg_len: usize) -> *mut CharDpTracker {
    if corpus.is_null() {
        return std::ptr::null_mut();
    }
    let c = json(cfg, cfg_len);
    let letters = c.field("space").and_then(|x| x.as_str()) == Some("letters");
    let search = !matches!(c.field("search"), Some(JsonVal::Bool(false)));
    let t = CharDpTracker::new_with_opts(space_of(&*corpus, letters), chardp_cfg(c.field("chardp")), search);
    Box::into_raw(Box::new(t))
}

#[no_mangle]
pub unsafe extern "C" fn rw_dp_free(t: *mut CharDpTracker) {
    if !t.is_null() {
        drop(Box::from_raw(t));
    }
}

/// The page shown, as its first and last corpus word; `a0` < 0: no neighbour pages, else around = (a0, a1).
#[no_mangle]
pub unsafe extern "C" fn rw_dp_set_page(t: *mut CharDpTracker, first: u32, last: u32, a0: i32, a1: i32) {
    let around = if a0 < 0 { None } else { Some((a0 as usize, a1.max(0) as usize)) };
    (*t).set_page(first as usize, last as usize, around);
}

#[no_mangle]
pub unsafe extern "C" fn rw_dp_set_anchor(t: *mut CharDpTracker, word: u32) {
    (*t).set_anchor(word as usize);
}

#[no_mangle]
pub unsafe extern "C" fn rw_dp_set_search_mode(t: *mut CharDpTracker, on: u32) {
    (*t).set_search_mode(on != 0);
}

/// One transcript (the needle, raw text: the space normalises it). Answers the hit {word, confidence, via} or null.
#[no_mangle]
pub unsafe extern "C" fn rw_dp_transcript(t: *mut CharDpTracker, p: *const u8, n: usize) -> usize {
    let mut s = String::new();
    match (*t).on_transcript(text(p, n)) {
        None => s.push_str("null"),
        Some(h) => {
            let via = match h.via {
                HitVia::Local => "local",
                HitVia::Expanded => "expanded",
                HitVia::Search => "search",
            };
            let _ = write!(s, "{{\"word\":{}", h.word);
            kn(&mut s, "confidence", h.confidence);
            ks(&mut s, "via", via);
            s.push('}');
        }
    }
    out(s)
}

/// {state, anchor, found, tentative: {word, start} | null}.
#[no_mangle]
pub unsafe extern "C" fn rw_dp_info(t: *const CharDpTracker) -> usize {
    let t = &*t;
    let mut s = String::new();
    let _ = write!(s, "{{\"state\":\"{}\",\"anchor\":{},\"found\":{},\"tentative\":", state(t.state()), t.anchor, t.found());
    match t.tentative() {
        Some((w, st)) => {
            let _ = write!(s, "{{\"word\":{w},\"start\":{st}}}");
        }
        None => s.push_str("null"),
    }
    s.push('}');
    out(s)
}

/// The space as the tracker sees it: {stream, wordStart, surahOf, basmala, istiadha, istiadhaCore, prayer} (strings in UTF-16 units).
#[no_mangle]
pub unsafe extern "C" fn rw_dp_space(corpus: *const QuranCorpus, letters: u32) -> usize {
    let sp = space_of(&*corpus, letters != 0);
    let u = |v: &[u16]| String::from_utf16_lossy(v);
    let mut s = String::from("{\"stream\":");
    string(&mut s, &u(&sp.stream));
    s.push_str(",\"wordStart\":[");
    for (i, w) in sp.word_start.iter().enumerate() {
        let _ = write!(s, "{}{w}", if i > 0 { "," } else { "" });
    }
    s.push_str("],\"surahOf\":[");
    for (i, w) in sp.surah_of.iter().enumerate() {
        let _ = write!(s, "{}{w}", if i > 0 { "," } else { "" });
    }
    s.push(']');
    ks(&mut s, "basmala", &u(&sp.basmala));
    ks(&mut s, "istiadha", &u(&sp.istiadha));
    ks(&mut s, "istiadhaCore", &u(&sp.istiadha_core));
    s.push_str(",\"prayer\":[");
    for (i, p) in sp.prayer.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        string(&mut s, &u(p));
    }
    s.push_str("]}");
    out(s)
}

/// The tracker's semi-global alignment of two texts as they are (UTF-16 units, no normalising): {similarity, endRef}.
#[no_mangle]
pub unsafe extern "C" fn rw_sg_align(q: *const u8, qn: usize, r: *const u8, rn: usize) -> usize {
    let a: Vec<u16> = text(q, qn).encode_utf16().collect();
    let b: Vec<u16> = text(r, rn).encode_utf16().collect();
    let (sim, end) = crate::char_dp::sg_align_u16(&a, &b);
    let mut s = String::from("{\"similarity\":");
    num(&mut s, sim);
    kn(&mut s, "endRef", end as f64);
    s.push('}');
    out(s)
}
