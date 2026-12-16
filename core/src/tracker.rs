//! Streaming tracker facade matching `packages/recite-sdk/src/tracker/trackerHost.ts` (phoneme profile).

use crate::char_dp::{CharDpState, CharDpTracker, CharSpace, ChardpConfig, HitVia, SpaceModeKind};
use crate::corpus::{PortableWord, QuranCorpus};
use crate::letters::{fold_sep, LetterLexicon, LetterNeedle};
use crate::units::{UnitLexicon, WordUnits};
use crate::viterbi::{ViterbiCfg, ViterbiFollower};

pub const CONTEXT_GAP_SEC: f64 = 2.0;
pub const REANCHOR_WORDS: usize = 6;
pub const DEFAULT_WINDOW: usize = 60;
/// The letter head's word marker (TS `ViterbiOpts.sep` default).
pub const DEFAULT_SEP: &str = "\u{2581}";

#[derive(Debug, Clone)]
pub struct TrackerConfig {
    pub space: SpaceModeKind,
    pub chardp: ChardpConfig,
    pub chardp_window: usize,
    pub viterbi: ViterbiCfg,
    pub search_enabled: bool,
    /// Letters + Viterbi: the word marker unit folded into the blank (TS `ViterbiOpts.sep`, default '▁').
    pub viterbi_sep: String,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            space: SpaceModeKind::Phonemes,
            chardp: ChardpConfig::default(),
            chardp_window: DEFAULT_WINDOW,
            viterbi: ViterbiCfg::default(),
            search_enabled: true,
            viterbi_sep: DEFAULT_SEP.to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrackerUpdate {
    pub cursor: Option<PortableWord>,
    pub cursor_word: i32,
    pub state: CharDpState,
    pub located: bool,
    pub transcript: String,
    /// Before the first lock: the eager ayah-start match (word reached, its ayah's first word); TS `candidate` (`at`, `from`).
    pub tentative: Option<(usize, usize)>,
    /// While finding the place: how many places in the Quran fit what was heard (0 = locked / not counted).
    pub found: usize,
    /// Letters: more tracker inputs of this feed are waiting (call `resume`).
    pub pending: bool,
    /// Letters: the needle the cursor came from ("" = a basmala); only with a cursor.
    pub needle: Option<String>,
    /// Letters: the charDp hit of this update (corpus word), what TS reports to its observer (`onCursor`).
    pub hit_word: Option<usize>,
    /// Letters: the open segment (id, text) when the update carries a transcript (TS `segment`).
    pub segment: Option<(usize, String)>,
}

/// The follower's word lexicon: the corpus's phoneme spellings (phonemes) or each word's letters (letters).
pub enum FollowerLexicon {
    Phonemes(UnitLexicon),
    Letters(LetterLexicon),
}

impl FollowerLexicon {
    pub fn units(&self) -> &dyn WordUnits {
        match self {
            FollowerLexicon::Phonemes(l) => l,
            FollowerLexicon::Letters(l) => l,
        }
    }
}

/// A tracker input of the letter profile, in order (TS `LetterItem`).
#[derive(Debug, Clone)]
enum LetterItem {
    Transcript(String, usize),
    Basmala,
    Needle(String),
}

struct LetterState {
    needle: LetterNeedle,
    queue: std::collections::VecDeque<LetterItem>,
    display: String,
    /// Letters + Viterbi: the word marker's unit (folded into the blank) and a row buffer.
    sep: usize,
    row: Vec<f32>,
}

pub struct TrackerEngine {
    pub corpus: std::sync::Arc<QuranCorpus>,
    pub tracker: CharDpTracker,
    pub follower: Option<(ViterbiFollower, FollowerLexicon)>,
    letters: Option<LetterState>,
    blank: usize,
    chardp_window: usize,
    page: Option<(usize, usize)>,
    cursor_word: i32,
    transcript: String,
    utterance: String,
    last_heard: f64,
    last_hit: i32,
}

impl TrackerEngine {
    pub fn new(
        corpus: std::sync::Arc<QuranCorpus>,
        viterbi_units: Option<(&[String], usize)>,
        chardp_cfg: ChardpConfig,
        chardp_window: Option<usize>,
    ) -> Self {
        Self::new_with_config(
            corpus,
            viterbi_units,
            TrackerConfig {
                chardp: chardp_cfg,
                chardp_window: chardp_window.unwrap_or(DEFAULT_WINDOW),
                ..TrackerConfig::default()
            },
        )
    }

    /// As `try_new_with_config`; panics where TS throws (letters + Viterbi with units that have no word marker).
    pub fn new_with_config(
        corpus: std::sync::Arc<QuranCorpus>,
        viterbi_units: Option<(&[String], usize)>,
        cfg: TrackerConfig,
    ) -> Self {
        match Self::try_new_with_config(corpus, viterbi_units, cfg) {
            Ok(e) => e,
            Err(m) => panic!("{m}"),
        }
    }

    /// TS `new TrackerHost(corpus, runner, opts)`. Letters + Viterbi: the follower's lexicon is each word's letters
    /// (`LetterLexicon`), the word marker `cfg.viterbi_sep` folded into the blank; an error when the units have no marker.
    pub fn try_new_with_config(
        corpus: std::sync::Arc<QuranCorpus>,
        viterbi_units: Option<(&[String], usize)>,
        cfg: TrackerConfig,
    ) -> Result<Self, String> {
        let space = match cfg.space {
            SpaceModeKind::Phonemes => CharSpace::phoneme_space(&corpus),
            SpaceModeKind::Letters => CharSpace::letter_space(&corpus),
        };
        let tracker = CharDpTracker::new_with_opts(space, cfg.chardp, cfg.search_enabled);
        let mut letters = None;
        let mut follower = None;
        let mut blank = 0usize;
        if cfg.space == SpaceModeKind::Letters {
            let mut sep = 0usize;
            if let Some((units, b)) = viterbi_units {
                sep = units
                    .iter()
                    .position(|u| *u == cfg.viterbi_sep)
                    .ok_or_else(|| "letter Viterbi: the units have no word marker".to_string())?;
                follower = Some((
                    ViterbiFollower::new(b, cfg.viterbi),
                    FollowerLexicon::Letters(LetterLexicon::new(units)),
                ));
                blank = b;
            }
            letters = Some(LetterState {
                needle: LetterNeedle::new(),
                queue: std::collections::VecDeque::new(),
                display: String::new(),
                sep,
                row: Vec::new(),
            });
        } else if let Some((units, b)) = viterbi_units {
            follower = Some((
                ViterbiFollower::new(b, cfg.viterbi),
                FollowerLexicon::Phonemes(UnitLexicon::new(units)),
            ));
            blank = b;
        }
        Ok(Self {
            corpus,
            tracker,
            follower,
            letters,
            blank,
            chardp_window: cfg.chardp_window,
            page: None,
            cursor_word: -1,
            transcript: String::new(),
            utterance: String::new(),
            last_heard: -1.0,
            last_hit: -1,
        })
    }

    /// The letter profile (TS `opts.space === 'letters'`).
    pub fn is_letters(&self) -> bool {
        self.letters.is_some()
    }

    /// Corpus word of the last cursor reported since reset, -1 = none (TS `TrackerHost.cursor`).
    pub fn cursor(&self) -> i32 {
        self.cursor_word
    }

    pub fn vad_event(&mut self, is_on: bool, at_sec: f64) {
        if let Some(l) = &mut self.letters {
            l.needle.vad_event(is_on, at_sec, CONTEXT_GAP_SEC);
        }
    }

    /// Letters (TS `apply` of the letter profile): one feed, the open segment's transcript (`text`, None = no new transcript)
    /// and the batch's frames (`lp`, rows of `k`). Returns the first update; `pending` = call `resume` for the rest.
    /// On a phoneme tracker nothing happens (an empty update).
    pub fn consume_letter_segment(
        &mut self,
        text: Option<&str>,
        segment: usize,
        lp: Option<&[f32]>,
        k: usize,
    ) -> TrackerUpdate {
        let Some(l) = &mut self.letters else {
            return self.make_update(None, false);
        };
        if let Some(t) = text {
            l.queue.push_back(LetterItem::Transcript(t.to_string(), segment));
        }
        let Some((f, lex)) = &mut self.follower else {
            return self.track_letters();
        };
        let before = f.current_word().map(|w| w as i32).unwrap_or(-1);
        if f.active() && self.tracker.state() == CharDpState::Tracking {
            if let Some(frames) = lp {
                if k > 0 {
                    let (p0, p1) = (0, self.corpus.word_count);
                    for row in frames.chunks_exact(k) {
                        fold_sep(row, self.blank, l.sep, &mut l.row);
                        f.step(&self.corpus, lex.units(), &l.row, p0, p1);
                    }
                }
            }
        }
        let u = self.track_letters();
        self.apply_follower(u, before, false)
    }

    /// Letters: the tracker inputs left from the last feed (the update said `pending`); TS `TrackerHost.resume`.
    pub fn resume(&mut self) -> TrackerUpdate {
        if self.letters.is_none() {
            return self.make_update(None, false);
        }
        match &self.follower {
            Some((f, _)) => {
                let before = f.current_word().map(|w| w as i32).unwrap_or(-1);
                let u = self.track_letters();
                self.apply_follower(u, before, false)
            }
            None => self.track_letters(),
        }
    }

    /// Letters (TS `trackLetters`): the queued inputs in order, a transcript then its basmala and needle; one transcript per update
    /// and its inputs up to the first that moved the cursor or changed the state; `pending` when more are left.
    fn track_letters(&mut self) -> TrackerUpdate {
        let mut shown = false;
        loop {
            let l = self.letters.as_mut().expect("letter profile");
            let it = match l.queue.front() {
                None => return self.letter_update(None, false, String::new(), shown),
                Some(LetterItem::Transcript(..)) if shown => {
                    return self.letter_update(None, false, String::new(), shown)
                }
                Some(_) => l.queue.pop_front().expect("queue item"),
            };
            match it {
                LetterItem::Transcript(text, segment) => {
                    let n = l.needle.take(&text, segment);
                    l.display = n.display;
                    shown = true;
                    if !n.needle.is_empty() {
                        l.queue.push_front(LetterItem::Needle(n.needle));
                    }
                    if n.basmala {
                        l.queue.push_front(LetterItem::Basmala);
                    }
                }
                LetterItem::Basmala | LetterItem::Needle(_) => {
                    let before = self.tracker.state();
                    let (hit, needle) = match it {
                        LetterItem::Needle(t) => (self.tracker.on_transcript(&t), t),
                        _ => (self.tracker.on_basmala(), String::new()),
                    };
                    if hit.is_none() && self.tracker.state() == before {
                        continue;
                    }
                    let (cursor, located) = match &hit {
                        Some(h) => (Some(self.corpus.portable_word(h.word)), h.via == HitVia::Search),
                        None => (None, false),
                    };
                    let mut upd = self.letter_update(cursor, located, needle, shown);
                    if let Some(h) = hit {
                        self.cursor_word = h.word as i32;
                        upd.cursor_word = self.cursor_word;
                        upd.hit_word = Some(h.word);
                    }
                    return upd;
                }
            }
        }
    }

    fn letter_update(&self, cursor: Option<PortableWord>, located: bool, needle: String, shown: bool) -> TrackerUpdate {
        let l = self.letters.as_ref().expect("letter profile");
        let mut u = self.make_update(cursor, located);
        u.transcript = l.display.clone();
        if shown {
            let (id, text) = l.needle.segment();
            u.segment = Some((id, text.to_string()));
        }
        if u.cursor.is_some() {
            u.needle = Some(needle);
        }
        u.pending = !l.queue.is_empty();
        u
    }

    /// The Viterbi follower on a charDp update (TS `applyFollower`): charDp's hits anchor it (two agreeing ones first, then on a
    /// search hit or a disagreement of more than REANCHOR_WORDS); once anchored the cursor is the follower's word when it moved.
    fn apply_follower(&mut self, u: TrackerUpdate, before: i32, keep_unlocated: bool) -> TrackerUpdate {
        let (p0, p1_end) = (0, self.corpus.word_count);
        let Some((f, lex)) = &mut self.follower else {
            return u;
        };
        let mut w = f.current_word().map(|x| x as i32).unwrap_or(-1);
        if self.tracker.state() != CharDpState::Tracking {
            f.reset();
            self.last_hit = -1;
        } else if let Some(cw) = u.cursor {
            let hw = self.corpus.corpus_word(cw).map(|x| x as i32).unwrap_or(-1);
            let agreed = self.last_hit >= 0 && hw >= self.last_hit && hw - self.last_hit <= 3;
            self.last_hit = hw;
            let anchored = f.active();
            let cur_fw = f.current_word().map(|x| x as i32).unwrap_or(-1);
            let go = if anchored {
                u.located || (hw - cur_fw).abs() > REANCHOR_WORDS as i32
            } else {
                agreed
            };
            if go && hw >= 0 {
                f.build(&self.corpus, lex.units(), hw as usize, p0, p1_end);
                w = hw;
            }
        }
        if !f.active() {
            return u;
        }
        if w >= 0 {
            self.cursor_word = w;
        }
        let mut out = u;
        out.cursor_word = self.cursor_word;
        if w == before || w < 0 {
            out.cursor = None;
            if !keep_unlocated {
                out.located = false;
            }
            return out;
        }
        out.cursor = Some(self.corpus.portable_word(w as usize));
        out
    }

    /// TS `setHint`: the page on screen as its first and last ayah. Phonemes: the anchor moves to the page top only when it is off
    /// the page. Letters: the anchor goes to `anchor` (a word), else the page's top, every time.
    pub fn set_hint(
        &mut self,
        surah: i32,
        ayah: i32,
        last: Option<(i32, i32)>,
        around: Option<((i32, i32), (i32, i32))>,
        anchor: Option<PortableWord>,
    ) -> CharDpState {
        let Some((ls, la)) = last else {
            return self.tracker.state();
        };
        if !self.corpus.has_ayah(surah, ayah) || !self.corpus.has_ayah(ls, la) {
            return self.tracker.state();
        }
        let a = self.corpus.ayah_first_word(surah, ayah);
        let b = self.corpus.ayah_first_word(ls, la) + self.corpus.ayah_word_count(ls, la) - 1;
        let around_words = around.and_then(|((s0, a0), (s1, a1))| {
            if self.corpus.has_ayah(s0, a0) && self.corpus.has_ayah(s1, a1) {
                let f = self.corpus.ayah_first_word(s0, a0);
                let l = self.corpus.ayah_first_word(s1, a1) + self.corpus.ayah_word_count(s1, a1) - 1;
                Some((f, l))
            } else {
                None
            }
        });
        self.page = Some((a, b));
        self.tracker.set_page(a, b, around_words);
        if self.letters.is_some() {
            let w = anchor.and_then(|p| self.corpus.corpus_word(p));
            self.tracker.set_anchor(w.unwrap_or(a));
            return self.tracker.state();
        }
        let at = self.tracker.anchor;
        if at < a || at > b {
            self.tracker.set_anchor(a);
        }
        self.tracker.state()
    }

    pub fn search(&mut self, global: bool) {
        self.tracker.set_search_mode(global);
    }

    /// TS `setPrayer`: the charDp tracker's prayer following (Al-Fatiha every rak'ah, the surah resumed after it) on / off.
    pub fn set_prayer(&mut self, on: bool) {
        self.tracker.set_prayer(on);
    }

    pub fn reset(&mut self, global: bool) {
        self.cursor_word = -1;
        if let Some(l) = &mut self.letters {
            l.needle.reset();
            l.queue.clear();
            l.display.clear();
        }
        self.transcript.clear();
        self.utterance.clear();
        self.last_heard = -1.0;
        self.last_hit = -1;
        if let Some((f, _)) = &mut self.follower {
            f.reset();
        }
        self.search(global);
    }

    /// TS `track`: put the tracker on a word (manual seek). Letters: the anchor only (the needle keeps what was heard).
    pub fn track(&mut self, at: PortableWord) -> TrackerUpdate {
        if !self.corpus.has_ayah(at.surah, at.ayah) {
            return self.make_update(None, false);
        }
        let words = self.corpus.ayah_plain_words(at.surah, at.ayah);
        let w = if at.count == words.len() {
            at.word
        } else {
            crate::corpus::word_at_fraction(words, at.frac)
        };
        let clamped = w.min(words.len().saturating_sub(1));
        if let Some(wi) = self.corpus.word_index(at.surah, at.ayah, clamped) {
            self.tracker.set_anchor(wi);
        }
        if let Some((f, _)) = &mut self.follower {
            f.reset();
        }
        if self.letters.is_none() {
            self.utterance.clear();
        }
        self.make_update(None, false)
    }

    /// Consume one token batch (`syms`, `at` timestamps, optional `lp` frames of width `k`).
    pub fn consume_batch(
        &mut self,
        syms: &[&str],
        at: &[f64],
        lp: Option<&[f32]>,
        k: usize,
    ) -> TrackerUpdate {
        if self.letters.is_some() {
            return self.make_update(None, false);
        }
        if self.follower.is_some() {
            self.consume_viterbi(syms, at, lp, k)
        } else {
            self.consume_chardp(syms, at)
        }
    }

    fn consume_viterbi(
        &mut self,
        syms: &[&str],
        at: &[f64],
        lp: Option<&[f32]>,
        k: usize,
    ) -> TrackerUpdate {
        let (p0, p1_end) = (0, self.corpus.word_count);
        let before = self
            .follower
            .as_ref()
            .and_then(|(f, _)| f.current_word())
            .map(|w| w as i32)
            .unwrap_or(-1);
        if let (Some((f, lex)), Some(frames)) = (&mut self.follower, lp) {
            if k > 0 && f.active() && self.tracker.state() == CharDpState::Tracking {
                for row in frames.chunks_exact(k) {
                    f.step(&self.corpus, lex.units(), row, p0, p1_end);
                }
            }
        }
        let u = self.consume_chardp(syms, at);
        self.apply_follower(u, before, true)
    }

    fn consume_chardp(&mut self, syms: &[&str], at: &[f64]) -> TrackerUpdate {
        if syms.is_empty() {
            return self.make_update(None, false);
        }
        for i in 0..syms.len() {
            let ti = at.get(i).copied().unwrap_or(0.0);
            if self.last_heard >= 0.0 && ti - self.last_heard > CONTEXT_GAP_SEC {
                self.utterance.clear();
            }
            self.last_heard = ti;
            self.transcript.push_str(syms[i]);
            self.utterance.push_str(syms[i]);
        }
        trim_tail_chars(&mut self.transcript, 600, 400);
        // TS `utterance.slice(-chardpWindow)`: a window of 0 is slice(-0), the whole utterance (and no trim).
        let tail = if self.chardp_window == 0 {
            self.utterance.clone()
        } else {
            trim_tail_chars(&mut self.utterance, 2 * self.chardp_window, self.chardp_window);
            tail_chars(&self.utterance, self.chardp_window).to_string()
        };
        let Some(hit) = self.tracker.on_transcript(&tail) else {
            return self.make_update(None, false);
        };
        let pw = self.corpus.portable_word(hit.word);
        self.cursor_word = hit.word as i32;
        self.make_update(Some(pw), hit.via == HitVia::Search)
    }

    fn make_update(&self, cursor: Option<PortableWord>, located: bool) -> TrackerUpdate {
        TrackerUpdate {
            cursor,
            cursor_word: self.cursor_word,
            state: self.tracker.state(),
            located,
            transcript: tail_chars(&self.transcript, 200).to_string(),
            tentative: self.tracker.tentative(),
            found: self.tracker.found(),
            pending: false,
            needle: None,
            hit_word: None,
            segment: None,
        }
    }

    /// The update a feed with no decoder batch gives (TS `TrackerHost.update(null, false)`): state, transcript, candidate.
    pub fn status(&self) -> TrackerUpdate {
        self.make_update(None, false)
    }

    /// Letters: queue a segment transcript (TS `apply`: every transcript of the feed is queued before the tracker reads any). Tracked
    /// by the next `consume_letter_segment` / `resume`. No-op on a phoneme tracker.
    pub fn queue_letter_transcript(&mut self, text: &str, segment: usize) {
        if let Some(l) = &mut self.letters {
            l.queue.push_back(LetterItem::Transcript(text.to_string(), segment));
        }
    }
}

fn trim_tail_chars(s: &mut String, max_chars: usize, keep_chars: usize) {
    let count = s.chars().count();
    if count > max_chars {
        let drop = count - keep_chars;
        if let Some((idx, _)) = s.char_indices().nth(drop) {
            s.drain(..idx);
        }
    }
}

fn tail_chars(s: &str, keep_chars: usize) -> &str {
    let count = s.chars().count();
    if count <= keep_chars {
        return s;
    }
    let drop = count - keep_chars;
    match s.char_indices().nth(drop) {
        Some((idx, _)) => &s[idx..],
        None => s,
    }
}
