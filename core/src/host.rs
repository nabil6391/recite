//! Unified `ReciteHost` facade (streaming Quran recitation tracker).

use std::sync::Arc;

use crate::char_dp::CharDpState;
use crate::corpus::{PortableWord, QuranCorpus};
use crate::tracker::{TrackerConfig, TrackerEngine, TrackerUpdate};

#[derive(Debug, Clone)]
pub struct FeedResult {
    pub cursor: Option<PortableWord>,
    pub cursor_word: i32,
    pub state: CharDpState,
    pub located: bool,
    pub transcript: String,
    /// TS `candidate`: (word reached, its ayah's first word).
    pub tentative: Option<(usize, usize)>,
    /// While finding the place: how many places in the Quran fit what was heard (0 = locked / not counted).
    pub found: usize,
    /// Letters: more tracker inputs of this feed are waiting (call `resume`).
    pub pending: bool,
    /// Letters: the needle the cursor came from ("" = a basmala).
    pub needle: Option<String>,
    /// Letters: the open segment (id, text) when the update carries a transcript (TS `segment`).
    pub segment: Option<(usize, String)>,
}

impl FeedResult {
    fn from_update(u: TrackerUpdate, cursor_word: i32) -> Self {
        Self {
            cursor: u.cursor,
            cursor_word,
            state: u.state,
            located: u.located,
            transcript: u.transcript,
            tentative: u.tentative,
            found: u.found,
            pending: u.pending,
            needle: u.needle,
            segment: u.segment,
        }
    }
}

pub struct ReciteHost {
    pub corpus: Arc<QuranCorpus>,
    pub tracker: TrackerEngine,
    /// Optional observer events since the last `take_events`:
    /// [0, from, n] = frame rows pushed, [1, w] = cursor on corpus word w, [2] = lost.
    events: Option<Vec<[i64; 3]>>,
    pushed: i64,
}

impl ReciteHost {
    pub fn new(
        corpus: Arc<QuranCorpus>,
        units: Option<(&[String], usize)>,
        viterbi: bool,
    ) -> Self {
        Self::new_with_config(corpus, units, viterbi, TrackerConfig::default())
    }

    pub fn new_with_config(
        corpus: Arc<QuranCorpus>,
        units: Option<(&[String], usize)>,
        viterbi: bool,
        tracker_cfg: TrackerConfig,
    ) -> Self {
        match Self::try_new_with_config(corpus, units, viterbi, tracker_cfg) {
            Ok(h) => h,
            Err(m) => panic!("{m}"),
        }
    }

    pub fn try_new_with_config(
        corpus: Arc<QuranCorpus>,
        units: Option<(&[String], usize)>,
        viterbi: bool,
        tracker_cfg: TrackerConfig,
    ) -> Result<Self, String> {
        if viterbi && units.is_none() {
            return Err("follower viterbi needs the model units".into());
        }
        let v_units = if viterbi { units } else { None };
        let tracker = TrackerEngine::try_new_with_config(Arc::clone(&corpus), v_units, tracker_cfg)?;
        Ok(Self {
            corpus,
            tracker,
            events: None,
            pushed: 0,
        })
    }

    pub fn record_events(&mut self) {
        self.events.get_or_insert_with(Vec::new);
    }

    pub fn recording_events(&self) -> bool {
        self.events.is_some()
    }

    pub fn take_events(&mut self) -> Vec<[i64; 3]> {
        self.events.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Following an imam in prayer (the Prayer view) on / off; see ChardpConfig::prayer.
    pub fn set_prayer(&mut self, on: bool) {
        self.tracker.set_prayer(on);
    }

    pub fn status(&self) -> FeedResult {
        FeedResult::from_update(self.tracker.status(), self.tracker.cursor())
    }

    pub fn is_letters(&self) -> bool {
        self.tracker.is_letters()
    }

    pub fn vad_event(&mut self, is_on: bool, at_sec: f64) {
        self.tracker.vad_event(is_on, at_sec);
    }

    pub fn feed_letter_segment(
        &mut self,
        text: Option<&str>,
        segment: usize,
        lp: Option<&[f32]>,
        k_vocab: usize,
        _finish: bool,
    ) -> FeedResult {
        if !self.is_letters() {
            let u = self.tracker.consume_letter_segment(None, 0, None, 0);
            return FeedResult::from_update(u, self.tracker.cursor());
        }
        let u = self.tracker.consume_letter_segment(text, segment, lp, k_vocab);
        FeedResult::from_update(u, self.tracker.cursor())
    }

    pub fn feed_letters(
        &mut self,
        transcripts: &[(String, usize)],
        vad: &[(bool, f64)],
        lp: Option<&[f32]>,
        k_vocab: usize,
        _finish: bool,
    ) -> FeedResult {
        if !self.is_letters() {
            return FeedResult::from_update(self.tracker.status(), self.tracker.cursor());
        }
        for (t, seg) in transcripts {
            self.tracker.queue_letter_transcript(t, *seg);
        }
        for &(on, at) in vad {
            self.tracker.vad_event(on, at);
        }
        let u = self.tracker.consume_letter_segment(None, 0, lp, k_vocab);
        FeedResult::from_update(u, self.tracker.cursor())
    }

    pub fn feed_batches(
        &mut self,
        batches: &[(Vec<&str>, Vec<f64>, Option<&[f32]>)],
        k_vocab: usize,
        _finish: bool,
    ) -> FeedResult {
        let mut res = FeedResult::from_update(self.tracker.status(), self.tracker.cursor());
        if self.is_letters() {
            return res;
        }
        let (mut cursor, mut located) = (None, false);
        for (syms, at, lp) in batches {
            let r = self.feed(syms, at, *lp, k_vocab);
            if r.cursor.is_some() {
                cursor = r.cursor;
            }
            located |= r.located;
            res = r;
        }
        res.cursor = cursor;
        res.located = located;
        res.cursor_word = self.tracker.cursor();
        res
    }

    pub fn resume(&mut self) -> FeedResult {
        let u = self.tracker.resume();
        FeedResult::from_update(u, self.tracker.cursor())
    }

    pub fn set_page(
        &mut self,
        first: (i32, i32),
        last: Option<(i32, i32)>,
        around: Option<((i32, i32), (i32, i32))>,
        anchor: Option<PortableWord>,
    ) -> CharDpState {
        self.tracker.set_hint(first.0, first.1, last, around, anchor)
    }

    pub fn search(&mut self, global: bool) {
        self.tracker.search(global);
    }

    pub fn track(&mut self, at: PortableWord) -> FeedResult {
        let u = self.tracker.track(at);
        FeedResult::from_update(u, self.tracker.cursor())
    }

    pub fn reset(&mut self, global: bool) -> CharDpState {
        self.pushed = 0;
        self.tracker.reset(global);
        self.tracker.tracker.state()
    }

    pub fn feed(
        &mut self,
        syms: &[&str],
        at: &[f64],
        lp: Option<&[f32]>,
        k_vocab: usize,
    ) -> FeedResult {
        if self.is_letters() {
            let u = self.tracker.consume_batch(&[], &[], None, 0);
            return FeedResult::from_update(u, self.tracker.cursor());
        }
        if let (Some(frames), true) = (lp, k_vocab > 0) {
            let n = (frames.len() / k_vocab) as i64;
            if let Some(ev) = &mut self.events {
                ev.push([0, self.pushed, n]);
            }
            self.pushed += n;
        }
        let u = self.tracker.consume_batch(syms, at, lp, k_vocab);
        if let Some(ev) = &mut self.events {
            if u.cursor.is_some() {
                ev.push([1, u.cursor_word as i64, 0]);
            } else if u.state != CharDpState::Tracking {
                ev.push([2, 0, 0]);
            }
        }
        FeedResult::from_update(u, self.tracker.cursor())
    }

    pub fn finish(
        &mut self,
        syms: &[&str],
        at: &[f64],
        lp: Option<&[f32]>,
        k_vocab: usize,
    ) -> FeedResult {
        self.feed(syms, at, lp, k_vocab)
    }
}
