//! Letter tracking profile (`Naml Letters / Plus`, `Bayān`) matching `packages/recite-sdk/src/tracker/letters.ts`.

use crate::normalize::{cer, normalize_text};

pub const LETTER_NEEDLE_WORDS: usize = 4;
pub const LETTER_NEEDLE_LETTERS: usize = 20;
pub const LETTER_NEEDLE_HISTORY_WORDS: usize = 40;

const BASMALA_WORDS: &[&str] = &["بسم", "الله", "الرحمن", "الرحيم"];

fn split_nonempty(s: &str) -> Vec<&str> {
    s.split(' ').filter(|w| !w.is_empty()).collect()
}

fn close_basmala(ws: &[&str], r: &[&str]) -> bool {
    cer(&r.join(" "), &ws.join(" ")) <= 0.25
}

/// Remove (fuzzy, CER <= 0.25) basmala occurrences from normalised text, including truncated leading ones.
pub fn strip_basmala(text: &str) -> String {
    let w = split_nonempty(text);
    let b = BASMALA_WORDS;
    let mut out: Vec<&str> = Vec::new();
    let mut i = 0usize;
    for n in [3usize, 2usize] {
        if w.len() >= n && close_basmala(&w[..n], &b[b.len() - n..]) {
            i = n;
            break;
        }
    }
    while i < w.len() {
        let matched = [4usize, 3usize]
            .into_iter()
            .find(|&n| i + n <= w.len() && close_basmala(&w[i..i + n], b));
        if let Some(len) = matched {
            i += len;
        } else {
            out.push(w[i]);
            i += 1;
        }
    }
    out.join(" ")
}

fn shortest_tail(text: &str) -> String {
    let w = split_nonempty(text);
    let mut i = w.len();
    let mut letters = 0usize;
    while i > 0 && (w.len() - i < LETTER_NEEDLE_WORDS || letters < LETTER_NEEDLE_LETTERS) {
        i -= 1;
        letters += w[i].chars().count();
    }
    w[i..].join(" ")
}

fn tail_words(s: &str, n: usize) -> String {
    let w: Vec<&str> = s.split_whitespace().collect();
    let start = w.len().saturating_sub(n);
    w[start..].join(" ")
}

#[derive(Debug, Clone)]
pub struct LetterInput {
    pub display: String,
    pub basmala: bool,
    pub needle: String,
}

#[derive(Debug, Clone, Default)]
pub struct LetterNeedle {
    history: String,
    segment_text: String,
    last_segment: isize,
    fresh: bool,
    last_off: f64,
}

impl LetterNeedle {
    pub fn new() -> Self {
        Self {
            history: String::new(),
            segment_text: String::new(),
            last_segment: -1,
            fresh: false,
            last_off: -1.0,
        }
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.segment_text.clear();
        self.last_segment = -1;
        self.fresh = false;
        self.last_off = -1.0;
    }

    pub fn vad_event(&mut self, is_on: bool, at_sec: f64, gap_sec: f64) {
        if !is_on {
            self.last_off = at_sec;
        } else if self.last_off >= 0.0 && at_sec - self.last_off > gap_sec {
            self.fresh = true;
        }
    }

    pub fn segment(&self) -> (usize, &str) {
        (self.last_segment.max(0) as usize, &self.segment_text)
    }

    pub fn take(&mut self, text: &str, segment: usize) -> LetterInput {
        if segment as isize != self.last_segment {
            self.last_segment = segment as isize;
            if self.fresh {
                self.history.clear();
            } else {
                let joined = format!("{} {}", self.history, self.segment_text);
                self.history = tail_words(&joined, LETTER_NEEDLE_HISTORY_WORDS);
            }
            self.fresh = false;
        }
        self.segment_text = text.to_string();
        let joined = format!("{} {}", self.history, text);
        let full = normalize_text(&joined);
        let stripped = strip_basmala(&full);
        let basmala = split_nonempty(&full).len() > split_nonempty(&stripped).len() + 2;
        LetterInput {
            display: joined.trim().to_string(),
            basmala,
            needle: shortest_tail(&stripped),
        }
    }
}

/// The letter engines' word lexicon for the Viterbi follower (TS `letterLexicon.ts` `LetterLexicon`): each corpus word's letters
/// (`lab_text`) as unit ids of the head's single-character tokens. The word marker is folded into the blank by the caller (`fold_sep`).
pub struct LetterLexicon {
    id: std::collections::HashMap<char, i32>,
    cache: std::sync::Mutex<std::collections::HashMap<usize, Vec<i32>>>,
}

impl LetterLexicon {
    pub fn new(units: &[String]) -> Self {
        let mut id = std::collections::HashMap::new();
        for (i, u) in units.iter().enumerate() {
            let mut cs = u.chars();
            if let (Some(c), None) = (cs.next(), cs.next()) {
                id.insert(c, i as i32);
            }
        }
        Self {
            id,
            cache: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }
}

impl crate::units::WordUnits for LetterLexicon {
    fn word(&self, corpus: &crate::corpus::QuranCorpus, w: usize) -> Vec<i32> {
        let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .entry(w)
            .or_insert_with(|| {
                let plain = corpus.plain.get(w).map(String::as_str).unwrap_or("");
                crate::normalize::lab_text(plain)
                    .chars()
                    .filter_map(|ch| self.id.get(&ch).copied())
                    .collect()
            })
            .clone()
    }
}

/// One frame of the letter head with the word marker folded into the blank (TS `foldSep`): blank' = log(e^blank + e^sep).
pub fn fold_sep(lp: &[f32], blank: usize, sep: usize, out: &mut Vec<f32>) {
    out.clear();
    out.extend_from_slice(lp);
    let (a, b) = (lp[blank] as f64, lp[sep] as f64);
    let m = if a > b { a } else { b };
    out[blank] = (m + ((a - m).exp() + (b - m).exp()).ln()) as f32;
}
