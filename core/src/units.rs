//! Units parsing, expansion, and `UnitLexicon` matching `packages/recite-sdk/src/core/units.ts`.

use std::collections::HashMap;
use std::sync::Mutex;

use crate::corpus::QuranCorpus;

#[derive(Debug, Clone)]
pub struct S8PhoneUnits {
    pub units: Vec<String>,
    pub blank: usize,
}

/// Split `'ا4'` -> `("ا", 4)`, `'ل'` -> `("ل", 1)`.
pub fn parse_unit(u: &str) -> (&str, usize) {
    let bytes = u.as_bytes();
    let mut i = bytes.len();
    while i > 0 && bytes[i - 1].is_ascii_digit() {
        i -= 1;
    }
    if i > 0 && i < bytes.len() {
        if let Ok(k) = u[i..].parse::<usize>() {
            return (&u[..i], k);
        }
    }
    (u, 1)
}

/// Expand `'ا2'` -> `"اا"`.
pub fn expand_unit(u: &str) -> String {
    let (c, k) = parse_unit(u);
    c.repeat(k)
}

pub fn char_units(chars: &str, blank: usize) -> S8PhoneUnits {
    let mut units: Vec<String> = chars.chars().map(|c| c.to_string()).collect();
    let pos = blank.min(units.len());
    units.insert(pos, String::new());
    S8PhoneUnits { units, blank: pos }
}

/// A follower lexicon: the expected unit ids of corpus word `w` (TS `WordUnits`).
pub trait WordUnits {
    fn word(&self, corpus: &QuranCorpus, w: usize) -> Vec<i32>;
}

impl WordUnits for UnitLexicon {
    fn word(&self, corpus: &QuranCorpus, w: usize) -> Vec<i32> {
        UnitLexicon::word(self, corpus, w)
    }
}

pub struct UnitLexicon {
    best: HashMap<String, Vec<usize>>,
    id: HashMap<String, i32>,
    cache: Mutex<HashMap<usize, Vec<Vec<i32>>>>,
}

impl UnitLexicon {
    pub fn new(units: &[String]) -> Self {
        let mut best: HashMap<String, Vec<usize>> = HashMap::new();
        let mut id: HashMap<String, i32> = HashMap::new();
        for (i, u) in units.iter().enumerate() {
            id.insert(u.clone(), i as i32);
            let (c, k) = parse_unit(u);
            let list = best.entry(c.to_string()).or_default();
            list.push(k);
            list.sort_unstable_by(|a, b| b.cmp(a));
        }
        Self {
            best,
            id,
            cache: Mutex::new(HashMap::new()),
        }
    }

    pub fn word(&self, corpus: &QuranCorpus, w: usize) -> Vec<i32> {
        let (first, count) = corpus.ayah_of_word(w);
        let mut guard = self.cache.lock().expect("lexicon lock");
        let ayah_words = guard
            .entry(first)
            .or_insert_with(|| self.build(corpus, first, count));
        ayah_words.get(w - first).cloned().unwrap_or_default()
    }

    fn build(&self, corpus: &QuranCorpus, first: usize, count: usize) -> Vec<Vec<i32>> {
        let mut chars: Vec<char> = Vec::new();
        let mut owner: Vec<usize> = Vec::new();
        for i in 0..count {
            for ch in corpus.word_phonemes(first + i).chars() {
                chars.push(ch);
                owner.push(i);
            }
        }
        let mut out = vec![Vec::new(); count];
        let mut p = 0usize;
        while p < chars.len() {
            let mut q = p;
            while q < chars.len() && chars[q] == chars[p] {
                q += 1;
            }
            let mut left = q - p;
            let ch_str = chars[p].to_string();
            let lens = self.best.get(&ch_str).map(|v| v.as_slice()).unwrap_or(&[]);
            while left > 0 {
                let k = lens.iter().copied().find(|&l| l <= left);
                let Some(k) = k else {
                    p += 1;
                    left -= 1;
                    continue;
                };
                let key = if k == 1 {
                    ch_str.clone()
                } else {
                    format!("{ch_str}{k}")
                };
                if let Some(&uid) = self.id.get(&key) {
                    out[owner[p]].push(uid);
                }
                p += k;
                left -= k;
            }
        }
        out
    }
}
