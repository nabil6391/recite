//! CharDp semi-global alignment, k-gram index, and tracker matching `packages/recite-sdk/src/tracker/charDpTracker.ts`.

use std::collections::{HashMap, HashSet};

use crate::corpus::QuranCorpus;
use crate::normalize::normalize_text;

const MATCH: i32 = 2;
const MISMATCH: i32 = -1;
const GAP: i32 = 1;

const K: usize = 4;
const TABLE_BITS: usize = 18;
const BAND: usize = 16;
const BAND_SHIFT: usize = 4;
const INDEXED_MIN_CHARS: usize = 32;
const SEARCH_CANDIDATES: usize = 24;

pub const PH_ISTIADHA: &str = "ءَعُۥۥذُبِللَااهِمِنَششَييطَاانِررَجِۦۦم";
pub const PH_BASMALA: &str = "بِسمِللَااهِررَحمَاانِررَحِۦۦۦۦم";

pub const PRAYER_PHRASES_PHONEMES: &[&str] = &[
    "ءَللَااهُءَكبَر",
    "سَمِعَللَااهُلِمَنحَمِدَه",
    "رَببَنَاوَلَكَلحَمد",
    "رَببَنَالَكَلحَمد",
    "سُبحَاانَرَببِيَلعَظِۦۦۦۦم",
    "سُبحَاانَرَببِيَلءَعلَاا",
    "ءَسسَلَاامُعَلَيكُموَرَحمَتُللَااه",
];

pub const PRAYER_PHRASES_LETTERS: &[&str] = &[
    "الله اكبر",
    "سمع الله لمن حمده",
    "ربنا ولك الحمد",
    "ربنا لك الحمد",
    "سبحان ربي العظيم",
    "سبحان ربي الاعلى",
    "السلام عليكم ورحمة الله",
];

#[inline]
pub fn fold_confusion_char(c: char) -> char {
    match c {
        'ف' | 'ث' => 'ف',
        'ض' | 'د' | 'ذ' => 'ض',
        'ص' | 'س' | 'ش' => 'ص',
        'ح' | 'ه' | 'خ' => 'ح',
        'ع' | 'غ' => 'ع',
        'ز' | 'ر' => 'ز',
        'ق' | 'ك' => 'ق',
        'ا' | 'أ' | 'إ' | 'آ' => 'ا',
        _ => c,
    }
}

pub fn fold_confusions(s: &str) -> String {
    s.chars().map(fold_confusion_char).collect()
}

pub fn normalize_letter_stream(s: &str) -> Vec<u16> {
    normalize_text(s)
        .chars()
        .filter(|&c| c != ' ')
        .map(|c| fold_confusion_char(c) as u16)
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceModeKind {
    Phonemes,
    Letters,
}

pub const COMMON_WORDS: &[&str] = &[
    "بسم",
    "الله",
    "والله",
    "بالله",
    "لله",
    "تالله",
    "الرحمن",
    "الرحيم",
    "أعوذ",
];

#[derive(Debug, Clone, Copy)]
pub struct ChardpConfig {
    pub ahead_words: usize,
    pub back_words: usize,
    pub spill_words: usize,
    pub accept_score: f64,
    pub search_score: f64,
    pub clear_margin: f64,
    pub strong_score: f64,
    pub entry_page_score: f64,
    pub min_words: f64,
    pub short_words: f64,
    pub search_words: f64,
    pub large_jump_words: usize,
    pub misses_to_widen: usize,
    pub misses_to_search: usize,
    pub confirmations: usize,
    pub back_penalty: i32,
    pub forward_slack_words: f64,
    pub forward_penalty: i32,
    pub ayah_start_words: f64,
    pub ayah_start_score: f64,
    pub recheck_words: f64,
    pub recheck_misses: usize,
    pub ayah_start_eager: bool,
    pub ayah_start_tentative: bool,
    pub common_openings: i32,
    pub common_words: i32,
    pub eager_words: f64,
    pub eager_min_words: f64,
    pub eager_score: f64,
    pub eager_margin: f64,
    /// Following an imam in prayer (the app's Prayer view; off elsewhere): Al-Fatiha is expected at every rak'ah, so the last
    /// `prayer_tail_words` heard are checked against it with `prayer_fatiha_score` (well below a normal large jump's) and the cursor goes
    /// there, remembering where the imam was in the surah; once Al-Fatiha is done the tracker searches, the remembered place first
    /// (`prayer_resume_words` from it, `prayer_resume_score`), then the whole Quran.
    pub prayer: bool,
    pub prayer_tail_words: f64,
    pub prayer_fatiha_score: f64,
    pub prayer_resume_score: f64,
    pub prayer_resume_words: usize,
}

impl Default for ChardpConfig {
    fn default() -> Self {
        Self {
            ahead_words: 40,
            back_words: 15,
            spill_words: 10,
            accept_score: 0.4,
            search_score: 0.6,
            clear_margin: 0.1,
            strong_score: 0.8,
            entry_page_score: 0.55,
            min_words: 1.5,
            short_words: 2.0,
            search_words: 3.5,
            large_jump_words: 12,
            misses_to_widen: 3,
            misses_to_search: 6,
            confirmations: 2,
            back_penalty: 6,
            forward_slack_words: 3.0,
            forward_penalty: 10,
            ayah_start_words: 1.5,
            ayah_start_score: 0.75,
            recheck_words: 15.0,
            recheck_misses: 1,
            ayah_start_eager: true,
            ayah_start_tentative: true,
            common_openings: 0,
            common_words: 0,
            eager_words: 2.5,
            eager_min_words: 1.0,
            eager_score: 0.75,
            eager_margin: 0.0,
            prayer: false,
            prayer_tail_words: 3.0,
            prayer_fatiha_score: 0.6,
            prayer_resume_score: 0.45,
            prayer_resume_words: 40,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CharDpState {
    Tracking,
    Searching,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HitVia {
    Local,
    Expanded,
    Search,
}

#[derive(Debug, Clone, Copy)]
pub struct CharDpHit {
    pub word: usize,
    pub confidence: f64,
    pub via: HitVia,
}

#[inline]
pub fn to_u16(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

/// The phoneme space's normaliser: the Arabic block only, the consonant confusion groups folded (fold_confusion_char; harakat kept), as
/// the letter space and the TypeScript phonemeSpace (2026-12-10: subset40 27 -> 28 passed). Tracker only: the tajweed analysis reads the
/// frames, never this stream.
#[inline]
pub fn keep_arabic_block(s: &str) -> Vec<u16> {
    s.chars()
        .filter(|&c| ('\u{0600}'..='\u{06FF}').contains(&c))
        .map(|c| fold_confusion_char(c) as u16)
        .collect()
}

pub fn sg_align_u16(q: &[u16], r: &[u16]) -> (f64, isize) {
    let n = q.len();
    let m = r.len();
    if n == 0 || m == 0 {
        return (if q == r { 1.0 } else { 0.0 }, -1);
    }
    let mut prev = vec![0i32; m + 1];
    let mut cur = vec![0i32; m + 1];
    let mut best = i32::MIN;
    let mut best_ref = -1isize;

    for i in 1..=n {
        cur[0] = 0;
        let qc = q[i - 1];
        let mut left = 0i32;
        for j in 1..=m {
            let mut v = prev[j - 1] + if qc == r[j - 1] { MATCH } else { MISMATCH };
            let up = prev[j] - GAP;
            if up > v {
                v = up;
            }
            if left - GAP > v {
                v = left - GAP;
            }
            cur[j] = v;
            left = v;
        }
        if i == n {
            for j in 1..=m {
                if cur[j] > best {
                    best = cur[j];
                    best_ref = (j - 1) as isize;
                }
            }
        } else if cur[m] > best {
            best = cur[m];
            best_ref = (m - 1) as isize;
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let sim = (best as f64 / (MATCH * n as i32) as f64).clamp(0.0, 1.0);
    (sim, best_ref)
}

pub fn tail_from_start_u16(
    needle: &[u16],
    r: &[u16],
    from: usize,
    to: usize,
    min_len: usize,
) -> Option<(usize, f64)> {
    let n = needle.len();
    let m = to.saturating_sub(from);
    if n < min_len || m == 0 {
        return None;
    }
    let mut prev = vec![0i32; m + 1];
    let mut cur = vec![0i32; m + 1];
    let mut best: Option<(usize, f64)> = None;
    for i in 1..=n {
        let qc = needle[n - i];
        cur[0] = -(i as i32) * GAP;
        for j in 1..=m {
            let mut v = prev[j - 1] + if qc == r[to - j] { MATCH } else { MISMATCH };
            let up = prev[j] - GAP;
            let left = cur[j - 1] - GAP;
            if up > v {
                v = up;
            }
            if left > v {
                v = left;
            }
            cur[j] = v;
        }
        if i >= min_len {
            let score = (cur[m] as f64 / (MATCH * i as i32) as f64).clamp(0.0, 1.0);
            if best.is_none_or(|b| score >= b.1) {
                best = Some((i, score));
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    best
}

struct KgramIndex {
    start: Vec<i32>,
    pos: Vec<i32>,
    votes: Vec<i32>,
    touched: Vec<i32>,
}

#[inline]
fn kgram(s: &[u16], i: usize) -> usize {
    let mut h: u32 = 0;
    for k in 0..K {
        h = (h ^ (s[i + k] as u32)).wrapping_mul(0x9e3779b1);
    }
    (h >> (32 - TABLE_BITS)) as usize
}

impl KgramIndex {
    fn new(stream: &[u16]) -> Self {
        let n = stream.len().saturating_sub(K - 1);
        let mut hashes = vec![0usize; n];
        let mut count = vec![0i32; (1 << TABLE_BITS) + 1];
        for i in 0..n {
            let h = kgram(stream, i);
            hashes[i] = h;
            count[h + 1] += 1;
        }
        for h in 0..(1 << TABLE_BITS) {
            count[h + 1] += count[h];
        }
        let start = count.clone();
        let mut pos = vec![0i32; n];
        for i in 0..n {
            let h = hashes[i];
            pos[count[h] as usize] = i as i32;
            count[h] += 1;
        }
        let bands = (stream.len() + BAND - 1) / BAND + 2;
        Self {
            start,
            pos,
            votes: vec![0i32; bands],
            touched: vec![0i32; bands],
        }
    }

    fn search_candidates(&mut self, needle: &[u16], min_votes: i32) -> Vec<usize> {
        let bands = self.votes.len() as i32;
        let mut nt = 0usize;
        if needle.len() >= K {
            for q in 0..=needle.len() - K {
                let h = kgram(needle, q);
                let s = self.start[h] as usize;
                let e = self.start[h + 1] as usize;
                for &p in &self.pos[s..e] {
                    let b = ((p - q as i32) >> BAND_SHIFT) + 1;
                    if b < 0 || b >= bands {
                        continue;
                    }
                    let bu = b as usize;
                    if self.votes[bu] == 0 {
                        self.touched[nt] = b;
                        nt += 1;
                    }
                    self.votes[bu] += 1;
                }
            }
        }
        let res = pick_bands(&self.votes, &self.touched[..nt], bands as usize, needle.len(), min_votes);
        for &b in &self.touched[..nt] {
            self.votes[b as usize] = 0;
        }
        res
    }
}

impl KgramIndex {
    /// How many places in the stream the needle's k-grams line up with, `frac` of them or more (the "N found" while searching; owner
    /// 2026-12-10: "89 found", then "2 found" as the reciter goes on). Each diagonal's votes are summed over two neighbouring bands, and
    /// runs of qualifying bands count once.
    fn count_matches(&mut self, needle: &[u16], frac: f64) -> usize {
        if needle.len() < K + 2 {
            return 0;
        }
        let bands = self.votes.len() as i32;
        let mut nt = 0usize;
        for q in 0..=needle.len() - K {
            let h = kgram(needle, q);
            let (s, e) = (self.start[h] as usize, self.start[h + 1] as usize);
            for &p in &self.pos[s..e] {
                let b = ((p - q as i32) >> BAND_SHIFT) + 1;
                if b < 0 || b >= bands {
                    continue;
                }
                if self.votes[b as usize] == 0 {
                    self.touched[nt] = b;
                    nt += 1;
                }
                self.votes[b as usize] += 1;
            }
        }
        let need = ((needle.len() - K + 1) as f64 * frac).ceil() as i32;
        let mut good: Vec<i32> = self.touched[..nt]
            .iter()
            .copied()
            .filter(|&b| self.votes[b as usize] + if b + 1 < bands { self.votes[(b + 1) as usize] } else { 0 } >= need)
            .collect();
        for &b in &self.touched[..nt] {
            self.votes[b as usize] = 0;
        }
        good.sort_unstable();
        let mut n = 0;
        let mut last = i32::MIN / 2;
        for b in good {
            if b > last + 2 {
                n += 1;
            }
            last = b;
        }
        n
    }
}

fn pick_bands(
    votes: &[i32],
    touched: &[i32],
    bands: usize,
    needle_len: usize,
    min_votes: i32,
) -> Vec<usize> {
    let nt = touched.len();
    let mut sup = vec![0i32; nt];
    let mut max_sup = 0i32;
    for (t, &b_i) in touched.iter().enumerate() {
        let b = b_i as usize;
        let v = votes[b]
            + if b > 0 { votes[b - 1] } else { 0 }
            + if b + 1 < bands { votes[b + 1] } else { 0 };
        sup[t] = v;
        if v > max_sup {
            max_sup = v;
        }
    }
    if max_sup < min_votes {
        return Vec::new();
    }
    let mut first = vec![0usize; (max_sup + 2) as usize];
    for &s in &sup {
        if s >= min_votes {
            first[(max_sup - s + 1) as usize] += 1;
        }
    }
    for v in 1..=(max_sup + 1) as usize {
        first[v] += first[v - 1];
    }
    let mut order = vec![0i32; first[(max_sup - min_votes + 1) as usize]];
    for (t, &s) in sup.iter().enumerate() {
        if s >= min_votes {
            let idx = (max_sup - s) as usize;
            order[first[idx]] = touched[t];
            first[idx] += 1;
        }
    }
    let span = ((needle_len + BAND - 1) / BAND + 1) as i32;
    let mut out = Vec::new();
    let mut picked: Vec<i32> = Vec::new();
    for b in order {
        if out.len() >= SEARCH_CANDIDATES {
            break;
        }
        if picked.iter().any(|&p| (p - b).abs() <= span) {
            continue;
        }
        picked.push(b);
        out.push(((b - 1).max(0) as usize) * BAND);
    }
    out
}

pub struct CharSpace {
    pub mode: SpaceModeKind,
    pub stream: Vec<u16>,
    pub word_start: Vec<usize>,
    pub char_to_word: Vec<usize>,
    pub surah_of: Vec<i32>,
    pub surah_end: Vec<usize>,
    pub basmala: Vec<u16>,
    pub istiadha: Vec<u16>,
    pub istiadha_core: Vec<u16>,
    pub prayer: Vec<Vec<u16>>,
    pub chars_per_word: f64,
    pub ayah_starts: Vec<usize>,
    pub openings: Vec<i32>,
    pub occurrences: Vec<i32>,
    pub listed: Vec<u8>,
    pub word_count: usize,
    kgram: KgramIndex,
    /// The web build's SIMD scans of the stream (crate::sgscan; None: the scalar loops).
    #[cfg(recite_simd)]
    sg: Option<crate::sgscan::SgScan>,
}

impl CharSpace {
    pub fn phoneme_space(corpus: &QuranCorpus) -> Self {
        let wc = corpus.word_count;
        let mut word_start = Vec::with_capacity(wc + 1);
        let mut stream = Vec::with_capacity(corpus.text.len());
        let mut off = 0usize;
        for w in 0..wc {
            word_start.push(off);
            let ph = keep_arabic_block(corpus.word_phonemes(w));
            off += ph.len();
            stream.extend_from_slice(&ph);
        }
        word_start.push(off);
        let chars_per_word = off as f64 / (wc.max(1) as f64);
        let mut char_to_word = vec![0usize; off];
        for i in 0..wc {
            for slot in &mut char_to_word[word_start[i]..word_start[i + 1]] {
                *slot = i;
            }
        }

        let mut ayah_starts = Vec::new();
        for i in 0..wc {
            if i == 0
                || corpus.word_surah[i] != corpus.word_surah[i - 1]
                || corpus.word_ayah[i] != corpus.word_ayah[i - 1]
            {
                ayah_starts.push(i);
            }
        }

        let keys: Vec<String> = corpus.plain.iter().map(|w| normalize_text(w)).collect();
        let mut open_map: HashMap<&str, i32> = HashMap::new();
        let mut all_map: HashMap<&str, i32> = HashMap::new();
        for &w in &ayah_starts {
            *open_map.entry(keys[w].as_str()).or_insert(0) += 1;
        }
        for k in &keys {
            *all_map.entry(k.as_str()).or_insert(0) += 1;
        }
        let common_set: HashSet<String> = COMMON_WORDS.iter().map(|w| normalize_text(w)).collect();
        let mut openings = vec![0i32; wc];
        let mut occurrences = vec![0i32; wc];
        let mut listed = vec![0u8; wc];
        for i in 0..wc {
            openings[i] = *open_map.get(keys[i].as_str()).unwrap_or(&0);
            occurrences[i] = *all_map.get(keys[i].as_str()).unwrap_or(&0);
            listed[i] = u8::from(common_set.contains(&keys[i]));
        }

        let mut surah_end = vec![wc; wc];
        let mut end = wc;
        for i in (0..wc).rev() {
            if i + 1 < wc && corpus.word_surah[i] != corpus.word_surah[i + 1] {
                end = i + 1;
            }
            surah_end[i] = end;
        }

        let mut core = String::new();
        if corpus.has_ayah(16, 98) {
            let f = corpus.ayah_first_word(16, 98);
            let n = corpus.ayah_word_count(16, 98);
            for i in f + n.saturating_sub(4)..f + n {
                core.push_str(corpus.word_phonemes(i));
            }
        }
        let istiadha_str = if !core.is_empty() {
            let idx = PH_ISTIADHA.find("بِ").unwrap_or(0);
            format!("{}{}", &PH_ISTIADHA[..idx], core)
        } else {
            PH_ISTIADHA.to_string()
        };

        let kgram = KgramIndex::new(&stream);
        #[cfg(recite_simd)]
        let sg = crate::sgscan::SgScan::new(&stream, &char_to_word);

        Self {
            mode: SpaceModeKind::Phonemes,
            stream,
            word_start,
            char_to_word,
            surah_of: corpus.word_surah.clone(),
            surah_end,
            basmala: keep_arabic_block(PH_BASMALA),
            istiadha: keep_arabic_block(&istiadha_str),
            istiadha_core: keep_arabic_block(&core),
            prayer: PRAYER_PHRASES_PHONEMES
                .iter()
                .map(|p| keep_arabic_block(p))
                .filter(|p| p.len() >= 5)
                .collect(),
            chars_per_word,
            ayah_starts,
            openings,
            occurrences,
            listed,
            word_count: wc,
            kgram,
            #[cfg(recite_simd)]
            sg,
        }
    }

    pub fn letter_space(corpus: &QuranCorpus) -> Self {
        let wc = corpus.word_count;
        let mut word_start = Vec::with_capacity(wc + 1);
        let mut stream = Vec::with_capacity(350_000);
        let mut off = 0usize;
        for w in 0..wc {
            word_start.push(off);
            let lw = normalize_letter_stream(&corpus.plain[w]);
            off += lw.len();
            stream.extend_from_slice(&lw);
        }
        word_start.push(off);
        let chars_per_word = off as f64 / (wc.max(1) as f64);
        let mut char_to_word = vec![0usize; off];
        for i in 0..wc {
            for slot in &mut char_to_word[word_start[i]..word_start[i + 1]] {
                *slot = i;
            }
        }

        let mut ayah_starts = Vec::new();
        for i in 0..wc {
            if i == 0
                || corpus.word_surah[i] != corpus.word_surah[i - 1]
                || corpus.word_ayah[i] != corpus.word_ayah[i - 1]
            {
                ayah_starts.push(i);
            }
        }

        let keys: Vec<String> = corpus.plain.iter().map(|w| normalize_text(w)).collect();
        let mut open_map: HashMap<&str, i32> = HashMap::new();
        let mut all_map: HashMap<&str, i32> = HashMap::new();
        for &w in &ayah_starts {
            *open_map.entry(keys[w].as_str()).or_insert(0) += 1;
        }
        for k in &keys {
            *all_map.entry(k.as_str()).or_insert(0) += 1;
        }
        let common_set: HashSet<String> = COMMON_WORDS.iter().map(|w| normalize_text(w)).collect();
        let mut openings = vec![0i32; wc];
        let mut occurrences = vec![0i32; wc];
        let mut listed = vec![0u8; wc];
        for i in 0..wc {
            openings[i] = *open_map.get(keys[i].as_str()).unwrap_or(&0);
            occurrences[i] = *all_map.get(keys[i].as_str()).unwrap_or(&0);
            listed[i] = u8::from(common_set.contains(&keys[i]));
        }

        let mut surah_end = vec![wc; wc];
        let mut end = wc;
        for i in (0..wc).rev() {
            if i + 1 < wc && corpus.word_surah[i] != corpus.word_surah[i + 1] {
                end = i + 1;
            }
            surah_end[i] = end;
        }

        let kgram = KgramIndex::new(&stream);
        #[cfg(recite_simd)]
        let sg = crate::sgscan::SgScan::new(&stream, &char_to_word);

        Self {
            mode: SpaceModeKind::Letters,
            stream,
            word_start,
            char_to_word,
            surah_of: corpus.word_surah.clone(),
            surah_end,
            basmala: normalize_letter_stream("بسم الله الرحمن الرحيم"),
            istiadha: normalize_letter_stream("أعوذ بالله من الشيطان الرجيم"),
            istiadha_core: normalize_letter_stream("بالله من الشيطان الرجيم"),
            prayer: PRAYER_PHRASES_LETTERS
                .iter()
                .map(|p| normalize_letter_stream(p))
                .filter(|p| p.len() >= 5)
                .collect(),
            chars_per_word,
            ayah_starts,
            openings,
            occurrences,
            listed,
            word_count: wc,
            kgram,
            #[cfg(recite_simd)]
            sg,
        }
    }

    pub fn normalize(&self, s: &str) -> Vec<u16> {
        match self.mode {
            SpaceModeKind::Phonemes => keep_arabic_block(s),
            SpaceModeKind::Letters => normalize_letter_stream(s),
        }
    }
}

pub struct CharDpTracker {
    pub space: CharSpace,
    pub cfg: ChardpConfig,
    pub anchor: usize,
    misses: usize,
    page: Option<(usize, usize)>,
    around: Option<(usize, usize)>,
    surah_starts: Vec<usize>,
    page_has_basmala: bool,
    preplaced: bool,
    basmala_heard: bool,
    /// The open page's one surah opening, highlighted after a basmala until words after it are heard (on_basmala).
    basmala_hint: Option<usize>,
    /// While finding the place: how many places in the Quran fit what was heard (0 = not counted / locked).
    found: usize,
    state: CharDpState,
    candidate: Option<usize>,
    confirmations: usize,
    candidate_tail: Vec<u16>,
    candidate_heard: usize,
    entry: bool,
    last_needle: Vec<u16>,
    heard: usize,
    settled: usize,
    since_lock: isize,
    tentative: Option<(usize, usize)>,
    /// Prayer: where the imam was in the surah when Al-Fatiha began (the place to resume after it).
    resume: Option<usize>,
    /// The newest heard text looks like a prayer phrase (a garbled takbir etc. that remove_prayer's 0.72 missed): no crossing into the next
    /// ayah on it (rule 3, owner 2026-12-10: at the rukū' the takbir pulled the cursor onto the next ayah's first words).
    prayerish: bool,
    last_added: usize,
    search_enabled: bool,
}

impl CharDpTracker {
    pub fn new(space: CharSpace, cfg: ChardpConfig) -> Self {
        Self::new_with_opts(space, cfg, true)
    }

    pub fn new_with_opts(space: CharSpace, cfg: ChardpConfig, search_enabled: bool) -> Self {
        let mut surah_starts = Vec::new();
        for w in 0..space.surah_of.len() {
            if w == 0 || space.surah_of[w] != space.surah_of[w - 1] {
                surah_starts.push(if space.surah_of[w] == 1 { w + 4 } else { w });
            }
        }
        Self {
            space,
            cfg,
            anchor: 0,
            misses: 0,
            page: None,
            around: None,
            surah_starts,
            page_has_basmala: false,
            preplaced: false,
            basmala_heard: false,
            basmala_hint: None,
            found: 0,
            state: CharDpState::Tracking,
            candidate: None,
            confirmations: 0,
            candidate_tail: Vec::new(),
            candidate_heard: 0,
            entry: true,
            last_needle: Vec::new(),
            heard: 0,
            settled: 0,
            since_lock: -1,
            tentative: None,
            resume: None,
            prayerish: false,
            last_added: 0,
            search_enabled,
        }
    }

    pub fn state(&self) -> CharDpState {
        self.state
    }

    pub fn tentative(&self) -> Option<(usize, usize)> {
        self.tentative
    }

    /// While finding the place (before the first lock, or searching): how many places fit what was heard; 0 once locked.
    pub fn found(&self) -> usize {
        self.found
    }

    /// The ayah's first word for a corpus word.
    fn ayah_start_of(&self, w: usize) -> usize {
        let i = self.space.ayah_starts.partition_point(|&s| s <= w);
        if i == 0 { 0 } else { self.space.ayah_starts[i - 1] }
    }

    pub fn set_page(&mut self, first: usize, last: usize, around: Option<(usize, usize)>) {
        self.page = Some((first, last));
        self.around = around;
        self.tentative = None;
        self.preplaced = false;
        self.basmala_heard = false;
        self.basmala_hint = None;
        let c0 = self.space.word_start[first];
        let c1 = self.space.word_start[(last + 1).min(self.space.word_count)];
        self.page_has_basmala = sg_align_u16(&self.space.basmala, &self.space.stream[c0..c1]).0 >= 0.85;
    }

    pub fn set_anchor(&mut self, word: usize) {
        if word >= self.space.word_count {
            return;
        }
        self.anchor = word;
        self.heard = 0;
        self.settled = 0;
        self.misses = 0;
        self.resume = None;
        self.state = CharDpState::Tracking;
    }

    /// Following an imam in prayer on / off (ChardpConfig::prayer; the app's Prayer view). Forgets the place to resume.
    pub fn set_prayer(&mut self, on: bool) {
        self.cfg.prayer = on;
        self.resume = None;
    }

    pub fn set_search_mode(&mut self, enabled: bool) {
        self.entry = true;
        self.preplaced = false;
        self.basmala_heard = false;
        self.basmala_hint = None;
        self.candidate = None;
        self.confirmations = 0;
        self.since_lock = -1;
        self.tentative = None;
        if enabled {
            self.misses = 0;
        }
        self.state = if enabled {
            CharDpState::Searching
        } else {
            CharDpState::Tracking
        };
    }

    fn ch(&self, words: f64) -> usize {
        (words * self.space.chars_per_word).round() as usize
    }

    pub fn on_transcript(&mut self, transcript: &str) -> Option<CharDpHit> {
        if self.state == CharDpState::Searching {
            self.tentative = None;
        }
        let hit = self.read(transcript);
        if !self.entry || hit.is_some() {
            self.tentative = None;
            self.found = 0;
        }
        hit
    }

    fn read(&mut self, transcript: &str) -> Option<CharDpHit> {
        let eager = self.cfg.ayah_start_eager && self.entry && self.state == CharDpState::Tracking;
        let tentative = self.cfg.ayah_start_tentative && self.entry && self.state == CharDpState::Tracking;
        if tentative {
            self.tentative = None;
        }
        let trimmed_len = transcript.trim().encode_utf16().count();
        if trimmed_len < self.ch(if eager || tentative { 1.0 } else { self.cfg.min_words }) {
            return None;
        }
        let norm = self.space.normalize(transcript);
        if self.is_basmala(&norm) {
            self.basmala_heard = true;
            if let Some(hit) = self.on_basmala() {
                return Some(hit);
            }
        }
        self.prayerish = self.ends_like_prayer(&norm);
        let raw = self.remove_prayer(&norm);
        if self.could_be_istiadha(&raw) {
            return None;
        }
        let needle = self.strip_special_phrases(&raw);
        let window = self.ch(self.cfg.eager_words.max(self.cfg.eager_min_words + 1.0));
        if tentative && needle.len() >= self.ch(1.0) && needle.len() < window {
            if let Some(o) = self.ayah_start_on_page(&needle, 1) {
                self.tentative = Some((o.0, o.1));
            }
        }
        // the basmala's highlight stays until the words after it are heard (then they decide)
        if tentative && needle.len() < self.ch(1.0) {
            if let Some(w) = self.basmala_hint {
                self.tentative = Some((w, w));
            }
        }
        if self.entry || self.state == CharDpState::Searching {
            self.found = if needle.len() >= self.ch(1.0) { self.space.kgram.count_matches(&needle, 0.8) } else { 0 };
        }
        let short = needle.len() < self.ch(self.cfg.min_words);
        if short && !eager {
            return None;
        }
        // a basmala then the highlighted surah's own opening: lock there at once (the evidence the old preplacement assumed)
        if eager && needle.len() >= self.ch(1.0) {
            if let Some(w) = self.basmala_hint {
                let to = (w + 4).min(self.space.surah_end[w]);
                if let Some((hw, hs)) = self.align(&needle, w, to) {
                    if hs >= self.cfg.eager_score {
                        self.basmala_hint = None;
                        return Some(self.commit(hw, hs));
                    }
                }
            }
        }
        let early = eager && needle.len() < window;
        if self.entry && !self.page_has_basmala && self.could_be_opening(&needle) {
            return None;
        }
        let added = appended(&self.last_needle, &needle);
        self.last_added = added;
        self.heard += added;
        self.settled = if self.entry { 0 } else { self.settled + added };
        if !self.entry && self.since_lock >= 0 {
            self.since_lock = self.since_lock.saturating_add(added as isize);
        }
        self.last_needle = needle.clone();

        if early {
            if let Some(o) = self.ayah_start_on_page(&needle, 2) {
                self.anchor = o.0;
                return Some(CharDpHit {
                    word: o.0,
                    confidence: o.2,
                    via: HitVia::Search,
                });
            }
        }
        if short {
            return None;
        }
        if self.cfg.prayer {
            if let Some(hit) = self.prayer_step(&needle) {
                return Some(hit);
            }
        }
        if self.state == CharDpState::Tracking {
            self.track(&needle)
        } else {
            self.search(&needle, self.entry)
        }
    }

    fn track(&mut self, needle: &[u16]) -> Option<CharDpHit> {
        let words = (self.heard as f64 / self.space.chars_per_word).floor() as usize;
        let local = self.page.and_then(|(p0, p1)| {
            let end = (p1 + 1 + self.cfg.spill_words)
                .min(self.space.surah_end[p1])
                .min(self.space.word_count);
            self.align(needle, p0, end)
        });
        let likely = if self.entry {
            self.likely_start(needle)
        } else {
            None
        };
        let opening = if self.entry {
            self.ayah_start_on_page(needle, 0)
        } else {
            None
        };
        if let Some((ow, _os, oscore)) = opening {
            let likely_blocks = likely
                .as_ref()
                .is_some_and(|l| !l.2 && l.1 >= oscore - self.cfg.clear_margin);
            if !likely_blocks {
                return Some(self.commit(ow, oscore));
            }
        }
        if let Some((lw, lscore, ambig)) = likely {
            if ambig {
                if local.is_none_or(|loc| loc.1 < self.cfg.strong_score - self.cfg.clear_margin) {
                    if self.tentative.is_none() {
                        self.tentative = Some((lw, self.ayah_start_of(lw)));
                    }
                    return None;
                }
            } else if local.is_none_or(|loc| lscore > loc.1) {
                return Some(self.commit(lw, lscore));
            }
        }
        let local_ok = local
            .is_some_and(|loc| self.accepted(loc, words) && !(self.entry && loc.1 < self.cfg.entry_page_score));
        if local_ok {
            let loc = local.unwrap();
            if self.holds_at_ayah_end(loc.0, needle) {
                return None;
            }
            return Some(self.hit(loc.0, loc.1, HitVia::Local));
        }
        self.misses += 1;
        if self.misses >= self.cfg.misses_to_widen || self.page.is_none() {
            let from = self.anchor.saturating_sub(self.cfg.back_words);
            let mut to = (self.anchor + self.cfg.ahead_words).min(self.space.word_count - 1) + 1;
            // prayer, in Al-Fatiha with a place to resume: what follows it is that place (prayer_step) or a search, not Al-Baqarah
            if self.cfg.prayer && self.resume.is_some() && self.space.surah_of[self.anchor] == 1 {
                to = to.min(self.space.surah_end[0]);
            }
            if let Some(wide) = self.align(needle, from, to) {
                if self.accepted(wide, words) && !self.holds_at_ayah_end(wide.0, needle) {
                    return Some(self.hit(wide.0, wide.1, HitVia::Expanded));
                }
            }
        }
        let rechecking = !self.entry
            && self.cfg.recheck_words > 0.0
            && self.since_lock >= 0
            && (self.since_lock as usize) < self.ch(self.cfg.recheck_words);
        let need_misses = if self.entry {
            self.cfg.misses_to_widen.saturating_sub(1)
        } else {
            self.cfg.recheck_misses
        };
        if self.search_enabled && (self.entry || rechecking) && self.misses >= need_misses {
            if let Some(found) = self.search(needle, true) {
                if rechecking {
                    self.since_lock = isize::MAX / 2;
                }
                return Some(found);
            }
        }
        if self.entry {
            return None;
        }
        if self.search_enabled && self.misses >= self.cfg.misses_to_search {
            self.set_search_mode(true);
            self.entry = false;
        }
        None
    }

    fn search(&mut self, needle: &[u16], early: bool) -> Option<CharDpHit> {
        let full = self.ch(self.cfg.search_words);
        if needle.len() < if early { self.ch(self.cfg.short_words) } else { full } {
            return None;
        }
        let slice_start = needle.len().saturating_sub(3 * full);
        let found = self.search_corpus(&needle[slice_start..])?;
        let margin = found.1 - found.2;
        if found.1 >= self.cfg.search_score && self.tentative.is_none() {
            // a good match not yet clear of the others (or not yet confirmed): highlighted while the reciter goes on (owner 2026-12-10)
            self.tentative = Some((found.0, self.ayah_start_of(found.0)));
        }
        if found.1 < self.cfg.search_score || margin < self.cfg.clear_margin {
            return None;
        }
        let idx = found.0;
        if early {
            if needle.len() >= full {
                return Some(self.commit(idx, found.1));
            }
            if found.1 >= self.cfg.strong_score && margin >= 2.0 * self.cfg.clear_margin {
                return Some(self.commit(idx, found.1));
            }
        }
        if needle.len() < full {
            return None;
        }
        let tail = &needle[needle.len().saturating_sub(6)..];
        if let Some(cand) = self.candidate {
            if idx.abs_diff(cand) <= self.cfg.back_words {
                if tail == self.candidate_tail.as_slice()
                    || self.heard.saturating_sub(self.candidate_heard) < self.ch(self.cfg.min_words)
                {
                    return None;
                }
                self.confirmations += 1;
                self.candidate_tail = tail.to_vec();
                self.candidate_heard = self.heard;
            } else {
                self.candidate = Some(idx);
                self.candidate_tail = tail.to_vec();
                self.candidate_heard = self.heard;
                self.confirmations = 1;
                return None;
            }
        } else {
            self.candidate = Some(idx);
            self.candidate_tail = tail.to_vec();
            self.candidate_heard = self.heard;
            self.confirmations = 1;
            return None;
        }
        if self.confirmations < self.cfg.confirmations {
            return None;
        }
        Some(self.commit(idx, found.1))
    }

    fn likely_start(&mut self, needle: &[u16]) -> Option<(usize, f64, bool)> {
        let mut neighbour: Option<(usize, f64)> = None;
        if let (Some(around), Some(page)) = (self.around, self.page) {
            if needle.len() >= self.ch(self.cfg.short_words) {
                if let Some(r) = self.align(needle, around.0, around.1 + 1) {
                    if r.1 >= self.cfg.strong_score && (r.0 < page.0 || r.0 > page.1) {
                        neighbour = Some(r);
                    }
                }
            }
        }
        let opening = self.opening_start(needle);
        if let (Some(n), Some(o)) = (neighbour, opening) {
            if o.1 > n.1 || (self.basmala_heard && o.1 >= n.1) {
                return Some(o);
            }
        }
        neighbour.map(|n| (n.0, n.1, false)).or(opening)
    }

    fn opening_start(&self, needle: &[u16]) -> Option<(usize, f64, bool)> {
        if needle.len() < self.ch(self.cfg.short_words) {
            return None;
        }
        let span = ((needle.len() + 2) / 3).max(6);
        let mut best: Option<(usize, f64)> = None;
        let mut second = 0.0f64;
        for &w in &self.surah_starts {
            if let Some(r) = self.align(needle, w, (w + span).min(self.space.word_count)) {
                if best.is_none_or(|b| r.1 > b.1) {
                    if let Some(b) = best {
                        second = second.max(b.1);
                    }
                    best = Some(r);
                } else {
                    second = second.max(r.1);
                }
            }
        }
        best.and_then(|b| {
            if b.1 >= self.cfg.strong_score {
                let ambig = b.1 - second < 2.0 * self.cfg.clear_margin;
                Some((b.0, b.1, ambig))
            } else {
                None
            }
        })
    }

    /// mode: 0 = guarded, 1 = tentative, 2 = eager
    fn ayah_start_on_page(&mut self, needle: &[u16], mode: u8) -> Option<(usize, usize, f64)> {
        let (p0, p1) = self.page?;
        if self.cfg.ayah_start_words <= 0.0 {
            return None;
        }
        let eager = mode != 0;
        let min = self.ch(match mode {
            2 => self.cfg.eager_min_words,
            1 => 1.0,
            _ => self.cfg.ayah_start_words,
        });
        let min_score = if mode == 2 {
            self.cfg.eager_score
        } else {
            self.cfg.ayah_start_score
        };
        if needle.len() < min {
            return None;
        }
        let mut k = self.space.ayah_starts.partition_point(|&w| w < p0);
        let mut hits: Vec<(usize, usize, f64)> = Vec::new();
        while k < self.space.ayah_starts.len() && self.space.ayah_starts[k] <= p1 {
            let w = self.space.ayah_starts[k];
            k += 1;
            let c0 = self.space.word_start[w];
            let need = if eager && self.common_opening(w) {
                let w2 = (w + 2).min(self.space.word_count);
                let len2 = self.space.word_start[w2] - c0;
                min.max(((0.75 * len2 as f64).ceil()) as usize)
            } else {
                min
            };
            if needle.len() < need {
                continue;
            }
            let to = (c0 + ((needle.len() as f64 * 1.5).ceil() as usize) + self.ch(1.0))
                .min(self.space.stream.len());
            if let Some((len, score)) = tail_from_start_u16(needle, &self.space.stream, c0, to, need) {
                if score >= min_score {
                    hits.push((w, len, score));
                }
            }
        }
        if hits.is_empty() {
            return None;
        }
        let best_score = hits.iter().map(|h| h.2).fold(f64::NEG_INFINITY, f64::max);
        let close: Vec<(usize, usize, f64)> = hits
            .iter()
            .copied()
            .filter(|h| h.2 >= best_score - self.cfg.clear_margin)
            .collect();
        let pick = close
            .iter()
            .copied()
            .find(|h| h.0 >= self.anchor)
            .unwrap_or(close[0]);
        if mode == 2 && self.cfg.eager_margin > 0.0 {
            let second = hits
                .iter()
                .filter(|h| h.0 != pick.0)
                .map(|h| h.2)
                .fold(0.0f64, f64::max);
            if pick.2 - second < self.cfg.eager_margin {
                return None;
            }
        }
        let tail = &needle[needle.len() - pick.1..];
        if sg_align_u16(tail, &self.space.basmala).0 >= 0.7
            || sg_align_u16(&self.space.basmala, tail).0 >= 0.7
            || sg_align_u16(tail, &self.space.istiadha).0 >= 0.7
            || sg_align_u16(&self.space.istiadha, tail).0 >= 0.7
        {
            return None;
        }
        let c0 = self.space.word_start[pick.0];
        let to = (c0 + ((tail.len() as f64 * 1.5).ceil() as usize) + self.ch(1.0))
            .min(self.space.stream.len());
        let (_, end_ref) = sg_align_u16(tail, &self.space.stream[c0..to]);
        let word = if end_ref >= 0 {
            self.space.char_to_word[c0 + end_ref as usize]
        } else {
            pick.0
        };
        if self.search_enabled && !eager {
            let full_slice = &needle[needle.len().saturating_sub(3 * self.ch(self.cfg.search_words))..];
            let all = if pick.1 < needle.len() {
                self.search_corpus(full_slice)
            } else {
                None
            };
            let own = self.search_corpus(tail);
            let g = match (all, own) {
                (Some(a), _) if a.1 > pick.2 => Some((a, pick.2)),
                (_, Some(o)) => Some((o, pick.2 + self.cfg.clear_margin)),
                _ => None,
            };
            if let Some((best_g, bar)) = g {
                if best_g.1 >= bar && best_g.0.abs_diff(word) > self.cfg.back_words {
                    return None;
                }
            }
            if let Some(o) = own {
                if o.2 >= o.1 - self.cfg.clear_margin && pick.1 < self.ch(self.cfg.short_words) {
                    return None;
                }
            }
        }
        Some((word, pick.0, pick.2))
    }

    fn common_opening(&self, w: usize) -> bool {
        self.space.listed[w] == 1
            || (self.cfg.common_openings > 0 && self.space.openings[w] >= self.cfg.common_openings)
            || (self.cfg.common_words > 0 && self.space.occurrences[w] >= self.cfg.common_words)
    }

    fn commit(&mut self, idx: usize, score: f64) -> CharDpHit {
        if self.entry {
            self.since_lock = 0;
        }
        self.anchor = idx;
        self.heard = 0;
        self.misses = 0;
        self.candidate = None;
        self.confirmations = 0;
        self.entry = false;
        self.state = CharDpState::Tracking;
        CharDpHit {
            word: idx,
            confidence: score,
            via: HitVia::Search,
        }
    }

    fn align(&self, needle: &[u16], from: usize, to: usize) -> Option<(usize, f64)> {
        let c0 = self.space.word_start[from];
        let c1 = self.space.word_start[to.min(self.space.word_count)];
        if c1 <= c0 {
            return None;
        }
        let r = &self.space.stream[c0..c1];
        let n = needle.len();
        let m = r.len();
        if n == 0 || m == 0 {
            return None;
        }
        let slack = self.ch(self.cfg.forward_slack_words);
        let reach = if self.settled < 3 * slack {
            usize::MAX
        } else {
            self.space.word_start[self.anchor + 1] - 1 + 2 * self.heard + slack
        };

        let mut prev = vec![0i32; m + 1];
        let mut cur = vec![0i32; m + 1];
        let mut best = i32::MIN;
        let mut best_adj = i32::MIN;
        let mut best_ref: isize = -1;

        for i in 1..=n {
            cur[0] = 0;
            let qc = needle[i - 1];
            let mut left = 0i32;
            for j in 1..=m {
                let mut v = prev[j - 1] + if qc == r[j - 1] { MATCH } else { MISMATCH };
                let up = prev[j] - GAP;
                if up > v {
                    v = up;
                }
                if left - GAP > v {
                    v = left - GAP;
                }
                cur[j] = v;
                left = v;
            }
            if i == n {
                for j in 1..=m {
                    if self.entry {
                        if cur[j] > best {
                            best = cur[j];
                            best_ref = (j - 1) as isize;
                        }
                    } else {
                        let wj = self.space.char_to_word[(c0 + j - 1).min(self.space.stream.len() - 1)];
                        let cost = if wj + 2 < self.anchor {
                            self.cfg.back_penalty
                        } else if c0 + j - 1 > reach {
                            self.cfg.forward_penalty
                        } else {
                            0
                        };
                        let v = cur[j] - cost;
                        let pref_j = wj.abs_diff(self.anchor);
                        let pref_best = if best_ref >= 0 {
                            self.space.char_to_word[(c0 + best_ref as usize).min(self.space.stream.len() - 1)]
                                .abs_diff(self.anchor)
                        } else {
                            usize::MAX
                        };
                        if v > best_adj || (v == best_adj && pref_j < pref_best) {
                            best_adj = v;
                            best = cur[j];
                            best_ref = (j - 1) as isize;
                        }
                    }
                }
            } else if self.entry {
                if cur[m] > best {
                    best = cur[m];
                    best_ref = (m - 1) as isize;
                }
            } else {
                let wm = self.space.char_to_word[(c0 + m - 1).min(self.space.stream.len() - 1)];
                let cost = if wm + 2 < self.anchor {
                    self.cfg.back_penalty
                } else if c0 + m - 1 > reach {
                    self.cfg.forward_penalty
                } else {
                    0
                };
                if cur[m] - cost > best_adj {
                    best = cur[m];
                    best_adj = cur[m] - cost;
                    best_ref = (m - 1) as isize;
                }
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        let sim = (best as f64 / (MATCH * n as i32) as f64).clamp(0.0, 1.0);
        if sim < self.cfg.accept_score || best_ref < 0 {
            return None;
        }
        let word = self.space.char_to_word[(c0 + best_ref as usize).min(self.space.stream.len() - 1)];
        Some((word, sim))
    }

    fn search_corpus(&mut self, needle: &[u16]) -> Option<(usize, f64, f64)> {
        if needle.len() >= INDEXED_MIN_CHARS {
            if let Some(hit) = self.search_indexed(needle) {
                return Some(hit);
            }
        }
        self.search_full(needle)
    }

    fn search_indexed(&mut self, needle: &[u16]) -> Option<(usize, f64, f64)> {
        let n = needle.len();
        let min_votes = ((n.saturating_sub(K - 1)) / 8).max(3) as i32;
        let starts = self.space.kgram.search_candidates(needle, min_votes);
        if starts.is_empty() {
            return None;
        }
        let mut hits: Vec<(usize, f64)> = Vec::new();
        let windows: Vec<(usize, usize)> = starts
            .iter()
            .map(|&at| (at.saturating_sub(BAND), (at + n + n / 2 + 2 * BAND).min(self.space.stream.len())))
            .collect();
        #[cfg(recite_simd)]
        let simd = self.space.sg.as_ref().and_then(|sg| sg.align(needle, &windows));
        #[cfg(not(recite_simd))]
        let simd: Option<Vec<(i32, isize)>> = None;
        for (c, &(from, to)) in windows.iter().enumerate() {
            let (sim, end_ref) = match &simd {
                Some(r) => ((r[c].0 as f64 / (MATCH * n as i32) as f64).clamp(0.0, 1.0), r[c].1),
                None => sg_align_u16(needle, &self.space.stream[from..to]),
            };
            if end_ref >= 0 && sim > self.cfg.accept_score {
                hits.push((self.space.char_to_word[from + end_ref as usize], sim));
            }
        }
        if hits.is_empty() {
            return None;
        }
        let mut best = hits[0];
        for &h in &hits[1..] {
            if h.1 > best.1 {
                best = h;
            }
        }
        let runner_up = hits
            .iter()
            .filter(|h| h.0.abs_diff(best.0) > self.cfg.back_words)
            .map(|h| h.1)
            .fold(0.0f64, f64::max);
        Some((best.0, best.1, runner_up))
    }

    fn search_full(&self, needle: &[u16]) -> Option<(usize, f64, f64)> {
        let n = needle.len();
        let m = self.space.stream.len();
        if n == 0 || m == 0 {
            return None;
        }
        #[cfg(recite_simd)]
        if let Some((best_raw, best_j, runner_raw)) = self.space.sg.as_ref().and_then(|sg| sg.best(needle, self.cfg.back_words)) {
            let norm = (MATCH * n as i32) as f64;
            let score = (best_raw as f64 / norm).clamp(0.0, 1.0);
            if score <= self.cfg.accept_score {
                return None;
            }
            let runner_up = (runner_raw as f64 / norm).clamp(0.0, 1.0);
            return Some((self.space.char_to_word[best_j], score, if runner_up > self.cfg.accept_score { runner_up } else { 0.0 }));
        }
        let mut prev = vec![0i32; m + 1];
        let mut cur = vec![0i32; m + 1];
        let stream = &self.space.stream[..m];
        for &qc in needle {
            cur[0] = 0;
            let mut left = 0i32;
            // The same cells in the same order as indexing prev[j - 1], prev[j], stream[j - 1] and cur[j]; zipped, so the loop has no
            // bounds checks (it is the one scalar loop over the whole Quran, 20-40 ms a call on a phone-class core).
            for ((p, &sc), out) in prev.windows(2).zip(stream).zip(cur[1..].iter_mut()) {
                let mut v = p[0] + if qc == sc { MATCH } else { MISMATCH };
                let up = p[1] - GAP;
                if up > v {
                    v = up;
                }
                if left - GAP > v {
                    v = left - GAP;
                }
                *out = v;
                left = v;
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        let norm = (MATCH * n as i32) as f64;
        let mut best_raw = i32::MIN;
        let mut best_j = -1isize;
        for j in 0..m {
            if prev[j + 1] > best_raw {
                best_raw = prev[j + 1];
                best_j = j as isize;
            }
        }
        let score = (best_raw as f64 / norm).clamp(0.0, 1.0);
        if best_j < 0 || score <= self.cfg.accept_score {
            return None;
        }
        let word = self.space.char_to_word[best_j as usize];
        let mut runner_raw = 0i32;
        for j in 0..m {
            let v = prev[j + 1];
            if v > runner_raw && self.space.char_to_word[j].abs_diff(word) > self.cfg.back_words {
                runner_raw = v;
            }
        }
        let runner_up = (runner_raw as f64 / norm).clamp(0.0, 1.0);
        Some((
            word,
            score,
            if runner_up > self.cfg.accept_score {
                runner_up
            } else {
                0.0
            },
        ))
    }

    /// ChardpConfig::prayer: Al-Fatiha at a new rak'ah, the surah resumed after it, a search once it is done (see the config).
    fn prayer_step(&mut self, needle: &[u16]) -> Option<CharDpHit> {
        let tl = self.ch(self.cfg.prayer_tail_words);
        if self.last_added == 0 || tl == 0 || needle.len() < tl {
            return None;
        }
        let tail = &needle[needle.len() - tl..];
        let fatiha_end = self.space.surah_end[0];
        let (fs, fe) = sg_align_u16(tail, &self.space.stream[..self.space.word_start[fatiha_end]]);
        let fw = if fe >= 0 { self.space.char_to_word[fe as usize] } else { 0 };
        let locked = self.state == CharDpState::Tracking && !self.entry;
        let in_fatiha = locked && self.space.surah_of[self.anchor] == 1;
        // a new rak'ah: Al-Fatiha while the cursor is elsewhere (or nowhere yet)
        if !in_fatiha && fs >= self.cfg.prayer_fatiha_score {
            // the place in the surah: the cursor's, or (searching through a pause between rak'ahs) the last one it had
            if self.space.surah_of[self.anchor] != 1 {
                self.resume = Some(self.anchor);
            }
            self.set_search_mode(false);
            return Some(self.hit(fw, fs, HitVia::Search));
        }
        if !in_fatiha && self.state == CharDpState::Tracking {
            return None;
        }
        // after (or at the end of) Al-Fatiha: the remembered place in the surah first
        if let Some(rw) = self.resume {
            let to = (rw + self.cfg.prayer_resume_words).min(self.space.word_count);
            let (c0, c1) = (self.space.word_start[rw], self.space.word_start[to]);
            if c1 > c0 {
                let (rs, re) = sg_align_u16(tail, &self.space.stream[c0..c1]);
                if re >= 0 && rs >= self.cfg.prayer_resume_score && rs > fs + self.cfg.clear_margin {
                    let w = self.space.char_to_word[c0 + re as usize];
                    self.resume = None;
                    self.set_search_mode(false);
                    return Some(self.hit(w, rs, HitVia::Expanded));
                }
            }
        }
        // Al-Fatiha done and the recitation has left it: search (the whole Quran) instead of following page 1
        let near_end = self.anchor + 6 >= fatiha_end;
        if in_fatiha && near_end && fs < self.cfg.accept_score + 0.1 {
            self.set_search_mode(true);
        }
        None
    }

    fn accepted(&self, r: (usize, f64), words: usize) -> bool {
        let jump = r.0.abs_diff(self.anchor);
        if r.1 <= self.cfg.accept_score || jump < self.cfg.large_jump_words {
            return r.1 > self.cfg.accept_score;
        }
        if self.near_boundary()
            && r.0 >= self.anchor
            && (words as f64) >= self.cfg.search_words
            && r.1 >= self.cfg.search_score
        {
            return true;
        }
        words >= 3 && r.1 >= self.cfg.strong_score
    }

    fn near_boundary(&self) -> bool {
        let near_surah = self.space.surah_end[self.anchor].saturating_sub(self.anchor) <= self.cfg.large_jump_words;
        let near_page = self
            .page
            .is_some_and(|(_, p1)| self.anchor <= p1 && p1 - self.anchor <= self.cfg.spill_words);
        near_surah || near_page
    }

    fn hit(&mut self, word: usize, conf: f64, via: HitVia) -> CharDpHit {
        if word != self.anchor {
            self.heard = 0;
        }
        self.anchor = word;
        self.misses = 0;
        if self.entry {
            self.since_lock = 0;
        }
        self.entry = false;
        CharDpHit {
            word,
            confidence: conf,
            via,
        }
    }

    pub fn on_basmala(&mut self) -> Option<CharDpHit> {
        if self.entry {
            self.basmala_heard = true;
        }
        if !self.entry || self.preplaced || self.state != CharDpState::Tracking {
            return None;
        }
        let (p0, p1) = self.page?;
        if self.page_has_basmala {
            return None;
        }
        let mut candidates = Vec::new();
        for &w in &self.surah_starts {
            let raw_start = if self.space.surah_of[w] == 1 { w - 4 } else { w };
            if raw_start >= p0
                && raw_start <= p1
                && self.space.surah_of[raw_start] != 1
                && self.space.surah_of[raw_start] != 9
            {
                candidates.push(raw_start);
            }
        }
        if candidates.len() != 1 {
            return None;
        }
        // owner 2026-12-10: only a highlight (as a likely ayah start's), not the cursor: the reciter may be starting another surah
        // (open-kahf: the basmala on page 50 put the cursor on 3:1 for 5 s of 18:1). The words after it lock (ayah_start_on_page prefers
        // an opening once the basmala was heard) or search.
        let w = candidates[0];
        self.preplaced = true;
        self.basmala_hint = Some(w);
        self.tentative = Some((w, w));
        None
    }

    fn is_basmala(&self, raw: &[u16]) -> bool {
        if (raw.len() as f64) < self.space.basmala.len() as f64 * 0.8 {
            return false;
        }
        let lim = (((self.space.istiadha.len() + self.space.basmala.len()) as f64 * 1.2).ceil() as usize)
            .min(raw.len());
        sg_align_u16(&self.space.basmala, &raw[..lim]).0 >= 0.8
    }

    fn could_be_opening(&self, raw: &[u16]) -> bool {
        let mut both = self.space.istiadha.clone();
        both.extend_from_slice(&self.space.basmala);
        for phrase in [&self.space.istiadha, &self.space.basmala, &both] {
            if raw.len() > phrase.len() + 2 {
                continue;
            }
            if sg_align_u16(raw, phrase).0 >= 0.7 {
                return true;
            }
        }
        false
    }

    fn strip_special_phrases(&self, needle: &[u16]) -> Vec<u16> {
        let mut rest = needle.to_vec();
        let mut tries: Vec<(&[u16], f64)> = vec![(&self.space.istiadha, 0.7)];
        if !self.space.istiadha_core.is_empty() {
            tries.push((&self.space.istiadha_core, 0.6));
        }
        tries.push((&self.space.basmala, 0.7));
        for (phrase, min) in tries {
            if (rest.len() as f64) < phrase.len() as f64 * 0.6 {
                continue;
            }
            let head_len = ((phrase.len() as f64 * 1.4).ceil() as usize).min(rest.len());
            let (sim, end_ref) = sg_align_u16(phrase, &rest[..head_len]);
            if sim >= min && end_ref >= 0 && (end_ref as usize + 1) < rest.len() {
                rest = rest[end_ref as usize + 1..].to_vec();
            }
        }
        rest
    }

    fn could_be_istiadha(&self, raw: &[u16]) -> bool {
        if self.space.istiadha_core.is_empty() {
            return false;
        }
        for phrase in [&self.space.istiadha, &self.space.istiadha_core] {
            if raw.len() > phrase.len() + 4 {
                continue;
            }
            if sg_align_u16(raw, phrase).0 >= 0.55 {
                return true;
            }
        }
        false
    }

    /// Whether the end of what was heard loosely matches a prayer phrase (0.6; remove_prayer takes them out at 0.72) or its opening.
    fn ends_like_prayer(&self, raw: &[u16]) -> bool {
        // the whole phrase near the end, or the end being a phrase's opening (a takbir half spoken: its الله already pulls)
        self.space.prayer.iter().any(|p| {
            let tail = &raw[raw.len().saturating_sub(p.len() + 4)..];
            if (tail.len() as f64) >= p.len() as f64 * 0.6 && sg_align_u16(p, tail).0 >= 0.6 {
                return true;
            }
            let k = 10.min(raw.len());
            k >= 6 && sg_align_u16(&raw[raw.len() - k..], &p[..p.len().min(k + 2)]).0 >= 0.75
        })
    }

    /// Rule 3 (owner 2026-12-10): no move from the cursor's ayah into a later one without that ayah's own words. Held when the newest
    /// text looks like a prayer phrase, or when the end of the needle does not read as the new ayah's opening up to `w` (0.5): at a
    /// rukū' the first sounds of the takbir ("ءَ" after مهتدين) pulled the alignment's end onto 6:141's وهو, then الذي.
    fn holds_at_ayah_end(&self, w: usize, needle: &[u16]) -> bool {
        if w <= self.anchor {
            return false;
        }
        let ayah = |x: usize| self.space.ayah_starts.partition_point(|&s| s <= x);
        let (from, to) = (ayah(self.anchor), ayah(w));
        if to <= from {
            return false;
        }
        if self.prayerish {
            return true;
        }
        // the opening of the ayah the cursor would land in, up to the end of `w`, against as much of the needle's end
        let a0 = self.space.ayah_starts[to - 1];
        let (c0, c1) = (self.space.word_start[a0], self.space.word_start[w + 1]);
        let q = &needle[needle.len().saturating_sub(c1 - c0)..];
        sg_align_u16(q, &self.space.stream[c0..c1]).0 < 0.5
    }

    fn remove_prayer(&self, raw: &[u16]) -> Vec<u16> {
        let mut out = raw.to_vec();
        for p in &self.space.prayer {
            for _ in 0..4 {
                if (out.len() as f64) < p.len() as f64 * 0.7 {
                    break;
                }
                let (sim, end_ref) = sg_align_u16(p, &out);
                if sim < 0.72 || end_ref < 0 {
                    break;
                }
                let end = end_ref as usize + 1;
                let start = end.saturating_sub(p.len());
                let mut next = Vec::with_capacity(out.len() - (end - start));
                next.extend_from_slice(&out[..start]);
                next.extend_from_slice(&out[end..]);
                out = next;
            }
        }
        out
    }
}

fn appended(prev: &[u16], cur: &[u16]) -> usize {
    let plen = prev.len();
    let clen = cur.len();
    for t in 0..plen {
        let rem = plen - t;
        if rem > clen {
            continue;
        }
        if cur[..rem] == prev[t..] {
            return clen - rem;
        }
    }
    clen
}
