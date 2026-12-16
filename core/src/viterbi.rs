//! Per-frame Viterbi follower matching `packages/recite-sdk/src/tracker/viterbiFollower.ts`.

use crate::corpus::QuranCorpus;
use crate::numeric::row_max;
use crate::units::WordUnits;

const NEG: f64 = -1e30;

#[derive(Debug, Clone, Copy)]
pub struct ViterbiCfg {
    pub back_hold: usize,
    pub window: usize,
    pub back_words: usize,
    pub skip: f64,
    pub jump: f64,
    pub garb: f64,
    pub garb_enter: f64,
}

impl Default for ViterbiCfg {
    fn default() -> Self {
        Self {
            back_hold: 20,
            window: 40,
            back_words: 8,
            skip: 8.0,
            jump: 8.0,
            garb: 3.0,
            garb_enter: 2.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ViterbiStep {
    pub word: Option<usize>,
    pub frame: usize,
    pub margin: f64,
}

pub struct ViterbiFollower {
    blank: usize,
    cfg: ViterbiCfg,
    a: isize,
    n_words: usize,
    emit: Vec<i32>,
    word_of: Vec<usize>,
    first_state: Vec<usize>,
    end_state: Vec<usize>,
    v: Vec<f64>,
    nv: Vec<f64>,
    enter_buf: Vec<f64>,
    endv_buf: Vec<f64>,
    g: f64,
    g_word: isize,
    word: Option<usize>,
    behind: usize,
    frame: usize,
}

impl ViterbiFollower {
    pub fn new(blank: usize, cfg: ViterbiCfg) -> Self {
        Self {
            blank,
            cfg,
            a: -1,
            n_words: 0,
            emit: Vec::new(),
            word_of: Vec::new(),
            first_state: Vec::new(),
            end_state: Vec::new(),
            v: Vec::new(),
            nv: Vec::new(),
            enter_buf: Vec::new(),
            endv_buf: Vec::new(),
            g: NEG,
            g_word: -1,
            word: None,
            behind: 0,
            frame: 0,
        }
    }

    pub fn active(&self) -> bool {
        self.a >= 0
    }

    pub fn current_word(&self) -> Option<usize> {
        self.word
    }

    pub fn reset(&mut self) {
        self.a = -1;
        self.word = None;
        self.behind = 0;
        self.frame = 0;
        self.g = NEG;
        self.g_word = -1;
    }

    pub fn build(
        &mut self,
        corpus: &QuranCorpus,
        lexicon: &dyn WordUnits,
        anchor: usize,
        _page_first: usize,
        _page_end: usize,
    ) -> bool {
        if anchor >= corpus.word_count {
            self.reset();
            return false;
        }
        let start_a = anchor.saturating_sub(self.cfg.back_words);
        self.build_window(corpus, lexicon, start_a);
        self.v.fill(NEG);
        let i = anchor - (self.a as usize);
        if i < self.first_state.len() {
            let fs = self.first_state[i];
            if fs > 0 {
                self.v[fs - 1] = 0.0;
            }
            if fs < self.v.len() {
                self.v[fs] = 0.0;
            }
        }
        self.g = NEG;
        self.g_word = -1;
        self.word = Some(anchor);
        self.behind = 0;
        self.frame = 0;
        true
    }

    fn build_window(&mut self, corpus: &QuranCorpus, lexicon: &dyn WordUnits, a: usize) {
        self.a = a as isize;
        let w_cnt = self.cfg.window.min(corpus.word_count - a);
        self.n_words = w_cnt;
        let mut emit = vec![-1i32];
        let mut word_of = vec![0usize];
        self.first_state.resize(w_cnt, 0);
        self.end_state.resize(w_cnt, 0);

        for i in 0..w_cnt {
            let mut u = lexicon.word(corpus, a + i);
            if u.is_empty() {
                u.push(self.blank as i32);
            }
            self.first_state[i] = emit.len();
            for id in u {
                emit.push(if id == self.blank as i32 { -1 } else { id });
                word_of.push(i);
                emit.push(-1);
                word_of.push(i);
            }
            self.end_state[i] = emit.len() - 1;
        }
        self.v.resize(emit.len(), NEG);
        self.v.fill(NEG);
        self.nv.resize(emit.len(), 0.0);
        self.emit = emit;
        self.word_of = word_of;
    }

    pub fn step(
        &mut self,
        corpus: &QuranCorpus,
        lexicon: &dyn WordUnits,
        row: &[f32],
        _page_first: usize,
        _page_end: usize,
    ) -> ViterbiStep {
        if self.a < 0 || row.len() <= self.blank {
            return ViterbiStep {
                word: self.word,
                frame: self.frame,
                margin: 0.0,
            };
        }
        let n = self.v.len();
        let w_cnt = self.n_words;
        let fbest = row_max(row) as f64;

        if self.enter_buf.len() < w_cnt {
            self.enter_buf.resize(w_cnt, NEG);
            self.endv_buf.resize(w_cnt, NEG);
        }
        let enter = &mut self.enter_buf[..w_cnt];
        let endv = &mut self.endv_buf[..w_cnt];
        enter.fill(NEG);
        for i in 0..w_cnt {
            let es = self.end_state[i];
            endv[i] = self.v[es].max(self.v[es - 1]);
        }

        let mut g_in = NEG;
        let mut g_from = -1isize;
        for i in 0..w_cnt {
            if i >= 2 {
                enter[i] = enter[i].max(endv[i - 2] - self.cfg.skip);
            }
            for j in i..w_cnt.min(i + self.cfg.back_words) {
                enter[i] = enter[i].max(endv[j] - self.cfg.jump);
            }
            if endv[i] - self.cfg.garb_enter > g_in {
                g_in = endv[i] - self.cfg.garb_enter;
                g_from = i as isize;
            }
        }

        if self.g_word >= 0 && self.g > NEG / 2.0 {
            let gw = self.g_word as usize;
            if gw < w_cnt {
                enter[gw] = enter[gw].max(self.g);
            }
            if gw + 1 < w_cnt {
                enter[gw + 1] = enter[gw + 1].max(self.g);
            }
            if gw + 2 < w_cnt {
                enter[gw + 2] = enter[gw + 2].max(self.g - self.cfg.skip);
            }
        }

        let mut best = NEG;
        let mut best_s = -1isize;
        for s in 0..n {
            let mut b = self.v[s];
            if s >= 1 && self.v[s - 1] > b {
                b = self.v[s - 1];
            }
            if s >= 2
                && self.emit[s] >= 0
                && self.emit[s - 2] >= 0
                && self.emit[s - 2] != self.emit[s]
                && self.v[s - 2] > b
            {
                b = self.v[s - 2];
            }
            let e = self.emit[s];
            if e >= 0 {
                let wi = self.word_of[s];
                if self.first_state[wi] == s && enter[wi] > b {
                    b = enter[wi];
                }
            } else if s + 1 < n
                && self.emit[s + 1] >= 0
                && self.first_state[self.word_of[s + 1]] == s + 1
            {
                let wi = self.word_of[s + 1];
                if enter[wi] > b {
                    b = enter[wi];
                }
            }
            if b <= NEG / 2.0 {
                self.nv[s] = NEG;
                continue;
            }
            let unit_idx = if e >= 0 { e as usize } else { self.blank };
            let emit = row.get(unit_idx).copied().unwrap_or(-1e30) as f64;
            let x = b + emit;
            self.nv[s] = x;
            if x > best {
                best = x;
                best_s = s as isize;
            }
        }

        let g_stay = self.g;
        let ng = g_stay.max(g_in) + (fbest - self.cfg.garb);
        if g_in > g_stay {
            self.g_word = g_from;
        }
        self.g = ng;

        let norm = best.max(ng);
        for s in 0..n {
            self.v[s] = if self.nv[s] > NEG / 2.0 {
                self.nv[s] - norm
            } else {
                NEG
            };
        }
        self.g -= norm;
        self.frame += 1;

        if best_s >= 0 && best >= ng {
            let w = (self.a as usize) + self.word_of[best_s as usize];
            if self.word.is_none_or(|cw| w >= cw) {
                self.word = Some(w);
                self.behind = 0;
            } else {
                self.behind += 1;
                if self.behind >= self.cfg.back_hold {
                    self.word = Some(w);
                    self.behind = 0;
                }
            }
        }

        if let Some(cw) = self.word {
            let a_u = self.a as usize;
            if cw.saturating_sub(a_u) > w_cnt.saturating_sub(12) && a_u + w_cnt < corpus.word_count {
                self.slide_window(corpus, lexicon, cw.saturating_sub(self.cfg.back_words));
            }
        }

        ViterbiStep {
            word: self.word,
            frame: self.frame,
            margin: best - self.g,
        }
    }

    fn slide_window(&mut self, corpus: &QuranCorpus, lexicon: &dyn WordUnits, new_a: usize) {
        let old_v = std::mem::take(&mut self.v);
        let old_a = self.a;
        let old_first = std::mem::take(&mut self.first_state);
        let old_w = self.n_words;
        let old_g = self.g;
        let old_g_word = self.g_word;

        self.build_window(corpus, lexicon, new_a);
        self.v.fill(NEG);
        let d = (new_a as isize) - old_a;
        for i in 0..self.n_words {
            let oi_i = (i as isize) + d;
            if oi_i < 0 || (oi_i as usize) >= old_w {
                continue;
            }
            let oi = oi_i as usize;
            let next_start = if oi + 1 < old_w {
                old_first[oi + 1] - 1
            } else {
                old_v.len()
            };
            let span = next_start - (old_first[oi] - 1);
            for k in 0..span {
                let ns = self.first_state[i] - 1 + k;
                let os = old_first[oi] - 1 + k;
                if ns < self.v.len() && os < old_v.len() {
                    self.v[ns] = self.v[ns].max(old_v[os]);
                }
            }
        }
        self.g = old_g;
        self.g_word = if old_g_word >= 0 { old_g_word - d } else { -1 };
        if self.g_word < 0 {
            self.g = NEG;
            self.g_word = -1;
        }
    }
}
