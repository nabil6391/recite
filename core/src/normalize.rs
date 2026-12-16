//! Arabic normalization and bounded Levenshtein distance matching `packages/recite-sdk/src/core/normalize.ts`.

#[inline]
fn is_diacritic(c: char) -> bool {
    matches!(c, '\u{064B}'..='\u{065F}' | '\u{0670}')
}

#[inline]
fn fold_char(c: char) -> Option<char> {
    match c {
        '\u{0640}' | '\u{0621}' => None, // tatweel and hamza dropped
        c if is_diacritic(c) => None,
        'ٱ' | 'أ' | 'إ' | 'آ' | 'ٲ' | 'ٳ' | 'ٵ' => Some('ا'),
        'ؤ' => Some('و'),
        'ئ' => Some('ي'),
        'ى' => Some('ي'),
        'ة' => Some('ه'),
        '\u{0621}'..='\u{063A}' | '\u{0641}'..='\u{064A}' => Some(c),
        _ => Some(' '),
    }
}

/// Normalize Arabic text identically to `normalizeText` in TS / Dart.
pub fn normalize_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = true;
    for ch in text.chars() {
        if let Some(mapped) = fold_char(ch) {
            if mapped.is_whitespace() {
                if !prev_space {
                    out.push(' ');
                    prev_space = true;
                }
            } else {
                out.push(mapped);
                prev_space = false;
            }
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

pub fn split_words(normalized: &str) -> Vec<&str> {
    normalized.split_whitespace().collect()
}

pub fn word_count(original_text: &str) -> usize {
    split_words(&normalize_text(original_text)).len()
}

/// Character error rate matching `cer(ref, hyp)` in TS.
pub fn cer(reference: &str, hyp: &str) -> f64 {
    let ref_len = reference.chars().count();
    if ref_len == 0 {
        return if hyp.is_empty() { 0.0 } else { 1.0 };
    }
    levenshtein(reference, hyp, None) as f64 / ref_len as f64
}

/// Ukkonen-banded Levenshtein edit distance over Unicode scalar values (chars).
/// If `cap` is `Some(c)` and true distance > `c`, returns `c + 1`.
pub fn levenshtein(a: &str, b: &str, cap: Option<usize>) -> usize {
    if a == b {
        return 0;
    }
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let m = ac.len();
    let n = bc.len();
    if let Some(c) = cap {
        if m == 0 {
            return if n > c { c + 1 } else { n };
        }
        if n == 0 {
            return if m > c { c + 1 } else { m };
        }
        if m.abs_diff(n) > c {
            return c + 1;
        }
        if c < m && c < n {
            return banded(&ac, &bc, c);
        }
    } else {
        if m == 0 {
            return n;
        }
        if n == 0 {
            return m;
        }
    }

    let mut prev: Vec<usize> = (0..=n).collect();
    let mut cur = vec![0usize; n + 1];
    for i in 1..=m {
        cur[0] = i;
        let ca = ac[i - 1];
        for j in 1..=n {
            let cost = usize::from(ca != bc[j - 1]);
            let sub = prev[j - 1] + cost;
            let del = prev[j] + 1;
            let ins = cur[j - 1] + 1;
            cur[j] = sub.min(del).min(ins);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    match cap {
        Some(c) if prev[n] > c => c + 1,
        _ => prev[n],
    }
}

fn banded(a: &[char], b: &[char], cap: usize) -> usize {
    let m = a.len();
    let n = b.len();
    let inf = cap + 1;
    let mut prev: Vec<usize> = (0..=n).map(|j| if j <= cap { j } else { inf }).collect();
    let mut cur = vec![inf; n + 1];
    for i in 1..=m {
        let j_lo = i.saturating_sub(cap).max(1);
        let j_hi = (i + cap).min(n);
        cur.fill(inf);
        if i <= cap {
            cur[0] = i;
        }
        let ca = a[i - 1];
        for j in j_lo..=j_hi {
            let cost = usize::from(ca != b[j - 1]);
            let sub = prev[j - 1] + cost;
            let del = prev[j] + 1;
            let ins = cur[j - 1] + 1;
            cur[j] = sub.min(del).min(ins);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    if prev[n] > cap { cap + 1 } else { prev[n] }
}

/// The letter head's spelling of a text (TS `labText`): quran-simple without harakat or tatweel, alef wasla as alef, letters only.
pub fn lab_text(t: &str) -> String {
    let mut out = String::with_capacity(t.len());
    for ch in t.chars() {
        let c = ch as u32;
        if c == 0x0640 {
            continue;
        }
        if (0x064b..=0x0670).contains(&c) || c == 0x065f {
            continue;
        }
        if c == 0x0671 {
            out.push('ا');
            continue;
        }
        let letter = (0x0621..=0x063a).contains(&c) || (0x0641..=0x064a).contains(&c);
        if letter || matches!(c, 0x20 | 0x09 | 0x0a | 0x0d) {
            out.push(ch);
        } else {
            out.push(' ');
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}
