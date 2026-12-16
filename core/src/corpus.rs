//! Quran corpus (`s8_quran.json` v2) and `PortableWord` mapping matching `packages/recite-sdk/src/core/corpus.ts`, `wordMap.ts`, and `words.ts`.

use crate::normalize::normalize_text;

#[derive(Debug, Clone)]
pub struct SurahRecord {
    pub n: i32,
    pub name: String,
    pub name_en: String,
    pub ayah_count: usize,
    pub first_word: usize,
    pub end_word: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PortableWord {
    pub surah: i32,
    pub ayah: i32,
    pub word: usize,
    pub count: usize,
    pub frac: f64,
}

pub struct QuranCorpus {
    pub text: String,
    pub word_start: Vec<usize>, // byte offsets in `text` (length = word_count + 1)
    pub word_char_start: Vec<usize>, // char offsets in `text` (length = word_count + 1)
    pub word_surah: Vec<i32>,
    pub word_ayah: Vec<i32>,
    pub word_in_ayah: Vec<usize>,
    pub mushaf: Vec<String>,
    pub plain: Vec<String>,
    pub ayah_first: Vec<Vec<usize>>,
    pub ayah_words: Vec<Vec<usize>>,
    pub markers: Vec<Vec<String>>,
    pub surahs: Vec<SurahRecord>,
    pub word_count: usize,
}

impl QuranCorpus {
    pub fn from_json_str(json: &str) -> Result<Self, String> {
        let root = JsonParser::new(json).parse_value()?;
        let obj = root.as_object().ok_or("quran.json root must be object")?;
        let v = obj
            .iter()
            .find(|(k, _)| k == "v")
            .and_then(|(_, val)| val.as_i64())
            .ok_or("quran.json missing v")?;
        if v != 2 {
            return Err("quran.json must be v2".to_string());
        }
        let raw_surahs = obj
            .iter()
            .find(|(k, _)| k == "surahs")
            .and_then(|(_, val)| val.as_array())
            .ok_or("quran.json missing surahs")?;
        if raw_surahs.len() != 114 {
            return Err("quran.json must contain 114 surahs".to_string());
        }

        let mut text = String::with_capacity(400_000);
        let mut word_start = Vec::with_capacity(80_000);
        let mut word_char_start = Vec::with_capacity(80_000);
        let mut word_surah = Vec::with_capacity(80_000);
        let mut word_ayah = Vec::with_capacity(80_000);
        let mut word_in_ayah = Vec::with_capacity(80_000);
        let mut mushaf = Vec::with_capacity(80_000);
        let mut plain = Vec::with_capacity(80_000);
        let mut ayah_first = Vec::with_capacity(114);
        let mut ayah_words = Vec::with_capacity(114);
        let mut markers = Vec::with_capacity(114);
        let mut surahs = Vec::with_capacity(114);

        let mut char_offset = 0usize;
        let mut w = 0usize;

        for s_val in raw_surahs {
            let s_obj = s_val.as_object().ok_or("surah must be object")?;
            let sn = field_i64(s_obj, "n")? as i32;
            let sname = field_str(s_obj, "name")?.to_string();
            let sname_en = field_str(s_obj, "nameEn")?.to_string();
            let raw_ayahs = field_array(s_obj, "ayahs")?;

            let first_word = w;
            let mut first_arr = Vec::with_capacity(raw_ayahs.len());
            let mut count_arr = Vec::with_capacity(raw_ayahs.len());
            let mut marks = Vec::with_capacity(raw_ayahs.len());

            for (ai, a_val) in raw_ayahs.iter().enumerate() {
                let a_obj = a_val.as_object().ok_or("ayah must be object")?;
                let an = field_i64(a_obj, "n")? as i32;
                if an != (ai as i32 + 1) {
                    return Err(format!("surah {sn} ayah index {ai} has n={an}"));
                }
                let marker = field_str(a_obj, "m")?.to_string();
                let words = field_array(a_obj, "w")?;
                first_arr.push(w);
                count_arr.push(words.len());
                marks.push(marker);

                for (wi, w_val) in words.iter().enumerate() {
                    let triple = w_val.as_array().ok_or("word must be array")?;
                    if triple.len() < 3 {
                        return Err("word triple must have 3 strings".to_string());
                    }
                    let gly = triple[0].as_str().ok_or("glyph must be str")?.to_string();
                    let ph = triple[1].as_str().ok_or("phonemes must be str")?;
                    let pl = triple[2].as_str().ok_or("plain must be str")?.to_string();

                    word_start.push(text.len());
                    word_char_start.push(char_offset);
                    word_surah.push(sn);
                    word_ayah.push(an);
                    word_in_ayah.push(wi);
                    mushaf.push(gly);
                    plain.push(pl);
                    text.push_str(ph);
                    char_offset += ph.chars().count();
                    w += 1;
                }
            }
            ayah_first.push(first_arr);
            ayah_words.push(count_arr);
            markers.push(marks);
            surahs.push(SurahRecord {
                n: sn,
                name: sname,
                name_en: sname_en,
                ayah_count: raw_ayahs.len(),
                first_word,
                end_word: w,
            });
        }
        word_start.push(text.len());
        word_char_start.push(char_offset);

        Ok(Self {
            text,
            word_start,
            word_char_start,
            word_surah,
            word_ayah,
            word_in_ayah,
            mushaf,
            plain,
            ayah_first,
            ayah_words,
            markers,
            surahs,
            word_count: w,
        })
    }

    pub fn has_ayah(&self, surah: i32, ayah: i32) -> bool {
        if !(1..=114).contains(&surah) || ayah < 1 {
            return false;
        }
        self.surahs
            .get((surah - 1) as usize)
            .is_some_and(|s| (ayah as usize) <= s.ayah_count)
    }

    pub fn ayah_first_word(&self, surah: i32, ayah: i32) -> usize {
        self.ayah_first[(surah - 1) as usize][(ayah - 1) as usize]
    }

    pub fn ayah_word_count(&self, surah: i32, ayah: i32) -> usize {
        self.ayah_words[(surah - 1) as usize][(ayah - 1) as usize]
    }

    pub fn word_index(&self, surah: i32, ayah: i32, word: usize) -> Option<usize> {
        if !self.has_ayah(surah, ayah) {
            return None;
        }
        let count = self.ayah_word_count(surah, ayah);
        if word >= count {
            return None;
        }
        Some(self.ayah_first_word(surah, ayah) + word)
    }

    /// Binary search by character offset in `text`, matching TS `wordAt(offset)`.
    pub fn word_at(&self, char_offset: isize) -> usize {
        if char_offset < 0 {
            return 0;
        }
        let total_chars = *self.word_char_start.last().unwrap_or(&0);
        if (char_offset as usize) >= total_chars {
            return self.word_count.saturating_sub(1);
        }
        let offset = char_offset as usize;
        let mut lo = 0usize;
        let mut hi = self.word_count;
        while lo < hi {
            let mid = (lo + hi + 1) >> 1;
            if self.word_char_start[mid] <= offset {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    }

    pub fn word_phonemes(&self, word_index: usize) -> &str {
        &self.text[self.word_start[word_index]..self.word_start[word_index + 1]]
    }

    pub fn ayah_phonemes(&self, surah: i32, ayah: i32) -> &str {
        let first = self.ayah_first_word(surah, ayah);
        let end = first + self.ayah_word_count(surah, ayah);
        &self.text[self.word_start[first]..self.word_start[end]]
    }

    pub fn ayah_of_word(&self, w: usize) -> (usize, usize) {
        let sr = self.word_surah[w];
        let ay = self.word_ayah[w];
        (self.ayah_first_word(sr, ay), self.ayah_word_count(sr, ay))
    }

    pub fn ayah_plain_words(&self, surah: i32, ayah: i32) -> &[String] {
        let first = self.ayah_first_word(surah, ayah);
        let count = self.ayah_word_count(surah, ayah);
        &self.plain[first..first + count]
    }

    pub fn portable_word(&self, w: usize) -> PortableWord {
        let surah = self.word_surah[w];
        let ayah = self.word_ayah[w];
        let word = self.word_in_ayah[w];
        let words = self.ayah_plain_words(surah, ayah);
        let mids = word_midpoints(words);
        PortableWord {
            surah,
            ayah,
            word,
            count: words.len(),
            frac: mids.get(word).copied().unwrap_or(0.0),
        }
    }

    pub fn corpus_word(&self, at: PortableWord) -> Option<usize> {
        if !self.has_ayah(at.surah, at.ayah) {
            return None;
        }
        let count = self.ayah_word_count(at.surah, at.ayah);
        if count == 0 {
            return None;
        }
        self.word_index(at.surah, at.ayah, at.word.min(count - 1))
    }
}

pub fn word_midpoints(words: &[String]) -> Vec<f64> {
    let lens: Vec<usize> = words
        .iter()
        .map(|w| {
            normalize_text(w)
                .chars()
                .filter(|&c| c != ' ')
                .count()
                .max(1)
        })
        .collect();
    let total: usize = lens.iter().sum();
    let mut out = Vec::with_capacity(lens.len());
    let mut acc = 0usize;
    for l in lens {
        out.push((acc as f64 + l as f64 / 2.0) / total as f64);
        acc += l;
    }
    out
}

pub fn word_at_fraction(words: &[String], frac: f64) -> usize {
    if words.is_empty() {
        return 0;
    }
    let lens: Vec<usize> = words
        .iter()
        .map(|w| {
            normalize_text(w)
                .chars()
                .filter(|&c| c != ' ')
                .count()
                .max(1)
        })
        .collect();
    let total: usize = lens.iter().sum();
    let target = frac.clamp(0.0, 0.999_999) * total as f64;
    let mut acc = 0usize;
    for (i, &l) in lens.iter().enumerate() {
        acc += l;
        if target < acc as f64 {
            return i;
        }
    }
    lens.len() - 1
}

// --- Minimal zero-dependency JSON parser for `s8_quran.json` ---

#[derive(Clone)]
pub enum JsonVal {
    Null,
    #[allow(dead_code)]
    Bool(bool),
    Num(i64),
    Float(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    pub fn parse(s: &str) -> Result<Self, String> {
        JsonParser::new(s).parse_value()
    }
    pub fn as_object(&self) -> Option<&[(String, JsonVal)]> {
        match self {
            JsonVal::Obj(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonVal::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Num(n) => Some(*n as f64),
            JsonVal::Float(f) => Some(*f),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn field(&self, key: &str) -> Option<&JsonVal> {
        self.as_object()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }
}

fn field_val<'a>(obj: &'a [(String, JsonVal)], key: &str) -> Result<&'a JsonVal, String> {
    obj.iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v)
        .ok_or_else(|| format!("missing json field {key}"))
}
fn field_i64(obj: &[(String, JsonVal)], key: &str) -> Result<i64, String> {
    field_val(obj, key)?
        .as_i64()
        .ok_or_else(|| format!("field {key} not int"))
}
fn field_str<'a>(obj: &'a [(String, JsonVal)], key: &str) -> Result<&'a str, String> {
    field_val(obj, key)?
        .as_str()
        .ok_or_else(|| format!("field {key} not string"))
}
fn field_array<'a>(obj: &'a [(String, JsonVal)], key: &str) -> Result<&'a [JsonVal], String> {
    field_val(obj, key)?
        .as_array()
        .ok_or_else(|| format!("field {key} not array"))
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            b: s.as_bytes(),
            i: 0,
        }
    }
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Result<u8, String> {
        self.skip_ws();
        self.b
            .get(self.i)
            .copied()
            .ok_or_else(|| "unexpected EOF".to_string())
    }
    fn parse_value(&mut self) -> Result<JsonVal, String> {
        match self.peek()? {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => Ok(JsonVal::Str(self.parse_str()?)),
            b't' => {
                self.i += 4;
                Ok(JsonVal::Bool(true))
            }
            b'f' => {
                self.i += 5;
                Ok(JsonVal::Bool(false))
            }
            b'n' => {
                self.i += 4;
                Ok(JsonVal::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected byte {c} at {}", self.i)),
        }
    }
    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.i += 1; // '{'
        let mut out = Vec::new();
        if self.peek()? == b'}' {
            self.i += 1;
            return Ok(JsonVal::Obj(out));
        }
        loop {
            self.skip_ws();
            let k = self.parse_str()?;
            if self.peek()? != b':' {
                return Err("expected ':'".to_string());
            }
            self.i += 1;
            let v = self.parse_value()?;
            out.push((k, v));
            match self.peek()? {
                b',' => self.i += 1,
                b'}' => {
                    self.i += 1;
                    return Ok(JsonVal::Obj(out));
                }
                _ => return Err("expected ',' or '}'".to_string()),
            }
        }
    }
    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.i += 1; // '['
        let mut out = Vec::new();
        if self.peek()? == b']' {
            self.i += 1;
            return Ok(JsonVal::Arr(out));
        }
        loop {
            let v = self.parse_value()?;
            out.push(v);
            match self.peek()? {
                b',' => self.i += 1,
                b']' => {
                    self.i += 1;
                    return Ok(JsonVal::Arr(out));
                }
                _ => return Err("expected ',' or ']'".to_string()),
            }
        }
    }
    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.i;
        if self.b[self.i] == b'-' {
            self.i += 1;
        }
        while self.i < self.b.len()
            && (self.b[self.i].is_ascii_digit()
                || matches!(self.b[self.i], b'.' | b'e' | b'E' | b'+' | b'-'))
        {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
        if let Ok(n) = s.parse::<i64>() {
            Ok(JsonVal::Num(n))
        } else {
            Ok(JsonVal::Float(s.parse::<f64>().map_err(|e| e.to_string())?))
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        if self.b.get(self.i) != Some(&b'"') {
            return Err("expected '\"'".to_string());
        }
        self.i += 1;
        let start = self.i;
        // Fast path: no escapes
        while self.i < self.b.len() {
            let byte = self.b[self.i];
            if byte == b'"' {
                let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
                self.i += 1;
                return Ok(s.to_string());
            }
            if byte == b'\\' {
                break;
            }
            self.i += 1;
        }
        let mut out = std::str::from_utf8(&self.b[start..self.i])
            .map_err(|e| e.to_string())?
            .to_string();
        while self.i < self.b.len() {
            let byte = self.b[self.i];
            self.i += 1;
            if byte == b'"' {
                return Ok(out);
            }
            if byte != b'\\' {
                // Rewind and read full UTF-8 char
                let ch_start = self.i - 1;
                while self.i < self.b.len() && (self.b[self.i] & 0xC0) == 0x80 {
                    self.i += 1;
                }
                let s = std::str::from_utf8(&self.b[ch_start..self.i]).map_err(|e| e.to_string())?;
                out.push_str(s);
                continue;
            }
            let esc = *self.b.get(self.i).ok_or("unterminated escape")?;
            self.i += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000C}'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    let hex = std::str::from_utf8(
                        self.b.get(self.i..self.i + 4).ok_or("bad unicode escape")?,
                    )
                    .map_err(|e| e.to_string())?;
                    self.i += 4;
                    let code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                    if (0xD800..=0xDBFF).contains(&code)
                        && self.b.get(self.i..self.i + 2) == Some(b"\\u")
                    {
                        let hex2 = std::str::from_utf8(
                            self.b.get(self.i + 2..self.i + 6).ok_or("bad surrogate")?,
                        )
                        .map_err(|e| e.to_string())?;
                        self.i += 6;
                        let lo = u32::from_str_radix(hex2, 16).map_err(|e| e.to_string())?;
                        if (0xDC00..=0xDFFF).contains(&lo) {
                            let cp = 0x10000 + (((code - 0xD800) << 10) | (lo - 0xDC00));
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                        }
                    } else if let Some(ch) = char::from_u32(code) {
                        out.push(ch);
                    }
                }
                _ => return Err(format!("unknown escape \\{}", esc as char)),
            }
        }
        Err("unterminated string".to_string())
    }
}
