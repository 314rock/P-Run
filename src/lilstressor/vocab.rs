//! Pure UTF-8 character vocabulary, zero-dict deterministic tokenizer, and FNV-1a n-gram hasher
//! for LilStressor v22 (`ARCH_LILSTRESSOR_V1 = 4`), matching `lilstressor/vocab.py` bit-for-bit.

use crate::{StressFormat, StressOptions};

pub const ACUTE: char = '\u{0301}';
pub const GRAVE: char = '\u{0300}';

pub const MAX_WORD_CHARS: usize = 32;
pub const MAX_NGRAMS_PER_WORD: usize = 48;
pub const VOCAB_SIZE: usize = 426;

const UNK_ID: usize = 3;
const BYTE_OFFSET: usize = 4;
const CHAR_OFFSET: usize = 260;

const UK_LOWER: &str = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя";
const UK_UPPER: &str = "АБВГҐДЕЄЖЗИІЇЙКЛМНОПРСТУФХЦЧШЩЬЮЯ";
const EXTRA_CHARS: &str = concat!(
    " 0123456789",
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
    ".,!?;:—–-()«»\"'№%+/\\@#$&*=[]{}<>~^_|…"
);

#[inline]
pub(crate) fn is_uk_letter(c: char) -> bool {
    matches!(
        c,
        'а'..='я' | 'А'..='Я' | 'є' | 'Є' | 'і' | 'І' | 'ї' | 'Ї' | 'ґ' | 'Ґ'
    )
}

#[inline]
pub(crate) fn is_uk_vowel(c: char) -> bool {
    matches!(
        c,
        'а' | 'е' | 'є' | 'и' | 'і' | 'ї' | 'о' | 'у' | 'ю' | 'я'
            | 'А' | 'Е' | 'Є' | 'И' | 'І' | 'Ї' | 'О' | 'У' | 'Ю' | 'Я'
    )
}

#[inline]
pub(crate) fn is_apos(c: char) -> bool {
    matches!(c, '\'' | '’' | 'ʼ' | '`' | '´' | '‘' | 'ʹ' | '′')
}

/// Build the exact 166-entry ordered character table matching `lilstressor/vocab.py`.
pub(crate) fn build_char_table() -> Vec<char> {
    let mut table = Vec::with_capacity(166);
    for s in [UK_LOWER, UK_UPPER, EXTRA_CHARS] {
        for ch in s.chars() {
            if !table.contains(&ch) {
                table.push(ch);
            }
        }
    }
    debug_assert_eq!(CHAR_OFFSET + table.len(), VOCAB_SIZE);
    table
}

#[inline]
pub(crate) fn encode_char(table: &[char], ch: char) -> usize {
    let c = if is_apos(ch) { '\'' } else { ch };
    for (i, &tc) in table.iter().enumerate() {
        if tc == c {
            return CHAR_OFFSET + i;
        }
    }
    let mut buf = [0u8; 4];
    let bytes = c.encode_utf8(&mut buf).as_bytes();
    if let Some(&b0) = bytes.first() {
        BYTE_OFFSET + b0 as usize
    } else {
        UNK_ID
    }
}

#[inline]
pub(crate) fn fnv1a_32(s: &str) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for &b in s.as_bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

pub(crate) fn canonical_lower(surface: &str) -> String {
    let mut out = String::with_capacity(surface.len());
    for ch in surface.chars() {
        if is_apos(ch) {
            out.push('\'');
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        }
    }
    out
}

pub(crate) fn hash_word_id(surface: &str, buckets: usize) -> usize {
    let norm = canonical_lower(surface);
    if norm.is_empty() {
        return 0;
    }
    let mut wrapped = String::with_capacity(norm.len() + 2);
    wrapped.push('<');
    wrapped.push_str(&norm);
    wrapped.push('>');
    1 + (fnv1a_32(&wrapped) as usize % (buckets - 1))
}

pub(crate) fn hash_ngram_ids(surface: &str, buckets: usize, out: &mut Vec<usize>) {
    out.clear();
    let norm = canonical_lower(surface);
    let mut chars = Vec::with_capacity(norm.chars().count() + 2);
    chars.push('<');
    chars.extend(norm.chars());
    chars.push('>');
    let l = chars.len();
    let mut scratch = String::with_capacity(16);
    for n in 3..=5 {
        if l < n {
            continue;
        }
        for i in 0..=l - n {
            scratch.clear();
            for &c in &chars[i..i + n] {
                scratch.push(c);
            }
            out.push(1 + (fnv1a_32(&scratch) as usize % (buckets - 1)));
            if out.len() >= MAX_NGRAMS_PER_WORD {
                return;
            }
        }
    }
    if out.is_empty() {
        scratch.clear();
        for &c in &chars {
            scratch.push(c);
        }
        out.push(1 + (fnv1a_32(&scratch) as usize % (buckets - 1)));
    }
}

#[derive(Clone, Debug)]
pub(crate) struct TokenSpan {
    /// Character offset in `clean` text (matches Python `TokenSpan.start`).
    pub(crate) char_start: usize,
    pub(crate) char_end: usize,
    pub(crate) surface: String,
    pub(crate) is_uk_word: bool,
    pub(crate) vowel_indices: Vec<usize>,
    pub(crate) hyphen_adjacent: bool,
}

pub(crate) fn strip_stress_marks(text: &str) -> String {
    if !text.contains(ACUTE) && !text.contains(GRAVE) {
        return text.to_string();
    }
    text.chars().filter(|&c| c != ACUTE && c != GRAVE).collect()
}

pub(crate) fn tokenize_text(text: &str) -> Vec<TokenSpan> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut tokens: Vec<TokenSpan> = Vec::new();
    let mut i = 0usize;

    while i < n {
        let ch = chars[i].1;
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if is_uk_letter(ch) {
            let start = i;
            let b_start = chars[i].0;
            i += 1;
            while i < n {
                let c = chars[i].1;
                if is_uk_letter(c) {
                    i += 1;
                } else if is_apos(c) && i + 1 < n && is_uk_letter(chars[i + 1].1) {
                    i += 2;
                } else {
                    break;
                }
            }
            let b_end = if i < n { chars[i].0 } else { text.len() };
            let surf = &text[b_start..b_end];
            let vi: Vec<usize> = surf
                .chars()
                .enumerate()
                .filter_map(|(j, c)| if is_uk_vowel(c) { Some(j) } else { None })
                .collect();
            tokens.push(TokenSpan {
                char_start: start,
                char_end: i,
                surface: surf.to_string(),
                is_uk_word: true,
                vowel_indices: vi,
                hyphen_adjacent: false,
            });
        } else {
            let start = i;
            let b_start = chars[i].0;
            if ch.is_alphanumeric() {
                i += 1;
                while i < n && chars[i].1.is_alphanumeric() && !is_uk_letter(chars[i].1) {
                    i += 1;
                }
            } else {
                i += 1;
            }
            let b_end = if i < n { chars[i].0 } else { text.len() };
            tokens.push(TokenSpan {
                char_start: start,
                char_end: i,
                surface: text[b_start..b_end].to_string(),
                is_uk_word: false,
                vowel_indices: Vec::new(),
                hyphen_adjacent: false,
            });
        }
    }

    let nt = tokens.len();
    for idx in 0..nt {
        if !tokens[idx].is_uk_word {
            continue;
        }
        let left_hy = idx > 0
            && tokens[idx - 1].surface == "-"
            && tokens[idx - 1].char_end == tokens[idx].char_start;
        let right_hy = idx + 1 < nt
            && tokens[idx + 1].surface == "-"
            && tokens[idx].char_end == tokens[idx + 1].char_start;
        if left_hy || right_hy {
            tokens[idx].hyphen_adjacent = true;
        }
    }

    tokens
}

pub(crate) fn chunk_tokens(tokens: &[TokenSpan], max_words: usize) -> Vec<&[TokenSpan]> {
    if tokens.is_empty() {
        return Vec::new();
    }
    if tokens.len() <= max_words {
        return vec![tokens];
    }
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let n = tokens.len();
    while start < n {
        let mut end = (start + max_words).min(n);
        if end < n {
            let lower = (start + max_words / 2).max(start);
            for j in (lower + 1..end).rev() {
                if matches!(tokens[j].surface.as_str(), "." | "!" | "?" | ";") {
                    end = j + 1;
                    break;
                }
            }
        }
        chunks.push(&tokens[start..end]);
        start = end;
    }
    chunks
}

pub(crate) fn insert_stress_marks(text: &str, stress_char_positions: &[usize], opts: &StressOptions) -> String {
    if stress_char_positions.is_empty() && !opts.normalize_apostrophes {
        return text.to_string();
    }
    let mut positions = stress_char_positions.to_vec();
    positions.sort_unstable();
    positions.dedup();

    let (mark, before_vowel) = match opts.format {
        StressFormat::AcuteAfterVowel => (ACUTE, false),
        StressFormat::PlusAfterVowel => ('+', false),
        StressFormat::PlusBeforeVowel => ('+', true),
        StressFormat::IpaBeforeVowel => ('ˈ', true),
    };

    let mut out = String::with_capacity(text.len() + positions.len() * 2);
    let mut pi = 0usize;
    for (ci, ch) in text.chars().enumerate() {
        let emit_ch = if opts.normalize_apostrophes && is_apos(ch) {
            '\''
        } else {
            ch
        };
        let is_stressed = if pi < positions.len() && positions[pi] == ci {
            pi += 1;
            true
        } else {
            false
        };
        if is_stressed && before_vowel {
            out.push(mark);
        }
        out.push(emit_ch);
        if is_stressed && !before_vowel {
            out.push(mark);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_table_and_fnv1a_match_upstream() {
        let tbl = build_char_table();
        assert_eq!(CHAR_OFFSET + tbl.len(), VOCAB_SIZE);
        assert_eq!(encode_char(&tbl, 'а'), 260);
        assert_eq!(encode_char(&tbl, '’'), encode_char(&tbl, '\''));
        // Check FNV-1a against known standard vector
        assert_eq!(fnv1a_32(""), 0x811C_9DC5);
        assert_eq!(fnv1a_32("a"), 0xE40C_292C);
    }

    #[test]
    fn tokenize_handles_apostrophes_and_hyphens() {
        let toks = tokenize_text("все-таки з'їсти 42.");
        assert_eq!(toks.len(), 6);
        assert_eq!(toks[0].surface, "все");
        assert!(toks[0].hyphen_adjacent);
        assert_eq!(toks[1].surface, "-");
        assert_eq!(toks[2].surface, "таки");
        assert!(toks[2].hyphen_adjacent);
        assert_eq!(toks[3].surface, "з'їсти");
        assert!(toks[3].is_uk_word);
        assert!(!toks[3].hyphen_adjacent);
        assert_eq!(toks[3].vowel_indices, vec![2, 5]);
        assert_eq!(toks[4].surface, "42");
        assert!(!toks[4].is_uk_word);
        assert_eq!(toks[5].surface, ".");
    }
}
