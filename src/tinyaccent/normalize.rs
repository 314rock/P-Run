//! Stage 0: Non-destructive Ukrainian UTF-8 normalizer, tokenizer, manual-stress guard,
//! hyphen/compound handler, and output emitter (ported from TinyAccentor, Apache-2.0).

pub use crate::{HomographFallback, StressFormat, StressOptions};

pub const ACUTE: char = '\u{0301}';
pub const GRAVE: char = '\u{0300}';
pub const SPACING_ACUTE: char = '\u{00B4}';

#[inline]
pub(crate) fn is_uk_vowel(c: char) -> bool {
    matches!(
        c,
        'а' | 'е' | 'є' | 'и' | 'і' | 'ї' | 'о' | 'у' | 'ю' | 'я'
            | 'А' | 'Е' | 'Є' | 'И' | 'І' | 'Ї' | 'О' | 'У' | 'Ю' | 'Я'
    )
}

#[inline]
pub(crate) fn is_uk_letter(c: char) -> bool {
    matches!(
        c,
        'а'..='я'
            | 'А'..='Я'
            | 'є' | 'Є'
            | 'і' | 'І'
            | 'ї' | 'Ї'
            | 'ґ' | 'Ґ'
    )
}

#[inline]
pub(crate) fn is_apostrophe(c: char) -> bool {
    matches!(c, '\'' | '’' | 'ʼ' | '`' | '‘')
}

#[inline]
pub(crate) fn is_hyphen(c: char) -> bool {
    matches!(c, '-' | '\u{2010}' | '\u{2011}')
}

pub(crate) fn is_unstressed_hyphen_affix(lower: &str) -> bool {
    matches!(
        lower,
        "по" | "будь" | "небудь" | "казна" | "хтозна" | "бозна" | "аби" | "де"
            | "но" | "то" | "бо" | "от" | "таки" | "пів" | "напів" | "екс"
            | "віце" | "міні" | "максі"
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpanKind {
    Word,
    Other,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TokenSpan {
    pub(crate) kind: SpanKind,
    pub(crate) clean_raw: String,
    pub(crate) norm: String,
    pub(crate) vowel_count: usize,
    pub(crate) manual_stresses: Vec<u8>,
    pub(crate) locked: bool,
}

pub(crate) fn parse_word_slice(raw: &str) -> (String, String, usize, Vec<u8>) {
    let chars: Vec<char> = raw.chars().collect();
    let mut clean_raw = String::with_capacity(raw.len());
    let mut norm = String::with_capacity(raw.len());
    let mut manual_stresses: Vec<u8> = Vec::new();
    let mut vowel_count: usize = 0;

    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch == ACUTE || ch == SPACING_ACUTE {
            if vowel_count > 0 {
                let idx = (vowel_count - 1) as u8;
                if !manual_stresses.contains(&idx) {
                    manual_stresses.push(idx);
                }
            }
            i += 1;
            continue;
        }
        if ch == GRAVE {
            i += 1;
            continue;
        }
        if ch == '+' {
            let prev_is_vowel = clean_raw.chars().last().is_some_and(is_uk_vowel);
            let next_is_vowel = i + 1 < chars.len() && is_uk_vowel(chars[i + 1]);
            if prev_is_vowel {
                let idx = (vowel_count - 1) as u8;
                if !manual_stresses.contains(&idx) {
                    manual_stresses.push(idx);
                }
                i += 1;
                continue;
            } else if next_is_vowel {
                let v = chars[i + 1];
                clean_raw.push(v);
                for lc in v.to_lowercase() {
                    norm.push(lc);
                }
                let idx = vowel_count as u8;
                vowel_count += 1;
                if !manual_stresses.contains(&idx) {
                    manual_stresses.push(idx);
                }
                i += 2;
                continue;
            } else {
                clean_raw.push('+');
                norm.push('+');
                i += 1;
                continue;
            }
        }

        clean_raw.push(ch);
        if is_uk_vowel(ch) {
            vowel_count += 1;
        }
        if is_apostrophe(ch) {
            norm.push('\'');
        } else if is_hyphen(ch) {
            norm.push('-');
        } else {
            for lc in ch.to_lowercase() {
                norm.push(lc);
            }
        }
        i += 1;
    }

    (clean_raw, norm, vowel_count, manual_stresses)
}

pub(crate) fn tokenize_spans(text: &str) -> Vec<TokenSpan> {
    let mut spans = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut i = 0;

    let is_word_start = |idx: usize| -> bool {
        let ch = chars[idx].1;
        if is_uk_letter(ch) {
            return true;
        }
        ch == '+' && idx + 1 < n && is_uk_vowel(chars[idx + 1].1)
    };

    while i < n {
        if is_word_start(i) {
            let byte_start = chars[i].0;
            i += 1;
            while i < n {
                let ch = chars[i].1;
                if is_uk_letter(ch) || ch == ACUTE || ch == GRAVE || ch == SPACING_ACUTE {
                    i += 1;
                } else if ch == '+' {
                    let prev_is_v = is_uk_vowel(chars[i - 1].1);
                    let next_is_v = i + 1 < n && is_uk_vowel(chars[i + 1].1);
                    if prev_is_v || next_is_v {
                        i += 1;
                    } else {
                        break;
                    }
                } else if is_apostrophe(ch) || is_hyphen(ch) {
                    if i + 1 < n
                        && (is_uk_letter(chars[i + 1].1)
                            || (chars[i + 1].1 == '+' && i + 2 < n && is_uk_vowel(chars[i + 2].1)))
                    {
                        i += 1;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            let byte_end = if i < n { chars[i].0 } else { text.len() };
            let slice = &text[byte_start..byte_end];
            let (clean_raw, norm, vowel_count, manual_stresses) = parse_word_slice(slice);
            let locked = !manual_stresses.is_empty() || slice.contains(GRAVE);
            spans.push(TokenSpan {
                kind: SpanKind::Word,
                clean_raw,
                norm,
                vowel_count,
                manual_stresses,
                locked,
            });
        } else {
            let byte_start = chars[i].0;
            i += 1;
            while i < n && !is_word_start(i) {
                i += 1;
            }
            let byte_end = if i < n { chars[i].0 } else { text.len() };
            let slice = &text[byte_start..byte_end];
            spans.push(TokenSpan {
                kind: SpanKind::Other,
                clean_raw: slice.to_string(),
                norm: String::new(),
                vowel_count: 0,
                manual_stresses: Vec::new(),
                locked: false,
            });
        }
    }

    spans
}

pub(crate) fn render_word(
    clean_raw: &str,
    primary_vowels: &[u8],
    secondary_vowels: &[u8],
    opts: &StressOptions,
) -> String {
    let mut out = String::with_capacity(clean_raw.len() + primary_vowels.len() * 2 + 4);
    let mut v_idx: usize = 0;

    for ch in clean_raw.chars() {
        let emitted_ch = if opts.normalize_apostrophes && is_apostrophe(ch) {
            '\''
        } else {
            ch
        };
        if is_uk_vowel(ch) {
            let idx = v_idx as u8;
            let is_primary = primary_vowels.contains(&idx);
            let is_secondary = !is_primary
                && opts.compound_secondary_stress
                && secondary_vowels.contains(&idx);
            match opts.format {
                StressFormat::AcuteAfterVowel => {
                    out.push(emitted_ch);
                    if is_primary {
                        out.push(ACUTE);
                    } else if is_secondary {
                        out.push(GRAVE);
                    }
                }
                StressFormat::PlusAfterVowel => {
                    out.push(emitted_ch);
                    if is_primary {
                        out.push('+');
                    }
                }
                StressFormat::PlusBeforeVowel => {
                    if is_primary {
                        out.push('+');
                    }
                    out.push(emitted_ch);
                }
                StressFormat::IpaBeforeVowel => {
                    if is_primary {
                        out.push('ˈ');
                    } else if is_secondary {
                        out.push('ˌ');
                    }
                    out.push(emitted_ch);
                }
            }
            v_idx += 1;
        } else {
            out.push(emitted_ch);
        }
    }

    out
}
