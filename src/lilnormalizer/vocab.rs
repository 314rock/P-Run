//! Raw Unicode character vocabulary with UTF-8 byte fallback for LilNormalizer v11.
//! Matches `lilnormalizer/vocab.py` bit-for-bit (681 tokens: 4 specials + 256 bytes + 421 chars).

use std::collections::HashMap;

#[allow(dead_code)]
pub const PAD: usize = 0;
pub const BOS: usize = 1;
pub const EOS: usize = 2;
#[allow(dead_code)]
pub const MASK: usize = 3;
pub const BYTE0: usize = 4;
pub const FIRST_CHAR: usize = 260;

pub(crate) struct NormVocab {
    chars: Vec<char>,
    char_to_id: HashMap<char, usize>,
}

impl NormVocab {
    pub(crate) fn from_chars(vocab_chars: &str) -> Self {
        let chars: Vec<char> = vocab_chars.chars().collect();
        let mut char_to_id = HashMap::with_capacity(chars.len());
        for (i, &ch) in chars.iter().enumerate() {
            char_to_id.insert(ch, FIRST_CHAR + i);
        }
        Self { chars, char_to_id }
    }

    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        FIRST_CHAR + self.chars.len()
    }

    /// Encode text into `(token_ids, char_offsets)` where `char_offsets[t]` is the
    /// Unicode scalar index in `text` of token `t`.
    pub(crate) fn encode(&self, text: &str) -> (Vec<usize>, Vec<usize>) {
        let mut ids = Vec::with_capacity(text.len());
        let mut offs = Vec::with_capacity(text.len());
        let mut utf8_buf = [0u8; 4];
        for (k, ch) in text.chars().enumerate() {
            if let Some(&tid) = self.char_to_id.get(&ch) {
                ids.push(tid);
                offs.push(k);
            } else {
                for &b in ch.encode_utf8(&mut utf8_buf).as_bytes() {
                    ids.push(BYTE0 + b as usize);
                    offs.push(k);
                }
            }
        }
        (ids, offs)
    }

    pub(crate) fn decode(&self, ids: &[usize]) -> String {
        let mut out = String::with_capacity(ids.len() * 2);
        let mut buf: Vec<u8> = Vec::new();
        for &id in ids {
            if id == EOS {
                break;
            }
            if (BYTE0..FIRST_CHAR).contains(&id) {
                buf.push((id - BYTE0) as u8);
                continue;
            }
            if !buf.is_empty() {
                out.push_str(&String::from_utf8_lossy(&buf));
                buf.clear();
            }
            if id >= FIRST_CHAR {
                if let Some(&ch) = self.chars.get(id - FIRST_CHAR) {
                    out.push(ch);
                }
            }
        }
        if !buf.is_empty() {
            out.push_str(&String::from_utf8_lossy(&buf));
        }
        out
    }
}

#[inline]
pub(crate) fn token_span_to_chars(
    offs: &[usize],
    n_chars: usize,
    ts: usize,
    te: usize,
) -> (usize, usize) {
    let s = offs[ts];
    let e = (offs[te - 1] + 1).min(n_chars);
    (s, e)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_encode_decode_byte_fallback() {
        let v = NormVocab::from_chars("абв123 ");
        let text = "а1 🌡️б";
        let (ids, offs) = v.encode(text);
        assert_eq!(ids.len(), offs.len());
        assert!(ids.iter().any(|&id| (BYTE0..FIRST_CHAR).contains(&id)));
        assert_eq!(v.decode(&ids), text);
        // EOS terminates decoding
        let mut with_eos = ids.clone();
        with_eos.push(EOS);
        with_eos.push(FIRST_CHAR);
        assert_eq!(v.decode(&with_eos), text);
    }
}
