//! Sliding-window planning, BIOES span extraction, and right-to-left splicing for LilNormalizer v11.
//! Matches `lilnormalizer/windowing.py` and `lilnormalizer/taxonomy.py` bit-for-bit.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Window {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) core_lo: usize,
    pub(crate) core_hi: usize,
}

/// Find all end offsets matching Python regex `r"[.!?…]+[\"»)\]]*\s+"` over Unicode chars.
fn find_sent_end_cuts(chars: &[char]) -> Vec<usize> {
    let n = chars.len();
    let mut cuts = Vec::new();
    cuts.push(0);
    cuts.push(n);
    let mut i = 0usize;
    while i < n {
        if matches!(chars[i], '.' | '!' | '?' | '…') {
            let mut j = i + 1;
            while j < n && matches!(chars[j], '.' | '!' | '?' | '…') {
                j += 1;
            }
            while j < n && matches!(chars[j], '"' | '»' | ')' | ']') {
                j += 1;
            }
            if j < n && chars[j].is_whitespace() {
                while j < n && chars[j].is_whitespace() {
                    j += 1;
                }
                cuts.push(j);
                i = j;
                continue;
            }
        }
        i += 1;
    }
    cuts.sort_unstable();
    cuts.dedup();
    cuts
}

pub(crate) fn plan_windows(chars: &[char], max_len: usize, overlap: usize) -> Vec<Window> {
    let n = chars.len();
    if n <= max_len {
        return vec![Window {
            start: 0,
            end: n,
            core_lo: 0,
            core_hi: n,
        }];
    }
    let cuts = find_sent_end_cuts(chars);
    let mut wins = Vec::new();
    let mut a = 0usize;
    let half = overlap / 2;
    while a < n {
        let limit = a + max_len.saturating_sub(overlap);
        let mut best_fit: Option<usize> = None;
        for &c in &cuts {
            if c > a && c <= limit {
                best_fit = Some(c);
            }
        }
        if let Some(b) = best_fit {
            wins.push(Window {
                start: a.saturating_sub(half),
                end: (b + half).min(n),
                core_lo: a,
                core_hi: b,
            });
            a = b;
            continue;
        }
        let b = cuts.iter().copied().find(|&c| c > a).unwrap_or(n);
        let mut pos = a;
        let mut lo = a;
        loop {
            let end = (pos + max_len).min(b);
            let hi = if end == b { b } else { end - overlap / 2 };
            wins.push(Window {
                start: pos,
                end,
                core_lo: lo,
                core_hi: hi,
            });
            if end == b {
                break;
            }
            let mut nxt = end - overlap;
            let search_end = (nxt + overlap / 2).min(hi);
            for k in nxt..search_end {
                if chars[k].is_whitespace() {
                    nxt = k + 1;
                    break;
                }
            }
            pos = nxt;
            lo = hi;
        }
        a = b;
    }
    wins
}

pub(crate) fn spans_from_tags(tags: &[usize]) -> Vec<(usize, usize)> {
    // Tags: O=0, B=1, I=2, E=3, S=4
    let mut spans = Vec::new();
    let mut start: Option<usize> = None;
    for (k, &t) in tags.iter().enumerate() {
        match t {
            4 => {
                spans.push((k, k + 1));
                start = None;
            }
            1 => {
                start = Some(k);
            }
            3 => {
                if let Some(s) = start {
                    spans.push((s, k + 1));
                    start = None;
                }
            }
            0 => {
                start = None;
            }
            _ => {}
        }
    }
    spans
}

pub(crate) fn merge_spans(mut spans: Vec<(usize, usize, String)>) -> Vec<(usize, usize, String)> {
    spans.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
    let mut out: Vec<(usize, usize, String)> = Vec::with_capacity(spans.len());
    for s in spans {
        if let Some(last) = out.last() {
            if s.0 < last.1 {
                continue;
            }
        }
        out.push(s);
    }
    out
}

pub(crate) fn splice_chars(chars: &[char], spans: &[(usize, usize, String)]) -> String {
    if spans.is_empty() {
        return chars.iter().collect();
    }
    // `spans` is non-overlapping and sorted ascending by `start`.
    let mut out = String::with_capacity(chars.len() * 2);
    let mut prev = 0usize;
    for (s, e, norm) in spans {
        for &c in &chars[prev..*s] {
            out.push(c);
        }
        out.push_str(norm);
        prev = *e;
    }
    for &c in &chars[prev..] {
        out.push(c);
    }
    out
}
