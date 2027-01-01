//! Zero-copy front-coded dictionary tables (`FCD1`, `FCH1`) and sorted binary-search
//! vocabulary tables (`SVOC`) borrowed directly out of `PrkPackage::bytes`.
//!
//! Zero heap copies of payloads and zero per-word String allocations on model load.

use crate::{Error, Result};
use std::cmp::Ordering;
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HomographEntry {
    pub cand_mask: u16,
    pub prior_v: u8,
}

/// Zero-copy header pointing into `PrkPackage::bytes` for a front-coded block table.
#[derive(Clone, Debug)]
pub(crate) struct FcTableRef {
    block_size: usize,
    num_entries: usize,
    num_blocks: usize,
    offsets_start: usize,
    payload_range: Range<usize>,
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16> {
    let b = buf
        .get(off..off + 2)
        .ok_or_else(|| Error::new("unexpected EOF reading u16 in aux table"))?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32> {
    let b = buf
        .get(off..off + 4)
        .ok_or_else(|| Error::new("unexpected EOF reading u32 in aux table"))?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

impl FcTableRef {
    pub(crate) fn parse(
        pkg_bytes: &[u8],
        range: Range<usize>,
        expected_magic: &[u8; 4],
    ) -> Result<Self> {
        let bytes = pkg_bytes
            .get(range.clone())
            .ok_or_else(|| Error::new("front-coded table range out of bounds"))?;
        if bytes.len() < 16 {
            return Err(Error::new("front-coded table too short"));
        }
        if &bytes[0..4] != expected_magic {
            return Err(Error::new(format!(
                "bad front-coded magic: expected {:?}, got {:?}",
                expected_magic,
                &bytes[0..4]
            )));
        }
        let block_size = read_u16_le(bytes, 4)? as usize;
        let _flags = read_u16_le(bytes, 6)?;
        let num_entries = read_u32_le(bytes, 8)? as usize;
        let num_blocks = read_u32_le(bytes, 12)? as usize;
        if block_size == 0 {
            return Err(Error::new("front-coded block_size must be > 0"));
        }
        let offsets_bytes = num_blocks
            .checked_mul(4)
            .ok_or_else(|| Error::new("front-coded block_offsets overflow"))?;
        let offsets_end = 16usize
            .checked_add(offsets_bytes)
            .ok_or_else(|| Error::new("front-coded header overflow"))?;
        if offsets_end > bytes.len() {
            return Err(Error::new("front-coded block offsets truncated"));
        }
        Ok(Self {
            block_size,
            num_entries,
            num_blocks,
            offsets_start: range.start + 16,
            payload_range: (range.start + offsets_end)..range.end,
        })
    }

    #[inline]
    fn block_offset(&self, pkg_bytes: &[u8], idx: usize) -> usize {
        let off = self.offsets_start + idx * 4;
        u32::from_le_bytes([
            pkg_bytes[off],
            pkg_bytes[off + 1],
            pkg_bytes[off + 2],
            pkg_bytes[off + 3],
        ]) as usize
    }

    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.num_entries
    }

    /// Exact zero-false-positive lookup in an `FCD1` exception table.
    pub(crate) fn get_exception(&self, pkg_bytes: &[u8], word: &str) -> Option<u8> {
        let key = word.as_bytes();
        let nb = self.num_blocks;
        if nb == 0 || key.is_empty() || key.len() > 255 {
            return None;
        }
        let payload = &pkg_bytes[self.payload_range.clone()];
        let mut lo = 0usize;
        let mut hi = nb;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let off = self.block_offset(pkg_bytes, mid);
            let suf_len = *payload.get(off + 1)? as usize;
            let first_key = payload.get(off + 3..off + 3 + suf_len)?;
            match first_key.cmp(key) {
                Ordering::Less => lo = mid + 1,
                Ordering::Equal => return Some(payload[off + 2]),
                Ordering::Greater => hi = mid,
            }
        }
        if lo == 0 {
            return None;
        }
        let block_idx = lo - 1;
        let mut pos = self.block_offset(pkg_bytes, block_idx);
        let end = if block_idx + 1 < nb {
            self.block_offset(pkg_bytes, block_idx + 1)
        } else {
            payload.len()
        };

        let mut cur = [0u8; 256];
        let mut cur_len = 0usize;
        let mut count = 0usize;
        while pos < end && count < self.block_size {
            if pos + 3 > end {
                break;
            }
            let cp = payload[pos] as usize;
            let suf_len = payload[pos + 1] as usize;
            let val = payload[pos + 2];
            pos += 3;
            if cp > cur_len || cp + suf_len > 256 || pos + suf_len > end {
                break;
            }
            cur[cp..cp + suf_len].copy_from_slice(&payload[pos..pos + suf_len]);
            cur_len = cp + suf_len;
            pos += suf_len;
            count += 1;

            match cur[..cur_len].cmp(key) {
                Ordering::Equal => return Some(val),
                Ordering::Greater => return None,
                Ordering::Less => {}
            }
        }
        None
    }

    /// Exact lookup in an `FCH1` homograph table.
    pub(crate) fn get_homograph(&self, pkg_bytes: &[u8], word: &str) -> Option<HomographEntry> {
        let key = word.as_bytes();
        let nb = self.num_blocks;
        if nb == 0 || key.is_empty() || key.len() > 255 {
            return None;
        }
        let payload = &pkg_bytes[self.payload_range.clone()];
        let mut lo = 0usize;
        let mut hi = nb;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let off = self.block_offset(pkg_bytes, mid);
            let suf_len = *payload.get(off + 1)? as usize;
            let first_key = payload.get(off + 5..off + 5 + suf_len)?;
            match first_key.cmp(key) {
                Ordering::Less => lo = mid + 1,
                Ordering::Equal => {
                    let mask = u16::from_le_bytes([payload[off + 2], payload[off + 3]]);
                    let prior = payload[off + 4];
                    return Some(HomographEntry {
                        cand_mask: mask,
                        prior_v: prior,
                    });
                }
                Ordering::Greater => hi = mid,
            }
        }
        if lo == 0 {
            return None;
        }
        let block_idx = lo - 1;
        let mut pos = self.block_offset(pkg_bytes, block_idx);
        let end = if block_idx + 1 < nb {
            self.block_offset(pkg_bytes, block_idx + 1)
        } else {
            payload.len()
        };

        let mut cur = [0u8; 256];
        let mut cur_len = 0usize;
        let mut count = 0usize;
        while pos < end && count < self.block_size {
            if pos + 5 > end {
                break;
            }
            let cp = payload[pos] as usize;
            let suf_len = payload[pos + 1] as usize;
            let mask = u16::from_le_bytes([payload[pos + 2], payload[pos + 3]]);
            let prior = payload[pos + 4];
            pos += 5;
            if cp > cur_len || cp + suf_len > 256 || pos + suf_len > end {
                break;
            }
            cur[cp..cp + suf_len].copy_from_slice(&payload[pos..pos + suf_len]);
            cur_len = cp + suf_len;
            pos += suf_len;
            count += 1;

            match cur[..cur_len].cmp(key) {
                Ordering::Equal => {
                    return Some(HomographEntry {
                        cand_mask: mask,
                        prior_v: prior,
                    })
                }
                Ordering::Greater => return None,
                Ordering::Less => {}
            }
        }
        None
    }
}

/// Zero-copy sorted vocabulary table (`SVOC`) stored directly inside `SEC_AUX_DATA`.
///
/// Binary layout:
/// - `magic`: `"SVOC"` (4 bytes)
/// - `count`: `u32` (number of entries sorted lexicographically by raw UTF-8 bytes)
/// - `entries`: `count` records of `(str_offset: u32, str_len: u16, vocab_id: u16)` (8 bytes each)
/// - `str_pool`: concatenated UTF-8 bytes
#[derive(Clone, Debug)]
pub(crate) struct SortedVocabRef {
    count: usize,
    entries_start: usize,
    pool_range: Range<usize>,
}

impl SortedVocabRef {
    pub(crate) fn parse(pkg_bytes: &[u8], range: Range<usize>) -> Result<Self> {
        let bytes = pkg_bytes
            .get(range.clone())
            .ok_or_else(|| Error::new("SVOC range out of bounds"))?;
        if bytes.len() < 8 || &bytes[0..4] != b"SVOC" {
            return Err(Error::new("invalid SVOC header"));
        }
        let count = read_u32_le(bytes, 4)? as usize;
        let entries_bytes = count
            .checked_mul(8)
            .ok_or_else(|| Error::new("SVOC entries overflow"))?;
        let pool_rel = 8usize
            .checked_add(entries_bytes)
            .ok_or_else(|| Error::new("SVOC header overflow"))?;
        if pool_rel > bytes.len() {
            return Err(Error::new("SVOC entries truncated"));
        }
        Ok(Self {
            count,
            entries_start: range.start + 8,
            pool_range: (range.start + pool_rel)..range.end,
        })
    }

    #[inline]
    pub(crate) fn get(&self, pkg_bytes: &[u8], key: &str) -> Option<usize> {
        let target = key.as_bytes();
        let pool = &pkg_bytes[self.pool_range.clone()];
        let mut lo = 0usize;
        let mut hi = self.count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let eoff = self.entries_start + mid * 8;
            let soff = u32::from_le_bytes([
                pkg_bytes[eoff],
                pkg_bytes[eoff + 1],
                pkg_bytes[eoff + 2],
                pkg_bytes[eoff + 3],
            ]) as usize;
            let slen = u16::from_le_bytes([pkg_bytes[eoff + 4], pkg_bytes[eoff + 5]]) as usize;
            let s = pool.get(soff..soff + slen)?;
            match s.cmp(target) {
                Ordering::Less => lo = mid + 1,
                Ordering::Equal => {
                    let id = u16::from_le_bytes([pkg_bytes[eoff + 6], pkg_bytes[eoff + 7]]);
                    return Some(id as usize);
                }
                Ordering::Greater => hi = mid,
            }
        }
        None
    }
}
