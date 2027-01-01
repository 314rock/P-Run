#![allow(dead_code)]
//! Minimal zero-dependency JSON parser for PRK `SEC_MODEL_CONFIG` metadata.

use crate::{Error, Result};
use std::collections::HashMap;

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) enum JVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(HashMap<String, JVal>),
}

#[allow(dead_code)]
impl JVal {
    pub(crate) fn as_obj(&self) -> Result<&HashMap<String, JVal>> {
        match self {
            Self::Obj(m) => Ok(m),
            _ => Err(Error::new("expected JSON object")),
        }
    }

    pub(crate) fn as_arr(&self) -> Result<&[JVal]> {
        match self {
            Self::Arr(a) => Ok(a),
            _ => Err(Error::new("expected JSON array")),
        }
    }

    pub(crate) fn as_str(&self) -> Result<&str> {
        match self {
            Self::Str(s) => Ok(s.as_str()),
            _ => Err(Error::new("expected JSON string")),
        }
    }

    pub(crate) fn as_f64(&self) -> Result<f64> {
        match self {
            Self::Num(n) => Ok(*n),
            _ => Err(Error::new("expected JSON number")),
        }
    }

    pub(crate) fn as_f32(&self) -> Result<f32> {
        Ok(self.as_f64()? as f32)
    }

    pub(crate) fn as_usize(&self) -> Result<usize> {
        match self {
            Self::Num(n) if *n >= 0.0 => Ok(*n as usize),
            _ => Err(Error::new("expected non-negative JSON integer")),
        }
    }

    pub(crate) fn as_bool(&self) -> Result<bool> {
        match self {
            Self::Bool(b) => Ok(*b),
            _ => Err(Error::new("expected JSON bool")),
        }
    }

    pub(crate) fn get(&self, key: &str) -> Result<&JVal> {
        self.as_obj()?
            .get(key)
            .ok_or_else(|| Error::new(format!("missing JSON key {key:?}")))
    }

    pub(crate) fn get_opt(&self, key: &str) -> Option<&JVal> {
        match self {
            Self::Obj(m) => m.get(key),
            _ => None,
        }
    }
}

pub(crate) fn parse_json(input: &str) -> Result<JVal> {
    let mut p = Parser {
        b: input.as_bytes(),
        i: 0,
    };
    p.parse()
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn parse(&mut self) -> Result<JVal> {
        self.skip_ws();
        let ch = *self
            .b
            .get(self.i)
            .ok_or_else(|| Error::new("unexpected EOF in JSON"))?;
        match ch {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => Ok(JVal::Str(self.parse_str()?)),
            b'-' | b'0'..=b'9' => Ok(JVal::Num(self.parse_num()?)),
            b't' if self.b.get(self.i..self.i + 4) == Some(b"true") => {
                self.i += 4;
                Ok(JVal::Bool(true))
            }
            b'f' if self.b.get(self.i..self.i + 5) == Some(b"false") => {
                self.i += 5;
                Ok(JVal::Bool(false))
            }
            b'n' if self.b.get(self.i..self.i + 4) == Some(b"null") => {
                self.i += 4;
                Ok(JVal::Null)
            }
            _ => Err(Error::new(format!("unexpected JSON byte {ch:#x}"))),
        }
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        let raw = self
            .b
            .get(self.i..self.i + 4)
            .ok_or_else(|| Error::new("EOF in \\u escape"))?;
        self.i += 4;
        let s = std::str::from_utf8(raw).map_err(|_| Error::new("invalid \\u escape"))?;
        u16::from_str_radix(s, 16).map_err(|_| Error::new("invalid hex in \\u escape"))
    }

    fn parse_str(&mut self) -> Result<String> {
        if self.b.get(self.i) != Some(&b'"') {
            return Err(Error::new("expected '\"'"));
        }
        self.i += 1;
        let mut out = Vec::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return String::from_utf8(out).map_err(|_| Error::new("invalid UTF-8 in JSON string"));
            }
            if c == b'\\' {
                let esc = *self
                    .b
                    .get(self.i)
                    .ok_or_else(|| Error::new("EOF in JSON escape"))?;
                self.i += 1;
                match esc {
                    b'"' => out.push(b'"'),
                    b'\\' => out.push(b'\\'),
                    b'/' => out.push(b'/'),
                    b'b' => out.push(0x08),
                    b'f' => out.push(0x0C),
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'u' => {
                        let u1 = self.parse_hex4()?;
                        let cp = if (0xD800..=0xDBFF).contains(&u1) {
                            // UTF-16 surrogate pair (critical for emoji in LilNormalizer vocab!)
                            if self.b.get(self.i..self.i + 2) != Some(b"\\u") {
                                return Err(Error::new("unpaired high surrogate in JSON"));
                            }
                            self.i += 2;
                            let u2 = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&u2) {
                                return Err(Error::new("invalid low surrogate in JSON"));
                            }
                            0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00))
                        } else {
                            u1 as u32
                        };
                        let ch = char::from_u32(cp)
                            .ok_or_else(|| Error::new("invalid unicode scalar in JSON"))?;
                        let mut tmp = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                    other => out.push(other),
                }
            } else {
                out.push(c);
            }
        }
        Err(Error::new("unterminated JSON string"))
    }

    fn parse_num(&mut self) -> Result<f64> {
        let start = self.i;
        if self.b.get(self.i) == Some(&b'-') {
            self.i += 1;
        }
        while self.i < self.b.len()
            && matches!(self.b[self.i], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
        {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i])
            .map_err(|_| Error::new("invalid JSON number"))?;
        s.parse::<f64>()
            .map_err(|_| Error::new(format!("bad JSON number {s:?}")))
    }

    fn parse_arr(&mut self) -> Result<JVal> {
        self.i += 1;
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.b.get(self.i) == Some(&b']') {
                self.i += 1;
                return Ok(JVal::Arr(items));
            }
            items.push(self.parse()?);
            self.skip_ws();
            if self.b.get(self.i) == Some(&b',') {
                self.i += 1;
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JVal> {
        self.i += 1;
        let mut map = HashMap::new();
        loop {
            self.skip_ws();
            if self.b.get(self.i) == Some(&b'}') {
                self.i += 1;
                return Ok(JVal::Obj(map));
            }
            let k = self.parse_str()?;
            self.skip_ws();
            if self.b.get(self.i) != Some(&b':') {
                return Err(Error::new("expected ':' in JSON object"));
            }
            self.i += 1;
            let v = self.parse()?;
            map.insert(k, v);
            self.skip_ws();
            if self.b.get(self.i) == Some(&b',') {
                self.i += 1;
            }
        }
    }
}
