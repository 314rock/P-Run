//! Parity verifier for TinyAccentor v5 PRK models against upstream Stage 2 & Stage 3 fixtures.
//!
//! Usage:
//!   cargo run --release --example verify_tinyaccent -- <model.prk> <stage2.jsonl|none> <stage3.jsonl|none> [--backend float|integer]

use p_run::{Backend, Model};
use std::io::BufRead;
use std::time::Instant;

fn parse_string_field(line: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\":");
    let pos = line.find(&pat)? + pat.len();
    let rest = line[pos..].trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let bytes = rest.as_bytes();
    let mut i = 1;
    let mut out = Vec::new();
    while i < bytes.len() {
        if bytes[i] == b'"' {
            return String::from_utf8(out).ok();
        }
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 1;
            match bytes[i] {
                b'"' => out.push(b'"'),
                b'\\' => out.push(b'\\'),
                b'n' => out.push(b'\n'),
                b't' => out.push(b'\t'),
                b'u' if i + 4 < bytes.len() => {
                    let hex = std::str::from_utf8(&bytes[i + 1..i + 5]).ok()?;
                    let cp = u32::from_str_radix(hex, 16).ok()?;
                    let ch = char::from_u32(cp)?;
                    let mut tmp = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    i += 4;
                }
                other => out.push(other),
            }
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    None
}

fn parse_u8_field(line: &str, key: &str) -> Option<u8> {
    let pat = format!("\"{key}\":");
    let pos = line.find(&pat)? + pat.len();
    let rest = line[pos..].trim_start();
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn parse_tokens_array(line: &str) -> Option<Vec<String>> {
    let pat = "\"tokens\":";
    let pos = line.find(pat)? + pat.len();
    let rest = line[pos..].trim_start();
    if !rest.starts_with('[') {
        return None;
    }
    let bytes = rest.as_bytes();
    let mut i = 1;
    let mut toks = Vec::new();
    while i < bytes.len() {
        while i < bytes.len() && matches!(bytes[i], b' ' | b',' | b'\t') {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b']' {
            break;
        }
        if bytes[i] != b'"' {
            return None;
        }
        i += 1;
        let mut out = Vec::new();
        while i < bytes.len() && bytes[i] != b'"' {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                i += 1;
                match bytes[i] {
                    b'"' => out.push(b'"'),
                    b'\\' => out.push(b'\\'),
                    b'u' if i + 4 < bytes.len() => {
                        let hex = std::str::from_utf8(&bytes[i + 1..i + 5]).ok()?;
                        let cp = u32::from_str_radix(hex, 16).ok()?;
                        let ch = char::from_u32(cp)?;
                        let mut tmp = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                        i += 4;
                    }
                    other => out.push(other),
                }
            } else {
                out.push(bytes[i]);
            }
            i += 1;
        }
        i += 1; // skip closing quote
        toks.push(String::from_utf8(out).ok()?);
    }
    Some(toks)
}

struct Target {
    t: usize,
    v: u8,
    logits: Vec<f32>,
}

fn parse_targets(line: &str) -> Vec<Target> {
    let mut targets = Vec::new();
    let Some(pos) = line.find("\"targets\":") else {
        return targets;
    };
    let mut rest = &line[pos..];
    while let Some(obj_start) = rest.find("{\"t\":") {
        let slice = &rest[obj_start..];
        let Some(obj_end) = slice.find('}') else {
            break;
        };
        let obj = &slice[..=obj_end];
        if let (Some(t), Some(v)) = (parse_u8_field(obj, "t"), parse_u8_field(obj, "v")) {
            let mut logits = Vec::new();
            if let Some(lpos) = obj.find("\"logits\":") {
                if let Some(b0) = obj[lpos..].find('[') {
                    if let Some(b1) = obj[lpos + b0..].find(']') {
                        for item in obj[lpos + b0 + 1..lpos + b0 + b1].split(',') {
                            if let Ok(val) = item.trim().parse::<f32>() {
                                logits.push(val);
                            }
                        }
                    }
                }
            }
            targets.push(Target { t: t as usize, v, logits });
        }
        rest = &slice[obj_end + 1..];
    }
    targets
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: verify_tinyaccent <model.prk> <stage2.jsonl|none> <stage3.jsonl|none> [--backend float|integer] [--threads N]");
        std::process::exit(1);
    }
    let model_path = &args[0];
    let s2_path = &args[1];
    let s3_path = &args[2];
    let mut backend = Backend::Float;
    let mut threads = 1usize;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--backend" => {
                i += 1;
                backend = match args[i].as_str() {
                    "float" => Backend::Float,
                    "integer" | "w4a8" => Backend::IntegerExperimental,
                    other => return Err(format!("unknown backend {other}").into()),
                };
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse()?;
            }
            other => return Err(format!("unknown arg {other}").into()),
        }
        i += 1;
    }

    let t0 = Instant::now();
    let model = Model::load(model_path)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Loaded {} (arch={}, load={:.2} ms, backend={:?}, threads={})",
        model_path,
        model.architecture(),
        load_ms,
        backend,
        threads
    );

    if s2_path != "none" {
        let f = std::io::BufReader::new(std::fs::File::open(s2_path)?);
        let mut total = 0usize;
        let mut match_cnn = 0usize;
        let mut match_gold = 0usize;
        let t_s2 = Instant::now();
        for line in f.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let word = parse_string_field(&line, "word").ok_or("bad word")?;
            let exp_cnn = parse_u8_field(&line, "cnn_int8_vowel").ok_or("bad cnn_int8_vowel")?;
            let exp_gold = parse_u8_field(&line, "final_unambig_vowel").unwrap_or(exp_cnn);
            if let Some((pred, _logits)) = model.tinyaccent_stage2_predict(&word, threads, backend)? {
                total += 1;
                if pred == exp_cnn {
                    match_cnn += 1;
                }
                if pred == exp_gold {
                    match_gold += 1;
                }
            }
        }
        let s2_ms = t_s2.elapsed().as_secs_f64() * 1000.0;
        println!(
            "Stage 2 ({total} words, {s2_ms:.1} ms, {:.3} ms/w): vs_tacc_int8={match_cnn}/{total} ({:.3}%), vs_gold={match_gold}/{total} ({:.3}%)",
            s2_ms / (total.max(1) as f64),
            100.0 * match_cnn as f64 / total.max(1) as f64,
            100.0 * match_gold as f64 / total.max(1) as f64
        );
    }

    if s3_path != "none" {
        let f = std::io::BufReader::new(std::fs::File::open(s3_path)?);
        let mut total_sents = 0usize;
        let mut total_targets = 0usize;
        let mut exact_argmax = 0usize;
        let mut max_logit_diff = 0.0f32;
        let mut sum_abs_diff = 0.0f64;
        let mut n_logits = 0usize;
        let t_s3 = Instant::now();
        for line in f.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let toks = parse_tokens_array(&line).ok_or("bad tokens")?;
            let targets = parse_targets(&line);
            let scores = model.tinyaccent_stage3_scores(&toks, threads, backend)?;
            total_sents += 1;
            for tgt in targets {
                let got = &scores[tgt.t];
                if got.len() != tgt.logits.len() {
                    eprintln!("len mismatch at sent {total_sents} tok {}: got {} vs {}", tgt.t, got.len(), tgt.logits.len());
                    continue;
                }
                total_targets += 1;
                let pred = got
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(idx, _)| idx as u8)
                    .unwrap_or(0);
                if pred == tgt.v {
                    exact_argmax += 1;
                }
                for (&a, &b) in got.iter().zip(&tgt.logits) {
                    let d = (a - b).abs();
                    if d > max_logit_diff {
                        max_logit_diff = d;
                    }
                    sum_abs_diff += d as f64;
                    n_logits += 1;
                }
            }
        }
        let s3_ms = t_s3.elapsed().as_secs_f64() * 1000.0;
        println!(
            "Stage 3 ({total_sents} sents, {total_targets} targets, {s3_ms:.1} ms, {:.3} ms/sent): argmax_parity={exact_argmax}/{total_targets} ({:.3}%), mean_logit_diff={:.5}, max_logit_diff={:.5}",
            s3_ms / (total_sents.max(1) as f64),
            100.0 * exact_argmax as f64 / total_targets.max(1) as f64,
            sum_abs_diff / n_logits.max(1) as f64,
            max_logit_diff
        );
    }

    Ok(())
}
