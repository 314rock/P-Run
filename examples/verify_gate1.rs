//! Gate-1 numerical parity dumper for LilStressor v22 and LilNormalizer v11.
//!
//! Usage:
//!   verify_gate1 <model.prk> lilstressor <texts.txt> [--backend float|integer]
//!   verify_gate1 <model.prk> lilnormalizer <texts.txt> [--backend float|integer]

use p_run::{Backend, Model, StressOptions};
use std::io::BufRead;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: verify_gate1 <model.prk> <lilstressor|lilnormalizer> <texts.txt> [--backend float|integer]");
        std::process::exit(1);
    }
    let model = Model::load(&args[0])?;
    let mode = args[1].as_str();
    let texts_path = &args[2];
    let mut backend = Backend::Float;
    if args.len() >= 5 && args[3] == "--backend" {
        backend = match args[4].as_str() {
            "float" => Backend::Float,
            "integer" | "w4a8" => Backend::IntegerExperimental,
            other => return Err(format!("unknown backend {other}").into()),
        };
    }

    let reader = std::io::BufReader::new(std::fs::File::open(texts_path)?);
    let lines: Vec<String> = reader.lines().collect::<std::io::Result<_>>()?;
    let mut sess = model.session_with_backend(1, backend)?;

    match mode {
        "lilstressor" => {
            for line in &lines {
                let (max_c, surfaces, logits) = model.lilstressor_chunk_logits(line, 1, backend)?;
                let stressed = sess.accentuate(line, StressOptions::default())?;
                print!("{{\"stressed\":{},\"max_c\":{max_c},\"w\":{},\"surfaces\":[",
                    json_str(&stressed), surfaces.len());
                for (i, s) in surfaces.iter().enumerate() {
                    if i > 0 { print!(","); }
                    print!("{}", json_str(s));
                }
                print!("],\"logits\":[");
                for (i, &v) in logits.iter().enumerate() {
                    if i > 0 { print!(","); }
                    print!("{v:.6}");
                }
                println!("]}}");
            }
        }
        "lilnormalizer" => {
            for line in &lines {
                let (h_head, em_head, output) = model.lilnormalizer_inspect(line, 1, backend)?;
                print!("{{\"output\":{},\"h_head\":[", json_str(&output));
                for (i, &v) in h_head.iter().enumerate() {
                    if i > 0 { print!(","); }
                    print!("{v:.6}");
                }
                print!("],\"em_head\":[");
                for (i, &v) in em_head.iter().enumerate() {
                    if i > 0 { print!(","); }
                    print!("{v:.6}");
                }
                println!("]}}");
            }
        }
        other => return Err(format!("unknown mode {other}").into()),
    }
    Ok(())
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
