use std::io::{BufRead, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;
use p_run::{wav, Backend, Model, Options};

fn main() {
    if let Err(error) = run() {
        eprintln!("p-run: {error}");
        std::process::exit(1);
    }
}

fn format_hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let help = "\
p-run <model.prk> --info
p-run <model.prk> text|accent|normalize <text|--file IN> [--out OUT] [--format acute|plus-after|plus-before|ipa] [--mark-monosyllables] [--normalize-apostrophes] [--compound-secondary] [--abstain-homographs] [--threads N] [--backend float|integer|integer-sym] [--iters N]
p-run <model.prk> <lang> <voice> <output.wav> <text> [--steps N] [--speed X] [--seed N] [--threads N] [--backend float|integer|integer-sym] [--trace DIR]";
    let Some(path) = args.next() else {
        println!("{help}");
        return Ok(());
    };
    if matches!(path.as_str(), "--help" | "-h") {
        println!("{help}");
        return Ok(());
    }
    let next = args.next().ok_or(help)?;
    if next == "--info" {
        let started = Instant::now();
        let model = Model::load(&path)?;
        let load = started.elapsed();
        let voices: Vec<&str> = model.voices().collect();
        println!("model:        {path}");
        println!("architecture: {}", model.architecture());
        println!("sample_rate:  {} Hz", model.sample_rate());
        println!("supports_int: {}", model.supports_w4a8());
        if let Some(author) = model.author() {
            println!(
                "author:       {} [{}] ({} bytes)",
                String::from_utf8_lossy(author),
                format_hex(author),
                author.len()
            );
        } else {
            println!("author:       (none)");
        }
        println!("voices ({}):  {}", voices.len(), voices.join(", "));
        println!("load:         {:.2} ms", load.as_secs_f64() * 1000.0);
        return Ok(());
    }

    if matches!(next.as_str(), "text" | "accent" | "normalize") {
        let mut input_text: Option<String> = None;
        let mut input_file: Option<PathBuf> = None;
        let mut out_file: Option<PathBuf> = None;
        let mut threads = 1usize;
        let mut backend = Backend::Float;
        let mut flags: u32 = 0;
        let mut iters: usize = 1;
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--file" => input_file = Some(args.next().ok_or("missing value for --file")?.into()),
                "--out" => out_file = Some(args.next().ok_or("missing value for --out")?.into()),
                "--threads" => threads = args.next().ok_or("missing value for --threads")?.parse()?,
                "--iters" => iters = args.next().ok_or("missing value for --iters")?.parse()?,
                "--format" => {
                    let v = args.next().ok_or("missing value for --format")?;
                    flags = (flags & !0x3)
                        | match v.as_str() {
                            "acute" => 0,
                            "plus-after" | "plus" => 1,
                            "plus-before" => 2,
                            "ipa" => 3,
                            _ => return Err(format!("unknown format {v}").into()),
                        };
                }
                "--mark-monosyllables" => flags |= 1 << 2,
                "--normalize-apostrophes" => flags |= 1 << 3,
                "--compound-secondary" => flags |= 1 << 4,
                "--abstain-homographs" => flags |= 1 << 5,
                "--backend" => {
                    let value = args.next().ok_or("missing value for --backend")?;
                    backend = match value.as_str() {
                        "float" => Backend::Float,
                        "integer" | "w4a8" => Backend::IntegerExperimental,
                        "integer-sym" | "w4a8-sym" => Backend::IntegerSymmetricExperimental,
                        _ => return Err(format!("unknown backend {value}").into()),
                    };
                }
                other if !other.starts_with("--") && input_text.is_none() => {
                    input_text = Some(other.to_string());
                }
                other => return Err(format!("unknown option {other}").into()),
            }
        }
        let t_load = Instant::now();
        let model = Model::load(&path)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let mut session = model.session_with_backend(threads, backend)?;
        if let Some(file_path) = input_file {
            let reader = std::io::BufReader::new(std::fs::File::open(&file_path)?);
            let lines: Vec<String> = reader.lines().collect::<std::io::Result<_>>()?;
            let mut outputs = Vec::with_capacity(lines.len());
            let mut lat_ms = Vec::with_capacity(lines.len() * iters);
            if let Some(first) = lines.iter().find(|l| !l.is_empty()) {
                let _ = session.process_text_with_flags(first, flags)?;
            }
            let t_all = Instant::now();
            for it in 0..iters {
                if it == 0 {
                    outputs.clear();
                }
                for line in &lines {
                    let t0 = Instant::now();
                    let res = session.process_text_with_flags(line, flags)?;
                    lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                    if it == 0 {
                        outputs.push(res);
                    }
                }
            }
            let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;
            if let Some(out_path) = out_file {
                let mut w = BufWriter::new(std::fs::File::create(out_path)?);
                for o in &outputs {
                    writeln!(w, "{o}")?;
                }
                w.flush()?;
            }
            lat_ms.sort_by(|a, b| a.total_cmp(b));
            let mean = lat_ms.iter().sum::<f64>() / (lat_ms.len().max(1) as f64);
            let p50 = lat_ms.get(lat_ms.len() / 2).copied().unwrap_or(0.0);
            let p95 = lat_ms.get((lat_ms.len() * 95) / 100).copied().unwrap_or(0.0);
            let p99 = lat_ms.get((lat_ms.len() * 99) / 100).copied().unwrap_or(0.0);
            eprintln!(
                "{} | load {:.2} ms | lines {} x {} | total {:.1} ms | mean {:.3} ms | p50 {:.3} ms | p95 {:.3} ms | p99 {:.3} ms",
                model.architecture(),
                load_ms,
                lines.len(),
                iters,
                total_ms,
                mean,
                p50,
                p95,
                p99
            );
        } else {
            let text = input_text.ok_or("expected text argument or --file <path>")?;
            let t0 = Instant::now();
            let res = session.process_text_with_flags(&text, flags)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("{res}");
            eprintln!(
                "{} | load {:.2} ms | infer {:.3} ms",
                model.architecture(),
                load_ms,
                elapsed_ms
            );
        }
        return Ok(());
    }

    let lang = next;
    let voice = args.next().ok_or(help)?;
    let output = args.next().ok_or(help)?;
    let text = args.next().ok_or(help)?;
    let mut options = Options::default();
    let mut backend = Backend::Float;
    let mut trace = None::<PathBuf>;
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--steps" => options.steps = value.parse()?,
            "--speed" => options.speed = value.parse()?,
            "--seed" => options.seed = value.parse()?,
            "--threads" => options.threads = value.parse()?,
            "--backend" => {
                backend = match value.as_str() {
                    "float" => Backend::Float,
                    "integer" | "w4a8" => Backend::IntegerExperimental,
                    "integer-sym" | "w4a8-sym" => Backend::IntegerSymmetricExperimental,
                    _ => return Err(format!("unknown backend {value} (expected float, integer, integer-sym)").into()),
                };
            }
            "--trace" => trace = Some(value.into()),
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    if let Some(dir) = &trace {
        std::fs::create_dir_all(dir)?;
    }
    let started = Instant::now();
    let model = Model::load(path)?;
    let load = started.elapsed();
    let started = Instant::now();
    let audio = if let Some(dir) = &trace {
        model.synthesize_with_trace(&text, &lang, &voice, options, |i, name, values| {
            let file = std::fs::File::create(dir.join(format!("{i}_{name}.f32")))?;
            let mut out = BufWriter::new(file);
            for &v in values {
                out.write_all(&v.to_le_bytes())?;
            }
            out.flush()?;
            Ok(())
        })?
    } else if backend != Backend::Float {
        let mut session = model.session_with_backend(options.threads, backend)?;
        let borrowed = session.synthesize(&text, &lang, &voice, options)?;
        p_run::Audio {
            samples: borrowed.samples.clone(),
            sample_rate: borrowed.sample_rate,
        }
    } else {
        model.synthesize(&text, &lang, &voice, options)?
    };
    let elapsed = started.elapsed().as_secs_f64();
    let seconds = audio.samples.len() as f64 / audio.sample_rate as f64;
    wav::write_pcm16(BufWriter::new(std::fs::File::create(output)?), &audio)?;
    eprintln!(
        "{} | load {:.0} ms | synth {elapsed:.3} s | audio {seconds:.3} s | RTF {:.3}",
        model.architecture(),
        load.as_secs_f64() * 1000.0,
        elapsed / seconds
    );
    Ok(())
}
