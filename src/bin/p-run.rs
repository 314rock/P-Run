use p_run::{wav, Backend, Model, Options};
use std::io::{BufRead, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

const HELP: &str = "\
p-run <model.prk> --info
p-run <model.prk> text|accent|normalize <text|--file IN> [--out OUT] [--format acute|plus-after|plus-before|ipa] [--mark-monosyllables] [--normalize-apostrophes] [--compound-secondary] [--abstain-homographs] [--threads N] [--backend float|integer|integer-sym] [--iters N]
p-run <model.prk> <lang> <voice> <output.wav> <text> [--steps N] [--speed X] [--seed N] [--threads N] [--backend float|integer|integer-sym] [--trace DIR]";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TextMode {
    Auto,
    Accent,
    Normalize,
}

#[derive(Debug, PartialEq, Eq)]
enum TextInput {
    Inline(String),
    File(PathBuf),
}

#[derive(Debug, PartialEq, Eq)]
struct TextArgs {
    mode: TextMode,
    input: TextInput,
    out_file: Option<PathBuf>,
    threads: usize,
    backend: Backend,
    flags: u32,
    has_stress_flags: bool,
    iters: usize,
}

struct TempFileGuard {
    path: PathBuf,
    keep: bool,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if !self.keep {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn write_file_atomic<F>(target: &Path, write_fn: F) -> Result<(), Box<dyn std::error::Error>>
where
    F: FnOnce(&mut BufWriter<std::fs::File>) -> Result<(), Box<dyn std::error::Error>>,
{
    if target.as_os_str().is_empty() {
        return Err("output path must not be empty".into());
    }
    if target.is_dir() {
        return Err(format!("output path is a directory: {}", target.display()).into());
    }
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("output");
    let pid = std::process::id();
    static COUNTER: AtomicU64 = AtomicU64::new(0);

    let mut created = None;
    for _ in 0..64 {
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{file_name}.p-run-tmp.{pid}.{seq}"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => {
                created = Some((tmp_path, file));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    let (tmp_path, file) = created.ok_or("failed to create temporary output file")?;
    let mut guard = TempFileGuard {
        path: tmp_path.clone(),
        keep: false,
    };

    let mut writer = BufWriter::new(file);
    write_fn(&mut writer)?;
    writer.flush()?;
    let file = writer.into_inner().map_err(|e| e.into_error())?;
    file.sync_all()?;
    drop(file);

    std::fs::rename(&tmp_path, target)?;
    guard.keep = true;
    Ok(())
}

fn parse_backend(value: &str) -> Result<Backend, String> {
    match value {
        "float" => Ok(Backend::Float),
        "integer" | "w4a8" => Ok(Backend::IntegerExperimental),
        "integer-sym" | "w4a8-sym" => Ok(Backend::IntegerSymmetricExperimental),
        _ => Err(format!(
            "unknown backend {value} (expected float, integer, integer-sym)"
        )),
    }
}

fn parse_text_args(
    subcmd: &str,
    mut args: impl Iterator<Item = String>,
) -> Result<TextArgs, String> {
    let mode = match subcmd {
        "text" => TextMode::Auto,
        "accent" => TextMode::Accent,
        "normalize" => TextMode::Normalize,
        other => return Err(format!("unknown text subcommand {other}")),
    };

    let mut input_text: Option<String> = None;
    let mut input_file: Option<PathBuf> = None;
    let mut out_file: Option<PathBuf> = None;
    let mut threads = 1usize;
    let mut backend = Backend::Float;
    let mut flags: u32 = 0;
    let mut has_stress_flags = false;
    let mut iters: usize = 1;
    let mut after_double_dash = false;

    while let Some(arg) = args.next() {
        if after_double_dash {
            if input_text.is_some() {
                return Err(format!("unexpected extra text argument: {arg}"));
            }
            input_text = Some(arg);
            continue;
        }
        match arg.as_str() {
            "--" => {
                after_double_dash = true;
            }
            "--file" => {
                if input_file.is_some() {
                    return Err("duplicate --file option".into());
                }
                let val = args.next().ok_or("missing value for --file")?;
                if val.is_empty() {
                    return Err("--file path must not be empty".into());
                }
                input_file = Some(val.into());
            }
            "--out" => {
                if out_file.is_some() {
                    return Err("duplicate --out option".into());
                }
                let val = args.next().ok_or("missing value for --out")?;
                if val.is_empty() {
                    return Err("--out path must not be empty".into());
                }
                out_file = Some(val.into());
            }
            "--threads" => {
                let val = args.next().ok_or("missing value for --threads")?;
                threads = val
                    .parse()
                    .map_err(|e| format!("invalid --threads value {val:?}: {e}"))?;
            }
            "--iters" => {
                let val = args.next().ok_or("missing value for --iters")?;
                iters = val
                    .parse()
                    .map_err(|e| format!("invalid --iters value {val:?}: {e}"))?;
            }
            "--format" => {
                let v = args.next().ok_or("missing value for --format")?;
                flags = (flags & !0x3)
                    | match v.as_str() {
                        "acute" => 0,
                        "plus-after" | "plus" => 1,
                        "plus-before" => 2,
                        "ipa" => 3,
                        _ => {
                            return Err(format!(
                                "unknown format {v} (expected acute, plus-after, plus-before, ipa)"
                            ))
                        }
                    };
                has_stress_flags = true;
            }
            "--mark-monosyllables" => {
                flags |= 1 << 2;
                has_stress_flags = true;
            }
            "--normalize-apostrophes" => {
                flags |= 1 << 3;
                has_stress_flags = true;
            }
            "--compound-secondary" => {
                flags |= 1 << 4;
                has_stress_flags = true;
            }
            "--abstain-homographs" => {
                flags |= 1 << 5;
                has_stress_flags = true;
            }
            "--backend" => {
                let value = args.next().ok_or("missing value for --backend")?;
                backend = parse_backend(&value)?;
            }
            other if !other.starts_with("--") => {
                if input_text.is_some() {
                    return Err(format!("unexpected extra text argument: {other}"));
                }
                input_text = Some(other.to_string());
            }
            other => return Err(format!("unknown option {other}")),
        }
    }

    if iters == 0 {
        return Err("--iters must be at least 1".into());
    }
    if !(1..=64).contains(&threads) {
        return Err("--threads must be between 1 and 64".into());
    }
    if backend == Backend::IntegerSymmetricExperimental
        && !cfg!(all(target_arch = "wasm32", target_feature = "simd128"))
    {
        return Err("integer-sym backend requires WASM SIMD128".into());
    }
    if mode == TextMode::Normalize && has_stress_flags {
        return Err("stress formatting options cannot be used with 'normalize'".into());
    }

    let input = match (input_text, input_file) {
        (Some(_), Some(_)) => {
            return Err("cannot specify both a text argument and --file".into());
        }
        (Some(text), None) => TextInput::Inline(text),
        (None, Some(path)) => TextInput::File(path),
        (None, None) => return Err("expected text argument or --file <path>".into()),
    };

    Ok(TextArgs {
        mode,
        input,
        out_file,
        threads,
        backend,
        flags,
        has_stress_flags,
        iters,
    })
}

fn validate_text_model_arch(arch: &str, args: &TextArgs) -> Result<(), String> {
    match args.mode {
        TextMode::Accent => match arch {
            "tinyaccent-v1" | "lilstressor-v1" => Ok(()),
            _ => Err(format!(
                "'accent' requires a stress model (tinyaccent-v1 or lilstressor-v1), got {arch}"
            )),
        },
        TextMode::Normalize => match arch {
            "lilnormalizer-v11" => Ok(()),
            _ => Err(format!(
                "'normalize' requires a LilNormalizer model (lilnormalizer-v11), got {arch}"
            )),
        },
        TextMode::Auto => match arch {
            "tinyaccent-v1" | "lilstressor-v1" => Ok(()),
            "lilnormalizer-v11" => {
                if args.has_stress_flags {
                    Err("stress formatting options are not supported by lilnormalizer-v11".into())
                } else {
                    Ok(())
                }
            }
            _ => Err(format!(
                "'text' requires a text model architecture, got {arch}"
            )),
        },
    }
}

fn validate_tts_options(output: &str, options: Options, backend: Backend) -> Result<(), String> {
    if output.is_empty() {
        return Err("output wav path must not be empty".into());
    }
    if !(1..=100).contains(&options.steps)
        || !options.speed.is_finite()
        || options.speed <= 0.0
        || !(1..=64).contains(&options.threads)
    {
        return Err("expected 1-100 steps, positive speed, and 1-64 threads".into());
    }
    if backend == Backend::IntegerSymmetricExperimental
        && !cfg!(all(target_arch = "wasm32", target_feature = "simd128"))
    {
        return Err("integer-sym backend requires WASM SIMD128".into());
    }
    Ok(())
}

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
    let Some(path) = args.next() else {
        println!("{HELP}");
        return Ok(());
    };
    if matches!(path.as_str(), "--help" | "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let next = args.next().ok_or(HELP)?;
    if next == "--info" {
        if let Some(extra) = args.next() {
            return Err(format!("unexpected argument after --info: {extra}").into());
        }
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
        let parsed = parse_text_args(&next, args).map_err(std::io::Error::other)?;
        // Validate input file readability before loading model weights.
        let file_lines = match &parsed.input {
            TextInput::File(file_path) => {
                let reader = std::io::BufReader::new(std::fs::File::open(file_path)?);
                Some(reader.lines().collect::<std::io::Result<Vec<String>>>()?)
            }
            TextInput::Inline(_) => None,
        };

        let t_load = Instant::now();
        let model = Model::load(&path)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        validate_text_model_arch(model.architecture(), &parsed).map_err(std::io::Error::other)?;
        let mut session = model.session_with_backend(parsed.threads, parsed.backend)?;

        if let Some(lines) = file_lines {
            let mut outputs = Vec::with_capacity(lines.len());
            let mut lat_ms = Vec::with_capacity(lines.len().saturating_mul(parsed.iters));
            if let Some(first) = lines.iter().find(|l| !l.is_empty()) {
                let _ = session.process_text_with_flags(first, parsed.flags)?;
            }
            let t_all = Instant::now();
            for it in 0..parsed.iters {
                if it == 0 {
                    outputs.clear();
                }
                for line in &lines {
                    let t0 = Instant::now();
                    let res = session.process_text_with_flags(line, parsed.flags)?;
                    lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                    if it == 0 {
                        outputs.push(res);
                    }
                }
            }
            let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;
            if let Some(out_path) = &parsed.out_file {
                write_file_atomic(out_path, |w| {
                    for o in &outputs {
                        writeln!(w, "{o}")?;
                    }
                    Ok(())
                })?;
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
                parsed.iters,
                total_ms,
                mean,
                p50,
                p95,
                p99
            );
        } else if let TextInput::Inline(text) = &parsed.input {
            let mut result = String::new();
            let mut lat_ms = Vec::with_capacity(parsed.iters);
            for it in 0..parsed.iters {
                let t0 = Instant::now();
                let res = session.process_text_with_flags(text, parsed.flags)?;
                lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                if it == 0 {
                    result = res;
                }
            }
            if let Some(out_path) = &parsed.out_file {
                write_file_atomic(out_path, |w| {
                    writeln!(w, "{result}")?;
                    Ok(())
                })?;
            } else {
                println!("{result}");
            }
            if parsed.iters == 1 {
                eprintln!(
                    "{} | load {:.2} ms | infer {:.3} ms",
                    model.architecture(),
                    load_ms,
                    lat_ms[0]
                );
            } else {
                lat_ms.sort_by(|a, b| a.total_cmp(b));
                let mean = lat_ms.iter().sum::<f64>() / (lat_ms.len() as f64);
                let p50 = lat_ms[lat_ms.len() / 2];
                eprintln!(
                    "{} | load {:.2} ms | iters {} | mean {:.3} ms | p50 {:.3} ms",
                    model.architecture(),
                    load_ms,
                    parsed.iters,
                    mean,
                    p50
                );
            }
        }
        return Ok(());
    }

    let lang = next;
    let voice = args.next().ok_or(HELP)?;
    let output = args.next().ok_or(HELP)?;
    let text = args.next().ok_or(HELP)?;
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
            "--backend" => backend = parse_backend(&value)?,
            "--trace" => trace = Some(value.into()),
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    validate_tts_options(&output, options, backend).map_err(std::io::Error::other)?;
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
    write_file_atomic(Path::new(&output), |w| {
        wav::write_pcm16(w, &audio)?;
        Ok(())
    })?;
    eprintln!(
        "{} | load {:.0} ms | synth {elapsed:.3} s | audio {seconds:.3} s | RTF {:.3}",
        model.architecture(),
        load.as_secs_f64() * 1000.0,
        elapsed / seconds
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_args<'a>(slice: &'a [&'a str]) -> impl Iterator<Item = String> + 'a {
        slice.iter().map(|s| (*s).to_string())
    }

    #[test]
    fn parse_text_args_rejects_zero_iters() {
        let err = parse_text_args("normalize", to_args(&["--file", "in.txt", "--out", "out.txt", "--iters", "0"]))
            .unwrap_err();
        assert!(err.contains("--iters"), "unexpected error: {err}");
    }

    #[test]
    fn parse_text_args_accepts_inline_with_out() {
        let parsed = parse_text_args(
            "accent",
            to_args(&["Привіт світ", "--out", "result.txt", "--format", "plus-after", "--threads", "2"]),
        )
        .unwrap();
        assert_eq!(parsed.mode, TextMode::Accent);
        assert_eq!(parsed.input, TextInput::Inline("Привіт світ".into()));
        assert_eq!(parsed.out_file, Some(PathBuf::from("result.txt")));
        assert_eq!(parsed.threads, 2);
        assert_eq!(parsed.flags & 0x3, 1);
        assert!(parsed.has_stress_flags);
        assert_eq!(parsed.iters, 1);
    }

    #[test]
    fn parse_text_args_rejects_incompatible_combinations() {
        assert!(parse_text_args("text", to_args(&["hello", "--file", "in.txt"]))
            .unwrap_err()
            .contains("both"));
        assert!(parse_text_args("text", to_args(&["--out", "out.txt"]))
            .unwrap_err()
            .contains("expected text argument"));
        assert!(parse_text_args("normalize", to_args(&["220 В", "--format", "plus"]))
            .unwrap_err()
            .contains("normalize"));
        assert!(parse_text_args("normalize", to_args(&["220 В", "--mark-monosyllables"]))
            .unwrap_err()
            .contains("normalize"));
        assert!(parse_text_args("accent", to_args(&["текст", "--threads", "0"]))
            .unwrap_err()
            .contains("--threads"));
        assert!(parse_text_args("accent", to_args(&["текст", "--threads", "65"]))
            .unwrap_err()
            .contains("--threads"));
        assert!(parse_text_args("accent", to_args(&["a", "b"]))
            .unwrap_err()
            .contains("extra"));
        assert!(parse_text_args("accent", to_args(&["текст", "--out", ""]))
            .unwrap_err()
            .contains("empty"));
        assert!(parse_text_args("accent", to_args(&["--file", "a", "--file", "b"]))
            .unwrap_err()
            .contains("duplicate"));
    }

    #[test]
    fn validate_text_model_arch_checks_mode_and_flags() {
        let norm_args = parse_text_args("normalize", to_args(&["220 В"])).unwrap();
        assert!(validate_text_model_arch("lilnormalizer-v11", &norm_args).is_ok());
        assert!(validate_text_model_arch("lilstressor-v1", &norm_args).is_err());

        let accent_args = parse_text_args("accent", to_args(&["замок"])).unwrap();
        assert!(validate_text_model_arch("tinyaccent-v1", &accent_args).is_ok());
        assert!(validate_text_model_arch("lilstressor-v1", &accent_args).is_ok());
        assert!(validate_text_model_arch("lilnormalizer-v11", &accent_args).is_err());

        let auto_stress = parse_text_args("text", to_args(&["220 В", "--format", "ipa"])).unwrap();
        assert!(validate_text_model_arch("tinyaccent-v1", &auto_stress).is_ok());
        assert!(validate_text_model_arch("lilnormalizer-v11", &auto_stress).is_err());
        assert!(validate_text_model_arch("supertonic-3", &auto_stress).is_err());
    }

    #[test]
    fn write_file_atomic_creates_replaces_and_preserves_on_error() {
        let dir = std::env::temp_dir().join(format!(
            "p-run-atomic-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("result.txt");

        // 1. Create new file atomically
        write_file_atomic(&target, |w| {
            writeln!(w, "first version")?;
            Ok(())
        })
        .unwrap();
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "first version\n");

        // 2. Error during write MUST leave existing target intact and clean up temp files
        let err = write_file_atomic(&target, |w| {
            writeln!(w, "partial corrupt data")?;
            Err(std::io::Error::other("simulated write failure").into())
        });
        assert!(err.is_err());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "first version\n");
        let leftover: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".p-run-tmp."))
            .collect();
        assert!(leftover.is_empty(), "temp file leaked: {leftover:?}");

        // 3. Successful overwrite atomically replaces existing file
        write_file_atomic(&target, |w| {
            writeln!(w, "second version")?;
            Ok(())
        })
        .unwrap();
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "second version\n");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
