use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

fn temp_test_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "p-run-cli-reg-{}-{}-{}",
        tag,
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn cli_cmd() -> Command {
    Command::new(env!("CARGO_BIN_EXE_p-run"))
}

#[test]
fn iters_zero_in_file_mode_is_rejected_and_preserves_existing_out() {
    let dir = temp_test_dir("iters0-file");
    let input = dir.join("in.txt");
    let out = dir.join("out.txt");
    let sentinel = "previous valuable output\n";
    fs::write(&input, "Напруга 220 В.\n").unwrap();
    fs::write(&out, sentinel).unwrap();

    // Intentionally pass a non-existent model path to prove validation happens BEFORE Model::load.
    let output = cli_cmd()
        .args([
            dir.join("missing.prk").to_str().unwrap(),
            "normalize",
            "--file",
            input.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--iters",
            "0",
        ])
        .output()
        .expect("run p-run");

    assert!(!output.status.success(), "expected non-zero exit for --iters 0");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--iters"),
        "expected --iters validation error before model load, got: {stderr}"
    );
    assert_eq!(
        fs::read_to_string(&out).unwrap(),
        sentinel,
        "existing --out file must remain untouched on --iters 0"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn iters_zero_in_inline_mode_is_rejected_and_preserves_existing_out() {
    let dir = temp_test_dir("iters0-inline");
    let out = dir.join("out.txt");
    let sentinel = "keep-me\n";
    fs::write(&out, sentinel).unwrap();

    let output = cli_cmd()
        .args([
            dir.join("missing.prk").to_str().unwrap(),
            "accent",
            "Привіт світе",
            "--out",
            out.to_str().unwrap(),
            "--iters",
            "0",
        ])
        .output()
        .expect("run p-run");

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--iters"), "stderr: {stderr}");
    assert_eq!(fs::read_to_string(&out).unwrap(), sentinel);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn incompatible_cli_combinations_fail_before_loading_or_truncating() {
    let dir = temp_test_dir("incompatible");
    let input = dir.join("in.txt");
    let out = dir.join("out.txt");
    let sentinel = "untouched-content\n";
    fs::write(&input, "текст\n").unwrap();
    fs::write(&out, sentinel).unwrap();
    let missing_model = dir.join("missing.prk");
    let m = missing_model.to_str().unwrap();
    let inp = input.to_str().unwrap();
    let out_s = out.to_str().unwrap();

    let cases: &[(&[&str], &str)] = &[
        // Both inline text and --file
        (&[m, "text", "inline", "--file", inp, "--out", out_s], "both"),
        // Neither inline text nor --file
        (&[m, "text", "--out", out_s], "expected text argument"),
        // Stress flag with normalize subcommand
        (&[m, "normalize", "220 В", "--format", "plus", "--out", out_s], "normalize"),
        (&[m, "normalize", "220 В", "--mark-monosyllables", "--out", out_s], "normalize"),
        // Invalid thread counts
        (&[m, "accent", "текст", "--threads", "0", "--out", out_s], "--threads"),
        (&[m, "accent", "текст", "--threads", "65", "--out", out_s], "--threads"),
        // Duplicate --out / --file
        (&[m, "accent", "текст", "--out", out_s, "--out", out_s], "duplicate --out"),
        (&[m, "accent", "--file", inp, "--file", inp, "--out", out_s], "duplicate --file"),
        // Extra argument after --info
        (&[m, "--info", "extra"], "--info"),
    ];

    for (args, expected_substr) in cases {
        let output = cli_cmd().args(*args).output().expect("run p-run");
        assert!(
            !output.status.success(),
            "expected failure for args {args:?}"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(expected_substr),
            "expected {expected_substr:?} in stderr for args {args:?}, got: {stderr}"
        );
        assert_eq!(
            fs::read_to_string(&out).unwrap(),
            sentinel,
            "existing --out file was modified for args {args:?}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn corrupt_model_error_preserves_existing_out_file() {
    let dir = temp_test_dir("corrupt-model");
    let bad_model = dir.join("bad.prk");
    let out = dir.join("out.txt");
    let sentinel = "existing-output-preserved\n";
    fs::write(&bad_model, b"NOT_A_PRK_FILE").unwrap();
    fs::write(&out, sentinel).unwrap();

    let output = cli_cmd()
        .args([
            bad_model.to_str().unwrap(),
            "accent",
            "Привіт",
            "--out",
            out.to_str().unwrap(),
        ])
        .output()
        .expect("run p-run");

    assert!(!output.status.success());
    assert_eq!(fs::read_to_string(&out).unwrap(), sentinel);
    let _ = fs::remove_dir_all(&dir);
}
