from pathlib import Path
import shutil


def prepare(repo, scratch):
    """Build the harness against a throwaway copy of P-Run's sources."""
    shutil.copytree(repo / "src", scratch / "src")
    (scratch / "Cargo.toml").write_text(
        """[package]
name = "p-run"
version = "0.1.0-alpha"
edition = "2021"

[features]
default = ["supertonic"]
supertonic = []
holos = []
c-api = []
profiling = []
wasm-profile = ["profiling"]
wasm-kernel-tests = []
wasm-relaxed-sdot = []

[profile.release]
lto = "thin"
codegen-units = 1
""",
        encoding="utf-8",
    )
    ops = scratch / "src/ops/mod.rs"
    text = ops.read_text(encoding="utf-8")
    marker = "                    if node.op == Op::Split {"
    if text.count(marker) != 1:
        raise RuntimeError("The capture hook no longer matches this P-Run revision.")
    ops.write_text(
        text.replace(marker, "                    pointwise_bench::capture(self.model, &args)?;\n" + marker)
        + '\n#[cfg(feature = "supertonic")]\npub(crate) mod pointwise_bench;\n',
        encoding="utf-8",
    )
    harness = Path(__file__).with_name("prun_bench.rs")
    shutil.copyfile(harness, scratch / "src/ops/pointwise_bench.rs")
    with (scratch / "src/lib.rs").open("a", encoding="utf-8") as file:
        file.write("""
#[cfg(feature = "supertonic")]
pub fn microbench_pointwise() -> Result<()> {
    ops::pointwise_bench::main()
}
""")
    (scratch / "src/bin/pointwise.rs").write_text(
        "fn main() -> p_run::Result<()> { p_run::microbench_pointwise() }\n",
        encoding="utf-8",
    )
