use super::{Args, Runtime, RuntimeState, Tensor};
use crate::{Backend, Model, ModelInner, Options, Result};
use std::{fs, path::Path, time::Instant};

const PREFIX: &str = "/vector_estimator/vector_field/main_blocks.0/convnext.1/";
const OPERATIONS: [(&str, &str, usize, usize); 2] =
    [("pwconv1/Conv", "expand", 512, 2048), ("pwconv2/Conv", "reduce", 2048, 512)];

fn write_floats(path: &Path, values: &[f32]) -> Result<()> {
    let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
    fs::write(path, bytes)?;
    Ok(())
}

pub(super) fn capture(package: &crate::format::Package, args: &Args<'_>) -> Result<()> {
    let Some(suffix) = args.node.name.strip_prefix(PREFIX) else { return Ok(()) };
    let Some(&(_, label, input, output)) = OPERATIONS.iter().find(|x| x.0 == suffix)
    else { return Ok(()) };
    let Some(directory) = std::env::var_os("PRUN_POINTWISE_CAPTURE") else { return Ok(()) };
    let directory = Path::new(&directory);
    let input_file = directory.join(format!("{label}-x.f32"));
    if input_file.is_file() { return Ok(()); }
    let x = args.slots[args.node.inputs[0]].as_ref().unwrap();
    let w = args.slots[args.node.inputs[1]].as_ref().unwrap();
    let b = args.slots[args.node.inputs[2]].as_ref().unwrap();
    assert_eq!(&w.shape[..], &[output, input, 1]);
    assert_eq!(&x.shape[..], &[2, input, 57]);
    println!("{label}: input {:?}, weight {:?}", &x.shape[..], &w.shape[..]);
    fs::write(directory.join(format!("{label}-shape.txt")), format!("{} {}", x.shape[0], x.shape[2]))?;
    write_floats(&directory.join(format!("{label}-weight.f32")), &w.float(package)?)?;
    write_floats(&directory.join(format!("{label}-bias.f32")), &b.float(package)?)?;
    write_floats(&input_file, &x.float(package)?)
}

pub(crate) fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let dir = Path::new(&args[0]);
    let model = Model::load(&args[1])?;
    if args[2] == "capture" {
        model.synthesize("Привіт, світе! Сьогодні чудовий день.", "uk", "M1",
            Options { threads: 4, steps: 8, speed: 1.05, seed: 42 })?;
        return Ok(());
    }

    let ModelInner::Supertonic(package) = &model.inner;
    let graph = &package.graphs[2];
    let tag = args[2].to_str().unwrap();
    let backend = if tag == "w4a8" { Backend::IntegerExperimental } else { Backend::Float };
    let mut state = RuntimeState::persistent(4, backend);
    let mut runtime = Runtime::new(package, &mut state);
    runtime.integer_graph = backend != Backend::Float;
    for (suffix, label, input, output) in OPERATIONS {
        let name = format!("{PREFIX}{suffix}");
        let node = graph.nodes.iter().find(|node| node.name == name).unwrap();
        let mut slots: Vec<Option<Tensor>> = (0..graph.uses.len()).map(|_| None).collect();
        for &slot in &node.inputs[1..] {
            let &(_, blob) = graph.bindings.iter().find(|p| p.0 == slot).unwrap();
            slots[slot] = Some(Tensor::blob(package, blob));
        }
        let weight = slots[node.inputs[1]].as_ref().unwrap();
        assert_eq!(&weight.shape[..], &[output, input, 1]);
        let expected = if tag == "w4a8" { crate::format::Kind::Q4 } else { crate::format::Kind::F32 };
        assert!(weight.kind(package) == expected);
        let x = fs::read(dir.join(format!("{label}-x.f32")))?;
        let shape = fs::read_to_string(dir.join(format!("{label}-shape.txt")))?;
        let geometry: Vec<usize> = shape.split_whitespace().map(|x| x.parse().unwrap()).collect();
        let (batch, frames) = (geometry[0], geometry[1]);
        assert_eq!(x.len(), 4 * batch * input * frames);
        let mut buffer = runtime.scratch.floats(batch * frames * input);
        for (dst, bytes) in buffer.iter_mut().zip(x.chunks_exact(4)) {
            *dst = f32::from_le_bytes(bytes.try_into().unwrap());
        }
        slots[node.inputs[0]] = Some(Tensor::floats([batch, input, frames].into(), buffer));
        let args = Args { node, slots: &slots };
        let mut times = Vec::new();
        for i in 0..25 {
            let start = Instant::now();
            let result = runtime.exec(&args)?;
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            if i >= 5 { times.push(elapsed); }
            if i == 24 {
                write_floats(&dir.join(format!("prun-{tag}-{label}.f32")), &result.float(package)?)?;
            }
            runtime.scratch.recycle(result);
        }
        println!("{tag} {label} {frames} {times:?}");
    }
    Ok(())
}
