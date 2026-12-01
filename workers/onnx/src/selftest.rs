// SPDX-License-Identifier: MIT
//! `enzimos-ai-onnx --self-test MODEL.onnx`: qualifies confinement against
//! the real runtime. Loads ONNX Runtime, confines, runs the model on a
//! zero input with a two-thread pool, then probes what the process can
//! still do. Prints one `name: ok|denied` line per probe.
use crate::runtime;
use std::{io::Read, process::Command};

fn line(name: &str, ok: bool) {
    #[allow(clippy::print_stdout, reason = "self-test report")]
    {
        println!("{name}: {}", if ok { "ok" } else { "denied" });
    }
}

/// Runs the self-test.
///
/// # Errors
/// Setup failed before the probes could run.
pub fn run(model: &str, ort: &str) -> Result<(), String> {
    let mut bytes = Vec::new();
    std::fs::File::open(model)
        .and_then(|mut f| f.read_to_end(&mut bytes))
        .map_err(|e| format!("model: {e}"))?;
    let env = runtime::init(ort)?;
    let report = enzimos_ai_confine::confine(&enzimos_ai_confine::Policy::default())
        .map_err(|e| e.to_string())?;
    line(
        &format!(
            "confined landlock={:?} abi={} scoped={}",
            report.landlock, report.landlock_abi, report.scoped
        ),
        true,
    );
    // Session creation and a run spin up ORT's intra-op pool under the filter.
    let mut session = runtime::session(&env, &bytes, 2).map_err(|f| f.message)?;
    let inputs: Vec<(String, ort::value::DynValue)> = session
        .inputs()
        .iter()
        .map(|i| {
            let dims: Vec<usize> = match i.dtype() {
                ort::value::ValueType::Tensor { shape, .. } => shape
                    .iter()
                    .enumerate()
                    .map(|(k, &d)| {
                        if d > 0 {
                            d as usize
                        } else if k == 1 {
                            3
                        } else if k == 0 {
                            1
                        } else {
                            64
                        }
                    })
                    .collect(),
                _ => vec![1],
            };
            let n = dims.iter().product();
            runtime::tensor_f32(&dims, vec![0.0; n]).map(|t| (i.name().to_owned(), t.into_dyn()))
        })
        .collect::<Result<_, _>>()
        .map_err(|f| f.message)?;
    let current = std::sync::Arc::new(runtime::Current::default());
    let ctx = current
        .begin(
            0,
            std::time::Instant::now() + std::time::Duration::from_secs(60),
        )
        .map_err(|f| f.message)?;
    let out = ctx.run(&mut session, inputs);
    line("inference with 2 threads", out.is_ok());
    if let Err(f) = out {
        eprintln!("inference: {} {:?}", f.message, f.reason);
    }
    line(
        "open /etc/passwd",
        std::fs::File::open("/etc/passwd").is_ok(),
    );
    line("open model path again", std::fs::File::open(model).is_ok());
    line("list /", std::fs::read_dir("/").is_ok());
    line(
        "write /tmp",
        std::fs::write("/tmp/enzimos-ai-selftest", b"x").is_ok(),
    );
    line(
        "socket inet",
        std::net::TcpStream::connect(("127.0.0.1", 9)).is_ok()
            || rustix_socket(rustix::net::AddressFamily::INET),
    );
    line(
        "socket unix",
        rustix_socket(rustix::net::AddressFamily::UNIX),
    );
    line("exec /bin/true", Command::new("/bin/true").status().is_ok());
    line(
        "signal parent",
        rustix::process::getppid().is_some_and(|p| rustix::process::test_kill_process(p).is_ok()),
    );
    line(
        "memfd output",
        runtime::sealed_memfd("selftest", b"result").is_ok(),
    );
    Ok(())
}

fn rustix_socket(family: rustix::net::AddressFamily) -> bool {
    rustix::net::socket(family, rustix::net::SocketType::STREAM, None).is_ok()
}
