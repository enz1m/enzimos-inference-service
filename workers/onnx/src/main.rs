// SPDX-License-Identifier: MIT
//! `enzimos-ai-onnx`: started by enzimos-inference with its IPC socket on fd 3.
use std::os::{fd::FromRawFd, unix::net::UnixStream};

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 3 && args[1] == "--self-test" {
        let ort = enzimos_ai_onnx::serve::Options::default().ort_path;
        return match enzimos_ai_onnx::selftest::run(&args[2], &ort) {
            Ok(()) => std::process::ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("enzimos-ai-onnx: self-test: {e}");
                std::process::ExitCode::FAILURE
            }
        };
    }
    // Die with the supervisor.
    let _ = rustix::process::set_parent_process_death_signal(Some(rustix::process::Signal::KILL));
    if rustix::process::getppid().is_none() {
        return std::process::ExitCode::FAILURE;
    }
    if rustix::io::fcntl_getfd(unsafe_fd3()).is_err() {
        eprintln!("enzimos-ai-onnx: no IPC socket on fd 3");
        return std::process::ExitCode::from(2);
    }
    #[allow(
        unsafe_code,
        reason = "taking ownership of the inherited IPC descriptor"
    )]
    // SAFETY: fd 3 is open (checked above) and nothing else in this process owns it.
    let stream = unsafe { UnixStream::from_raw_fd(3) };
    let options = enzimos_ai_onnx::serve::Options::default();
    match enzimos_ai_onnx::serve::serve(stream, &options) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("enzimos-ai-onnx: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn unsafe_fd3() -> std::os::fd::BorrowedFd<'static> {
    #[allow(unsafe_code, reason = "probing the inherited descriptor number")]
    // SAFETY: only used for fcntl(F_GETFD), which tolerates a closed fd.
    unsafe {
        std::os::fd::BorrowedFd::borrow_raw(3)
    }
}
