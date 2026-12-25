// SPDX-License-Identifier: MIT
//! ONNX Runtime setup, per-job cancellation and small helpers shared by the
//! profiles.
use enzimos_ai_ipc::{ErrorName, Failure};
use ort::{
    environment::Environment,
    session::{RunOptions, Session as CpuSession, SessionInputs, builder::GraphOptimizationLevel},
};
use std::{
    os::fd::OwnedFd,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

/// Default runtime location on enzimOS (Arch `onnxruntime-cpu`).
pub const DEFAULT_ORT: &str = "/usr/lib/libonnxruntime.so.1";

/// Loads the ONNX Runtime library and creates the process environment.
/// Must run before confinement: it `dlopen`s the runtime and its
/// dependencies.
///
/// # Errors
/// The library is missing or incompatible.
pub fn init(path: &str) -> Result<Environment, String> {
    ort::init_from(path)
        .map_err(|e| format!("load {path}: {e}"))?
        .with_name("enzimos-ai-onnx")
        .with_telemetry(false)
        .build()
        .map_err(|e| format!("environment: {e}"))
}

fn internal(e: impl std::fmt::Display) -> Failure {
    let mut f = Failure::internal("internal");
    f.message = format!("onnx runtime: {e}");
    f
}

/// CPU graph and optional device-qualified graph for the first input shape.
pub struct Session {
    cpu: CpuSession,
    device: Option<crate::accelerator::Graph>,
    output_limit: usize,
}

impl Session {
    /// Only copy the mask output. Matting graphs can also expose large
    /// auxiliary training tensors that the profile does not use.
    pub(crate) fn keep_first_output(&mut self) {
        self.output_limit = 1;
        if let Some(device) = &mut self.device {
            device.keep_first_output();
        }
    }
}

impl std::ops::Deref for Session {
    type Target = CpuSession;

    fn deref(&self) -> &Self::Target {
        &self.cpu
    }
}

/// Builds a CPU session from model bytes already verified by hash.
///
/// # Errors
/// The model is not a valid ONNX graph for this runtime.
pub fn session(env: &Environment, bytes: &[u8], threads: usize) -> Result<Session, Failure> {
    session_with(env, bytes, threads, false)
}

/// Like [`session`]; `low_memory` turns off the CPU arena and memory
/// pattern planning, which roughly halves the peak of models with large
/// activations (1024² mattes) for a small speed cost.
///
/// # Errors
/// The model is not a valid ONNX graph for this runtime.
pub fn session_with(
    env: &Environment,
    bytes: &[u8],
    threads: usize,
    low_memory: bool,
) -> Result<Session, Failure> {
    let step = |r: Result<ort::session::builder::SessionBuilder, ort::Error<_>>| {
        r.map_err(|e| internal(e.to_string()))
    };
    let mut b = CpuSession::builder(env).map_err(internal)?;
    b = step(b.with_optimization_level(GraphOptimizationLevel::Level3))?;
    b = step(b.with_memory_pattern(!low_memory))?;
    b = step(
        b.with_execution_providers([ort::ep::CPU::default()
            .with_arena_allocator(!low_memory)
            .build()]),
    )?;
    b = step(b.with_intra_threads(threads.max(1)))?;
    b = step(b.with_inter_threads(1))?;
    // Let idle worker threads sleep so concurrent work can use those cores.
    b = step(b.with_intra_op_spinning(false))?;
    b = step(b.with_config_entry("session.inter_op.allow_spinning", "0"))?;
    let cpu = b.commit_from_memory(bytes).map_err(|e| {
        let mut f = Failure::new(ErrorName::InvalidInput, "model rejected by the runtime");
        f.reason = Some(format!("{e}"));
        f
    })?;
    let device = crate::accelerator::Graph::load(bytes, &cpu);
    Ok(Session {
        cpu,
        device,
        output_limit: usize::MAX,
    })
}

/// Why a job stopped early.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// `Cancel` arrived.
    Cancelled,
    /// The job's `timeout_ms` passed.
    Timeout,
}

struct Active {
    id: u64,
    deadline: Instant,
    options: Arc<RunOptions>,
    stop: Option<Stop>,
}

/// The running job, shared by the job thread, the IPC reader (Cancel) and
/// the watchdog (timeout).
#[derive(Default)]
pub struct Current {
    active: Mutex<Option<Active>>,
    wake: Condvar,
    jobs: AtomicU64,
}

impl Current {
    /// Starts tracking a job; returns its context.
    ///
    /// # Errors
    /// Run options could not be created.
    pub fn begin(self: &Arc<Self>, id: u64, deadline: Instant) -> Result<Ctx, Failure> {
        let options = Arc::new(RunOptions::new().map_err(internal)?);
        let mut active = self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.jobs.fetch_add(1, Ordering::Relaxed);
        *active = Some(Active {
            id,
            deadline,
            options: Arc::clone(&options),
            stop: None,
        });
        self.wake.notify_all();
        Ok(Ctx {
            current: Arc::clone(self),
            options,
        })
    }

    /// Ends tracking.
    pub fn end(&self) {
        *self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.wake.notify_all();
    }

    /// How many jobs have started.
    pub(crate) fn jobs(&self) -> u64 {
        self.jobs.load(Ordering::Relaxed)
    }

    /// Blocks while a job runs; returns how many have started.
    pub(crate) fn wait_idle(&self) -> u64 {
        let _idle = self
            .wake
            .wait_while(
                self.active
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
                |active| active.is_some(),
            )
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.jobs()
    }

    fn stop_with(&self, id: Option<u64>, why: Stop) {
        let mut active = self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(a) = active.as_mut()
            && id.is_none_or(|id| id == a.id)
            && a.stop.is_none()
        {
            a.stop = Some(why);
            let _ = a.options.terminate();
        }
    }

    /// Cancels job `id` if it is running.
    pub fn cancel(&self, id: u64) {
        self.stop_with(Some(id), Stop::Cancelled);
    }

    /// Cancels whatever is running.
    pub fn cancel_any(&self) {
        self.stop_with(None, Stop::Cancelled);
    }

    fn stopped(&self) -> Option<Stop> {
        self.active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .and_then(|a| a.stop)
    }

    /// Watchdog loop: terminates the running job at its deadline. Never returns.
    pub fn watchdog(&self) {
        let mut active = self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            let wait = match active.as_ref() {
                Some(a) if a.stop.is_none() => {
                    let now = Instant::now();
                    if now >= a.deadline {
                        drop(active);
                        self.stop_with(None, Stop::Timeout);
                        active = self
                            .active
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        continue;
                    }
                    Some(a.deadline - now)
                }
                _ => None,
            };
            active = match wait {
                Some(d) => {
                    self.wake
                        .wait_timeout(active, d)
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .0
                }
                None => self
                    .wake
                    .wait(active)
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            };
        }
    }
}

/// Per-job context handed to profiles.
pub struct Ctx {
    current: Arc<Current>,
    options: Arc<RunOptions>,
}

/// The failure for a stopped job.
pub fn stop_failure(stop: Stop) -> Failure {
    match stop {
        Stop::Cancelled => Failure::new(ErrorName::Cancelled, "cancelled"),
        Stop::Timeout => Failure::internal("timeout"),
    }
}

impl Ctx {
    /// Fails if the job was cancelled or timed out. Call between steps.
    ///
    /// # Errors
    /// `Cancelled` or `Internal(timeout)`.
    pub fn check(&self) -> Result<(), Failure> {
        match self.current.stopped() {
            Some(stop) => Err(stop_failure(stop)),
            None => Ok(()),
        }
    }

    /// Runs a session with this job's terminable run options and copies
    /// every output out as `f32` (shape, data).
    ///
    /// # Errors
    /// Stopped, the runtime failed, or an output is not `f32`.
    pub fn run<'i, 'v: 'i, const N: usize>(
        &self,
        session: &mut Session,
        inputs: impl Into<SessionInputs<'i, 'v, N>>,
    ) -> Result<Vec<Tensor>, Failure> {
        self.check()?;
        let inputs = inputs.into();
        let cpu = &mut session.cpu;
        let output_limit = session.output_limit;
        let run = |inputs| self.run_cpu(cpu, inputs, output_limit);
        let result = if let Some(device) = &mut session.device {
            device.run(inputs, run, &self.current)
        } else {
            self.run_cpu(cpu, inputs, output_limit)
        };
        self.check()?;
        result
    }

    fn run_cpu<const N: usize>(
        &self,
        session: &mut CpuSession,
        inputs: SessionInputs<'_, '_, N>,
        output_limit: usize,
    ) -> Result<Vec<Tensor>, Failure> {
        let outputs = match session.run_with_options(inputs, &*self.options) {
            Ok(o) => o,
            Err(e) => {
                self.check()?;
                return Err(internal(e));
            }
        };
        outputs
            .values()
            .take(output_limit)
            .map(|value| {
                let (shape, data) = value.try_extract_tensor::<f32>().map_err(internal)?;
                Ok(Tensor {
                    shape: shape.iter().copied().collect(),
                    data: data.to_vec(),
                })
            })
            .collect()
    }
}

/// A copied `f32` model output.
#[derive(Debug, Clone)]
pub struct Tensor {
    /// Dimensions.
    pub shape: Vec<i64>,
    /// Row-major values.
    pub data: Vec<f32>,
}

/// Creates a sealed memfd holding `data` (`F_SEAL_SEAL|WRITE|GROW|SHRINK`).
///
/// # Errors
/// Out of memory or over `RLIMIT_FSIZE` (`TooLarge`).
pub fn sealed_memfd(name: &str, data: &[u8]) -> Result<OwnedFd, Failure> {
    use rustix::fs::{MemfdFlags, SealFlags, fcntl_add_seals, memfd_create};
    let fd =
        memfd_create(name, MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING).map_err(internal)?;
    let mut done = 0;
    while done < data.len() {
        match rustix::io::write(&fd, &data[done..]) {
            Ok(0) => return Err(internal("short write")),
            Ok(n) => done += n,
            Err(rustix::io::Errno::INTR) => {}
            Err(rustix::io::Errno::FBIG) => {
                return Err(Failure::new(
                    ErrorName::TooLarge,
                    "result over the output limit",
                ));
            }
            Err(e) => return Err(internal(e)),
        }
    }
    fcntl_add_seals(
        &fd,
        SealFlags::SEAL | SealFlags::WRITE | SealFlags::GROW | SealFlags::SHRINK,
    )
    .map_err(internal)?;
    Ok(fd)
}

/// Reads a whole descriptor from offset 0, refusing more than `max` bytes.
///
/// # Errors
/// `TooLarge` over `max`, `InvalidInput` when unreadable.
pub fn read_fd(fd: &OwnedFd, max: u64) -> Result<Vec<u8>, Failure> {
    let stat = rustix::fs::fstat(fd).map_err(|_| Failure::new(ErrorName::InvalidInput, "fstat"))?;
    let size = u64::try_from(stat.st_size).unwrap_or(0);
    if size > max {
        return Err(Failure::new(ErrorName::TooLarge, "input over the limit"));
    }
    let mut buf = vec![0u8; size as usize];
    let mut done = 0usize;
    while done < buf.len() {
        match rustix::io::pread(fd, &mut buf[done..], done as u64) {
            Ok(0) => break,
            Ok(n) => done += n,
            Err(rustix::io::Errno::INTR) => {}
            Err(_) => return Err(Failure::new(ErrorName::InvalidInput, "unreadable input")),
        }
    }
    buf.truncate(done);
    Ok(buf)
}

/// Builds an `f32` tensor input.
///
/// # Errors
/// Shape and data disagree.
pub fn tensor_f32(shape: &[usize], data: Vec<f32>) -> Result<ort::value::Tensor<f32>, Failure> {
    ort::value::Tensor::from_array((shape.to_vec(), data)).map_err(internal)
}

/// Builds an `i64` tensor input.
///
/// # Errors
/// Shape and data disagree.
pub fn tensor_i64(shape: &[usize], data: Vec<i64>) -> Result<ort::value::Tensor<i64>, Failure> {
    ort::value::Tensor::from_array((shape.to_vec(), data)).map_err(internal)
}

/// An internal failure with a message (no user content).
pub fn fail(message: impl Into<String>) -> Failure {
    let mut f = Failure::internal("internal");
    f.message = message.into();
    f
}
