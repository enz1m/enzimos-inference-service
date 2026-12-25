// SPDX-License-Identifier: MIT
//! Tensor-only bridge to the optional OpenVINO driver process. The profile
//! worker keeps its existing sandbox. Only release-pinned graph bytes are
//! passed to the driver, which shares the lane's memory limits.
use crate::runtime::{Current, Tensor};
use ort::{session::SessionInputs, value::Value};
use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};
use std::{
    cell::RefCell,
    io::{BufRead, BufReader, Read, Write},
    os::{fd::OwnedFd, unix::net::UnixStream},
    path::Path,
    process::{Command, Stdio},
    sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc},
    time::{Duration, Instant},
};

const EXECUTABLE: &str = "/usr/lib/enzimos-inference/openvino/enzimos-openvino";
const MAX_TENSOR_BYTES: usize = 64 << 20;
const MAX_MODEL_BYTES: usize = 256 << 20;
/// Longest a job waits for the driver.
const REPLY_TIMEOUT: Duration = Duration::from_secs(8);
/// Longest a trial, which no job waits for, lets the driver prepare a model.
const PREPARE_TIMEOUT: Duration = Duration::from_secs(60);
/// No automatic trial below this charge while running on battery.
const TRIAL_CHARGE_PERCENT: u32 = 30;

thread_local! {
    static DRIVER: RefCell<Option<Arc<Mutex<Driver>>>> = const { RefCell::new(None) };
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether a battery is discharging below [`TRIAL_CHARGE_PERCENT`].
fn battery_low(supplies: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(supplies) else {
        return false;
    };
    entries.flatten().any(|supply| {
        let read = |name: &str| std::fs::read_to_string(supply.path().join(name)).ok();
        let is = |name: &str, value: &str| read(name).is_some_and(|text| text.trim() == value);
        is("type", "Battery")
            && !is("scope", "Device")
            && is("status", "Discharging")
            && read("capacity")
                .and_then(|text| text.trim().parse::<u32>().ok())
                .is_some_and(|charge| charge < TRIAL_CHARGE_PERCENT)
    })
}

pub(crate) fn prepare() {
    let Some(units) = std::env::var("ENZIMOS_AI_ONNX_DEVICES").ok() else {
        return;
    };
    let (mode, units) = units.split_once(':').unwrap_or_default();
    let units: Vec<_> = units
        .split(',')
        .filter(|unit| matches!(*unit, "CPU" | "GPU" | "NPU"))
        .map(str::to_owned)
        .collect();
    if units.is_empty() {
        return;
    }
    if let Some(driver) = Driver::start(units, mode == "prefer") {
        DRIVER.set(Some(Arc::new(Mutex::new(driver))));
    }
}

/// Runs after confinement, which the trial thread inherits.
pub(crate) fn finish_loading() {
    let Some(driver) = DRIVER.take() else {
        return;
    };
    let mut driver = lock(&driver);
    if driver.trial_allowed {
        let (trials, queue) = mpsc::channel::<Trial>();
        let thread = std::thread::Builder::new()
            .name("trial".into())
            .spawn(move || {
                for trial in queue {
                    if trial.run().is_none() {
                        eprintln!("enzimos-ai-onnx: OpenVINO trial failed");
                    }
                }
            });
        driver.trials = thread.is_ok().then_some(trials);
    }
}

struct Driver {
    stream: BufReader<UnixStream>,
    units: Vec<String>,
    prefer: bool,
    broken: bool,
    /// How long [`Driver::reply`] waits.
    patience: Duration,
    trial_allowed: bool,
    /// Hands trials to their thread; `None` when trials are off.
    trials: Option<mpsc::Sender<Trial>>,
}

impl Driver {
    fn start(units: Vec<String>, prefer: bool) -> Option<Self> {
        let (ours, theirs) = UnixStream::pair().ok()?;
        let stdin: OwnedFd = theirs.try_clone().ok()?.into();
        let stdout: OwnedFd = theirs.into();
        ours.set_read_timeout(Some(PREPARE_TIMEOUT)).ok()?;
        ours.set_write_timeout(Some(REPLY_TIMEOUT)).ok()?;
        Command::new(EXECUTABLE)
            .args(["serve-onnx", &std::process::id().to_string()])
            .stdin(Stdio::from(stdin))
            .stdout(Stdio::from(stdout))
            .spawn()
            .ok()?;
        Some(Self {
            stream: BufReader::new(ours),
            units,
            prefer,
            broken: false,
            patience: REPLY_TIMEOUT,
            trial_allowed: prefer || !battery_low(Path::new("/sys/class/power_supply")),
            trials: None,
        })
    }

    fn send(&mut self, header: &Json) -> Option<()> {
        serde_json::to_writer(self.stream.get_mut(), header).ok()?;
        self.stream.get_mut().write_all(b"\n").ok()
    }

    fn reply(&mut self) -> Option<Json> {
        use rustix::event::{PollFd, PollFlags, Timespec, poll};
        // The sandbox refuses to change the socket's own timeout.
        let limit = Timespec::try_from(self.patience).ok()?;
        let mut ready = [PollFd::new(self.stream.get_ref(), PollFlags::IN)];
        while self.stream.buffer().is_empty() {
            match poll(&mut ready, Some(&limit)) {
                Ok(0) => return None,
                Ok(_) => break,
                Err(rustix::io::Errno::INTR) => {}
                Err(_) => return None,
            }
        }
        let mut line = Vec::new();
        (&mut self.stream)
            .take(16 << 10)
            .read_until(b'\n', &mut line)
            .ok()?;
        serde_json::from_slice(&line).ok()
    }

    fn load(&mut self, model: &[u8]) -> Option<(u64, Json)> {
        self.send(&json!({"load": model.len()}))?;
        self.stream.get_mut().write_all(model).ok()?;
        let reply = self.reply()?;
        Some((reply["loaded"].as_u64()?, reply["receipt"].clone()))
    }

    fn run(&mut self, request: &Json, tensors: &[Input]) -> Option<Option<Vec<Tensor>>> {
        self.send(request)?;
        for tensor in tensors {
            self.stream.get_mut().write_all(&tensor.data).ok()?;
        }
        let reply = self.reply()?;
        if reply["unsupported"] == true {
            return Some(None);
        }
        let shapes: Vec<Vec<i64>> = serde_json::from_value(reply["shapes"].clone()).ok()?;
        let mut remaining = MAX_TENSOR_BYTES;
        let mut outputs = Vec::with_capacity(shapes.len());
        for shape in shapes {
            if shape.len() > 6 {
                return None;
            }
            let bytes = shape.iter().try_fold(4usize, |bytes, dimension| {
                bytes.checked_mul(usize::try_from(*dimension).ok()?)
            })?;
            remaining = remaining.checked_sub(bytes)?;
            let mut raw = vec![0; bytes];
            self.stream.read_exact(&mut raw).ok()?;
            let data = raw
                .chunks_exact(4)
                .map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]]))
                .collect();
            outputs.push(Tensor { shape, data });
        }
        Some(Some(outputs))
    }

    fn disable(&mut self) {
        self.broken = true;
        let _ = self.stream.get_mut().shutdown(std::net::Shutdown::Both);
    }
}

#[derive(Deserialize, Serialize, PartialEq, Clone)]
struct Descriptor {
    name: String,
    shape: Vec<i64>,
    #[serde(rename = "type")]
    kind: String,
}

struct Input {
    descriptor: Descriptor,
    data: Vec<u8>,
}

impl Input {
    fn new(name: &str, value: &Value) -> Option<Self> {
        let (shape, kind, data) = if let Ok((shape, data)) = value.try_extract_tensor::<f32>() {
            (shape, "f32", encode(data, f32::to_le_bytes)?)
        } else if let Ok((shape, data)) = value.try_extract_tensor::<i64>() {
            (shape, "i64", encode(data, i64::to_le_bytes)?)
        } else {
            let (shape, data) = value.try_extract_tensor::<i32>().ok()?;
            (shape, "i32", encode(data, i32::to_le_bytes)?)
        };
        let descriptor = Descriptor {
            name: name.into(),
            shape: shape.iter().copied().collect(),
            kind: kind.into(),
        };
        Some(Self { descriptor, data })
    }
}

fn encode<T: Copy, const WIDTH: usize>(
    data: &[T],
    le_bytes: fn(T) -> [u8; WIDTH],
) -> Option<Vec<u8>> {
    (data.len() <= MAX_TENSOR_BYTES / WIDTH)
        .then(|| data.iter().copied().flat_map(le_bytes).collect())
}

type Choice = (Vec<Descriptor>, Option<String>);

pub(crate) struct Graph {
    driver: Arc<Mutex<Driver>>,
    id: u64,
    inputs: Vec<String>,
    outputs: Vec<String>,
    qualified: Arc<Mutex<Option<Choice>>>,
    tried: bool,
}

impl Graph {
    pub(crate) fn load(bytes: &[u8], session: &ort::session::Session) -> Option<Self> {
        if bytes.len() > MAX_MODEL_BYTES {
            return None;
        }
        let driver = DRIVER.with(|driver| driver.borrow().clone())?;
        let (id, qualified) = {
            let mut driver = lock(&driver);
            if driver.broken {
                return None;
            }
            let id = driver.load(bytes);
            if id.is_none() {
                driver.disable();
            }
            let (id, receipt) = id?;
            let qualified = if driver.prefer {
                None
            } else {
                serde_json::from_value::<Choice>(receipt)
                    .ok()
                    .filter(|(_, unit)| {
                        unit.as_ref().is_none_or(|unit| driver.units.contains(unit))
                    })
            };
            (id, qualified)
        };
        Some(Self {
            driver,
            id,
            inputs: session
                .inputs()
                .iter()
                .map(|input| input.name().to_owned())
                .collect(),
            outputs: session
                .outputs()
                .iter()
                .map(|output| output.name().to_owned())
                .collect(),
            qualified: Arc::new(Mutex::new(qualified)),
            tried: false,
        })
    }

    pub(crate) fn keep_first_output(&mut self) {
        self.outputs.truncate(1);
    }

    fn tensors<const N: usize>(&self, inputs: &SessionInputs<'_, '_, N>) -> Option<Vec<Input>> {
        let positional = |values: &[ort::session::SessionInputValue<'_>]| {
            (values.len() == self.inputs.len()).then_some(())?;
            self.inputs
                .iter()
                .zip(values)
                .map(|(name, value)| Input::new(name, value))
                .collect()
        };
        match inputs {
            SessionInputs::ValueMap(values) => values
                .iter()
                .map(|(name, value)| Input::new(name, value))
                .collect(),
            SessionInputs::ValueSlice(values) => positional(values),
            SessionInputs::ValueArray(values) => positional(values),
        }
    }

    pub(crate) fn run<'i, 'v: 'i, const N: usize>(
        &mut self,
        inputs: SessionInputs<'i, 'v, N>,
        mut cpu: impl FnMut(SessionInputs<'i, 'v, N>) -> Result<Vec<Tensor>, enzimos_ai_ipc::Failure>,
        current: &Arc<Current>,
    ) -> Result<Vec<Tensor>, enzimos_ai_ipc::Failure> {
        let choice = lock(&self.qualified).clone();
        if self.tried && choice.is_none() || matches!(choice, Some((_, None))) {
            return cpu(inputs);
        }
        // A trial holds the driver only while a unit prepares or runs.
        let Ok(mut driver) = self.driver.try_lock() else {
            return cpu(inputs);
        };
        if driver.broken || choice.is_none() && driver.trials.is_none() {
            return cpu(inputs);
        }
        let preparation = Instant::now();
        let Some(tensors) = self.tensors(&inputs) else {
            return cpu(inputs);
        };
        if tensors.iter().map(|input| input.data.len()).sum::<usize>() > MAX_TENSOR_BYTES {
            return cpu(inputs);
        }
        let descriptors: Vec<_> = tensors
            .iter()
            .map(|input| input.descriptor.clone())
            .collect();
        let mut request = json!({"graph": self.id, "inputs": descriptors, "outputs": self.outputs});
        if let Some((shape, Some(unit))) = choice {
            if shape == descriptors {
                request["device"] = json!(unit);
                match driver.run(&request, &tensors) {
                    Some(Some(output)) if output.len() == self.outputs.len() => return Ok(output),
                    None => driver.disable(),
                    _ => *lock(&self.qualified) = None,
                }
            }
            drop(driver);
            return cpu(inputs);
        }

        let trials = driver.trials.clone();
        drop(driver);
        let preparation = preparation.elapsed();
        let started = Instant::now();
        let output = cpu(inputs)?;
        self.tried = true;
        if let Some(trials) = trials {
            let _ = trials.send(Trial {
                driver: Arc::clone(&self.driver),
                current: Arc::clone(current),
                qualified: Arc::clone(&self.qualified),
                request,
                tensors,
                preparation,
                cpu: started.elapsed(),
                baseline: output.clone(),
            });
        }
        Ok(output)
    }
}

/// One graph's comparison of the processing units, on the input of a job the
/// CPU has already answered.
struct Trial {
    driver: Arc<Mutex<Driver>>,
    current: Arc<Current>,
    qualified: Arc<Mutex<Option<Choice>>>,
    request: Json,
    tensors: Vec<Input>,
    preparation: Duration,
    cpu: Duration,
    baseline: Vec<Tensor>,
}

impl Trial {
    /// Waits for a pause between jobs before every step. `None` when the
    /// driver failed.
    fn run(mut self) -> Option<()> {
        let (units, prefer) = {
            let driver = lock(&self.driver);
            (driver.units.clone(), driver.prefer)
        };
        let mut best = self.cpu;
        let mut winner = None;
        for unit in units {
            self.request["device"] = json!(unit);
            self.current.wait_idle();
            // The first pass compiles the shape. Only the next pass is timed.
            let started = Instant::now();
            if self.pass(PREPARE_TIMEOUT)?.is_none() {
                continue;
            }
            // A job that uses this unit in a new worker has to prepare it again.
            let usable = started.elapsed() < REPLY_TIMEOUT;
            let (measured, elapsed) = loop {
                let jobs = self.current.wait_idle();
                let started = Instant::now();
                let measured = self.pass(REPLY_TIMEOUT)?;
                let elapsed = self.preparation + started.elapsed();
                if self.current.jobs() == jobs {
                    break (measured, elapsed);
                }
            };
            if usable
                && (prefer || elapsed < best)
                && measured.is_some_and(|output| equivalent(&output, &self.baseline))
            {
                best = elapsed;
                winner = Some(unit);
            }
            let retain =
                json!({"graph": self.request["graph"], "retain": winner.as_deref().unwrap_or("")});
            self.command(|driver| driver.send(&retain))?;
        }
        if let Some(unit) = &winner {
            eprintln!("enzimos-ai-onnx: selected OpenVINO {unit}");
        }
        let descriptors: Vec<_> = self
            .tensors
            .iter()
            .map(|input| input.descriptor.clone())
            .collect();
        if !prefer {
            let save = json!({"graph": self.request["graph"], "save": [&descriptors, &winner]});
            self.command(|driver| driver.send(&save).and_then(|()| driver.reply()))?;
        }
        *lock(&self.qualified) = Some((descriptors, winner));
        Some(())
    }

    fn pass(&self, timeout: Duration) -> Option<Option<Vec<Tensor>>> {
        self.command(|driver| {
            driver.patience = timeout;
            let output = driver.run(&self.request, &self.tensors)?;
            driver.patience = REPLY_TIMEOUT;
            Some(output)
        })
    }

    fn command<T>(&self, action: impl FnOnce(&mut Driver) -> Option<T>) -> Option<T> {
        let mut driver = lock(&self.driver);
        if driver.broken {
            return None;
        }
        let done = action(&mut driver);
        if done.is_none() {
            driver.disable();
        }
        done
    }
}

fn equivalent(candidate: &[Tensor], baseline: &[Tensor]) -> bool {
    candidate.len() == baseline.len()
        && candidate.iter().zip(baseline).all(|(got, expected)| {
            got.shape == expected.shape
                && got.data.len() == expected.data.len()
                && got.data.iter().zip(&expected.data).all(|(&x, &y)| {
                    x.is_finite() && y.is_finite() && (x - y).abs() <= 0.02 + 0.05 * y.abs()
                })
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trials_wait_for_charge_only_on_battery() {
        let supplies = std::env::temp_dir().join(format!("supplies-{}", std::process::id()));
        let battery = supplies.join("BAT0");
        std::fs::create_dir_all(&battery).expect("directory");
        let set = |status: &str, capacity: &str| {
            for (name, value) in [
                ("type", "Battery"),
                ("status", status),
                ("capacity", capacity),
            ] {
                std::fs::write(battery.join(name), format!("{value}\n")).expect("write");
            }
            battery_low(&supplies)
        };
        assert!(set("Discharging", "29"));
        assert!(!set("Discharging", "30"));
        assert!(!set("Charging", "5"));
        std::fs::remove_dir_all(&supplies).expect("remove");
    }
}
