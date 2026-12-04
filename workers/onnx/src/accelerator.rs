// SPDX-License-Identifier: MIT
//! Tensor-only bridge to the optional OpenVINO driver process. The profile
//! worker keeps its existing sandbox. Only release-pinned graph bytes are
//! passed to the driver, which shares the lane's memory limits.
use crate::runtime::Tensor;
use ort::{session::SessionInputs, value::Value};
use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};
use std::{
    cell::RefCell,
    io::{BufRead, BufReader, Read, Write},
    os::{fd::OwnedFd, unix::net::UnixStream},
    process::{Command, Stdio},
    rc::Rc,
    time::{Duration, Instant},
};

const EXECUTABLE: &str = "/usr/lib/enzimos-inference/openvino/enzimos-openvino";
const MAX_TENSOR_BYTES: usize = 64 << 20;
const MAX_MODEL_BYTES: usize = 256 << 20;

thread_local! {
    static DRIVER: RefCell<Option<Rc<RefCell<Driver>>>> = const { RefCell::new(None) };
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
        DRIVER.set(Some(Rc::new(RefCell::new(driver))));
    }
}

pub(crate) fn finish_loading() {
    DRIVER.set(None);
}

struct Driver {
    stream: BufReader<UnixStream>,
    units: Vec<String>,
    prefer: bool,
    broken: bool,
}

impl Driver {
    fn start(units: Vec<String>, prefer: bool) -> Option<Self> {
        let (ours, theirs) = UnixStream::pair().ok()?;
        let stdin: OwnedFd = theirs.try_clone().ok()?.into();
        let stdout: OwnedFd = theirs.into();
        let timeout = Some(Duration::from_secs(8));
        ours.set_read_timeout(timeout).ok()?;
        ours.set_write_timeout(timeout).ok()?;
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
        })
    }

    fn send(&mut self, header: &Json) -> Option<()> {
        serde_json::to_writer(self.stream.get_mut(), header).ok()?;
        self.stream.get_mut().write_all(b"\n").ok()
    }

    fn reply(&mut self) -> Option<Json> {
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

pub(crate) struct Graph {
    driver: Rc<RefCell<Driver>>,
    id: u64,
    inputs: Vec<String>,
    outputs: Vec<String>,
    qualified: Option<(Vec<Descriptor>, Option<String>)>,
}

impl Graph {
    pub(crate) fn load(bytes: &[u8], session: &ort::session::Session) -> Option<Self> {
        if bytes.len() > MAX_MODEL_BYTES {
            return None;
        }
        let driver = DRIVER.with(|driver| driver.borrow().clone())?;
        let (id, qualified) = {
            let mut driver = driver.borrow_mut();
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
                serde_json::from_value::<(Vec<Descriptor>, Option<String>)>(receipt)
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
            qualified,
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
        allowed: impl Fn() -> bool,
    ) -> Result<Vec<Tensor>, enzimos_ai_ipc::Failure> {
        let mut driver = self.driver.borrow_mut();
        if driver.broken
            || self
                .qualified
                .as_ref()
                .is_some_and(|(_, unit)| unit.is_none())
        {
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
        if let Some((shape, choice)) = &self.qualified {
            if shape == &descriptors
                && let Some(unit) = choice
            {
                request["device"] = json!(unit);
                match driver.run(&request, &tensors) {
                    Some(Some(output)) if output.len() == self.outputs.len() => return Ok(output),
                    None => driver.disable(),
                    _ => self.qualified = None,
                }
            }
            return cpu(inputs);
        }

        let preparation = preparation.elapsed();
        let started = Instant::now();
        let baseline = cpu(inputs)?;
        let mut best = started.elapsed();
        let mut winner = None;
        let mut output = baseline.clone();
        let units = driver.units.clone();
        for unit in units {
            if !allowed() {
                break;
            }
            request["device"] = json!(unit);
            // The first pass compiles the shape. Only the next pass is timed.
            match driver.run(&request, &tensors) {
                Some(Some(_)) => {}
                Some(None) => continue,
                None => {
                    driver.disable();
                    break;
                }
            }
            let started = Instant::now();
            let measured = driver.run(&request, &tensors);
            let elapsed = preparation + started.elapsed();
            match measured {
                Some(Some(candidate))
                    if (driver.prefer || elapsed < best) && equivalent(&candidate, &baseline) =>
                {
                    best = elapsed;
                    winner = Some(unit);
                    output = candidate;
                }
                None => {
                    driver.disable();
                    break;
                }
                _ => {}
            }
            if driver
                .send(&json!({"graph": self.id, "retain": winner.as_deref().unwrap_or("")}))
                .is_none()
            {
                driver.disable();
                break;
            }
        }
        if winner.is_some() {
            eprintln!(
                "enzimos-ai-onnx: selected OpenVINO {}",
                winner.as_deref().unwrap_or_default()
            );
        }
        if !driver.prefer && !driver.broken && allowed() {
            let saved = driver
                .send(&json!({"graph": self.id, "save": [descriptors, winner]}))
                .and_then(|()| driver.reply());
            if saved.is_none() {
                driver.disable();
            }
        }
        self.qualified = Some((descriptors, winner));
        Ok(output)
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
