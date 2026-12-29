// SPDX-License-Identifier: MIT
//! Compare the actual text worker profiles before choosing Vulkan in Automatic.
use super::*;
use crate::{
    calibrate::native_request,
    scheduler::{Scheduler, cgroup::Leaf, memory_policy},
};
use serde::{Deserialize, Serialize};
use std::io::{Read, Seek, Write};

const MARGIN_MIB: u64 = 64;
const DEFAULT_VULKAN_CONTEXT: u64 = 8192;
const COMPACT_VULKAN_CONTEXT: u64 = 4096;
const WORKER_HEADROOM: &str = "worker has insufficient memory headroom";
const WORKER_OOM: &str = "worker exceeded its memory limit";
const STAGE_TIMEOUT: Duration = Duration::from_secs(15);
/// Preparing a GPU for its first use can take longer than running the model.
const REPEAT_STAGE_TIMEOUT: Duration = Duration::from_secs(45);
const MAX_ATTEMPTS: u32 = 3;
const TIMED_OUT: &str = "calibration timed out";
const HOST_PRESSURE: &str = "host memory pressure during calibration";
const PROMPT_TOKENS: usize = 256;
const OUTPUT_TOKENS: u64 = 16;
const MAX_RECEIPTS: usize = 16;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Measurement {
    prompt_ms: f64,
    generation_ms: f64,
    peak_mib: f64,
    /// Dedicated VRAM, where it is not part of `peak_mib`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    gpu_mib: Option<u64>,
}

impl Measurement {
    // Estimate a 512-token prompt and 64-token answer. Require a clear win
    // because scheduling, thermal state and shader caches add run-to-run noise.
    fn score(&self) -> f64 {
        2.0 * self.prompt_ms + 4.0 * self.generation_ms
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "result", rename_all = "snake_case")]
enum Outcome {
    Qualified {
        #[serde(default)]
        context: u64,
        cpu: Measurement,
        vulkan: Measurement,
    },
    Slower {
        #[serde(default)]
        context: u64,
        cpu: Measurement,
        vulkan: Measurement,
    },
    Failed {
        reason: String,
        #[serde(default)]
        attempts: u32,
    },
}

impl Outcome {
    /// The checks already made, if the failure says nothing lasting about the
    /// hardware and is worth another check.
    fn repeatable(&self) -> Option<u32> {
        match self {
            Self::Failed { reason, attempts }
                if matches!(reason.as_str(), TIMED_OUT | HOST_PRESSURE)
                    && *attempts < MAX_ATTEMPTS =>
            {
                Some((*attempts).max(1))
            }
            _ => None,
        }
    }
}

#[derive(Default)]
pub(super) struct Store {
    path: Option<PathBuf>,
    entries: Vec<(String, Outcome)>,
}

impl Store {
    fn open(path: Option<&Path>) -> Self {
        let path = path.map(|dir| dir.join("chat-auto-vulkan.json"));
        let mut entries: Vec<(String, Outcome)> = path
            .as_ref()
            .and_then(|path| memory_policy::read_private(path).ok().flatten())
            .and_then(|raw| serde_json::from_slice(&raw).ok())
            .unwrap_or_default();
        entries.truncate(MAX_RECEIPTS);
        Self { path, entries }
    }

    fn get(&self, key: &str) -> Option<Outcome> {
        self.entries
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.clone())
    }

    fn record(&mut self, key: String, result: Outcome) {
        self.entries.retain(|(k, _)| *k != key);
        self.entries.insert(0, (key, result));
        self.entries.truncate(MAX_RECEIPTS);
        if let Some(path) = &self.path
            && let Ok(raw) = serde_json::to_vec(&self.entries)
            && let Err(error) = memory_policy::write_private_atomic(path, &raw)
        {
            eprintln!("inference: could not save automatic Vulkan qualification: {error}");
        }
    }
}

fn candidate(config: &Value, hw: &Value, model: &str) -> bool {
    config["backend"].as_str().unwrap_or("auto") == "auto"
        && config["gpu_device"].is_null()
        && matches!(config["processing_unit"].as_str(), None | Some("auto"))
        && config["default_model"] == model
        && config["runtimes"]["vulkan"]["server"].is_string()
        && hw["devices"]
            .as_array()
            .is_some_and(|devices| !devices.is_empty())
}

/// Whether the machine has an NVIDIA GPU, whose dedicated memory the driver
/// reports only through its own tool.
fn nvidia_device(hw: &Value) -> bool {
    hw["devices"]
        .as_array()
        .is_some_and(|devices| devices.iter().any(|d| d["driver"] == "nvidia"))
}

/// Checks that a Vulkan worker's GPU memory is accounted for. Memory the DRM
/// driver attributes to the worker is system RAM and already counts against
/// its memory limit. Dedicated NVIDIA VRAM is held to the GPU budget instead.
fn gpu_memory(
    driver_mib: f64,
    vram_mib: Option<u64>,
    gpu_cap_mib: Option<u64>,
) -> Result<Option<u64>, &'static str> {
    if let (Some(vram), Some(cap)) = (vram_mib, gpu_cap_mib) {
        return if vram + MARGIN_MIB > cap {
            Err(WORKER_HEADROOM)
        } else {
            Ok(Some(vram))
        };
    }
    if driver_mib <= 0.0 {
        return Err("Vulkan worker has no attributable GPU system memory");
    }
    Ok(None)
}

pub(super) fn runtime_libraries(directory: &Path) -> Option<Map<String, Value>> {
    let libraries = std::fs::read_dir(directory)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            if !name.ends_with(".so") && !name.contains(".so.") {
                return None;
            }
            Some((name, policy::file_identity(&entry.path())?))
        })
        .collect();
    Some(libraries)
}

fn key(
    config: &Value,
    hw: &Value,
    model: &str,
    cpu: &Value,
    vulkan: &Value,
    gpu_cap_mib: Option<u64>,
) -> Option<String> {
    let runtime = |backend: &str| {
        let config = &config["runtimes"][backend];
        let path = Path::new(config["server"].as_str()?);
        // Package upgrades can replace libraries while leaving the launcher
        // unchanged. The shipped runtimes keep their libraries beside it.
        Some(json!([
            config,
            policy::file_identity(path)?,
            runtime_libraries(path.parent()?)?
        ]))
    };
    let mut identity = json!({
        "schema": 2, "hardware": hw, "vulkan_drivers": policy::vulkan_driver_identity(),
        "weights": config["models"][model]["sha256"], "budget": policy::memory_mib(config),
        "context": policy::context_for_model(config, model),
        "cpu": [runtime("cpu")?, cpu], "vulkan": [runtime("vulkan")?, vulkan],
    });
    if let Some(cap) = gpu_cap_mib {
        identity["gpu_budget"] = json!(cap);
    }
    Some(policy::fingerprint(&identity))
}

fn compact_retry(config: &Value, full_context: u64, reason: &str) -> bool {
    config["context"].is_null()
        && full_context == DEFAULT_VULKAN_CONTEXT
        && matches!(reason, WORKER_HEADROOM | WORKER_OOM)
}

fn context_fits(input: u64, output: u64, context: u64) -> bool {
    input.saturating_add(output) < context
}

async fn input_tokens(socket: &Path, path: &str, body: &Value) -> Option<u64> {
    if path == "/v1/chat/completions" {
        return native_request(socket, "/v1/chat/completions/input_tokens", body)
            .await
            .ok()?["input_tokens"]
            .as_u64();
    }
    let prompt = &body["prompt"];
    // A flat integer array is already tokenized. Other arrays can encode
    // mixed or batched prompts and use the full-context worker.
    if let Some(tokens) = prompt.as_array() {
        return tokens
            .iter()
            .all(Value::is_u64)
            .then_some(tokens.len() as u64);
    }
    let reply = native_request(
        socket,
        "/tokenize",
        &json!({
            "content": prompt.as_str()?, "add_special": true, "parse_special": true,
        }),
    )
    .await
    .ok()?;
    Some(reply["tokens"].as_array()?.len() as u64)
}

fn timings(reply: &Value) -> Option<(f64, f64)> {
    let timing = &reply["timings"];
    let (prompt, generation) = (
        timing["prompt_ms"].as_f64()?,
        timing["predicted_ms"].as_f64()?,
    );
    (timing["prompt_n"] == PROMPT_TOKENS
        && timing["predicted_n"] == OUTPUT_TOKENS
        && prompt > 0.0
        && generation > 0.0
        && reply["content"]
            .as_str()
            .is_some_and(|text| !text.trim().is_empty()))
    .then_some((prompt, generation))
}

async fn workload(socket: &Path) -> Result<(f64, f64), &'static str> {
    let request = |path, body| async move {
        native_request(socket, path, &body)
            .await
            .map_err(|_| "invalid runtime response")
    };
    let check = request("/v1/chat/completions", json!({
        "messages": [{"role":"user", "content":"Reply with only the lowercase English word for the color of a clear daytime sky."}],
        "temperature": 0, "seed": 0, "max_tokens": 16, "stream": false,
        "cache_prompt": false, "chat_template_kwargs": {"enable_thinking": false},
    })).await?;
    if !check["choices"][0]["message"]["content"]
        .as_str()
        .is_some_and(|text| {
            text.trim()
                .trim_end_matches('.')
                .eq_ignore_ascii_case("blue")
        })
    {
        return Err("incorrect calibration answer");
    }
    let tokens = request("/tokenize", json!({
        "content": "The history of computing spans from mechanical calculators to modern processors. ",
        "add_special": false
    })).await?;
    let tokens = tokens["tokens"]
        .as_array()
        .filter(|t| !t.is_empty() && t.len() <= 256 && t.iter().all(Value::is_u64))
        .ok_or("invalid tokenizer reply")?;
    let prompt = tokens
        .iter()
        .cycle()
        .take(PROMPT_TOKENS)
        .collect::<Vec<_>>();
    let reply = request(
        "/completion",
        json!({
            "prompt": prompt, "n_predict": OUTPUT_TOKENS, "temperature": 0, "seed": 0,
            "cache_prompt": false, "ignore_eos": true, "stream": false,
        }),
    )
    .await?;
    timings(&reply).ok_or("invalid calibration workload")
}

struct Memory<'a> {
    leaf: &'a Leaf,
    // A peak reset is specific to the file descriptor used for the write.
    peak: std::fs::File,
    oom_kills: u64,
    total: f64,
    driver: f64,
}

impl<'a> Memory<'a> {
    fn new(leaf: &'a Leaf) -> std::io::Result<Self> {
        let mut peak = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(leaf.dir.join("memory.peak"))?;
        peak.write_all(b"0")?;
        Ok(Self {
            leaf,
            peak,
            oom_kills: leaf.oom_kills(),
            total: 0.0,
            driver: 0.0,
        })
    }

    fn sample(&mut self, pid: Option<u32>) -> Result<(), &'static str> {
        self.peak
            .rewind()
            .map_err(|_| "worker memory accounting unavailable")?;
        let mut text = String::new();
        (&mut self.peak)
            .take(32)
            .read_to_string(&mut text)
            .map_err(|_| "worker memory accounting unavailable")?;
        let bytes = text
            .trim()
            .parse::<u64>()
            .map_err(|_| "worker memory accounting unavailable")?;
        self.total = self.total.max(bytes as f64 / (1024.0 * 1024.0));
        if let Some(pid) = pid {
            let driver = driver_ram_mib(pid);
            self.driver = self.driver.max(driver);
            // DRM system memory need not be charged to this worker's cgroup.
            self.total = self.total.max(rss_mib(pid) + driver);
        }
        if self.leaf.oom_kills() != self.oom_kills {
            return Err(WORKER_OOM);
        }
        Ok(())
    }
}

impl Supervisor {
    /// Use the service's private state directory for automatic calibration receipts.
    pub fn set_qualification_state(&self, directory: Option<&Path>) {
        *self.auto_vulkan.lock().unwrap() = Store::open(directory);
        self.set_openvino_state(directory);
    }

    pub(super) fn auto_vulkan_candidate(&self, model: &str) -> bool {
        let state = self.state.lock().unwrap();
        candidate(&state.config, &state.hw, model)
    }

    pub(super) async fn try_auto_vulkan(
        &self,
        engine: &mut Engine,
        model: &str,
        config: &Value,
        hw: &Value,
        cpu: &Value,
    ) -> bool {
        if !candidate(config, hw, model) {
            return false;
        }
        let Some(scheduler) = self.idle_policy.lock().unwrap().upgrade() else {
            return false;
        };
        let budget = policy::memory_mib(config) as u64;
        let mut explicit = config.clone();
        explicit["backend"] = json!("vulkan");
        let Ok(mut vulkan) = execution_plan(&explicit, model, hw) else {
            return false;
        };
        // Avoid keeping a CPU mapping or repacked copy alongside the GPU
        // weights. Smaller microbatches bound Vulkan scratch allocations.
        vulkan["load_mode"] = json!("none");
        vulkan["repack"] = json!(false);
        vulkan["ubatch_size"] = json!(32);
        let gpu_cap = if nvidia_device(hw) {
            let scheduler = std::sync::Arc::clone(&scheduler);
            tokio::task::spawn_blocking(move || scheduler.gpu_cap_mib())
                .await
                .ok()
        } else {
            None
        };
        let Some(key) = key(config, hw, model, cpu, &vulkan, gpu_cap) else {
            return false;
        };
        let full_context = policy::context_for_model(config, model);
        let cached = self.auto_vulkan.lock().unwrap().get(&key);
        let earlier = cached.as_ref().and_then(Outcome::repeatable);
        let cached = cached.filter(|_| earlier.is_none());
        let attempts = earlier.unwrap_or(0) + 1;
        let timeout = if earlier.is_some() {
            REPEAT_STAGE_TIMEOUT
        } else {
            STAGE_TIMEOUT
        };
        let measured_before = cached.is_some();
        let mut gpu_config = config.clone();
        let outcome = match cached {
            Some(Outcome::Qualified {
                context,
                cpu,
                vulkan: result,
            }) if (context == full_context
                || (context == COMPACT_VULKAN_CONTEXT
                    && compact_retry(config, full_context, WORKER_HEADROOM)))
                && result.peak_mib + MARGIN_MIB as f64 <= budget as f64 =>
            {
                let Some(leaf) = scheduler.chat_qualification_leaf("chat-auto-vulkan", budget)
                else {
                    return false;
                };
                gpu_config["context"] = json!(context);
                match self
                    .check_worker(
                        engine,
                        model,
                        &gpu_config,
                        &vulkan,
                        &scheduler,
                        &leaf,
                        None,
                        gpu_cap,
                    )
                    .await
                {
                    Ok(_) => Outcome::Qualified {
                        context,
                        cpu,
                        vulkan: result,
                    },
                    Err(reason) => Outcome::Failed {
                        reason: reason.into(),
                        attempts,
                    },
                }
            }
            Some(_) => return false,
            None => {
                let Some(leaf) = scheduler.chat_qualification_leaf("chat-auto-cpu", budget) else {
                    return false;
                };
                let cpu = self
                    .check_worker(
                        engine,
                        model,
                        config,
                        cpu,
                        &scheduler,
                        &leaf,
                        Some(timeout),
                        None,
                    )
                    .await;
                self.stop(engine).await;
                let measured = match cpu {
                    Ok(cpu) => self
                        .qualify_gpu_context(
                            engine, model, config, &vulkan, &scheduler, timeout, gpu_cap,
                        )
                        .await
                        .map(|result| result.map(|(context, gpu)| (context, cpu, gpu))),
                    Err(reason) => Err(reason),
                };
                match measured {
                    Ok(Some((context, cpu, vulkan))) if vulkan.score() < cpu.score() * 0.9 => {
                        Outcome::Qualified {
                            context,
                            cpu,
                            vulkan,
                        }
                    }
                    Ok(Some((context, cpu, vulkan))) => Outcome::Slower {
                        context,
                        cpu,
                        vulkan,
                    },
                    Ok(None) => return false,
                    Err(reason) => Outcome::Failed {
                        reason: reason.into(),
                        attempts,
                    },
                }
            }
        };
        let qualified = matches!(outcome, Outcome::Qualified { .. });
        if let Outcome::Qualified { context, .. } = &outcome {
            vulkan["context"] = json!(context);
            engine.compact_context = (*context < full_context).then_some(*context);
            vulkan["calibrated"] = json!(true);
            vulkan["qualification"] = json!("automatic");
            self.state.lock().unwrap().profile = vulkan;
            engine.auto_vulkan_key = Some(key.clone());
        } else {
            self.stop(engine).await;
        }
        if !qualified || !measured_before {
            self.auto_vulkan.lock().unwrap().record(key, outcome);
        }
        qualified
    }

    async fn qualify_gpu_context(
        &self,
        engine: &mut Engine,
        model: &str,
        config: &Value,
        profile: &Value,
        scheduler: &Scheduler,
        timeout: Duration,
        gpu_cap: Option<u64>,
    ) -> Result<Option<(u64, Measurement)>, &'static str> {
        let budget = policy::memory_mib(config) as u64;
        let full_context = policy::context_for_model(config, model);
        let Some(leaf) = scheduler.chat_qualification_leaf("chat-auto-vulkan", budget) else {
            return Ok(None);
        };
        let first = self
            .check_worker(
                engine,
                model,
                config,
                profile,
                scheduler,
                &leaf,
                Some(timeout),
                gpu_cap,
            )
            .await;
        if !first
            .as_ref()
            .is_err_and(|reason| compact_retry(config, full_context, reason))
        {
            return first.map(|measurement| Some((full_context, measurement)));
        }
        self.stop(engine).await;
        let Some(leaf) = scheduler.chat_qualification_leaf("chat-auto-vulkan", budget) else {
            return Ok(None);
        };
        let mut compact = config.clone();
        compact["context"] = json!(COMPACT_VULKAN_CONTEXT);
        self.check_worker(
            engine,
            model,
            &compact,
            profile,
            scheduler,
            &leaf,
            Some(timeout),
            gpu_cap,
        )
        .await
        .map(|measurement| Some((COMPACT_VULKAN_CONTEXT, measurement)))
    }

    async fn check_worker(
        &self,
        engine: &mut Engine,
        model: &str,
        config: &Value,
        profile: &Value,
        scheduler: &Scheduler,
        leaf: &Leaf,
        benchmark: Option<Duration>,
        gpu_cap: Option<u64>,
    ) -> Result<Measurement, &'static str> {
        let mut memory = Memory::new(leaf).map_err(|_| "worker memory accounting unavailable")?;
        let socket = self.engine_socket();
        let gpu = profile["backend"] == "vulkan";
        let margin = if gpu { MARGIN_MIB as f64 } else { 0.0 };
        let limit = policy::memory_mib(config) - margin;
        let memory_oom = memory.oom_kills;
        let work = async {
            self.launch_text(engine, model, config, profile, Some(leaf))
                .await
                .map_err(|error| {
                    if leaf.oom_kills() != memory_oom
                        || matches!(error, Failure::ModelLoad("model-out-of-memory"))
                    {
                        WORKER_OOM
                    } else {
                        "calibration worker could not load"
                    }
                })?;
            if benchmark.is_some() {
                workload(&socket).await
            } else {
                Ok((0.0, 0.0))
            }
        };
        let check_memory = |memory: &mut Memory<'_>| {
            memory.sample(self.state.lock().unwrap().pid)?;
            if memory.total > limit {
                return Err(WORKER_HEADROOM);
            }
            if scheduler.chat_qualification_under_pressure() {
                return Err(HOST_PRESSURE);
            }
            Ok(())
        };
        let (prompt_ms, generation_ms) = tokio::select! {
            measured = tokio::time::timeout(benchmark.unwrap_or(STAGE_TIMEOUT), work) => {
                measured.map_err(|_| TIMED_OUT)??
            },
            error = async {
                loop {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    if let Err(error) = check_memory(&mut memory) {
                        break error;
                    }
                }
            } => return Err(error),
        };
        check_memory(&mut memory)?;
        let Some(pid) = self.state.lock().unwrap().pid else {
            return Err("calibration worker exited");
        };
        let gpu_mib = if gpu {
            let vram = match gpu_cap {
                Some(_) => {
                    tokio::task::spawn_blocking(move || memory_policy::nvidia_process_vram_mib(pid))
                        .await
                        .ok()
                        .flatten()
                }
                None => None,
            };
            gpu_memory(memory.driver, vram, gpu_cap)?
        } else {
            None
        };
        Ok(Measurement {
            prompt_ms,
            generation_ms,
            peak_mib: memory.total,
            gpu_mib,
        })
    }

    pub(super) async fn ensure_request_context(
        &self,
        engine: &mut Engine,
        model: &str,
        path: &str,
        body: &Value,
    ) -> Result<(), Failure> {
        let Some(context) = engine.compact_context else {
            return Ok(());
        };
        let output = match path {
            "/v1/chat/completions" => body["max_tokens"].as_u64(),
            "/completion" => body["n_predict"].as_u64(),
            _ => return Ok(()),
        };
        let socket = self.engine_socket();
        let input = tokio::time::timeout(Duration::from_secs(2), input_tokens(&socket, path, body))
            .await
            .ok()
            .flatten();
        if input
            .zip(output)
            .is_some_and(|(input, output)| context_fits(input, output, context))
        {
            return Ok(());
        }
        // Keep the prompt intact and let the full-context runtime apply its
        // normal size error if the request also exceeds that context.
        let has_image = openvino::body_has_image(body.as_object().unwrap_or(&Map::new()));
        self.start_inner(engine, model, Some("cpu"), false, has_image, false)
            .await?;
        engine.context_fallback = true;
        Ok(())
    }

    pub(super) fn reject_automatic_worker(&self, engine: &mut Engine, reason: &str) {
        if let Some(key) = engine.auto_vulkan_key.take() {
            self.auto_vulkan.lock().unwrap().record(
                key,
                Outcome::Failed {
                    reason: reason.into(),
                    attempts: 1,
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt as _;

    #[test]
    fn a_check_that_only_ran_out_of_time_is_repeated_a_few_times() {
        let saved = |row| serde_json::from_value::<Outcome>(row).unwrap().repeatable();
        assert_eq!(
            saved(json!({"result": "failed", "reason": TIMED_OUT})),
            Some(1)
        );
        assert_eq!(
            saved(json!({"result": "failed", "reason": TIMED_OUT, "attempts": MAX_ATTEMPTS})),
            None
        );
        assert_eq!(
            saved(json!({"result": "failed", "reason": WORKER_OOM, "attempts": 1})),
            None
        );
    }

    #[test]
    fn remembers_failures_privately_for_each_fingerprint() {
        let directory = tempfile::tempdir().unwrap();
        let path = Some(directory.path());
        let mut store = Store::open(path);
        for key in ["driver-a", "driver-b"] {
            store.record(
                key.into(),
                Outcome::Failed {
                    reason: key.into(),
                    attempts: 1,
                },
            );
        }
        let restored = Store::open(path);
        assert!(
            matches!(restored.get("driver-a"), Some(Outcome::Failed { reason, .. }) if reason == "driver-a")
        );
        assert!(
            matches!(restored.get("driver-b"), Some(Outcome::Failed { reason, .. }) if reason == "driver-b")
        );
        assert!(restored.get("driver-c").is_none());
        let receipt = directory.path().join("chat-auto-vulkan.json");
        assert_eq!(
            std::fs::metadata(receipt).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
}
