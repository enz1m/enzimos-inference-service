// SPDX-License-Identifier: MIT
use super::{Abort, Failure, Supervisor, bad, driver_ram_mib, rss_mib, unavailable};
use base64::Engine as _;
use serde_json::{Map, Value, json};
use std::{
    future::Future,
    time::{Duration, Instant},
};

const PROMPT: &str = "Continue in plain English: A walk through the park on a sunny day";

// Synthetic English speech generated with eSpeak NG and resampled to 16 kHz mono PCM.
const AUDIO: &[u8] = include_bytes!("benchmark.wav");

impl Supervisor {
    pub(super) async fn benchmark(
        &self,
        body: Map<String, Value>,
    ) -> Result<Option<(u16, Value)>, Failure> {
        let model = body
            .get("model")
            .and_then(Value::as_str)
            .filter(|_| body.len() == 1)
            .ok_or_else(|| bad("Benchmark requires a model ID."))?;
        self.run_benchmark(model, None)
            .await
            .map(|result| Some((200, result)))
    }

    /// Measures the model on the requested runtime, with a cold text load.
    pub(crate) async fn control_benchmark(
        &self,
        model: &str,
        runtime: &str,
    ) -> Result<Map<String, Value>, enzimos_ai_ipc::Failure> {
        self.run_benchmark(model, Some(runtime))
            .await
            .map_err(super::control_failure)?
            .as_object()
            .cloned()
            .ok_or_else(|| enzimos_ai_ipc::Failure::internal("internal"))
    }

    async fn run_benchmark(&self, model: &str, runtime: Option<&str>) -> Result<Value, Failure> {
        let kind = {
            let state = self.state.lock().unwrap();
            if state.config["models"].get(model).is_none() {
                return Err(bad("Unknown model."));
            }
            crate::policy::kind(&state.config, model) == "speech"
        };
        if kind {
            let sample = base64::engine::general_purpose::STANDARD.encode(AUDIO);
            let started = Instant::now();
            let (_, result) = self
                .transcribe_on(
                    Map::from_iter([
                        ("model".into(), json!(model)),
                        ("language".into(), json!("en")),
                        ("wav_base64".into(), json!(sample)),
                    ]),
                    true,
                    runtime,
                )
                .await?
                .ok_or_else(|| unavailable("no benchmark response"))?;
            if runtime.is_none() {
                return Ok(result);
            }
            let elapsed = started.elapsed();
            let throughput = result["audio_seconds"].as_f64().unwrap_or_default()
                / elapsed.as_secs_f64().max(0.001);
            let measured_runtime = result["backend"].as_str().or(runtime).unwrap_or("cpu");
            return Ok(Value::Object(crate::scheduler::benchmark::result(
                model,
                measured_runtime,
                Duration::ZERO,
                elapsed,
                result["memory_mib"]
                    .as_u64()
                    .or_else(|| result["memory_mib"].as_f64().map(|mib| mib.ceil() as u64)),
                throughput,
                "× realtime",
            )));
        }

        let mut engine = self
            .engine
            .try_write()
            .map_err(|_| unavailable("Local AI is busy."))?;
        let _job = self
            .admit()
            .map_err(|()| unavailable("Local AI is busy."))?;
        let mut abort = Abort {
            supervisor: self,
            armed: true,
        };
        let loading = Instant::now();
        self.start_on(&mut engine, model, runtime).await?;
        let load = loading.elapsed();
        abort.armed = runtime.is_some();
        engine.cache_key = None;
        engine.preloaded = false;
        let request = json!({"prompt": PROMPT, "n_predict": 48, "temperature": 0,
            "cache_prompt": false, "stream": false});
        let socket = self.engine_socket();
        let started = Instant::now();
        let (reply, memory) = measure_memory(
            self,
            crate::calibrate::native_request(&socket, "/completion", &request),
        )
        .await;
        let reply = reply.map_err(|_| unavailable("The model could not finish the benchmark."))?;
        let timings = &reply["timings"];
        let (Some(first_ms), Some(rate)) = (
            timings["prompt_ms"]
                .as_f64()
                .filter(|ms| ms.is_finite() && *ms >= 0.0),
            timings["predicted_per_second"]
                .as_f64()
                .filter(|rate| *rate > 0.0),
        ) else {
            return Err(unavailable("The runtime did not report benchmark timings."));
        };
        if runtime.is_none() {
            return Ok(json!({
                "first_token_ms": first_ms,
                "tokens_per_second": rate,
                "memory_mib": memory,
            }));
        }
        let elapsed = started.elapsed();
        let actual = self
            .state
            .lock()
            .unwrap()
            .backend
            .clone()
            .unwrap_or_default();
        self.stop(&mut engine).await;
        abort.armed = false;
        let mut result = crate::scheduler::benchmark::result(
            model,
            &actual,
            load,
            Duration::from_secs_f64((first_ms / 1000.0).clamp(0.0, elapsed.as_secs_f64())),
            Some(memory.ceil() as u64),
            rate,
            "tokens/s",
        );
        result.insert(
            "total_ms".into(),
            json!((load + elapsed).as_millis() as u64),
        );
        Ok(Value::Object(result))
    }
}

pub(super) async fn measure_memory<T>(
    supervisor: &Supervisor,
    operation: impl Future<Output = T>,
) -> (T, f64) {
    let pid = supervisor.state.lock().unwrap().pid;
    let sample = || pid.map_or(0.0, |pid| rss_mib(pid) + driver_ram_mib(pid));
    let mut peak = sample();
    let mut interval = tokio::time::interval(Duration::from_millis(100));
    tokio::pin!(operation);
    loop {
        tokio::select! {
            result = &mut operation => return (result, peak.max(sample())),
            _ = interval.tick() => peak = peak.max(sample()),
        }
    }
}
