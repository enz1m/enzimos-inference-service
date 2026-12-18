// SPDX-License-Identifier: MIT
//! enzimos-ai-broker: owns dev.enzim.AI1 on the session bus.
use enzimos_ai_broker::{Config, log};

// The largest supported inline request holds 512 KiB plus its wire headers and options.
const MAX_SESSION_CALL_BYTES: usize = 1024 * 1024;

#[cfg(feature = "test-fixtures")]
fn fixtures(config: &mut Config) -> Result<(), String> {
    if let Some(path) = std::env::var_os("ENZIMOS_AI_BROKER_ROLE_TABLE") {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        config.roles = enzimos_ai_broker::RoleTable::from_json(&text)?;
    }
    if let Some(root) = std::env::var_os("ENZIMOS_AI_BROKER_PROC_ROOT") {
        config.proc_root = root.into();
    }
    if let Some(sock) = std::env::var_os("ENZIMOS_AI_BROKER_INFERENCE_SOCKET") {
        config.inference_socket = sock.into();
    }
    if let Some(s) = std::env::var("ENZIMOS_AI_BROKER_LINGER_MS")
        .ok()
        .and_then(|s| s.parse().ok())
    {
        config.linger = std::time::Duration::from_millis(s);
    }
    Ok(())
}

#[cfg(not(feature = "test-fixtures"))]
fn fixtures(_: &mut Config) -> Result<(), String> {
    Ok(())
}

async fn run(listeners: listenfd::ListenFd) -> Result<(), String> {
    let mut config = Config::from_env()?;
    fixtures(&mut config)?;
    let bus = zbus::connection::Builder::session()
        .map_err(|e| format!("session bus: {e}"))?
        .max_incoming_call_size(MAX_SESSION_CALL_BYTES)
        .build()
        .await
        .map_err(|e| format!("session bus: {e}"))?;
    let activated = listeners.len() != 0;
    let broker = enzimos_ai_broker::start_activated(config, bus, listeners).await?;
    log("ready");
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .map_err(|e| e.to_string())?;
    tokio::select! {
        _ = broker.wait_idle(), if activated => {}
        _ = term.recv() => {}
        _ = tokio::signal::ctrl_c() => {}
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    let listeners = listenfd::ListenFd::from_env();
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(32)
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            log(&format!("runtime: {e}"));
            return std::process::ExitCode::FAILURE;
        }
    };
    match runtime.block_on(run(listeners)) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            log(&e);
            std::process::ExitCode::FAILURE
        }
    }
}
