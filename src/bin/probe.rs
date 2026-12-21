// SPDX-License-Identifier: MIT
//! enzimos-inference-probe --config FILE | --hardware: hardware and runtime enumeration only.
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [flag] if flag == "--hardware" => {
            let inventory = enzimos_inference_service::hardware::HardwareInventory::detect(
                Path::new(enzimos_inference_service::models::RUNTIMES),
            );
            println!(
                "{}",
                serde_json::to_string_pretty(&inventory).unwrap_or_default()
            );
            ExitCode::SUCCESS
        }
        [flag, path] if flag == "--config" => {
            let Ok(Ok(config)) =
                std::fs::read(path).map(|raw| serde_json::from_slice::<serde_json::Value>(&raw))
            else {
                return ExitCode::FAILURE;
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&enzimos_inference_service::calibrate::probe(&config))
                    .unwrap_or_default()
            );
            ExitCode::SUCCESS
        }
        _ => {
            eprintln!("usage: enzimos-inference-probe --config FILE | --hardware");
            ExitCode::from(2)
        }
    }
}
