// SPDX-License-Identifier: MIT
//! Confined ONNX Runtime worker host for the enzimOS AI services.
//!
//! See `workers/README.md` for the protocol, the profiles and their models.
mod accelerator;

pub mod intake;
pub mod profiles;
pub mod runtime;
pub mod selftest;
pub mod serve;
