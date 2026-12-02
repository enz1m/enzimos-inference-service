// SPDX-License-Identifier: MIT
//! The private protocol behind `org.enzimos.AI1`.
//!
//! Broker, inference and workers communicate over connected Unix stream sockets.
//!
//! * broker → inference: `$XDG_RUNTIME_DIR/enzimos-inference/ai.sock`. The
//!   broker sends normalized [`Job`]s with the caller's input descriptors;
//!   inference is the only admission authority and replies with
//!   [`Message::Progress`], then exactly one [`Message::Done`] or
//!   [`Message::Failed`] per job. Settings control calls travel as
//!   [`Message::Control`] / [`Message::ControlReply`].
//! * inference → worker: a socketpair created before the worker is exec'd
//!   (the worker finds it on fd 3). Inference sends [`Message::Load`] and
//!   then [`Message::Run`] jobs; the worker answers like inference does.
//!
//! A frame is `u32 LE body length`, `u32 LE descriptor count`, then the JSON
//! body. Descriptors ride as `SCM_RIGHTS` on the `sendmsg` that carries the
//! header. Frames are at most [`MAX_FRAME`] bytes and [`MAX_FDS`]
//! descriptors; anything larger is a protocol error and the connection is
//! dropped. Large data (results, vectors, PCM) always goes in descriptors.

mod chat;
mod frame;
mod message;

/// Maximum UTF-8 bytes accepted by Text.Transform.
pub const MAX_TRANSFORM_BYTES: usize = 8192;
/// Maximum UTF-8 bytes in a transform result or snapshot.
pub const MAX_TRANSFORM_OUTPUT: usize = 16384;
/// Accepted Text.Transform task identifiers.
pub const TRANSFORM_KINDS: [&str; 6] = [
    "rewrite",
    "proofread",
    "summarize",
    "friendlier",
    "more_formal",
    "shorter",
];

pub use chat::{MAX_CHAT_BYTES, MAX_CHAT_STREAM_BYTES, chat_body};
pub use frame::{AsyncChannel, Channel, Error, Frame, MAX_FDS, MAX_FRAME};
pub use message::*;

/// Bumped on any incompatible message change; both sides refuse a mismatch.
pub const PROTOCOL_VERSION: u32 = 1;
