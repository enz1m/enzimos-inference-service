// SPDX-License-Identifier: MIT
//! Request quotas (API.md "Quotas").
//!
//! * Each app: one running plus one queued request (two outstanding).
//! * All apps together: at most [`GLOBAL_APP_REQUESTS`] outstanding.
//! * Input held for requests that have not started running: at most
//!   512 MiB and 64 descriptors across all callers, charged before any copy.
//! * Trusted roles have their own reserved pool and are not counted
//!   against apps.
use crate::error::fail;
use enzimos_ai_ipc::{ErrorName, Failure};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Outstanding requests per app.
pub const PER_APP: u32 = 2;
/// Outstanding app requests in total (8 queued plus running ones are
/// bounded by inference; the broker bounds what it holds).
pub const GLOBAL_APP_REQUESTS: u32 = 8;
/// Outstanding requests per trusted role.
pub const PER_ROLE: u32 = 8;
/// Input bytes held for queued requests.
pub const HELD_BYTES: u64 = 512 << 20;
/// Input descriptors held for queued requests.
pub const HELD_FDS: u32 = 64;
/// Retry hint for quota refusals.
pub const RETRY_MS: u32 = 1000;

#[derive(Debug, Default)]
struct State {
    per_key: HashMap<String, u32>,
    chat_starts: std::collections::VecDeque<(Instant, String)>,
    apps: u32,
    bytes: u64,
    fds: u32,
}

/// Shared counters.
#[derive(Debug, Clone, Default)]
pub struct Quotas(Arc<Mutex<State>>);

fn busy(message: &str) -> Failure {
    Failure::busy(message, RETRY_MS)
}

impl Quotas {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Admits one request for `key` (`app:…` or `role:…`).
    ///
    /// # Errors
    /// `Busy` when a limit is reached.
    pub fn admit(&self, key: &str, trusted: bool) -> Result<Ticket, Failure> {
        let mut s = self.lock();
        let held = s.per_key.get(key).copied().unwrap_or(0);
        let limit = if trusted { PER_ROLE } else { PER_APP };
        if held >= limit {
            return Err(busy("this app already has a running and a queued request"));
        }
        if !trusted && s.apps >= GLOBAL_APP_REQUESTS {
            return Err(busy("the local AI queue is full"));
        }
        *s.per_key.entry(key.to_owned()).or_default() += 1;
        if !trusted {
            s.apps += 1;
        }
        Ok(Ticket {
            quotas: self.clone(),
            key: key.to_owned(),
            trusted,
            bytes: 0,
            fds: 0,
        })
    }

    // Bound prompt churn and the number of retained terminal request objects,
    // including rapidly denied or cancelled requests.
    pub(crate) fn admit_chat(&self, key: &str) -> Result<(), Failure> {
        let now = Instant::now();
        let mut s = self.lock();
        while s.chat_starts.front().is_some_and(|(started, _)| {
            now.duration_since(*started) >= Duration::from_secs(60)
        }) {
            s.chat_starts.pop_front();
        }
        if s.chat_starts.len() >= 120
            || s.chat_starts.iter().filter(|(_, caller)| caller == key).count() >= 24
        {
            return Err(Failure::busy("chat request rate limit", 60_000));
        }
        s.chat_starts.push_back((now, key.to_owned()));
        Ok(())
    }

    /// Current totals (outstanding app requests, held bytes, held fds).
    pub fn totals(&self) -> (u32, u64, u32) {
        let s = self.lock();
        (s.apps, s.bytes, s.fds)
    }
}

/// One admitted request; releases everything when dropped.
#[derive(Debug)]
pub struct Ticket {
    quotas: Quotas,
    key: String,
    trusted: bool,
    bytes: u64,
    fds: u32,
}

impl Ticket {
    /// Charges held input. Trusted roles' input is charged too, but may use
    /// the whole budget even when apps filled it: Shell capacity is
    /// reserved, so only apps are refused at the ceiling.
    ///
    /// # Errors
    /// `Busy` when the global ceiling would be exceeded.
    pub fn hold(&mut self, bytes: u64, fds: u32) -> Result<(), Failure> {
        let mut s = self.quotas.lock();
        if !self.trusted && (s.bytes + bytes > HELD_BYTES || s.fds + fds > HELD_FDS) {
            return Err(busy("too much input is waiting"));
        }
        s.bytes += bytes;
        s.fds += fds;
        self.bytes += bytes;
        self.fds += fds;
        Ok(())
    }

    /// Releases held input (the request started running or ended).
    pub fn release_input(&mut self) {
        let mut s = self.quotas.lock();
        s.bytes = s.bytes.saturating_sub(self.bytes);
        s.fds = s.fds.saturating_sub(self.fds);
        self.bytes = 0;
        self.fds = 0;
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        self.release_input();
        let mut s = self.quotas.lock();
        if let Some(n) = s.per_key.get_mut(&self.key) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                s.per_key.remove(&self.key);
            }
        }
        if !self.trusted {
            s.apps = s.apps.saturating_sub(1);
        }
    }
}

/// A `Busy` failure for an unreachable inference service.
pub fn inference_unavailable() -> Failure {
    Failure {
        retry_after_ms: Some(2000),
        ..fail(
            ErrorName::Busy,
            "the local AI service is starting or unavailable",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_app_and_global_limits() {
        let q = Quotas::default();
        let a1 = q.admit("app:a", false).expect("1");
        let _a2 = q.admit("app:a", false).expect("2");
        assert_eq!(
            q.admit("app:a", false).expect_err("3").error,
            ErrorName::Busy,
            "per app"
        );
        drop(a1);
        let _a3 = q.admit("app:a", false).expect("after release");
        let mut others: Vec<_> = (0..6)
            .map(|i| q.admit(&format!("app:{i}"), false).expect("other"))
            .collect();
        assert_eq!(
            q.admit("app:x", false).expect_err("full").error,
            ErrorName::Busy,
            "global"
        );
        let _shell = q.admit("role:shell", true).expect("shell reserved");
        others.clear();
        assert_eq!(q.totals().0, 2, "released");
    }

    #[test]
    fn held_input_budget() {
        let q = Quotas::default();
        let mut a = q.admit("app:a", false).expect("a");
        a.hold(HELD_BYTES - 10, 1).expect("fits");
        let mut b = q.admit("app:b", false).expect("b");
        assert!(b.hold(11, 1).is_err(), "over");
        let mut s = q.admit("role:shell", true).expect("s");
        s.hold(1 << 20, 1).expect("shell reserved");
        a.release_input();
        b.hold(11, 1).expect("after release");
        drop((a, b, s));
        assert_eq!(q.totals(), (0, 0, 0), "all released");
    }
}
