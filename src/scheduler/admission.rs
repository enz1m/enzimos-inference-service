// SPDX-License-Identifier: MIT
//! Pure admission and eviction decisions. The scheduler gathers a
//! [`Snapshot`] and the lane table, asks [`decide`], and acts: evict one
//! lane and ask again, admit, or refuse with `Busy`.
use std::time::{Duration, Instant};

/// Host `MemAvailable` that must remain after admission.
pub const HOST_RESERVE_MIB: u64 = 768;
/// PSI `some avg10` above which nothing new is admitted.
pub const PSI_ADMIT_MAX: f64 = 10.0;
/// Once eviction starts, free this much beyond the need, so the next
/// request does not immediately evict again.
pub const HYSTERESIS_MIB: u64 = 64;
/// Default cooldown: a lane loaded less than this long ago is not evicted
/// to admit another lane (pressure still evicts it).
pub const LOAD_COOLDOWN: Duration = Duration::from_secs(10);

/// Measurements taken just before the decision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Snapshot {
    /// Smallest cgroup headroom over our ancestors; `None` = unlimited.
    pub cgroup_headroom_mib: Option<u64>,
    /// Host `MemAvailable`; `None` when unreadable.
    pub host_available_mib: Option<u64>,
    /// Host PSI `some avg10`; `None` when unreadable.
    pub psi_some_avg10: Option<f64>,
    /// Expected further growth of every running or loading job, plus the
    /// chat engine and the dictation reservation.
    pub reserved_mib: u64,
}

impl Snapshot {
    /// Memory a new job may still use.
    pub fn available_mib(&self) -> u64 {
        let cgroup = self
            .cgroup_headroom_mib
            .map_or(u64::MAX, |h| h.saturating_sub(self.reserved_mib));
        let host = self.host_available_mib.map_or(u64::MAX, |a| {
            a.saturating_sub(HOST_RESERVE_MIB)
                .saturating_sub(self.reserved_mib)
        });
        cgroup.min(host)
    }
    /// PSI says the host is already struggling.
    pub fn under_pressure(&self) -> bool {
        self.psi_some_avg10.is_some_and(|p| p > PSI_ADMIT_MAX)
    }
}

/// A resident lane the decision may evict.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// Lane id.
    pub lane: String,
    /// Memory its exit frees (its leaf's `memory.current`, or RSS).
    pub resident_mib: u64,
    /// Last job end.
    pub last_used: Instant,
    /// When it finished loading.
    pub loaded_at: Instant,
    /// Advisory keep-warm deadline.
    pub keep_warm_until: Option<Instant>,
}

/// What to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    /// Run it.
    Admit,
    /// Unload this idle lane, re-measure and decide again.
    Evict(String),
    /// Refuse with `Busy`.
    Busy {
        /// Hint for the caller.
        retry_after_ms: u32,
        /// Diagnostic (`memory-headroom`, `memory-pressure`, `host-memory`).
        reason: &'static str,
    },
}

/// Idle lanes in eviction order: lanes without a live keep-warm first,
/// then least recently used. Lanes inside the load `cooldown` are skipped
/// unless `pressure`.
pub fn eviction_order(
    candidates: &[Candidate],
    now: Instant,
    pressure: bool,
    cooldown: Duration,
) -> Vec<&Candidate> {
    let mut order = candidates
        .iter()
        .filter(|c| pressure || now.saturating_duration_since(c.loaded_at) >= cooldown)
        .collect::<Vec<_>>();
    order.sort_by_key(|c| (c.keep_warm_until.is_some_and(|t| t > now), c.last_used));
    order
}

/// Decides one step.
///
/// `need_mib` is the new job's expected peak growth (its lane's full
/// expected peak when the lane is cold). `evicting` is true once this
/// admission already evicted a lane; it raises the target by
/// [`HYSTERESIS_MIB`] so eviction frees a little more than just enough.
/// `running_jobs` shapes the retry hint: memory comes back when they end.
pub fn decide(
    snapshot: &Snapshot,
    need_mib: u64,
    candidates: &[Candidate],
    now: Instant,
    evicting: bool,
    running_jobs: usize,
    cooldown: Duration,
) -> Decision {
    let pressure = snapshot.under_pressure();
    let order = eviction_order(candidates, now, pressure, cooldown);
    if pressure {
        // Shed idle models first; never start new work under pressure.
        return match order.first() {
            Some(c) => Decision::Evict(c.lane.clone()),
            None => Decision::Busy {
                retry_after_ms: 2000,
                reason: "memory-pressure",
            },
        };
    }
    let available = snapshot.available_mib();
    let target = if evicting {
        need_mib.saturating_add(HYSTERESIS_MIB)
    } else {
        need_mib
    };
    if available >= target {
        return Decision::Admit;
    }
    if let Some(c) = order.first() {
        return Decision::Evict(c.lane.clone());
    }
    if available >= need_mib {
        return Decision::Admit;
    }
    let host_short = snapshot.host_available_mib.is_some_and(|a| {
        a.saturating_sub(HOST_RESERVE_MIB)
            .saturating_sub(snapshot.reserved_mib)
            < need_mib
    });
    // Lanes still cooling down free up within the cooldown.
    let cooling = candidates
        .iter()
        .map(|c| cooldown.saturating_sub(now.saturating_duration_since(c.loaded_at)))
        .filter(|d| !d.is_zero())
        .min();
    let retry_after_ms = match (cooling, running_jobs) {
        (Some(d), _) => d.as_millis().clamp(500, 10_000) as u32,
        (None, 0) => 5000,
        (None, _) => 1000,
    };
    Decision::Busy {
        retry_after_ms,
        reason: if host_short {
            "host-memory"
        } else {
            "memory-headroom"
        },
    }
}

/// Whether the pressure monitor should shed idle lanes now, before the
/// kernel, systemd-oomd or earlyoom act. Reservations count: when the chat
/// engine starts loading, idle lanes make room for it within a second.
pub fn should_shed(snapshot: &Snapshot) -> bool {
    snapshot.under_pressure()
        || snapshot.host_available_mib.is_some_and(|a| {
            a.saturating_sub(snapshot.reserved_mib) < HOST_RESERVE_MIB + SHED_MARGIN_MIB
        })
        || snapshot
            .cgroup_headroom_mib
            .is_some_and(|h| h.saturating_sub(snapshot.reserved_mib) < SHED_HEADROOM_MIB)
}

/// Host margin above the admission reserve at which idle lanes are shed.
pub const SHED_MARGIN_MIB: u64 = 256;
/// Cgroup headroom below which idle lanes are shed (MemoryHigh throttling
/// starts at zero).
pub const SHED_HEADROOM_MIB: u64 = 64;

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(headroom: Option<u64>, host: Option<u64>, psi: f64, reserved: u64) -> Snapshot {
        Snapshot {
            cgroup_headroom_mib: headroom,
            host_available_mib: host,
            psi_some_avg10: Some(psi),
            reserved_mib: reserved,
        }
    }

    fn lane(name: &str, now: Instant, idle_s: u64, loaded_s: u64, warm: bool) -> Candidate {
        Candidate {
            lane: name.into(),
            resident_mib: 100,
            last_used: now - Duration::from_secs(idle_s),
            loaded_at: now - Duration::from_secs(loaded_s),
            keep_warm_until: warm.then(|| now + Duration::from_secs(30)),
        }
    }

    #[test]
    fn admits_within_headroom_and_counts_reservations() {
        let now = Instant::now();
        let s = snap(Some(1000), Some(6000), 0.0, 300);
        assert_eq!(s.available_mib(), 700);
        assert_eq!(
            decide(&s, 700, &[], now, false, 0, LOAD_COOLDOWN),
            Decision::Admit
        );
        assert!(matches!(
            decide(&s, 701, &[], now, false, 1, LOAD_COOLDOWN),
            Decision::Busy {
                retry_after_ms: 1000,
                reason: "memory-headroom"
            }
        ));
        // Unlimited cgroups: the host reserve decides.
        let s = snap(None, Some(1000), 0.0, 0);
        assert_eq!(s.available_mib(), 232);
        assert!(matches!(
            decide(&s, 300, &[], now, false, 0, LOAD_COOLDOWN),
            Decision::Busy {
                reason: "host-memory",
                retry_after_ms: 5000
            }
        ));
        // Unreadable host and cgroup: nothing to refuse on.
        let s = Snapshot {
            cgroup_headroom_mib: None,
            host_available_mib: None,
            psi_some_avg10: None,
            reserved_mib: 0,
        };
        assert_eq!(
            decide(&s, 10_000, &[], now, false, 0, LOAD_COOLDOWN),
            Decision::Admit
        );
    }

    #[test]
    fn evicts_lru_then_keep_warm_and_respects_cooldown() {
        let now = Instant::now();
        let lanes = [
            lane("warm-old", now, 100, 200, true),
            lane("recent", now, 5, 200, false),
            lane("old", now, 50, 200, false),
            lane("just-loaded", now, 200, 2, false),
        ];
        let s = snap(Some(100), Some(8000), 0.0, 0);
        assert_eq!(
            decide(&s, 200, &lanes, now, false, 0, LOAD_COOLDOWN),
            Decision::Evict("old".into())
        );
        let order = eviction_order(&lanes, now, false, LOAD_COOLDOWN)
            .iter()
            .map(|c| c.lane.as_str())
            .collect::<Vec<_>>();
        assert_eq!(order, ["old", "recent", "warm-old"]);
        // Only a cooling lane left: Busy until its cooldown ends.
        let cooling = [lane("just-loaded", now, 200, 2, false)];
        assert!(matches!(
            decide(&s, 200, &cooling, now, false, 0, LOAD_COOLDOWN),
            Decision::Busy {
                retry_after_ms: 8000,
                ..
            }
        ));
        // Under pressure the cooldown does not protect it.
        let p = snap(Some(5000), Some(8000), 25.0, 0);
        assert_eq!(
            decide(&p, 1, &cooling, now, false, 0, LOAD_COOLDOWN),
            Decision::Evict("just-loaded".into())
        );
        assert!(matches!(
            decide(&p, 1, &[], now, false, 0, LOAD_COOLDOWN),
            Decision::Busy {
                reason: "memory-pressure",
                ..
            }
        ));
    }

    #[test]
    fn hysteresis_frees_a_margin_once_evicting() {
        let now = Instant::now();
        let lanes = [lane("a", now, 50, 200, false)];
        // 230 available, need 200: enough before eviction started...
        let s = snap(Some(230), Some(8000), 0.0, 0);
        assert_eq!(
            decide(&s, 200, &lanes, now, false, 0, LOAD_COOLDOWN),
            Decision::Admit
        );
        // ...but once evicting, aim for 264 while candidates remain.
        assert_eq!(
            decide(&s, 200, &lanes, now, true, 0, LOAD_COOLDOWN),
            Decision::Evict("a".into())
        );
        // Nothing left to evict: the bare need suffices.
        assert_eq!(
            decide(&s, 200, &[], now, true, 0, LOAD_COOLDOWN),
            Decision::Admit
        );
    }

    #[test]
    fn shedding_thresholds() {
        assert!(!should_shed(&snap(Some(500), Some(4000), 1.0, 0)));
        assert!(should_shed(&snap(Some(500), Some(4000), 11.0, 0)));
        assert!(should_shed(&snap(Some(500), Some(1000), 1.0, 0)));
        assert!(should_shed(&snap(Some(10), Some(4000), 1.0, 0)));
        // A chat engine loading into the slice reserves its budget.
        assert!(should_shed(&snap(Some(1500), Some(8000), 1.0, 1900)));
    }
}
