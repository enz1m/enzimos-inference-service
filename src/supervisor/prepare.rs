// SPDX-License-Identifier: MIT
//! Reads the shared Assistant prompt ahead of the first question, on an idle
//! computer with mains power. A prompt gets a few tries, well apart.
use super::*;
use std::sync::atomic::Ordering;

const QUIET_FOR: Duration = Duration::from_secs(2);
const WATCH: Duration = Duration::from_secs(1);
const WAIT_FOR_IDLE: Duration = Duration::from_secs(45);
const QUIET_CORES: f64 = 0.4;
const DEADLINE: Duration = Duration::from_secs(300);

enum End {
    Finished,
    /// Someone asked for the engine; a loaded worker goes on with their request.
    Wanted,
    Stopped,
}

/// False while any battery supplies the computer. One without a battery has mains power.
fn on_mains(supplies: &Path) -> bool {
    let read = |path: PathBuf| std::fs::read_to_string(path).unwrap_or_default();
    let mut battery = false;
    for supply in std::fs::read_dir(supplies).into_iter().flatten().flatten() {
        let path = supply.path();
        match read(path.join("type")).trim() {
            "Mains" | "USB" if read(path.join("online")).trim() == "1" => return true,
            // Mice and headsets report their own battery with the scope "Device".
            "Battery" => battery |= read(path.join("scope")).trim() != "Device",
            _ => {}
        }
    }
    !battery
}

/// Processor time in clock ticks before the worker starts.
struct Ticks {
    all: u64,
    busy: u64,
    cores: usize,
}

impl Ticks {
    fn read() -> Option<Self> {
        let stat = std::fs::read_to_string("/proc/stat").ok()?;
        // Guest time is already part of user time.
        let times: Vec<u64> = stat
            .lines()
            .next()?
            .split_whitespace()
            .skip(1)
            .take(8)
            .map(str::parse)
            .collect::<Result<_, _>>()
            .ok()?;
        // This service may use fewer processors than the computer has.
        let cores = stat
            .lines()
            .skip(1)
            .take_while(|line| line.starts_with("cpu"))
            .count();
        let all = times.iter().sum::<u64>();
        // Idle and waiting for a disk.
        let idle = times.get(3)? + times.get(4)?;
        Some(Self {
            all,
            busy: all - idle,
            cores,
        })
    }

    /// Cores used by other programs since `before`.
    fn other_cores(&self, before: &Self) -> f64 {
        let passed = self.all.saturating_sub(before.all).max(1) as f64;
        let other = self.busy.saturating_sub(before.busy);
        other as f64 / passed * self.cores as f64
    }
}

/// Left behind when the person turns the Assistant off for this session.
fn assistant_stopped() -> bool {
    std::env::var_os("XDG_RUNTIME_DIR")
        .is_some_and(|dir| Path::new(&dir).join("enzimos-agent-harness.stopped").exists())
}

impl Supervisor {
    fn may_prepare(&self) -> bool {
        openvino::local_ai_enabled()
            && !assistant_stopped()
            && on_mains(Path::new("/sys/class/power_supply"))
            && available_memory_mib().is_some_and(|mib| mib >= IDLE_MEMORY_RESERVE_MIB)
            && !self
                .idle_policy
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .upgrade()
                .is_some_and(|scheduler| scheduler.chat_qualification_under_pressure())
    }

    fn jobs(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
    }

    /// Resolves once the computer is needed for something else.
    async fn needed_elsewhere(&self) {
        loop {
            tokio::time::sleep(WATCH).await;
            if !self.may_prepare() {
                return;
            }
        }
    }

    async fn wait_for_idle(&self) -> bool {
        let Some(mut before) = Ticks::read() else {
            return false;
        };
        while self.may_prepare() && self.jobs() == 0 {
            tokio::time::sleep(QUIET_FOR).await;
            let Some(now) = Ticks::read() else {
                return false;
            };
            if now.other_cores(&before) <= QUIET_CORES {
                return self.may_prepare();
            }
            before = now;
        }
        false
    }

    /// Lets an engine at work on a preparation go to the request that needs it.
    pub(super) async fn take_over_preparation(
        &self,
    ) -> Option<tokio::sync::RwLockWriteGuard<'_, Engine>> {
        if !self.preparing.load(Ordering::Acquire) {
            return None;
        }
        self.openvino_preempt.notify_waiters();
        Some(self.engine.write().await)
    }

    pub(super) async fn prepare(&self, model: &str, prefix: &Value, config: &Value) -> bool {
        let Some(change) = prefix::Change::of(config, model, self.uid) else {
            return false;
        };
        let change = change.for_prefix(prefix);
        // Wait before taking the engine or spending a try. Once started, the
        // worker yields CPU time at nice 15 without losing its prefill.
        if !change.may_start()
            || !tokio::time::timeout(WAIT_FOR_IDLE, self.wait_for_idle())
                .await
                .unwrap_or(false)
        {
            return false;
        }
        let wanted = self.openvino_preempt.notified();
        tokio::pin!(wanted);
        wanted.as_mut().enable();
        let Ok(mut engine) = self.engine.try_write() else {
            return false;
        };
        // A resident worker belongs to someone's chat.
        if engine.child.is_some()
            || !available_memory_mib().is_some_and(|available| {
                available >= policy::memory_mib(config) + IDLE_MEMORY_RESERVE_MIB
            })
        {
            return false;
        }
        let Ok(_job) = self.admit_background() else {
            return false;
        };
        // Counted first, so work that is cut short uses up a try.
        if self.jobs() > 1 || !change.may_start() || change.start().is_none() {
            return false;
        }
        let _preparing = Preparing::new(&self.preparing);
        // The caller may disconnect at any point.
        let mut abort = Abort {
            supervisor: self,
            armed: true,
        };
        let work = async {
            if self.start(&mut engine, model).await.is_err() {
                return false;
            }
            if engine.snapshot.is_none() {
                // This worker cannot save a prompt, so trying again is no use.
                let _ = change.done();
                return false;
            }
            engine.cache_key = Some(CacheKey {
                session: None,
                prefix: Some(prefix.clone()),
            });
            engine.seed(&self.engine_socket(), prefix, true).await
        };
        let mut ready = false;
        let end = tokio::select! {
            biased;
            () = wanted => End::Wanted,
            () = self.needed_elsewhere() => End::Stopped,
            result = tokio::time::timeout(DEADLINE, work) => {
                ready = result.unwrap_or(false);
                End::Finished
            }
        };
        let loaded = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .loaded
            .is_some();
        if matches!(end, End::Wanted) && loaded {
            engine.preloaded = true;
        } else {
            if matches!(end, End::Stopped) {
                // Nothing is worth saving, and a polite stop waits for the current step.
                self.kill_worker();
            }
            self.stop(&mut engine).await;
        }
        abort.armed = false;
        ready
    }
}

struct Preparing<'a>(&'a std::sync::atomic::AtomicBool);

impl<'a> Preparing<'a> {
    fn new(flag: &'a std::sync::atomic::AtomicBool) -> Self {
        flag.store(true, Ordering::Release);
        Self(flag)
    }
}

impl Drop for Preparing<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_battery_in_use_is_never_mains_power() {
        let dir = tempfile::tempdir().unwrap();
        let supply = |name: &str, entries: &[(&str, &str)]| {
            std::fs::create_dir_all(dir.path().join(name)).unwrap();
            for (file, text) in entries {
                std::fs::write(dir.path().join(name).join(file), format!("{text}\n")).unwrap();
            }
        };
        assert!(on_mains(dir.path()));
        supply("mouse", &[("type", "Battery"), ("scope", "Device")]);
        assert!(on_mains(dir.path()));
        supply("BAT0", &[("type", "Battery")]);
        supply("AC", &[("type", "Mains"), ("online", "0")]);
        assert!(!on_mains(dir.path()));
        supply("AC", &[("online", "1")]);
        assert!(on_mains(dir.path()));
    }
}
