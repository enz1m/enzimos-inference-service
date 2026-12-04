// SPDX-License-Identifier: MIT
//! cgroup v2 observations (headroom, events, PSI) and per-worker leaves.
//!
//! Everything takes a filesystem root so tests can build fake trees in a
//! temporary directory.
use std::{
    io::Write,
    path::{Path, PathBuf},
};

/// `max` or a byte count, in MiB; `None` means unlimited.
fn read_limit_mib(path: &Path) -> Option<Option<u64>> {
    let text = std::fs::read_to_string(path).ok()?;
    let text = text.trim();
    if text == "max" {
        return Some(None);
    }
    text.parse::<u64>().ok().map(|b| Some(b / (1024 * 1024)))
}

fn read_mib(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path)
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
        .map(|b| b / (1024 * 1024))
}

/// The unified-hierarchy path in `/proc/<pid>/cgroup` text (`0::/a/b`).
pub fn parse_proc_cgroup(text: &str) -> Option<String> {
    text.lines()
        .find_map(|l| l.strip_prefix("0::"))
        .filter(|p| p.starts_with('/') && !p.contains(".."))
        .map(str::to_owned)
}

/// One limited ancestor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Level {
    /// Path relative to the cgroup root, starting with `/`.
    pub path: String,
    /// min(memory.max, memory.high).
    pub limit_mib: u64,
    /// memory.current less inactive file cache.
    pub current_mib: u64,
}

/// The headroom of a cgroup and all its ancestors.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Headroom {
    /// Smallest `limit - current` over limited ancestors; `None` when none is limited.
    pub mib: Option<u64>,
    /// The levels that have a limit, leaf first.
    pub levels: Vec<Level>,
}

/// Walks from `path` up to (not including) the root.
///
/// The root cgroup has no `memory.max`. A level whose files are missing
/// (the controller not enabled there) contributes nothing.
pub fn headroom(root: &Path, path: &str) -> Headroom {
    let mut levels = Vec::new();
    let mut current = path.trim_end_matches('/').to_owned();
    while !current.is_empty() && current != "/" {
        let dir = root.join(current.trim_start_matches('/'));
        let max = read_limit_mib(&dir.join("memory.max")).flatten();
        let high = read_limit_mib(&dir.join("memory.high")).flatten();
        let limit = match (max, high) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        if let (Some(limit_mib), Some(charged)) = (limit, read_mib(&dir.join("memory.current"))) {
            // Model pages stay charged after exit, but inactive pages can be reclaimed before the limit.
            let reclaimable = std::fs::read_to_string(dir.join("memory.stat"))
                .map_or(0, |t| parse_events(&t, "inactive_file") / (1024 * 1024));
            levels.push(Level {
                path: current.clone(),
                limit_mib,
                current_mib: charged.saturating_sub(reclaimable),
            });
        }
        current = current
            .rsplit_once('/')
            .map_or_else(String::new, |(up, _)| up.to_owned());
    }
    Headroom {
        mib: levels
            .iter()
            .map(|l| l.limit_mib.saturating_sub(l.current_mib))
            .min(),
        levels,
    }
}

/// `some avg10` from `/proc/pressure/memory` (or a cgroup's `memory.pressure`).
pub fn parse_psi_some_avg10(text: &str) -> Option<f64> {
    let line = text.lines().find(|l| l.starts_with("some "))?;
    line.split_whitespace()
        .find_map(|f| f.strip_prefix("avg10="))?
        .parse()
        .ok()
}

/// A counter from `memory.events`.
pub fn parse_events(text: &str, key: &str) -> u64 {
    text.lines()
        .filter_map(|l| l.split_once(' '))
        .find(|(k, _)| *k == key)
        .and_then(|(_, v)| v.trim().parse().ok())
        .unwrap_or(0)
}

/// Where the system files are.
#[derive(Debug, Clone)]
pub struct Paths {
    /// `/sys/fs/cgroup`.
    pub cgroup_root: PathBuf,
    /// `/proc/self/cgroup`.
    pub proc_self_cgroup: PathBuf,
    /// `/proc/pressure/memory`.
    pub pressure: PathBuf,
    /// `/proc/meminfo`.
    pub meminfo: PathBuf,
}

impl Default for Paths {
    fn default() -> Self {
        Self {
            cgroup_root: "/sys/fs/cgroup".into(),
            proc_self_cgroup: "/proc/self/cgroup".into(),
            pressure: "/proc/pressure/memory".into(),
            meminfo: "/proc/meminfo".into(),
        }
    }
}

impl Paths {
    /// Our own cgroup path.
    pub fn own(&self) -> Option<String> {
        parse_proc_cgroup(&std::fs::read_to_string(&self.proc_self_cgroup).ok()?)
    }
    /// Host PSI `some avg10`.
    pub fn psi(&self) -> Option<f64> {
        parse_psi_some_avg10(&std::fs::read_to_string(&self.pressure).ok()?)
    }
    /// Host `MemAvailable` in MiB.
    pub fn mem_available_mib(&self) -> Option<u64> {
        super::memory_policy::parse_meminfo(&std::fs::read_to_string(&self.meminfo).ok()?)
            .map(|(_, a)| a)
    }
}

/// The service cgroup after delegation: we run in `<base>/supervisor` and
/// each worker in `<base>/workers/<lane>`.
#[derive(Debug, Clone)]
pub struct Delegated {
    root: PathBuf,
    /// The delegated service cgroup, relative to the root.
    pub base: String,
}

fn write(path: &Path, value: &str) -> std::io::Result<()> {
    std::fs::OpenOptions::new()
        .write(true)
        .open(path)?
        .write_all(value.as_bytes())
}

impl Delegated {
    /// Moves this process into `<own>/supervisor` and enables the memory
    /// controller for `workers/`. Returns `None` (logged) when the cgroup is
    /// not delegated to us, as in tests and development runs.
    ///
    /// Run before spawning any child: the "no internal processes" rule
    /// needs every process out of the service cgroup before its
    /// `subtree_control` can change.
    pub fn setup(paths: &Paths) -> Option<Self> {
        let own = paths.own()?;
        let (base, already) = match own.strip_suffix("/supervisor") {
            Some(base) => (base.to_owned(), true),
            None => (own, false),
        };
        let root = paths.cgroup_root.clone();
        let dir = root.join(base.trim_start_matches('/'));
        let result = (|| -> std::io::Result<()> {
            if !already {
                // Fails with EACCES unless Delegate=yes gave us the subtree.
                std::fs::create_dir_all(dir.join("supervisor"))?;
                write(
                    &dir.join("supervisor/cgroup.procs"),
                    &std::process::id().to_string(),
                )?;
            }
            write(&dir.join("cgroup.subtree_control"), "+memory")?;
            std::fs::create_dir_all(dir.join("workers"))?;
            write(&dir.join("workers/cgroup.subtree_control"), "+memory")?;
            Ok(())
        })();
        match result {
            Ok(()) => Some(Self { root, base }),
            Err(e) => {
                eprintln!(
                    "inference: per-worker cgroups unavailable ({e}); workers share the service cgroup"
                );
                None
            }
        }
    }

    /// Creates (or resets) `workers/<lane>` with `memory.max` and no swap.
    ///
    /// # Errors
    /// The leaf could not be created or configured.
    pub fn worker_leaf(&self, lane: &str, max_mib: u64) -> std::io::Result<Leaf> {
        let dir = self
            .root
            .join(self.base.trim_start_matches('/'))
            .join("workers")
            .join(lane);
        match std::fs::create_dir(&dir) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
        write(
            &dir.join("memory.max"),
            &(max_mib * 1024 * 1024).to_string(),
        )?;
        // Missing on kernels without swap accounting; not fatal.
        let _ = write(&dir.join("memory.swap.max"), "0");
        // Kill the whole worker (its threads and helpers) together.
        let _ = write(&dir.join("memory.oom.group"), "1");
        Ok(Leaf { dir })
    }

    /// The delegated service cgroup path, for headroom.
    pub fn base_dir(&self) -> PathBuf {
        self.root.join(self.base.trim_start_matches('/'))
    }
}

/// Joins the already opened cgroup with an async-signal-safe write.
#[allow(unsafe_code, reason = "Fork-child cgroup entry must precede exec.")]
pub(crate) fn join_child(procs: std::os::fd::RawFd) -> std::io::Result<()> {
    // SAFETY: the caller keeps the file descriptor open across fork.
    if unsafe { libc::write(procs, b"0".as_ptr().cast(), 1) } != 1 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// One worker leaf.
#[derive(Debug, Clone)]
pub struct Leaf {
    /// Absolute directory.
    pub dir: PathBuf,
}

impl Leaf {
    /// `cgroup.procs`, opened before fork so the child can join in `pre_exec`.
    ///
    /// # Errors
    /// The file could not be opened.
    pub fn procs(&self) -> std::io::Result<std::fs::File> {
        std::fs::OpenOptions::new()
            .write(true)
            .open(self.dir.join("cgroup.procs"))
    }
    /// `oom_kill` from `memory.events`.
    pub fn oom_kills(&self) -> u64 {
        std::fs::read_to_string(self.dir.join("memory.events"))
            .map_or(0, |t| parse_events(&t, "oom_kill"))
    }
    /// `memory.peak` in MiB.
    pub fn peak_mib(&self) -> Option<u64> {
        read_mib(&self.dir.join("memory.peak"))
    }
    /// `memory.current` in MiB.
    pub fn current_mib(&self) -> Option<u64> {
        read_mib(&self.dir.join("memory.current"))
    }
    /// Resets `memory.peak` (kernel 6.12+ accepts any write); ignored elsewhere.
    pub fn reset_peak(&self) {
        let _ = write(&self.dir.join("memory.peak"), "0");
    }
    /// Removes the leaf after its worker exited.
    pub fn remove(&self) {
        let _ = std::fs::remove_dir(&self.dir);
    }
}

/// Members of a cgroup (`cgroup.procs` not empty) and its `memory.current`.
pub fn unit_usage(root: &Path, path: &str) -> Option<(bool, u64)> {
    let dir = root.join(path.trim_start_matches('/'));
    let procs = std::fs::read_to_string(dir.join("cgroup.procs")).ok()?;
    Some((
        !procs.trim().is_empty(),
        read_mib(&dir.join("memory.current")).unwrap_or(0),
    ))
}

/// The parent of a cgroup path (`/a/b` → `/a`).
pub fn parent(path: &str) -> &str {
    match path.rsplit_once('/') {
        Some((up, _)) if !up.is_empty() => up,
        _ => "/",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;

    fn level(root: &Path, path: &str, max: Option<u64>, high: Option<u64>, current: u64) {
        let dir = root.join(path.trim_start_matches('/'));
        std::fs::create_dir_all(&dir).unwrap();
        let v = |x: Option<u64>| x.map_or_else(|| "max\n".into(), |m| format!("{}\n", m * MIB));
        std::fs::write(dir.join("memory.max"), v(max)).unwrap();
        std::fs::write(dir.join("memory.high"), v(high)).unwrap();
        std::fs::write(dir.join("memory.current"), format!("{}\n", current * MIB)).unwrap();
    }

    #[test]
    fn headroom_is_the_minimum_over_ancestors() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        let user = "/user.slice/user-1000.slice/user@1000.service";
        level(r, "/user.slice", None, None, 9000);
        level(r, "/user.slice/user-1000.slice", Some(12_000), None, 9000);
        level(r, user, None, None, 8000);
        level(r, &format!("{user}/app.slice"), None, None, 3000);
        let slice = format!("{user}/app.slice/enzimos-ai.slice");
        level(r, &slice, Some(2700), Some(2400), 2000);
        let service = format!("{slice}/enzimos-inference.service");
        level(r, &service, None, None, 1900);
        level(r, &format!("{service}/supervisor"), None, None, 10);
        let h = headroom(r, &format!("{service}/supervisor"));
        // The slice: min(2700, 2400) - 2000 = 400; the user slice: 12000 - 9000.
        assert_eq!(h.mib, Some(400));
        assert_eq!(h.levels.len(), 2);
        // Inactive page cache (model files of an exited worker) is reclaimable.
        let slice_dir = r.join(slice.trim_start_matches('/'));
        std::fs::write(
            slice_dir.join("memory.stat"),
            format!("anon 1\ninactive_file {}\nactive_file 5\n", 300 * MIB),
        )
        .unwrap();
        assert_eq!(headroom(r, &service).mib, Some(700));
        std::fs::remove_file(slice_dir.join("memory.stat")).unwrap();
        // The user slice becomes the tightest once it is nearly full.
        level(r, "/user.slice/user-1000.slice", Some(12_000), None, 11_900);
        assert_eq!(headroom(r, &service).mib, Some(100));
        // Unlimited everywhere: no bound from cgroups.
        let free = tempfile::tempdir().unwrap();
        level(free.path(), "/a", None, None, 5);
        assert_eq!(headroom(free.path(), "/a/b").mib, None);
    }

    #[test]
    fn current_above_limit_is_zero_headroom() {
        let dir = tempfile::tempdir().unwrap();
        level(dir.path(), "/s", Some(100), None, 150);
        assert_eq!(headroom(dir.path(), "/s").mib, Some(0));
    }

    #[test]
    fn psi_and_events() {
        let psi = "some avg10=12.50 avg60=3.00 avg300=0.50 total=1234\nfull avg10=1.00 avg60=0.00 avg300=0.00 total=5\n";
        assert_eq!(parse_psi_some_avg10(psi), Some(12.5));
        assert_eq!(parse_psi_some_avg10("garbage"), None);
        let events = "low 0\nhigh 4\nmax 2\noom 1\noom_kill 1\noom_group_kill 0\n";
        assert_eq!(parse_events(events, "oom_kill"), 1);
        assert_eq!(parse_events(events, "oom_group_kill"), 0);
        assert_eq!(parse_events(events, "missing"), 0);
        assert_eq!(
            parse_proc_cgroup("0::/user.slice/x.service\n").as_deref(),
            Some("/user.slice/x.service")
        );
        assert_eq!(parse_proc_cgroup("1:name=systemd:/\n"), None);
        assert_eq!(parent("/a/b/c"), "/a/b");
        assert_eq!(parent("/a"), "/");
    }

    #[test]
    fn delegation_builds_leaves_or_falls_back() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path().join("cg");
        let base = "/user.slice/enzimos-inference.service";
        std::fs::create_dir_all(r.join(base.trim_start_matches('/'))).unwrap();
        let svc = r.join(base.trim_start_matches('/'));
        std::fs::write(svc.join("cgroup.subtree_control"), "").unwrap();
        let proc_cgroup = dir.path().join("proc-cgroup");
        std::fs::write(&proc_cgroup, format!("0::{base}\n")).unwrap();
        let paths = Paths {
            cgroup_root: r,
            proc_self_cgroup: proc_cgroup.clone(),
            ..Paths::default()
        };
        // Plain directories lack the kernel-created cgroup.procs file.
        assert!(Delegated::setup(&paths).is_none());
        std::fs::write(svc.join("supervisor/cgroup.procs"), "").unwrap();
        std::fs::create_dir_all(svc.join("workers")).unwrap();
        std::fs::write(svc.join("workers/cgroup.subtree_control"), "").unwrap();
        let d = Delegated::setup(&paths).expect("delegated");
        assert_eq!(d.base, base);
        assert_eq!(
            std::fs::read_to_string(svc.join("supervisor/cgroup.procs")).unwrap(),
            std::process::id().to_string()
        );
        assert_eq!(
            std::fs::read_to_string(svc.join("cgroup.subtree_control")).unwrap(),
            "+memory"
        );
        let leaf_dir = svc.join("workers/ocr");
        std::fs::create_dir_all(&leaf_dir).unwrap();
        for f in ["memory.max", "memory.swap.max", "memory.oom.group"] {
            std::fs::write(leaf_dir.join(f), "").unwrap();
        }
        let leaf = d.worker_leaf("ocr", 300).unwrap();
        assert_eq!(
            std::fs::read_to_string(leaf_dir.join("memory.max")).unwrap(),
            (300 * MIB).to_string()
        );
        assert_eq!(
            std::fs::read_to_string(leaf_dir.join("memory.swap.max")).unwrap(),
            "0"
        );
        std::fs::write(leaf_dir.join("memory.events"), "oom 2\noom_kill 1\n").unwrap();
        assert_eq!(leaf.oom_kills(), 1);
        // Already in the supervisor leaf (a restart in place).
        std::fs::write(&proc_cgroup, format!("0::{base}/supervisor\n")).unwrap();
        assert_eq!(Delegated::setup(&paths).expect("again").base, base);
    }
}
