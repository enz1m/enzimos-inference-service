// SPDX-License-Identifier: MIT
//! Confinement applied by every enzimOS AI worker before it parses any
//! untrusted input.
//!
//! A worker opens everything it needs first (the runtime library, model
//! descriptors, its IPC socket), then calls [`confine`] while it is still
//! single-threaded. After that the process:
//!
//! * cannot gain privileges (`PR_SET_NO_NEW_PRIVS`) or be dumped;
//! * has resource limits: no core files, few descriptors, bounded file and
//!   address-space sizes;
//! * under Landlock, may only read beneath [`Policy::read_paths`] and write
//!   nowhere; TCP bind/connect is refused (ABI v4), and on ABI v6 kernels it
//!   can neither signal processes outside its domain nor reach abstract
//!   Unix sockets;
//! * under seccomp, may only make the system calls in [`allowed_syscalls`]:
//!   no `socket`, `execve`, `ptrace`, `mount`, `bpf`, `perf_event_open`,
//!   `keyctl`, `userfaultfd` or new processes. Threads are allowed
//!   (`clone` with `CLONE_THREAD`), executable mappings are not, and signals
//!   go only to this process.
//!
//! Denied calls fail with `EPERM` (`ENOSYS` for `clone3`, so glibc falls back
//! to the filtered `clone`), so a runtime that probes an optional feature
//! keeps working instead of being killed.

use landlock::{
    ABI, Access, AccessFs, AccessNet, CompatLevel, Compatible, LandlockStatus, Ruleset,
    RulesetAttr, RulesetCreatedAttr, RulesetStatus, Scope, path_beneath_rules,
};
use seccompiler::{
    BpfProgram, SeccompAction, SeccompCmpArgLen, SeccompCmpOp, SeccompCondition, SeccompFilter,
    SeccompRule,
};
use std::{collections::BTreeMap, path::PathBuf};

/// What a confined worker may still do.
#[derive(Debug, Clone)]
pub struct Policy {
    /// Directories or files the worker may read after confinement. Missing
    /// paths are skipped. Empty means no filesystem access at all.
    pub read_paths: Vec<PathBuf>,
    /// `RLIMIT_NOFILE`.
    pub max_open_files: u64,
    /// `RLIMIT_FSIZE`: bounds every memfd the worker writes results into.
    pub max_file_bytes: u64,
    /// `RLIMIT_AS`, when set. ONNX Runtime reserves address space for its
    /// arenas and thread stacks, so this is calibrated per host.
    pub address_space_bytes: Option<u64>,
    /// Refuse to run when Landlock is not fully enforced (unsupported kernel
    /// or ABI below 4).
    pub require_landlock: bool,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            read_paths: Vec::new(),
            max_open_files: 64,
            max_file_bytes: 256 << 20,
            address_space_bytes: None,
            require_landlock: true,
        }
    }
}

/// What was enforced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    /// Landlock filesystem + network rules.
    pub landlock: Enforcement,
    /// Highest Landlock ABI the kernel offers (0 when unsupported).
    pub landlock_abi: i32,
    /// Landlock scopes (signals, abstract sockets), ABI 6.
    pub scoped: bool,
}

/// Landlock enforcement level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Enforcement {
    /// Everything requested is enforced.
    Full,
    /// Some rights could not be restricted on this kernel.
    Partial,
    /// Landlock is unavailable.
    None,
}

/// Why confinement failed. The worker must exit.
#[derive(Debug)]
pub enum Error {
    /// More than one thread was running; restrictions would not cover them.
    Threads(usize),
    /// A prctl or rlimit call failed.
    Process(String),
    /// Landlock setup failed or was not fully enforced while required.
    Landlock(String),
    /// The seccomp filter could not be built or installed.
    Seccomp(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Threads(n) => write!(f, "{n} threads running before confinement"),
            Self::Process(m) => write!(f, "process limits: {m}"),
            Self::Landlock(m) => write!(f, "landlock: {m}"),
            Self::Seccomp(m) => write!(f, "seccomp: {m}"),
        }
    }
}
impl std::error::Error for Error {}

/// Counts this process's threads.
///
/// # Errors
/// `/proc/self/task` is unreadable.
pub fn thread_count() -> std::io::Result<usize> {
    Ok(std::fs::read_dir("/proc/self/task")?.count())
}

/// Confines the calling process. Call it once, single-threaded, after every
/// file the worker needs is open and before reading untrusted input.
///
/// # Errors
/// Any step failed; the process may be partially confined and must exit.
pub fn confine(policy: &Policy) -> Result<Report, Error> {
    let threads = thread_count().map_err(|e| Error::Process(e.to_string()))?;
    if threads != 1 {
        return Err(Error::Threads(threads));
    }
    process_limits(policy)?;
    let report = landlock(policy)?;
    seccomp()?;
    Ok(report)
}

fn process_limits(policy: &Policy) -> Result<(), Error> {
    use rustix::process::{Resource, Rlimit, setrlimit};
    let err = |what: &str, e: rustix::io::Errno| Error::Process(format!("{what}: {e}"));
    rustix::thread::set_no_new_privs(true).map_err(|e| err("no_new_privs", e))?;
    rustix::process::set_dumpable_behavior(rustix::process::DumpableBehavior::NotDumpable)
        .map_err(|e| err("dumpable", e))?;
    let limit = |resource, value: u64| {
        setrlimit(
            resource,
            Rlimit {
                current: Some(value),
                maximum: Some(value),
            },
        )
    };
    limit(Resource::Core, 0).map_err(|e| err("RLIMIT_CORE", e))?;
    limit(Resource::Nofile, policy.max_open_files).map_err(|e| err("RLIMIT_NOFILE", e))?;
    limit(Resource::Fsize, policy.max_file_bytes).map_err(|e| err("RLIMIT_FSIZE", e))?;
    limit(Resource::Memlock, 0).map_err(|e| err("RLIMIT_MEMLOCK", e))?;
    if let Some(bytes) = policy.address_space_bytes {
        limit(Resource::As, bytes).map_err(|e| err("RLIMIT_AS", e))?;
    }
    Ok(())
}

fn landlock(policy: &Policy) -> Result<Report, Error> {
    let err = |e: landlock::RulesetError| Error::Landlock(e.to_string());
    // The newest ABI this code was written and tested against. Rights a
    // kernel lacks are dropped (best effort) and reported below.
    let abi = ABI::V6;
    let status = Ruleset::default()
        .set_compatibility(CompatLevel::BestEffort)
        .handle_access(AccessFs::from_all(abi))
        .map_err(err)?
        .handle_access(AccessNet::from_all(abi))
        .map_err(err)?
        .scope(Scope::from_all(abi))
        .map_err(err)?
        .create()
        .map_err(err)?
        .add_rules(path_beneath_rules(
            &policy.read_paths,
            AccessFs::from_read(abi),
        ))
        .map_err(err)?
        .restrict_self()
        .map_err(err)?;
    let kernel_abi = match status.landlock {
        LandlockStatus::Available {
            effective_abi,
            kernel_abi,
        } => kernel_abi.unwrap_or(effective_abi as i32),
        LandlockStatus::NotEnabled | LandlockStatus::NotImplemented => 0,
    };
    let landlock = match status.ruleset {
        RulesetStatus::FullyEnforced => Enforcement::Full,
        RulesetStatus::PartiallyEnforced => Enforcement::Partial,
        RulesetStatus::NotEnforced => Enforcement::None,
    };
    // ABI 4 completes the filesystem rights this worker cares about
    // (truncate arrived in 3) and adds TCP; older kernels are refused.
    if policy.require_landlock && (landlock == Enforcement::None || kernel_abi < 4) {
        return Err(Error::Landlock(format!(
            "not enforced (kernel ABI {kernel_abi}, need 4)"
        )));
    }
    Ok(Report {
        landlock,
        landlock_abi: kernel_abi,
        scoped: kernel_abi >= 6,
    })
}

/// The system calls a confined worker may make, without argument filters.
/// `clone`, `mmap`, `mprotect`, `prctl`, `kill` and `tgkill` are allowed
/// separately with argument checks.
pub fn allowed_syscalls() -> Vec<i64> {
    let mut calls = vec![
        // I/O on descriptors the worker already holds.
        libc::SYS_read,
        libc::SYS_write,
        libc::SYS_readv,
        libc::SYS_writev,
        libc::SYS_pread64,
        libc::SYS_pwrite64,
        libc::SYS_lseek,
        libc::SYS_close,
        libc::SYS_fstat,
        libc::SYS_newfstatat,
        libc::SYS_statx,
        libc::SYS_fcntl,
        libc::SYS_ftruncate,
        libc::SYS_fallocate,
        libc::SYS_dup,
        libc::SYS_dup3,
        libc::SYS_ppoll,
        libc::SYS_sendmsg,
        libc::SYS_recvmsg,
        libc::SYS_sendto,
        libc::SYS_recvfrom,
        libc::SYS_shutdown,
        libc::SYS_memfd_create,
        // Path lookups; Landlock decides what they reach.
        libc::SYS_openat,
        libc::SYS_faccessat,
        libc::SYS_faccessat2,
        libc::SYS_readlinkat,
        libc::SYS_getdents64,
        libc::SYS_getcwd,
        // Memory.
        libc::SYS_munmap,
        libc::SYS_mremap,
        libc::SYS_madvise,
        libc::SYS_brk,
        libc::SYS_membarrier,
        // Threads and scheduling.
        libc::SYS_futex,
        libc::SYS_set_robust_list,
        libc::SYS_get_robust_list,
        libc::SYS_rseq,
        libc::SYS_set_tid_address,
        libc::SYS_sched_yield,
        libc::SYS_sched_getaffinity,
        libc::SYS_sched_getparam,
        libc::SYS_sched_getscheduler,
        libc::SYS_getpriority,
        libc::SYS_exit,
        libc::SYS_exit_group,
        libc::SYS_restart_syscall,
        // Signals (delivery is filtered separately).
        libc::SYS_rt_sigaction,
        libc::SYS_rt_sigprocmask,
        libc::SYS_rt_sigreturn,
        libc::SYS_sigaltstack,
        // Identity, time, randomness, limits.
        libc::SYS_getpid,
        libc::SYS_gettid,
        libc::SYS_getppid,
        libc::SYS_getuid,
        libc::SYS_geteuid,
        libc::SYS_getgid,
        libc::SYS_getegid,
        libc::SYS_uname,
        libc::SYS_sysinfo,
        libc::SYS_getrusage,
        libc::SYS_prlimit64,
        libc::SYS_clock_gettime,
        libc::SYS_clock_getres,
        libc::SYS_clock_nanosleep,
        libc::SYS_nanosleep,
        libc::SYS_gettimeofday,
        libc::SYS_getrandom,
    ];
    #[cfg(target_arch = "x86_64")]
    calls.extend([
        libc::SYS_open,
        libc::SYS_stat,
        libc::SYS_lstat,
        libc::SYS_access,
        libc::SYS_readlink,
        libc::SYS_poll,
        libc::SYS_dup2,
        libc::SYS_getrlimit,
        libc::SYS_arch_prctl,
        libc::SYS_time,
    ]);
    calls
}

fn cond(arg: u8, op: SeccompCmpOp, value: u64) -> Result<SeccompCondition, Error> {
    SeccompCondition::new(arg, SeccompCmpArgLen::Qword, op, value)
        .map_err(|e| Error::Seccomp(e.to_string()))
}

fn dword(arg: u8, op: SeccompCmpOp, value: u64) -> Result<SeccompCondition, Error> {
    SeccompCondition::new(arg, SeccompCmpArgLen::Dword, op, value)
        .map_err(|e| Error::Seccomp(e.to_string()))
}

fn rule(conditions: Vec<SeccompCondition>) -> Result<SeccompRule, Error> {
    SeccompRule::new(conditions).map_err(|e| Error::Seccomp(e.to_string()))
}

fn arch() -> Result<seccompiler::TargetArch, Error> {
    std::env::consts::ARCH
        .try_into()
        .map_err(|e: seccompiler::BackendError| Error::Seccomp(e.to_string()))
}

/// Builds the allowlist filter. Public for tests and for workers that want
/// to inspect it.
///
/// # Errors
/// The filter could not be compiled for this architecture.
pub fn filter() -> Result<BpfProgram, Error> {
    let mut rules: BTreeMap<i64, Vec<SeccompRule>> = allowed_syscalls()
        .into_iter()
        .map(|nr| (nr, Vec::new()))
        .collect();
    let no_exec = || {
        rule(vec![cond(
            2,
            SeccompCmpOp::MaskedEq(libc::PROT_EXEC as u64),
            0,
        )?])
    };
    rules.insert(libc::SYS_mmap, vec![no_exec()?]);
    rules.insert(libc::SYS_mprotect, vec![no_exec()?]);
    // Threads only: no fork, no new namespaces.
    let thread = libc::CLONE_THREAD as u64;
    rules.insert(
        libc::SYS_clone,
        vec![rule(vec![cond(
            0,
            SeccompCmpOp::MaskedEq(thread),
            thread,
        )?])?],
    );
    // Thread names (glibc pthread_setname_np), anonymous mapping names
    // (glibc 2.39 PR_SET_VMA), and no-new-privs, which seccompiler sets again
    // before installing the second filter.
    rules.insert(
        libc::SYS_prctl,
        [
            libc::PR_SET_NAME as u64,
            libc::PR_GET_NAME as u64,
            libc::PR_SET_NO_NEW_PRIVS as u64,
            0x5356_4d41, // PR_SET_VMA
        ]
        .into_iter()
        .map(|op| rule(vec![dword(0, SeccompCmpOp::Eq, op)?]))
        .collect::<Result<_, _>>()?,
    );
    // Adding filters only narrows what is allowed; needed for the clone3
    // filter installed after this one.
    rules.insert(
        libc::SYS_seccomp,
        vec![rule(vec![dword(0, SeccompCmpOp::Eq, 1)?])?], // SECCOMP_SET_MODE_FILTER
    );
    // Signals only to this process (abort, thread cancellation).
    let pid = rustix::process::getpid().as_raw_nonzero().get() as u64;
    rules.insert(
        libc::SYS_tgkill,
        vec![rule(vec![dword(0, SeccompCmpOp::Eq, pid)?])?],
    );
    rules.insert(
        libc::SYS_kill,
        vec![rule(vec![dword(0, SeccompCmpOp::Eq, pid)?])?],
    );
    let filter = SeccompFilter::new(
        rules,
        SeccompAction::Errno(libc::EPERM as u32),
        SeccompAction::Allow,
        arch()?,
    )
    .map_err(|e| Error::Seccomp(e.to_string()))?;
    filter
        .try_into()
        .map_err(|e: seccompiler::BackendError| Error::Seccomp(e.to_string()))
}

/// `clone3` must fail with `ENOSYS` so glibc falls back to `clone`, whose
/// flags the main filter can inspect. Installed after the main filter: for
/// two `ERRNO` results the most recently installed filter wins.
fn clone3_filter() -> Result<BpfProgram, Error> {
    let rules = BTreeMap::from([(libc::SYS_clone3, Vec::new())]);
    SeccompFilter::new(
        rules,
        SeccompAction::Allow,
        SeccompAction::Errno(libc::ENOSYS as u32),
        arch()?,
    )
    .map_err(|e| Error::Seccomp(e.to_string()))?
    .try_into()
    .map_err(|e: seccompiler::BackendError| Error::Seccomp(e.to_string()))
}

fn seccomp() -> Result<(), Error> {
    let main = filter()?;
    let clone3 = clone3_filter()?;
    seccompiler::apply_filter_all_threads(&main).map_err(|e| Error::Seccomp(e.to_string()))?;
    seccompiler::apply_filter_all_threads(&clone3).map_err(|e| Error::Seccomp(e.to_string()))?;
    Ok(())
}
