// SPDX-License-Identifier: MIT
//! Input descriptor intake (API.md "Input descriptors").
//!
//! Accepted: a memfd carrying at least `F_SEAL_WRITE | F_SEAL_GROW |
//! F_SEAL_SHRINK` (passed on as is), or a readable regular file, which is
//! snapshotted into the broker's own sealed memfd so later edits cannot
//! change the bytes. Everything else is refused with `InvalidInput`. The
//! size is checked against the limit before anything is copied.
use crate::error::{invalid, too_large};
use enzimos_ai_ipc::{ErrorName, Failure};
use rustix::fs::{FileType, MemfdFlags, OFlags, SealFlags};
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd};
use std::time::Duration;

const REQUIRED: SealFlags = SealFlags::WRITE
    .union(SealFlags::GROW)
    .union(SealFlags::SHRINK);
const CHUNK: usize = 1 << 20;
/// Longest a snapshot copy may take (slow FUSE files from the Documents
/// portal are the realistic case).
pub const COPY_TIMEOUT: Duration = Duration::from_secs(20);

/// What the descriptor is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A memfd with the required seals: used without copying.
    Sealed {
        /// Its size.
        bytes: u64,
    },
    /// A regular file to snapshot.
    Regular {
        /// Its size when inspected.
        bytes: u64,
    },
}

fn is_memfd(fd: BorrowedFd<'_>) -> bool {
    std::fs::read_link(format!("/proc/self/fd/{}", fd.as_raw_fd()))
        .is_ok_and(|p| p.to_string_lossy().starts_with("/memfd:"))
}

/// Classifies a caller's descriptor without reading it.
///
/// # Errors
/// `InvalidInput` for `O_PATH`, write-only descriptors, directories,
/// devices, sockets, pipes and unsealed memfds.
pub fn classify(fd: BorrowedFd<'_>) -> Result<Kind, Failure> {
    let flags = rustix::fs::fcntl_getfl(fd).map_err(|_| invalid("not a descriptor"))?;
    if flags.contains(OFlags::PATH) {
        return Err(invalid("O_PATH descriptors are not accepted"));
    }
    if flags.contains(OFlags::WRONLY) {
        return Err(invalid("the descriptor is not readable"));
    }
    let st = rustix::fs::fstat(fd).map_err(|_| invalid("not a descriptor"))?;
    match FileType::from_raw_mode(st.st_mode) {
        FileType::RegularFile => {}
        FileType::Directory => return Err(invalid("directories are not accepted")),
        FileType::Socket => return Err(invalid("sockets are not accepted")),
        FileType::Fifo => return Err(invalid("pipes are not accepted")),
        FileType::CharacterDevice | FileType::BlockDevice => {
            return Err(invalid("devices are not accepted"));
        }
        _ => return Err(invalid("unsupported descriptor type")),
    }
    let bytes = u64::try_from(st.st_size).map_err(|_| invalid("bad size"))?;
    let seals = rustix::fs::fcntl_get_seals(fd).unwrap_or(SealFlags::empty());
    if seals.contains(REQUIRED) {
        return Ok(Kind::Sealed { bytes });
    }
    if is_memfd(fd) {
        return Err(invalid(
            "memfds must be sealed with F_SEAL_WRITE|F_SEAL_GROW|F_SEAL_SHRINK",
        ));
    }
    Ok(Kind::Regular { bytes })
}

/// Copies the first `bytes` bytes of `src` into a new sealed memfd.
/// A file that shrank meanwhile gives a shorter snapshot.
///
/// # Errors
/// `InvalidInput` on read errors.
pub fn snapshot(src: BorrowedFd<'_>, bytes: u64) -> Result<(OwnedFd, u64), Failure> {
    let internal = |_| Failure::internal("internal");
    let dst = rustix::fs::memfd_create(
        "enzimos-ai-input",
        MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
    )
    .map_err(internal)?;
    let mut buf = vec![0u8; CHUNK.min(usize::try_from(bytes).unwrap_or(CHUNK).max(1))];
    let mut done: u64 = 0;
    while done < bytes {
        let want = usize::try_from((bytes - done).min(buf.len() as u64)).unwrap_or(buf.len());
        let n = match rustix::io::pread(src, &mut buf[..want], done) {
            Ok(0) => break,
            Ok(n) => n,
            Err(rustix::io::Errno::INTR) => continue,
            Err(_) => return Err(invalid("the file could not be read")),
        };
        let mut written = 0;
        while written < n {
            written += rustix::io::write(&dst, &buf[written..n]).map_err(internal)?;
        }
        done += n as u64;
    }
    rustix::fs::fcntl_add_seals(&dst, REQUIRED | SealFlags::SEAL).map_err(internal)?;
    Ok((dst, done))
}

/// A sealed input ready to forward.
#[derive(Debug)]
pub struct Sealed {
    /// The sealed memfd.
    pub fd: OwnedFd,
    /// Its size.
    pub bytes: u64,
}

/// Takes a caller's descriptor: checks it, bounds it by `max` and, for a
/// regular file, snapshots it (off the async runtime, with a deadline).
/// `reserve` is called with the size before any copy, so global budgets
/// are charged first.
///
/// # Errors
/// `InvalidInput`, `TooLarge`, or whatever `reserve` returns.
pub async fn take(
    fd: OwnedFd,
    max: u64,
    reserve: impl FnOnce(u64) -> Result<(), Failure>,
) -> Result<Sealed, Failure> {
    match classify(fd.as_fd())? {
        Kind::Sealed { bytes } => {
            if bytes > max {
                return Err(too_large("input over the size limit"));
            }
            reserve(bytes)?;
            Ok(Sealed { fd, bytes })
        }
        Kind::Regular { bytes } => {
            if bytes > max {
                return Err(too_large("input over the size limit"));
            }
            reserve(bytes)?;
            let copy = tokio::task::spawn_blocking(move || snapshot(fd.as_fd(), bytes));
            match tokio::time::timeout(COPY_TIMEOUT, copy).await {
                Ok(Ok(Ok((fd, bytes)))) => Ok(Sealed { fd, bytes }),
                Ok(Ok(Err(e))) => Err(e),
                Ok(Err(_)) => Err(Failure::internal("internal")),
                Err(_) => Err(Failure::new(
                    ErrorName::InvalidInput,
                    "the file could not be read in time",
                )),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn memfd(bytes: &[u8], seals: SealFlags) -> OwnedFd {
        let fd = rustix::fs::memfd_create("t", MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)
            .expect("memfd");
        rustix::io::write(&fd, bytes).expect("write");
        if !seals.is_empty() {
            rustix::fs::fcntl_add_seals(&fd, seals).expect("seal");
        }
        fd
    }

    #[test]
    fn sealed_memfd_is_accepted_and_unsealed_refused() {
        let fd = memfd(b"abc", REQUIRED);
        assert_eq!(
            classify(fd.as_fd()).expect("ok"),
            Kind::Sealed { bytes: 3 },
            "sealed"
        );
        let fd = memfd(b"abc", SealFlags::WRITE);
        assert!(classify(fd.as_fd()).is_err(), "partly sealed");
        let fd = memfd(b"abc", SealFlags::empty());
        assert!(classify(fd.as_fd()).is_err(), "unsealed");
    }

    #[test]
    fn refused_kinds() {
        let dir = rustix::fs::open(
            "/",
            OFlags::RDONLY | OFlags::DIRECTORY,
            rustix::fs::Mode::empty(),
        )
        .expect("dir");
        assert!(classify(dir.as_fd()).is_err(), "directory");
        let path = rustix::fs::open("/etc/hostname", OFlags::PATH, rustix::fs::Mode::empty())
            .expect("path");
        assert!(classify(path.as_fd()).is_err(), "O_PATH");
        let null =
            rustix::fs::open("/dev/null", OFlags::RDONLY, rustix::fs::Mode::empty()).expect("null");
        assert!(classify(null.as_fd()).is_err(), "device");
        let (r, _w) = rustix::pipe::pipe().expect("pipe");
        assert!(classify(r.as_fd()).is_err(), "pipe");
        let (a, _b) = std::os::unix::net::UnixStream::pair().expect("pair");
        assert!(classify(a.as_fd()).is_err(), "socket");
    }

    #[tokio::test]
    async fn regular_file_is_snapshotted_and_sealed() {
        let mut f = tempfile::NamedTempFile::new().expect("tmp");
        f.write_all(b"hello world").expect("write");
        let fd = OwnedFd::from(std::fs::File::open(f.path()).expect("open"));
        let mut charged = 0;
        let sealed = take(fd, 100, |n| {
            charged = n;
            Ok(())
        })
        .await
        .expect("take");
        assert_eq!((sealed.bytes, charged), (11, 11), "size");
        let seals = rustix::fs::fcntl_get_seals(&sealed.fd).expect("seals");
        assert!(seals.contains(REQUIRED | SealFlags::SEAL), "sealed");
        // Later edits do not reach the snapshot.
        f.write_all(b"!!!").expect("write");
        let mut buf = [0u8; 16];
        let n = rustix::io::pread(&sealed.fd, &mut buf, 0).expect("read");
        assert_eq!(&buf[..n], b"hello world", "snapshot");
    }

    #[tokio::test]
    async fn too_large_is_refused_before_copy() {
        let mut f = tempfile::NamedTempFile::new().expect("tmp");
        f.write_all(&[0u8; 64]).expect("write");
        let fd = OwnedFd::from(std::fs::File::open(f.path()).expect("open"));
        let r = take(fd, 10, |_| panic!("must not reserve")).await;
        assert_eq!(r.expect_err("large").error, ErrorName::TooLarge, "limit");
    }
}
