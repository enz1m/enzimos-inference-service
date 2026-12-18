// SPDX-License-Identifier: MIT
//! Trusted channels (API.md "Trusted channels").
//!
//! * `trusted.sock`: the broker takes the peer's pidfd (`SO_PEERPIDFD`),
//!   requires an untraced process of this user whose executable (device and
//!   inode) is one of the installed role executables, and derives the role
//!   from that executable. The client never names a role.
//! * `issuer.sock`: a verified launcher writes a role name and a newline;
//!   when the launcher may issue that role, the broker replies `OK\n` with
//!   one end of a fresh socket pair (`SCM_RIGHTS`) and serves the other end
//!   with that role. Otherwise it replies `DENIED\n` and closes.
//!
//! Each channel is a peer-to-peer D-Bus connection serving the same object
//! as the bus, plus Control. Closing it cancels its requests.
use crate::core::{Channel, Core, Peer};
use crate::identity::{Identity, Origin, Role, peer_pidfd};
use crate::log;
use std::io;
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::{UnixListener, UnixStream};

const ROLE_READ_TIMEOUT: Duration = Duration::from_secs(2);

fn bind(path: &Path) -> io::Result<UnixListener> {
    match std::fs::symlink_metadata(path) {
        Ok(m) if std::os::unix::fs::FileTypeExt::is_socket(&m.file_type()) => {
            std::fs::remove_file(path)?;
        }
        Ok(_) => {
            return Err(io::Error::other(format!(
                "{} is not a socket",
                path.display()
            )));
        }
        Err(_) => {}
    }
    let listener = std::os::unix::net::UnixListener::bind(path)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    listener.set_nonblocking(true)?;
    UnixListener::from_std(listener)
}

/// Creates the channel directory and listens on both sockets.
///
/// # Errors
/// The directory or sockets cannot be created.
pub fn listen(core: Arc<Core>, mut listeners: listenfd::ListenFd) -> io::Result<()> {
    let dir = core.config.channel_dir.clone();
    std::fs::create_dir_all(&dir)?;
    let meta = std::fs::symlink_metadata(&dir)?;
    if !meta.is_dir()
        || std::os::unix::fs::MetadataExt::uid(&meta) != rustix::process::getuid().as_raw()
    {
        return Err(io::Error::other("channel directory is not ours"));
    }
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
    let (trusted, issuer) = if listeners.len() == 0 {
        (
            bind(&dir.join("trusted.sock"))?,
            bind(&dir.join("issuer.sock"))?,
        )
    } else {
        if listeners.len() != 2 {
            return Err(io::Error::other("expected both trusted listeners"));
        }
        let mut take = |index, name: &str| {
            let listener = listeners
                .take_unix_listener(index)?
                .ok_or_else(|| io::Error::other("missing trusted listener"))?;
            if listener.local_addr()?.as_pathname() != Some(dir.join(name).as_path()) {
                return Err(io::Error::other("unexpected trusted listener path"));
            }
            listener.set_nonblocking(true)?;
            UnixListener::from_std(listener)
        };
        (take(0, "trusted.sock")?, take(1, "issuer.sock")?)
    };
    let c = Arc::clone(&core);
    tokio::spawn(async move {
        loop {
            if let Ok((stream, _)) = trusted.accept().await {
                c.channel_activity.notify_one();
                let c = Arc::clone(&c);
                tokio::spawn(async move {
                    if let Err(e) = accept_trusted(c, stream).await {
                        log(&format!("trusted channel refused: {e}"));
                    }
                });
            }
        }
    });
    tokio::spawn(async move {
        loop {
            if let Ok((stream, _)) = issuer.accept().await {
                core.channel_activity.notify_one();
                let c = Arc::clone(&core);
                tokio::spawn(async move {
                    if let Err(e) = accept_issuer(c, stream).await {
                        log(&format!("issuer refused: {e}"));
                    }
                });
            }
        }
    });
    Ok(())
}

async fn accept_trusted(core: Arc<Core>, stream: UnixStream) -> Result<(), String> {
    let pidfd = peer_pidfd(stream.as_fd()).map_err(|e| format!("no peer pidfd: {e}"))?;
    let paths: Vec<_> = core
        .config
        .roles
        .roles
        .iter()
        .map(|(_, p)| p.clone())
        .collect();
    let procfs = core.procfs.clone();
    let (pidfd, index) = tokio::task::spawn_blocking(move || {
        let r = procfs.verify_exe(pidfd.as_fd(), &paths);
        (pidfd, r)
    })
    .await
    .map_err(|e| e.to_string())?;
    let index = index.map_err(|f| f.message)?;
    let role = core.config.roles.roles[index].0;
    serve_channel(core, stream, role, Some(pidfd)).await
}

fn read_role(stream: &mut std::os::unix::net::UnixStream) -> Option<Role> {
    use std::io::Read;
    stream.set_read_timeout(Some(ROLE_READ_TIMEOUT)).ok()?;
    let mut buf = Vec::new();
    let mut byte = [0u8; 1];
    while buf.len() < 32 {
        match stream.read(&mut byte) {
            Ok(1) if byte[0] == b'\n' => return Role::from_name(std::str::from_utf8(&buf).ok()?),
            Ok(1) => buf.push(byte[0]),
            _ => return None,
        }
    }
    None
}

fn send_with_fd(
    stream: &std::os::unix::net::UnixStream,
    data: &[u8],
    fd: Option<&OwnedFd>,
) -> io::Result<()> {
    use rustix::net::{SendAncillaryBuffer, SendAncillaryMessage, SendFlags};
    let fds: Vec<_> = fd.iter().map(|f| f.as_fd()).collect();
    let mut space = [std::mem::MaybeUninit::<u8>::uninit(); rustix::cmsg_space!(ScmRights(1))];
    let mut control = SendAncillaryBuffer::new(&mut space);
    if !fds.is_empty() && !control.push(SendAncillaryMessage::ScmRights(&fds)) {
        return Err(io::Error::other("control buffer"));
    }
    rustix::net::sendmsg(
        stream,
        &[io::IoSlice::new(data)],
        &mut control,
        SendFlags::NOSIGNAL,
    )?;
    Ok(())
}

async fn accept_issuer(core: Arc<Core>, stream: UnixStream) -> Result<(), String> {
    let pidfd = peer_pidfd(stream.as_fd()).map_err(|e| format!("no peer pidfd: {e}"))?;
    let launchers = core.config.roles.launchers.clone();
    let procfs = core.procfs.clone();
    let mut stream = stream.into_std().map_err(|e| e.to_string())?;
    stream.set_nonblocking(false).map_err(|e| e.to_string())?;
    let issued = tokio::task::spawn_blocking(
        move || -> Result<(Role, std::os::unix::net::UnixStream), String> {
            let paths: Vec<_> = launchers.iter().map(|(p, _)| p.clone()).collect();
            let refuse = |stream: &std::os::unix::net::UnixStream, why: String| {
                let _ = send_with_fd(stream, b"DENIED\n", None);
                Err(why)
            };
            let index = match procfs.verify_exe(pidfd.as_fd(), &paths) {
                Ok(i) => i,
                Err(f) => return refuse(&stream, f.message),
            };
            let Some(role) = read_role(&mut stream).filter(|r| launchers[index].1.contains(r))
            else {
                return refuse(&stream, "launcher asked for a role it may not issue".into());
            };
            let (ours, theirs) =
                std::os::unix::net::UnixStream::pair().map_err(|e| e.to_string())?;
            send_with_fd(&stream, b"OK\n", Some(&OwnedFd::from(theirs)))
                .map_err(|e| e.to_string())?;
            Ok((role, ours))
        },
    )
    .await
    .map_err(|e| e.to_string())?;
    let (role, ours) = issued?;
    ours.set_nonblocking(true).map_err(|e| e.to_string())?;
    let ours = UnixStream::from_std(ours).map_err(|e| e.to_string())?;
    serve_channel(core, ours, role, None).await
}

/// Serves a verified channel until it closes, then cancels its requests.
async fn serve_channel(
    core: Arc<Core>,
    stream: UnixStream,
    role: Role,
    pidfd: Option<OwnedFd>,
) -> Result<(), String> {
    let watch = stream
        .as_fd()
        .try_clone_to_owned()
        .map_err(|e| e.to_string())?;
    let peer = Arc::new(Peer {
        role,
        identity: Identity {
            origin: Origin::System(role),
            pidfd: pidfd.map(Arc::new),
        },
        owner: format!("p2p{}", core.next_id()),
        closed: tokio::sync::watch::channel(false).0,
    });
    let guid = zbus::Guid::generate();
    let builder = zbus::connection::Builder::unix_stream(stream)
        .server(guid)
        .map_err(|e| e.to_string())?
        .p2p();
    let builder = crate::core::serve_builder(builder, &core, Channel::Trusted(Arc::clone(&peer)))
        .map_err(|e| e.to_string())?;
    let conn = builder.build().await.map_err(|e| e.to_string())?;
    log(&format!("trusted channel open: {}", role.name()));
    core.add_trusted(Arc::clone(&peer), conn.clone());
    let _ = tokio::task::spawn_blocking(move || wait_hangup(&watch)).await;
    peer.closed.send_replace(true);
    core.owner_left(&conn, &peer.owner).await;
    core.channel_activity.notify_one();
    log(&format!("trusted channel closed: {}", role.name()));
    Ok(())
}

fn wait_hangup(fd: &OwnedFd) {
    use rustix::event::{PollFd, PollFlags, poll};
    loop {
        let mut fds = [PollFd::new(fd, PollFlags::RDHUP)];
        match poll(&mut fds, None) {
            Ok(n) if n > 0 && !fds[0].revents().is_empty() => return,
            Ok(_) | Err(rustix::io::Errno::INTR) => {}
            Err(_) => return,
        }
    }
}
