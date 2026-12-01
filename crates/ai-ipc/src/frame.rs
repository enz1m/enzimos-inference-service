// SPDX-License-Identifier: MIT
//! Length-prefixed JSON frames with `SCM_RIGHTS` descriptors.
use crate::Message;
use rustix::net::{
    RecvAncillaryBuffer, RecvAncillaryMessage, RecvFlags, SendAncillaryBuffer,
    SendAncillaryMessage, SendFlags,
};
use std::{
    io::{self, IoSlice, IoSliceMut, Read, Write},
    mem::MaybeUninit,
    os::{fd::OwnedFd, unix::net::UnixStream},
};

/// Largest JSON body accepted.
pub const MAX_FRAME: usize = 4 << 20;
/// Most descriptors accepted on one frame.
pub const MAX_FDS: usize = 8;
const HEADER: usize = 8;
const CMSG_SPACE: usize = rustix::cmsg_space!(ScmRights(MAX_FDS));

/// A protocol or transport failure. Either way the connection is unusable.
#[derive(Debug)]
pub enum Error {
    /// The peer closed the connection cleanly between frames.
    Closed,
    /// I/O error.
    Io(io::Error),
    /// Oversized frame, too many descriptors, truncated control data or bad JSON.
    Protocol(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Closed => f.write_str("connection closed"),
            Self::Io(e) => write!(f, "{e}"),
            Self::Protocol(m) => write!(f, "protocol error: {m}"),
        }
    }
}
impl std::error::Error for Error {}
impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<rustix::io::Errno> for Error {
    fn from(e: rustix::io::Errno) -> Self {
        Self::Io(e.into())
    }
}

/// One message and the descriptors it carries, in order.
#[derive(Debug)]
pub struct Frame {
    /// The message.
    pub message: Message,
    /// Descriptors referenced by index from the message.
    pub fds: Vec<OwnedFd>,
}

impl Frame {
    /// A frame without descriptors.
    pub fn new(message: Message) -> Self {
        Self {
            message,
            fds: Vec::new(),
        }
    }
    /// A frame with descriptors.
    pub fn with_fds(message: Message, fds: Vec<OwnedFd>) -> Self {
        Self { message, fds }
    }
}

fn encode(frame: &Frame) -> Result<(Vec<u8>, [u8; HEADER]), Error> {
    if frame.fds.len() > MAX_FDS {
        return Err(Error::Protocol("too many descriptors".into()));
    }
    let body = serde_json::to_vec(&frame.message).map_err(|e| Error::Protocol(e.to_string()))?;
    if body.len() > MAX_FRAME {
        return Err(Error::Protocol("frame too large".into()));
    }
    let mut header = [0u8; HEADER];
    header[..4].copy_from_slice(&(body.len() as u32).to_le_bytes());
    header[4..].copy_from_slice(&(frame.fds.len() as u32).to_le_bytes());
    Ok((body, header))
}

fn parse_header(header: &[u8; HEADER]) -> Result<(usize, usize), Error> {
    let len = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
    let nfds = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
    if len > MAX_FRAME || nfds > MAX_FDS {
        return Err(Error::Protocol("frame limits exceeded".into()));
    }
    Ok((len, nfds))
}

fn decode(body: &[u8], fds: Vec<OwnedFd>, expected: usize) -> Result<Frame, Error> {
    if fds.len() != expected {
        return Err(Error::Protocol("descriptor count mismatch".into()));
    }
    let message = serde_json::from_slice(body).map_err(|e| Error::Protocol(e.to_string()))?;
    Ok(Frame { message, fds })
}

/// Sends the header (and descriptors) with one `sendmsg`; returns bytes sent.
fn send_head(
    fd: impl rustix::fd::AsFd,
    header: &[u8; HEADER],
    body: &[u8],
    fds: &[OwnedFd],
) -> rustix::io::Result<usize> {
    let borrowed: Vec<_> = fds.iter().map(rustix::fd::AsFd::as_fd).collect();
    let mut space = [MaybeUninit::<u8>::uninit(); CMSG_SPACE];
    let mut control = SendAncillaryBuffer::new(&mut space);
    if !borrowed.is_empty() && !control.push(SendAncillaryMessage::ScmRights(&borrowed)) {
        return Err(rustix::io::Errno::NOBUFS);
    }
    rustix::net::sendmsg(
        fd,
        &[IoSlice::new(header), IoSlice::new(body)],
        &mut control,
        SendFlags::NOSIGNAL,
    )
}

/// Receives exactly the 8-byte header and any descriptors.
fn recv_head(
    fd: impl rustix::fd::AsFd,
    header: &mut [u8; HEADER],
    have: usize,
    fds: &mut Vec<OwnedFd>,
) -> Result<usize, Error> {
    let mut space = [MaybeUninit::<u8>::uninit(); CMSG_SPACE];
    let mut control = RecvAncillaryBuffer::new(&mut space);
    let result = rustix::net::recvmsg(
        fd,
        &mut [IoSliceMut::new(&mut header[have..])],
        &mut control,
        RecvFlags::CMSG_CLOEXEC,
    )?;
    if result.flags.contains(rustix::net::ReturnFlags::CTRUNC) {
        return Err(Error::Protocol("descriptors truncated".into()));
    }
    for message in control.drain() {
        if let RecvAncillaryMessage::ScmRights(rights) = message {
            fds.extend(rights);
        }
    }
    if fds.len() > MAX_FDS {
        return Err(Error::Protocol("too many descriptors".into()));
    }
    Ok(result.bytes)
}

/// A blocking channel, used by workers.
pub struct Channel {
    stream: UnixStream,
}

impl Channel {
    /// Wraps a connected stream socket.
    pub fn new(stream: UnixStream) -> Self {
        Self { stream }
    }
    /// The underlying socket.
    pub fn stream(&self) -> &UnixStream {
        &self.stream
    }
    /// Sends one frame.
    ///
    /// # Errors
    /// Transport or encoding failure.
    pub fn send(&mut self, frame: Frame) -> Result<(), Error> {
        let (body, header) = encode(&frame)?;
        let sent = loop {
            match send_head(&self.stream, &header, &body, &frame.fds) {
                Err(rustix::io::Errno::INTR) => {}
                other => break other?,
            }
        };
        write_rest(&mut self.stream, &header, &body, sent)?;
        Ok(())
    }
    /// Receives one frame.
    ///
    /// # Errors
    /// [`Error::Closed`] at a clean end of stream, otherwise transport or protocol failure.
    pub fn recv(&mut self) -> Result<Frame, Error> {
        let mut header = [0u8; HEADER];
        let mut fds = Vec::new();
        let mut have = 0;
        while have < HEADER {
            let n = match recv_head(&self.stream, &mut header, have, &mut fds) {
                Err(Error::Io(e)) if e.kind() == io::ErrorKind::Interrupted => continue,
                other => other?,
            };
            if n == 0 {
                return Err(if have == 0 {
                    Error::Closed
                } else {
                    truncated()
                });
            }
            have += n;
        }
        let (len, nfds) = parse_header(&header)?;
        let mut body = vec![0u8; len];
        self.stream.read_exact(&mut body).map_err(eof)?;
        decode(&body, fds, nfds)
    }
}

fn truncated() -> Error {
    Error::Protocol("truncated frame".into())
}
fn eof(e: io::Error) -> Error {
    if e.kind() == io::ErrorKind::UnexpectedEof {
        truncated()
    } else {
        Error::Io(e)
    }
}

fn write_rest(out: &mut impl Write, header: &[u8], body: &[u8], sent: usize) -> io::Result<()> {
    if sent < HEADER {
        out.write_all(&header[sent..])?;
        out.write_all(body)
    } else {
        out.write_all(&body[sent - HEADER..])
    }
}

/// An async channel on Tokio, used by the broker and inference.
///
/// `send` and `recv` take `&self`, so one task may read while another writes;
/// callers must serialize their own sends (for example behind a mutex).
pub struct AsyncChannel {
    stream: tokio::net::UnixStream,
}

impl AsyncChannel {
    /// Wraps a connected Tokio stream socket.
    pub fn new(stream: tokio::net::UnixStream) -> Self {
        Self { stream }
    }
    /// The underlying socket, for peer credentials.
    pub fn stream(&self) -> &tokio::net::UnixStream {
        &self.stream
    }
    /// Sends one frame.
    ///
    /// # Errors
    /// Transport or encoding failure.
    pub async fn send(&self, frame: Frame) -> Result<(), Error> {
        let (body, header) = encode(&frame)?;
        let sent = self
            .stream
            .async_io(tokio::io::Interest::WRITABLE, || {
                send_head(&self.stream, &header, &body, &frame.fds).map_err(io::Error::from)
            })
            .await?;
        let mut done = sent;
        let total = HEADER + body.len();
        while done < total {
            let (a, b) = if done < HEADER {
                (&header[done..], &body[..])
            } else {
                (&[][..], &body[done - HEADER..])
            };
            let n = self
                .stream
                .async_io(tokio::io::Interest::WRITABLE, || {
                    rustix::net::sendmsg(
                        &self.stream,
                        &[IoSlice::new(a), IoSlice::new(b)],
                        &mut SendAncillaryBuffer::default(),
                        SendFlags::NOSIGNAL,
                    )
                    .map_err(io::Error::from)
                })
                .await?;
            if n == 0 {
                return Err(Error::Io(io::ErrorKind::WriteZero.into()));
            }
            done += n;
        }
        Ok(())
    }
    /// Receives one frame.
    ///
    /// Not cancellation-safe: dropping the future mid-frame desynchronizes
    /// the stream, so run it in a dedicated reader task.
    ///
    /// # Errors
    /// [`Error::Closed`] at a clean end of stream, otherwise transport or protocol failure.
    pub async fn recv(&self) -> Result<Frame, Error> {
        let mut header = [0u8; HEADER];
        let mut fds = Vec::new();
        let mut have = 0;
        while have < HEADER {
            let n = self
                .stream
                .async_io(tokio::io::Interest::READABLE, || {
                    recv_head(&self.stream, &mut header, have, &mut fds).map_err(|e| match e {
                        Error::Io(e) => e,
                        other => io::Error::other(other.to_string()),
                    })
                })
                .await
                .map_err(|e| {
                    if e.kind() == io::ErrorKind::Other {
                        Error::Protocol(e.to_string())
                    } else {
                        Error::Io(e)
                    }
                })?;
            if n == 0 {
                return Err(if have == 0 {
                    Error::Closed
                } else {
                    truncated()
                });
            }
            have += n;
        }
        let (len, nfds) = parse_header(&header)?;
        let mut body = vec![0u8; len];
        let mut got = 0;
        while got < len {
            let n = self
                .stream
                .async_io(tokio::io::Interest::READABLE, || {
                    rustix::io::read(&self.stream, &mut body[got..]).map_err(io::Error::from)
                })
                .await?;
            if n == 0 {
                return Err(truncated());
            }
            got += n;
        }
        decode(&body, fds, nfds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Caller, CallerKind, Message, Phase};
    use std::os::fd::AsFd;

    fn memfd(bytes: &[u8]) -> OwnedFd {
        let fd = rustix::fs::memfd_create("t", rustix::fs::MemfdFlags::CLOEXEC).expect("memfd");
        rustix::io::write(&fd, bytes).expect("write");
        fd
    }

    #[test]
    fn blocking_round_trip_with_fds_and_large_body() {
        let (a, b) = UnixStream::pair().expect("pair");
        let (mut a, mut b) = (Channel::new(a), Channel::new(b));
        let text = "x".repeat(1 << 20);
        let writer = std::thread::spawn(move || {
            a.send(Frame::with_fds(
                Message::Progress {
                    id: 7,
                    phase: Phase::Running,
                    fraction: 0.5,
                },
                vec![memfd(b"one"), memfd(b"two")],
            ))
            .expect("send");
            a.send(Frame::new(Message::KeepWarm {
                caller: Caller::system("shell"),
                capability: text,
                seconds: 3,
            }))
            .expect("send");
        });
        let first = b.recv().expect("recv");
        assert!(matches!(first.message, Message::Progress { id: 7, .. }));
        assert_eq!(first.fds.len(), 2);
        let mut buf = [0u8; 3];
        rustix::io::pread(first.fds[1].as_fd(), &mut buf, 0).expect("pread");
        assert_eq!(&buf, b"two");
        let second = b.recv().expect("recv");
        match second.message {
            Message::KeepWarm {
                capability, caller, ..
            } => {
                assert_eq!(capability.len(), 1 << 20);
                assert_eq!(caller.kind, CallerKind::System);
            }
            other => panic!("{other:?}"),
        }
        writer.join().expect("join");
        assert!(matches!(b.recv(), Err(Error::Closed)));
    }

    #[test]
    fn oversized_header_is_rejected() {
        let (mut a, b) = UnixStream::pair().expect("pair");
        let mut b = Channel::new(b);
        let mut header = [0u8; 8];
        header[..4].copy_from_slice(&((MAX_FRAME as u32) + 1).to_le_bytes());
        a.write_all(&header).expect("write");
        assert!(matches!(b.recv(), Err(Error::Protocol(_))));
    }

    #[tokio::test]
    async fn async_round_trip() {
        let (a, b) = tokio::net::UnixStream::pair().expect("pair");
        let (a, b) = (AsyncChannel::new(a), AsyncChannel::new(b));
        let body = "y".repeat(3 << 20);
        let send = async {
            a.send(Frame::with_fds(
                Message::KeepWarm {
                    caller: Caller::system("shell"),
                    capability: body,
                    seconds: 1,
                },
                vec![memfd(b"z")],
            ))
            .await
        };
        let (sent, got) = tokio::join!(send, b.recv());
        sent.expect("send");
        let got = got.expect("recv");
        assert_eq!(got.fds.len(), 1);
        assert!(matches!(got.message, Message::KeepWarm { seconds: 1, .. }));
    }
}
