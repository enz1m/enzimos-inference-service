# SPDX-License-Identifier: MIT
"""Run inside tools/test-session/run with the broker executable as argv[1].

Keep the session bus and the two user-manager listeners alive across the
former six-minute shutdown deadline. No inference worker is required.
"""
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


def capabilities():
    return subprocess.Popen([
        "gdbus", "call", "--session", "--dest", "dev.enzim.AI1",
        "--object-path", "/dev/enzim/AI1",
        "--method", "dev.enzim.AI1.Capabilities.GetCapabilities", "{}",
    ], stdout=subprocess.PIPE)


def check_reply(request):
    reply, _ = request.communicate(timeout=10)
    assert request.returncode == 0 and len(reply) > 10


def channels(paths):
    # This process has no trusted role. Both listeners must handle it promptly.
    for path in paths:
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(4)
            client.connect(str(path))
            try:
                client.sendall(b"unknown\n")
                reply = client.recv(128)
            except ConnectionResetError:
                reply = b""
            assert reply == (b"DENIED\n" if path.name == "issuer.sock" else b"")


def main(binary):
    if not os.environ.get("TS_ROOT"):
        raise SystemExit("use a private test session")
    directory = Path(os.environ["XDG_RUNTIME_DIR"]) / "enzimos-ai"
    directory.mkdir(mode=0o700)
    paths = [directory / name for name in ("trusted.sock", "issuer.sock")]
    listeners = []
    for path in paths:
        listener = socket.socket(socket.AF_UNIX)
        listener.bind(str(path))
        listener.listen()
        listeners.append(listener)

    start = time.monotonic()
    pid = os.fork()
    if not pid:
        for fd, listener in enumerate(listeners, 3):
            os.dup2(listener.fileno(), fd)
            os.set_inheritable(fd, True)
        os.environ.update(LISTEN_PID=str(os.getpid()), LISTEN_FDS="2")
        os.execv(binary, [binary])
    try:
        time.sleep(0.5)
        check_reply(capabilities())
        channels(paths)
        time.sleep(359.7 - (time.monotonic() - start))
        os.kill(pid, signal.SIGSTOP)
        request = capabilities()
        time.sleep(1.5)
        assert request.poll() is None
        os.kill(pid, signal.SIGCONT)
        check_reply(request)
        channels(paths)
        check_reply(capabilities())
        # A broker with no further traffic must retain ownership too.
        time.sleep(362)
        assert os.waitpid(pid, os.WNOHANG) == (0, 0)
        channels(paths)
        check_reply(capabilities())
    finally:
        try:
            os.kill(pid, signal.SIGCONT)
            os.kill(pid, signal.SIGTERM)
            os.waitpid(pid, 0)
        except ProcessLookupError:
            pass


if __name__ == "__main__":
    main(sys.argv[1])
