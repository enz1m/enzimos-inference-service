#!/usr/bin/env python3
"""Run a saved-audio request and a live capture against one real worker."""
import os
import socket
import struct
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOCKET = ROOT / "concurrency-test.sock"
WORKER = ROOT.parent / "worker-lock-check"
VAD = ROOT.parent / "models/silero-vad.onnx"
AUDIO = ROOT.parent / "test-12s.wav"
assert WORKER.is_file(), "build worker-lock-check before running this test"
assert VAD.is_file() and AUDIO.is_file()
SOCKET.unlink(missing_ok=True)
pcm = subprocess.check_output([
    "ffmpeg", "-v", "error", "-i", str(AUDIO), "-f", "s16le", "-acodec", "pcm_s16le", "-",
])
proc = subprocess.Popen(
    [str(WORKER), str(SOCKET), str(VAD)],
    cwd=ROOT.parent / "runtime",
    env={**os.environ, "LD_LIBRARY_PATH": str(ROOT.parent / "sherpa-build/lib"),
         "PATH": str(ROOT.parent / "probe-bin") + ":/usr/bin:/bin"},
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
try:
    deadline = time.monotonic() + 30
    while not SOCKET.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert SOCKET.exists(), "worker did not become ready"
    batch = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    batch.settimeout(10)
    batch.connect(str(SOCKET))
    batch.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
    batch.sendall(b"b" + bytes([60]) + struct.pack("<I", len(pcm) * 5) + pcm * 5)
    batch.shutdown(socket.SHUT_WR)
    # Do not read the batch socket while the live request runs.
    live = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    live.settimeout(10)
    start = time.monotonic()
    live.connect(str(SOCKET))
    live.sendall(b"m\x03")
    ready = live.recv(65536)
    assert ready.startswith(b"ready\t"), ready
    live.sendall(b"f")
    result = b""
    while b"final\t" not in result and b"error\t" not in result:
        packet = live.recv(65536)
        if not packet:
            break
        result += packet
    elapsed = time.monotonic() - start
    assert b"final\t" in result, result
    assert elapsed < 3.0, f"live request delayed by saved-audio client: {elapsed:.3f}s"
    print(f"live request completed in {elapsed:.3f}s with an unread saved-audio client")
    batch.close()
    live.close()
finally:
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    SOCKET.unlink(missing_ok=True)
