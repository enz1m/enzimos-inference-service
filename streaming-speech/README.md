# Streaming speech

The resident process shares a single one-thread sherpa-onnx recognizer across
capture clients. Each take has its own decoder stream and Silero VAD.
Recognition uses Kroko Community 64-L English. The worker reads PipeWire audio
in memory.

Build with the sherpa-onnx v2.0.3 shared C API. With the header in `include/`
and the library in `lib/`, compile the worker from this directory:

```sh
cc -std=c11 -O2 -Wall -Wextra -pthread -I include worker.c -L lib \
  -Wl,-rpath,'$ORIGIN' -lsherpa-onnx-c-api -lsystemd -o enzimos-streaming-speech
```

On Arch, build the package with `makepkg` from this directory. Its user
unit starts the worker only when both speech assets are present. The verified
model catalog downloads Kroko English and Silero VAD into
`${XDG_DATA_HOME:-$HOME/.local/share}/enzimos/streaming-speech`. On upgrading
a package that carried the weights, the package saves those files under
`/var/lib/enzimos-streaming-speech` for all accounts to keep using.

Banafo identifies the pinned Kroko Community model as CC BY-SA and does not
name a version. The catalog redirects to Banafo's official unchanged
artifact. Silero VAD is MIT and sherpa-onnx is Apache-2.0.

The private user socket accepts a two-byte header. Send ASCII `m` for manual
or `a` for automatic, followed by one unsigned byte with the maximum speech
duration from 1 to 60 seconds. Send `a` to enable automatic endpointing in an
open take or `f` to finish. Closing the socket cancels capture. Saved audio
uses ASCII `b`, the maximum duration byte, and a little-endian unsigned 32-bit
PCM length, followed by 16 kHz mono signed 16-bit PCM. Batch requests do not
open the microphone; they are bounded by the declared duration and length.

Replies are UTF-8 lines containing an event name, a tab and an optional
payload. After `ready`, `level` reports the PCM peak (0–32768) over the last
64 ms, and `partial` reports tentative text. `transcribing` announces
finalization after capture. The terminal event is `final` with the completed
text or `error` with the reason.
