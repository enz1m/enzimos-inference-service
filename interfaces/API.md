# org.enzimos.AI1: local AI services API (version 1, preview)

enzimOS runs small AI models on the device and offers them to apps and the
Shell over D-Bus. Nothing leaves the device and nothing is stored. The
contract is in two introspection files next to this one:

| File | Who calls it |
|---|---|
| [org.enzimos.AI1.xml](org.enzimos.AI1.xml) | Apps (native and Flatpak) and the Shell |
| [org.enzimos.AI1.Control.xml](org.enzimos.AI1.Control.xml) | Settings, over a trusted channel |

Both install to `/usr/share/dbus-1/interfaces/`. Rust callers use the
`enzui-ai` crate (`enzui/crates/enzui-ai`); other toolkits generate bindings
from the XML.

## Capabilities

| Id | Interface.Method | v1 model |
|---|---|---|
| `ocr` | `OCR.Recognize` | PP-OCRv5 mobile, English |
| `embeddings` | `Embeddings.EmbedText` | text embedding model, English |
| `text` | `Text.Transform` | configured local Assistant model |
| `speech` | `Speech.Synthesize` | English voice |
| `transcription` | `Transcription.Transcribe` | the existing speech model |
| `translation` | `Translation.Translate` | not installed by default |
| `vision.detect` | `Vision.Detect` | COCO-80 detector |
| `vision.labels` | `Vision.Labels` | ImageNet-class labeller |
| `image.remove-background` | `Image.RemoveBackground` | salient-object matting model |
| `image.segment` | `Image.Segment` | promptable segmentation model (box or point prompts) |

`Capabilities.GetCapabilities` reports each one's `state`: `ready`,
`installable` (a signed catalog offer exists), `unavailable`, `disabled` or
`denied` (this caller may not use it). It never loads a model. Settings can
list installed models through `Control.ListModels`.

## Request lifecycle

1. Call a work method, for example `OCR.Recognize(h image, a{sv} options)`.
   It returns a `Request` object path right away, or fails with an
   `org.enzimos.AI1.Error.*` D-Bus error when the call is refused up front
   (bad descriptor, unknown option, quota).
2. To avoid missing signals, subscribe to the predicted path before calling:
   `/org/enzimos/AI1/request/SENDER/TOKEN`, where `SENDER` is your unique
   bus name without `:` and with `.` replaced by `_`, and `TOKEN` is the
   `handle_token` option you passed.
3. `Progress(phase, fraction)` reports `queued`, `consent`, `loading` and
   `running`.
4. Exactly one `Response(code, results)` ends the request: `0` success,
   `1` cancelled, `2` failed. If you subscribed late, `GetResult()` returns
   the same pair, or fails with `Busy` while the request is still running.
5. `Cancel()` is idempotent. Leaving the bus cancels all of your requests.
   Request objects disappear 60 s after the terminal response.

Only the unique bus name that created a request may call it or receive its
signals.

### Writing Tools

`Text.Transform(s text, s kind, a{sv} options) → o request` accepts
`rewrite`, `proofread`, `summarize`, `friendlier`, `more_formal` or
`shorter`. It accepts the common options. Keep-warm is advisory and does
not extend the lifetime of the isolated text process.

`Request.PartialText(s text)` carries a bounded series of full snapshots
of the generated text so far. Replace the previous preview with each
snapshot. The terminal success has the complete `text`, the `model` id
and the `prompt_version` (u). Treat all output as untrusted plain text.
The service uses the local chat model and runtime selected for Assistant.
An occupied engine or insufficient headroom returns `Busy`.

## App chat

Discover capability `chat` and call
`org.enzimos.AI1.Chat.Complete(s body, a{sv} options) → (o request, h stream)`.
The JSON body takes `messages`, optional `tools` and optional `max_tokens`
(1–512, default 512). Messages support the system, user, assistant and tool roles,
text content, assistant function calls and their tool replies. Functions are
descriptions and JSON schemas supplied by the caller. The service has no tools
of its own. Limits are 96 KiB of input, 64 messages, 32 functions and a 1 MiB
worker response. Images, external resources and runtime or model overrides are
unsupported. Chat uses the selected on-device model.

The output pipe carries newline-delimited JSON with an OpenAI-style
`choices[0].delta` and `choices[0].finish_reason`. Read it until EOF, then
confirm success through `Request.GetResult` or `Response` before acting on
any returned function calls. Cancel with `Request.Cancel` or disconnect.
Flatpak callers need consent, as described under consent below. The normal concurrency
limits also apply, with at most 24 starts per caller and 120 across the broker
in a rolling minute. The worker starts fresh for each request and is retired
at the end. Chat shares the local AI memory budget and the chat engine slot.

## Errors

`org.enzimos.AI1.Error.` + one of:

| Name | When | Extra results |
|---|---|---|
| `NotInstalled` | no model for the capability | `installable` b, `download_bytes` t |
| `Disabled` | Local AI or the service is off | |
| `Denied` | declined, revoked, or identity not verifiable | |
| `Unsupported` | unknown option, unsupported value, format or language | |
| `InvalidInput` | wrong fd type or seals, undecodable content, value out of range | |
| `TooLarge` | input or result over a limit | |
| `Busy` | quota, queue or memory headroom exhausted | `retry_after_ms` u |
| `Cancelled` | cancelled by the caller or the system | |
| `Internal` | worker crash, timeout, out of memory, other failures | `reason` s |

Unknown options are never ignored: they fail with `Unsupported`, so a
client knows when the service cannot honor a request. New error names may
appear in later versions; treat an unknown name like `Internal`.

`Internal` reasons: `worker-crashed`, `worker-out-of-memory`, `timeout`,
`model-changed`, `internal`.

## Input descriptors

Images and audio are passed as file descriptors (`h`). The service never
opens a path you name.

- **Accepted:** a memfd sealed with at least
  `F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK`, or a regular file opened for
  reading (for example from the Documents or FileChooser portal). The broker
  copies an unsealed regular file into its own sealed memfd, so later edits
  to your file cannot change the bytes being processed. The whole file is
  read from offset 0.
- **Refused** with `InvalidInput`: `O_PATH` descriptors, directories,
  devices, sockets, pipes, unsealed memfds and anything else.
- Sizes are checked before anything is decoded, and image dimensions are
  read from the header before pixels are decoded.
- Decoding happens in a confined worker process with no network and
  read-only access to its model files.

Outputs that are large (cutouts, masks, PCM, many vectors) come back as
descriptors the service created: sealed memfds for finished data, the read
end of a pipe for audio streams.

Raw pixels: `format` `rgba8` or `bgra8` with `width`, `height` and `stride`
(bytes per row, at least `width * 4`). The fd must hold at least
`stride * height` bytes. The Shell uses this for screen regions to avoid
encoding.

## Limits

Returned in `GetCapabilities()[id]["limits"]` and enforced before decoding.

| Capability | Limits |
|---|---|
| ocr, vision.*, image.remove-background, image.segment | `max_encoded_bytes` 32 MiB; `max_pixels` 40,000,000 (decoded; header-checked); `max_side` 16384; raw `stride*height` ≤ 160 MiB; `timeout_ms` default 30 s, max 120 s |
| embeddings | `max_texts` 256; `max_text_bytes` 8 KiB; `max_total_bytes` 512 KiB; `max_inline_texts` 64 |
| text | `max_text_bytes` 8 KiB; `max_result_bytes` 16 KiB; up to 512 output tokens; `timeout_ms` default and max 120 s |
| speech | `max_text_bytes` 4 KiB; `sample_rate` 24000; at most 10 min of audio |
| transcription | `max_encoded_bytes` 25 MiB; `max_seconds` 120 for apps, 600 for the Shell; `timeout_ms` max 300 s |
| translation | `max_segments` 128; `max_total_bytes` 64 KiB |
| all | D-Bus results ≤ 4 MiB; output fds ≤ 256 MiB |

## Who may call, and consent

The broker identifies every caller from its process, pinned with a pidfd for
the life of the request. Anything ambiguous is refused with `Denied`.

| Caller | How identified | Consent |
|---|---|---|
| Shell, Settings, Dictation | trusted channel (below) | none; reserved capacity |
| Native app | pidfd, no Flatpak metadata | none for foreground requests on data it supplies; metered and attributed |
| Flatpak app | pidfd of the bus proxy, `.flatpak-info` read from the proxy's root | prompt: "Allow" or "Deny", with "Always allow for this app" |

Flatpak apps must declare the bus name in their manifest:

```yaml
finish-args:
  - --talk-name=org.enzimos.AI1
```

Without it the sandbox's bus proxy hides the service. The prompt is drawn by
the broker's trusted consent dialog with the verified app name and fixed
wording. Pass `parent_window` so it appears over your window. An Allow covers the
request and the app's further requests for the same capability while each
follows the previous one within a minute (at most ten minutes), so one user
action that makes several calls is asked about once. "Always allow for this
app" is remembered per app and capability until Settings › AI removes it
(`Control.ListGrants` and `Control.RevokeGrant`). Denial returns `Denied`, and
`Control.RevokeGrant` cancels the app's queued and running work. A request's
`timeout_ms` starts once consent is given, not while the prompt waits.

Background or unattended third-party requests are not supported in v1.

### Quotas

- Each app: one running request plus one queued request. More fail with
  `Busy`.
- Global: at most 8 queued requests, one consent prompt at a time, and at
  most 512 MiB and 64 descriptors held for queued input across all callers.
- Shell requests have reserved capacity and are not counted against apps.
- `GetCapabilities`, `GetResult` and `Cancel` are never queued.

## Memory and model lifetime

All local AI shares one memory cap (default 2,400 MiB on 8 GB machines,
larger on machines with more RAM, adjustable in Settings up to a computed
safe maximum). The service:

- admits a request only when the measured headroom (the smallest across the
  AI slice's cgroup ancestors, minus the expected growth of every running
  and loading job) covers the request's expected peak, host
  `MemAvailable` stays above a reserve, and memory pressure is low;
- keeps a request queued, within its time limit, while the memory it needs
  is held by a running job or by an idle model that was loaded moments ago;
  otherwise the request fails with `Busy` and a `retry_after_ms`;
- runs each model in its own worker process with its own cgroup and a high
  `oom_score_adj`, so the kernel and earlyoom pick AI workers first;
- unloads its own idle models when memory pressure rises, before the kernel
  or systemd-oomd act;
- reports a worker killed for memory as a per-request `Internal`
  (`worker-out-of-memory`); the service keeps running;
- unloads a model after a short idle grace period (default 15 s,
  configurable 2–600 s). `keep_warm_seconds` or `Capabilities.KeepWarm`
  can ask for up to 300 s; a request for another model or memory pressure
  overrides the hint.

The Assistant's chat model and Voice Typing keep their own request paths and
their own idle settings, inside the same memory budget.

## Trusted channels

The Shell, Settings and Dictation talk to the broker over a peer-to-peer
D-Bus connection (no bus name; the same `/org/enzimos/AI1` object with the
same interfaces plus `org.enzimos.AI1.Control`). A trusted channel is opened
in one of two ways:

1. **Launcher-issued.** The session launcher, which the broker verifies by
   its pidfd and executable, connects to
   `$XDG_RUNTIME_DIR/enzimos-ai/issuer.sock`, names the role, and receives one
   end of a connected socket pair (`SCM_RIGHTS`). It passes the descriptor to
   the child it starts and sets `ENZIMOS_AI_CHANNEL_FD=N`. The client takes
   that descriptor and removes the variable.
2. **Verified connect.** The client connects to
   `$XDG_RUNTIME_DIR/enzimos-ai/trusted.sock`. The broker resolves the peer's
   pidfd, requires its executable to be one of the installed role
   executables (device and inode) and the process to be untraced, and derives
   the role from the executable. It never takes a role the client names.

Roles:

| Role | Interfaces | Notes |
|---|---|---|
| `shell` | all public + Control read-only | reserved capacity, longer audio limits |
| `settings` | all public + all of Control | |
| `dictation` | `Transcription` | reserved capacity |

A role check that fails closes the connection.

## Settings control interface

`org.enzimos.AI1.Control` (see the XML for every field) gives Settings
everything for the "AI services" page:

- `ListServices()`: each service with its selected model, runtime, the
  installed runtimes and whether each is qualified on this device.
- `ListModels({service})`: installed and downloadable models with size,
  expected memory, license and attribution.
- `SelectModel`, `InstallModel` (returns a Job with byte progress),
  `AddLocalModel`, `RemoveModel`.
- `SetRuntime(service, runtime)` and `Benchmark(service, runtime)` (a Job
  whose result has load time, first-result time, peak memory and
  throughput).
- `GetMemoryPolicy()` / `SetMemoryPolicy(changes, revision)`: the cap with
  detected RAM and VRAM and a safe maximum, the GPU budget, and the idle
  unload grace period.
- `ListGrants()` / `RevokeGrant()` and `GetActivity()` for Settings › Apps.
- `Changed(what)` tells Settings to re-read.

### Memory policy values

- `default_cap_mib`: 2,400 MiB up to 8 GiB of RAM, then +256 MiB per extra
  GiB, at most 6,144 MiB.
- `safe_max_cap_mib`: the smaller of 60% of RAM and RAM − 3,072 MiB, never
  below the default.
- `min_cap_mib`: 1,024 MiB.
- `gpu_cap_mib`: VRAM budget for discrete GPUs (default half the VRAM,
  `gpu_safe_max_mib` 85%). Integrated GPUs share system RAM
  (`unified = true`), so their allocations count against `cap_mib`.
- The cap is applied to the AI slice as `MemoryHigh = cap` and
  `MemoryMax = cap + 12.5%` and persisted across restarts.

### Adding a local model

`AddLocalModel(fd, service, options)` accepts what the user picked in the
file chooser:

- a regular file or a folder opened `O_RDONLY` (`O_DIRECTORY` for folders);
  symlinks inside folders, devices and sockets are refused;
- at most 4 GiB in total and 64 files;
- the format must suit the service: GGUF v2/v3 for `chat`, whisper.cpp or a
  sherpa-onnx folder for `transcription`, and ONNX for the ONNX services
  with the input/output signature the service's model profile requires;
- ONNX models may not use custom operator domains, and external data must
  be a plain file inside the same folder;
- an optional `sha256` must match;
- the files are copied read-only into the account's content store
  (`~/.local/share/enzimos/models/<sha256>`), then verified again by the
  worker before every load. The license is recorded as `user-provided`.

## Examples

Rust (`enzui-ai`):

```rust
let file = std::fs::File::open(path)?;
let page = enzui_ai::ocr(enzui_ai::Image::from_file(&file)?).await?;
println!("{}", page.text);
```

Python (GIO), using a sealed memfd:

```python
import os, fcntl
from gi.repository import Gio, GLib
data = open("scan.png", "rb").read()
fd = os.memfd_create("img", os.MFD_ALLOW_SEALING)
os.write(fd, data)
fcntl.fcntl(fd, fcntl.F_ADD_SEALS,
            fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK)
bus = Gio.bus_get_sync(Gio.BusType.SESSION)
fds = Gio.UnixFDList.new_from_array([fd])
reply, _ = bus.call_with_unix_fd_list_sync(
    "org.enzimos.AI1", "/org/enzimos/AI1", "org.enzimos.AI1.OCR", "Recognize",
    GLib.Variant("(ha{sv})", (0, {"handle_token": GLib.Variant("s", "t1")})),
    GLib.VariantType("(o)"), Gio.DBusCallFlags.NONE, -1, fds)
# Subscribe to Response on reply[0] (or call GetResult) for the text.
```

A complete C example is in `examples/ocr-gio.c`, and a Flatpak manifest in
`examples/flatpak/`.

## Versioning

Interfaces carry `Version` (`u`). Additions are new optional option keys,
result keys, capability ids and methods. Clients ignore unknown result keys,
capability ids, states and error names. A breaking change becomes
`org.enzimos.AI2`, served alongside version 1 for at least two releases.
