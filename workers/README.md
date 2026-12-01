# enzimOS AI worker hosts

Workers run models for `enzimos-inference`. Each one is a separate,
confined process per (runtime, model profile), started by inference with a
connected `AF_UNIX` socketpair on **fd 3** speaking `enzimos-ai-ipc`
(`Role::Worker`).

| Directory | Crate | What |
|---|---|---|
| `confine/` | `enzimos-ai-confine` | Landlock (read-only paths, no writes, no TCP, scoped signals and abstract sockets), seccomp allowlist, no-new-privs, rlimits. Used by every worker. |
| `onnx/` | `enzimos-ai-onnx` (binary `enzimos-ai-onnx`) | ONNX Runtime host: OCR, embeddings, detection, labels, background removal, speech. |

Installed path: `/usr/lib/enzimos-ai/enzimos-ai-onnx`. Runtime: the Arch
`onnxruntime-cpu` package (`/usr/lib/libonnxruntime.so.1`, tested with
1.29.0-3), loaded with `dlopen` before confinement; override with
`ORT_DYLIB_PATH` for tests.

## Protocol (inference ↔ worker)

1. Both sides send `Hello { role, version }` (`Role::Worker` from the worker).
2. Inference sends `Load { model, profile, files, threads }` with one
   read-only descriptor per `ModelFile` (`fd` = index in the frame).
   The worker:
   - checks the profile is one it implements and every required role is
     present (extra roles are refused);
   - loads the ONNX Runtime library, then **confines itself** (no
     filesystem access at all, no network, seccomp);
   - reads each model descriptor, hashes it and compares it with `sha256`
     (`Failed{id:0, InvalidInput "model-hash-mismatch"}` on mismatch), then
     builds the ONNX sessions from memory, so even model parsing runs
     confined;
   - replies `Loaded { rss_kib }`, or `Failed { id: 0, … }` and exits.
3. Inference sends `Run(Job)`; the worker replies `Progress` (optional),
   then exactly one `Done` or `Failed` with the job id. One job at a time.
4. `Cancel { id }` while a job runs terminates the ONNX run and answers
   `Failed { Cancelled }`. `Shutdown` or EOF exits.

A crash (signal), OOM kill or exit is the worker's whole failure domain:
inference reports `Internal` (`worker-crashed` / `worker-out-of-memory`) and
starts a new worker for the next job.

### Descriptors on `Run`

| Capability | Frame fd 0 | `Job` fields used |
|---|---|---|
| `ocr`, `vision.detect`, `vision.labels`, `image.remove-background` | sealed input memfd | `input` (`format` `encoded`/`rgba8`/`bgra8`, `bytes`, raw `width`/`height`/`stride`), `options` |
| `embeddings` | none | `texts`, `options.kind`, `options.output` |
| `speech` | **write end of the PCM pipe** (the broker keeps the read end and returns it to the caller) | `texts[0]`, `options.voice`, `options.rate` |

Results follow the introspection XML. Keys whose D-Bus type is `h` hold the
index of a descriptor attached to the `Done` frame: sealed memfds
(`F_SEAL_SEAL|WRITE|GROW|SHRINK`) created by the worker. Boxes are JSON
arrays `[x, y, w, h]` of integers (D-Bus `(iiii)`).

| Capability | `Done.result` |
|---|---|
| `ocr` | `text`, `width`, `height`, `lines` [{`text`, `box`, `confidence`, `block`, `words`? [{`text`, `box`, `confidence`}]}], `language` `"en"`, `model` |
| `embeddings` | `space`, `dimensions`, `count`, `vectors` (inline) or `vectors_fd` (fd index; `count*dimensions` LE f32), `truncated`, `model` |
| `vision.detect` | `objects` [{`label`, `label_id`, `confidence`, `box`}], `vocabulary` `"coco-80"`, `width`, `height`, `model` |
| `vision.labels` | `labels` [{`label`, `label_id`, `confidence`}], `vocabulary` `"imagenet-1k"`, `model` |
| `image.remove-background` | `cutout`/`mask` (fd indices, PNG), `box`, `width`, `height`, `model` |
| `speech` | `sample_rate` 24000, `duration_ms`, `voice`, `model` (PCM already written to the pipe, which the worker closes) |

`label_id` is the class index in the model's vocabulary as a decimal string
(stable within a vocabulary).

### Decode bounds (enforced in the worker, before pixel allocation)

Encoded PNG/JPEG/WebP only; the header is parsed first and images over
`max_side` 16384 or `max_pixels` 40,000,000 fail with `TooLarge` before any
pixel buffer is allocated; the decoder's allocation limit is also set.
Raw `rgba8`/`bgra8` must satisfy `stride >= width*4` and
`stride*height <= bytes <= 160 MiB`. EXIF orientation is applied; boxes are
in oriented image pixels. `region` crops before inference, but results stay
in whole-image terms: boxes are offset back to image pixels, `width`/`height`
are the whole image's, and matting outputs cover the whole image
(transparent outside the region).

## Model profiles

English only. All files are fetched by `workers/onnx/fetch-models.sh` into
`/build/enzimos-ai-models/<model>/` (or `$ENZIMOS_AI_MODELS`) and checked
against the pinned SHA-256 below. Role names are the `ModelFile.role`
values `Load` must carry.

| Capability | Profile id | Model id | Role → file | Bytes | SHA-256 | License |
|---|---|---|---|---:|---|---|
| `ocr` | `ocr-ppocr-v5` | `pp-ocrv5-mobile-en` | `det` → [PP-OCRv5_mobile_det_onnx/inference.onnx](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx/resolve/e6f4fa85f00e168c862bc462aebca69eef9b3d3d/inference.onnx) | 4,826,518 | `a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d` | Apache-2.0 (PaddlePaddle) |
| | | | `rec` → [en_PP-OCRv5_mobile_rec_onnx/inference.onnx](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx/resolve/3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b/inference.onnx) | 7,848,423 | `b5f833dfc5d0eb71da397b4efa06ebeee9b431b690a47d6af40d77d8eabc557f` | Apache-2.0 |
| | | | `dict` → [en_PP-OCRv5_mobile_rec_onnx/inference.yml](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx/resolve/3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b/inference.yml) (its `character_dict`) | 3,964 | `27e91d0582f40168aa218303c76e184bc78fa7a5d105aad0cfbad8458b441067` | Apache-2.0 |
| `embeddings` | `embed-bert-cls` | `bge-small-en-v1.5` | `model` → [BAAI/bge-small-en-v1.5 onnx/model.onnx](https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/onnx/model.onnx) | 133,093,490 | `828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35` | MIT (BAAI) |
| | | | `vocab` → [vocab.txt](https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/vocab.txt) | 231,508 | `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3` | MIT |
| `vision.detect` | `detect-dfine` | `d-fine-s-coco` | `model` → [onnx-community/dfine_s_coco-ONNX onnx/model.onnx](https://huggingface.co/onnx-community/dfine_s_coco-ONNX/resolve/a3cf03147a9b86c78475139115c8ac142577352d/onnx/model.onnx) | 41,535,197 | `cd8a49a945feda6d28c6304ae8ae85c2759ba1d78a5a83a22c5ce8db82ef7238` | Apache-2.0 ([D-FINE](https://github.com/Peterande/D-FINE), [ustc-community/dfine-small-coco](https://huggingface.co/ustc-community/dfine-small-coco)) |
| | | | `config` → [config.json](https://huggingface.co/onnx-community/dfine_s_coco-ONNX/resolve/a3cf03147a9b86c78475139115c8ac142577352d/config.json) (`id2label`) | 6,656 | `9338ef3863d6e95627d4ab06009fa85b1dd523b346b5c3595de2b08862136e99` | Apache-2.0 |
| `vision.labels` | `labels-imagenet` | `mobilenetv4-conv-medium-in1k` | `model` → [onnx-community/mobilenetv4_conv_medium.e500_r256_in1k onnx/model.onnx](https://huggingface.co/onnx-community/mobilenetv4_conv_medium.e500_r256_in1k/resolve/46483fa826d2e19a097d182e35d1988f51c2180b/onnx/model.onnx) | 38,790,007 | `f67257da6f91c00cd1d063a61a377718f004305c1299360a5c077e4c2b02b67a` | Apache-2.0 ([timm](https://huggingface.co/timm/mobilenetv4_conv_medium.e500_r256_in1k)) |
| | | | `config` → [config.json](https://huggingface.co/onnx-community/mobilenetv4_conv_medium.e500_r256_in1k/resolve/46483fa826d2e19a097d182e35d1988f51c2180b/config.json) (`id2label`) | 69,894 | `a0090e6ae4a15aefd9c8e7cab0c4e410874affc9d8a3e9aedbf8939ce3a1a052` | Apache-2.0 |
| `image.remove-background` | `matte-isnet` | `isnet-general-use` | `model` → [rembg v0.0.0 isnet-general-use.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx) | 178,648,008 | `60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a` | Apache-2.0 ([DIS / IS-Net](https://github.com/xuebinqin/DIS)); rembg export MIT |
| `image.remove-background` (small) | `matte-u2net` | `u2netp` | `model` → [rembg v0.0.0 u2netp.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx) | 4,574,861 | `309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8` | Apache-2.0 ([U-2-Net](https://github.com/xuebinqin/U-2-Net)) |
| `speech` | `tts-piper` | `piper-en-us-ljspeech-medium` | `model` → [rhasspy/piper-voices en_US-ljspeech-medium.onnx](https://huggingface.co/rhasspy/piper-voices/resolve/5ec43b186ef915a195d3ddbcfd9916e76c503c3f/en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx) | 63,531,379 | `6f52a751e2349abe7a76735eb09dc1875298c77ea2342ffd2fef79ff81b87f22` | MIT voice (piper-voices); LJ Speech dataset public domain |
| | | | `config` → [en_US-ljspeech-medium.onnx.json](https://huggingface.co/rhasspy/piper-voices/resolve/5ec43b186ef915a195d3ddbcfd9916e76c503c3f/en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx.json) | 4,972 | `141d612cc0a95ed7efc1ca936b845c2364967f2e9217c5dbfcf69fc4d6c65860` | MIT |
| | | | `lexicon` → CMUdict (pinned in `fetch-models.sh`) | see script | see script | BSD-2-Clause-style (CMU) |
| `translation` | — | not installed | see "Translation" below | | | |
| `transcription` | — | existing whisper.cpp path in inference | no ONNX worker | | | |

`model` ids are what `Done.result.model` reports and what catalog v2 offers
should use; profile ids are what the `Load.profile` field names.

### Model choices that changed during M4

- **Detection:** D-FINE-N (15 MB) gave only duplicate 0.4–0.5 boxes on the
  fixtures (reproduced with Python ORT, so not a preprocessing bug); D-FINE-S
  (42 MB) gives one clean 0.89 box. D-FINE-S is the default.
- **Background removal:** BiRefNet-lite (MIT, 224 MB) needs ~12 GiB peak and
  ~15 s per image on 2 cores at its fixed 1024² input, so it is not usable.
  IS-Net general use (Apache-2.0) peaks under 1 GiB with the CPU arena off
  and takes ~2 s; U²-Net-p (4.6 MB) is the small, fast, lower-quality
  alternative. Matting sessions run without the ORT arena.
- The onnx-community `ISNet-ONNX` card says AGPL-3.0; the weights used here
  are rembg's export of the upstream DIS `isnet-general-use` checkpoint, whose
  repository is Apache-2.0. Do not substitute the onnx-community files.

### Expected memory and timing (measured; M2 uses these as expected peaks)

Release build, workstation (i9-12900K) pinned with `taskset -c 8,10` to two
P-cores, `threads=2`, one worker per row in its own `systemd-run --user
--scope`; **peak** is that scope's `memory.peak`. Load = `Load` sent →
`Loaded` (includes hashing the files). First/warm = `Run` sent → `Done`.
Reproduce with `workers/onnx/tests/measure.rs` (command in its header).
Timings varied by up to ~40% between runs on this machine (turbo); the
Surface (i5-7200U) should be expected at roughly 2× these times.

| Profile / model | Input | Load | First | Warm | Peak |
|---|---|---:|---:|---:|---:|
| `ocr-ppocr-v5` / `pp-ocrv5-mobile-en` | 1920×1080 screenshot, 36 lines | 0.11 s | 1.29 s | 0.8–1.3 s | 516 MiB |
| | 4000×3000, 30 tiled pages | | 4.1 s | 4.1 s | 628 MiB |
| `embed-bert-cls` / `bge-small-en-v1.5` | 1 query | 0.33 s | 7 ms | 7 ms | 323 MiB |
| | 32 sentences | | 118 ms | 117 ms | 331 MiB |
| `detect-dfine` / `d-fine-s-coco` | 480×360 photo | 0.27 s | 188 ms | 174 ms | 209 MiB |
| `labels-imagenet` / `mobilenetv4-conv-medium-in1k` | 480×360 photo | 0.12 s | 25 ms | 25 ms | 163 MiB |
| `matte-isnet` / `isnet-general-use` | 400×480 photo | 0.46 s | 1.51 s | 1.53 s | 717 MiB |
| | 4000×3000 photo | | 2.23 s | 2.21 s | 761 MiB |
| `matte-u2net` / `u2netp` | 400×480 photo | 0.06 s | 263 ms | 256 ms | 297 MiB |
| `tts-piper` / `piper-en-us-ljspeech-medium` | 15-word sentence | 0.95 s | 196 ms | 186 ms | 247 MiB |

Suggested `expected_peak_mib` for admission (measured peak + ~25%, rounded
up): OCR 800, embeddings 420, detect 270, labels 210, IS-Net 960, U²-Net-p
380, Piper 320. Image profiles grow by roughly 8 bytes per input pixel
(RGBA + RGB copies; mattes add the full-size mask and PNG output), so a
40 MP input adds about 300 MB to these numbers; inference may scale the
reservation by `Input.width*height` when the broker knows it, or use the
40 MP bound. `Loaded.rss_kib` is the resident size after load (OCR 66 MiB,
embeddings 216 MiB, detect 117 MiB, labels 136 MiB, IS-Net 412 MiB,
U²-Net-p 48 MiB, Piper 178 MiB).

### Translation

Not installed in v1. The plan's choice is Bergamot (Marian int8, MPL-2.0
models), which is a separate C++ runtime and worker (`workers/translate/`)
with its own packaging and ISA qualification. ONNX Marian exports (opus-mt)
would also need a SentencePiece tokenizer and an autoregressive decoder
loop in this host; neither fits the M4 time box. `translation` therefore
reports `NotInstalled` (no catalog offer yet).

## Confinement

Applied once, single-threaded, after the ONNX Runtime library is loaded
and before the model files or any job input are read:

- `PR_SET_NO_NEW_PRIVS`, not dumpable, `RLIMIT_CORE=0`, `RLIMIT_NOFILE=64`,
  `RLIMIT_FSIZE=256 MiB` (bounds output memfds), `RLIMIT_MEMLOCK=0`.
- Landlock (best effort up to ABI 6, **ABI ≥ 4 required**, the worker exits
  otherwise): no filesystem rights at all, TCP bind/connect denied,
  signals and abstract Unix sockets scoped to the worker.
- seccomp allowlist (`EPERM` otherwise): no `socket`, `execve`, `fork`
  (`clone` only with `CLONE_THREAD`; `clone3` → `ENOSYS`), no `PROT_EXEC`
  mappings, `kill`/`tgkill` only to itself, `prctl` only for thread names,
  VMA names and no-new-privs.

Qualified with the real ORT 1.29 thread pool on Linux 6.18 LTS (Landlock
ABI 7): every integration test was run under `strace -ff -Z` through
`ENZIMOS_AI_TEST_WRAPPER`; after confinement the only failing calls were
`clone3` (`ENOSYS`, by design), `futex` `EAGAIN`, and the `EPIPE` of the
closed-reader speech test. `enzimos-ai-onnx --self-test MODEL.onnx` repeats
the probe on any machine: it confines, runs the model with a two-thread
pool, then shows that opening files, sockets, exec and signalling the parent
are refused.

## Speech front end

Piper voices are trained on eSpeak NG phonemes, but eSpeak NG (and
`piper-phonemize`) are GPL-3.0. The worker instead looks words up in
CMUdict (BSD-style, pinned in `models.tsv` as the voice's `lexicon` file)
and maps ARPAbet to the IPA symbols eSpeak's `en` voice produces
(non-rhotic; stress mark before the vowel; LOT/CLOTH split from
PALM/THOUGHT). Unknown words are split into known parts or spelled out;
digits, currency, years, `%` and `&` are expanded to words. Text is split
into sentences and each sentence's audio is resampled to 24 kHz and written
to the pipe as soon as it is ready. A Whisper base.en round trip of a
55-word passage transcribed every word correctly.

## Fuzzing the intake path

`workers/onnx/fuzz` (cargo-fuzz, standalone workspace) has two targets:
`image_intake` (format sniffing, header bounds, PNG/JPEG/WebP decode, EXIF
orientation, raw RGBA/BGRA layouts, region crop) and `wav_intake` (RIFF
chunk walking, PCM bounds). The toolchain must be ≥ 1.95; with only an older
nightly, `RUSTC_BOOTSTRAP=1 cargo +stable fuzz …` works.

```sh
cd workers/onnx
mkdir -p fuzz/corpus/image_intake fuzz/corpus/wav_intake
for f in tests/fixtures/*.png tests/fixtures/*.jpg; do
  (printf '\000'; cat "$f") > "fuzz/corpus/image_intake/$(basename "$f")"
done
# Release gate: 24 h on the image decoder, one core each, in parallel.
RUSTC_BOOTSTRAP=1 cargo +stable fuzz run -O image_intake -- \
  -max_total_time=86400 -rss_limit_mb=2048 -max_len=262144 -jobs=4 -workers=4
RUSTC_BOOTSTRAP=1 cargo +stable fuzz run -O wav_intake -- -max_total_time=86400 -rss_limit_mb=1024
```

The first byte of each `image_intake` input selects the format (encoded,
`rgba8`, `bgra8`) and an optional region, so one corpus covers all paths.
