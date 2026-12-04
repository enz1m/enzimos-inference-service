# enzimOS AI worker hosts

Workers run models for `enzimos-inference`. Each one is a separate,
confined process per (runtime, model profile), started by inference with a
connected `AF_UNIX` socketpair on **fd 3** speaking `enzimos-ai-ipc`
(`Role::Worker`).

| Directory | Crate | What |
|---|---|---|
| `confine/` | `enzimos-ai-confine` | Landlock (read-only paths, no writes, no TCP, scoped signals and abstract sockets), seccomp allowlist, no-new-privs, rlimits. Used by every worker. |
| `onnx/` | `enzimos-ai-onnx` (binary `enzimos-ai-onnx`) | ONNX Runtime host: OCR, embeddings, detection, labels, background removal, speech, translation. |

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
| `translation` | none | `texts`, `target`, `options.source` |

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
| `translation` | `translations` (input order, line breaks kept), `source`, `target`, `model` |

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
| `image.segment` | `segment-sam` | `mobilesam-vit-t` | `encoder` → encoder.onnx, MobileSAM TinyViT image encoder exported from [MobileSAM f706ad9](https://github.com/ChaoningZhang/MobileSAM/tree/f706ad9c4eb7f219c00d9050e46328518ffb65d2) (`weights/mobile_sam.pt`), 1×3×1024×1024 input, opset 17 | 27,969,729 | `f04642fac98b9b61597adec652b3f94f5165fafdcb2d2f6cda50615dcf075c2e` | Apache-2.0 ([MobileSAM](https://github.com/ChaoningZhang/MobileSAM), [Segment Anything](https://github.com/facebookresearch/segment-anything)) |
| | | | `decoder` → decoder.onnx, Segment Anything prompt decoder (`SamOnnxModel`, single mask), same export | 16,501,737 | `b2f74183732e1bd499ec8087d8338f4bcd46272dde4d927831ad6488ccd622c0` | Apache-2.0 |
| `speech` | `tts-piper` | `piper-en-us-ljspeech-medium` | `model` → [rhasspy/piper-voices en_US-ljspeech-medium.onnx](https://huggingface.co/rhasspy/piper-voices/resolve/5ec43b186ef915a195d3ddbcfd9916e76c503c3f/en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx) | 63,531,379 | `6f52a751e2349abe7a76735eb09dc1875298c77ea2342ffd2fef79ff81b87f22` | MIT voice (piper-voices); LJ Speech dataset public domain |
| | | | `config` → [en_US-ljspeech-medium.onnx.json](https://huggingface.co/rhasspy/piper-voices/resolve/5ec43b186ef915a195d3ddbcfd9916e76c503c3f/en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx.json) | 4,972 | `141d612cc0a95ed7efc1ca936b845c2364967f2e9217c5dbfcf69fc4d6c65860` | MIT |
| | | | `lexicon` → CMUdict (pinned in `fetch-models.sh`) | see script | see script | BSD-2-Clause-style (CMU) |
| `translation` | `translate-marian` | `opus-mt-de-en`, `opus-mt-en-de`, `opus-mt-fr-en`, `opus-mt-en-fr`, `opus-mt-es-en`, `opus-mt-en-es` | `encoder`, `decoder` (merged, with key/value cache), `tokenizer` (`tokenizer.json`), `config` → Opus-MT 8-bit ONNX exports, pinned in `models.tsv` | see `models.tsv` | see `models.tsv` | CC-BY-4.0 ([Helsinki-NLP Opus-MT](https://github.com/Helsinki-NLP/Opus-MT)) |
| `transcription` | — | existing whisper.cpp path in inference | no ONNX worker | | | |

`model` ids are what `Done.result.model` reports and what catalog v2 offers
should use; profile ids are what the `Load.profile` field names.

### Memory policy

Matting sessions disable the ONNX Runtime arena to bound peak memory. Use the
model catalog's validated peak for admission until a representative local benchmark
is available. The [measurement harness](onnx/tests/measure.rs) records load, first
result, warm result and peak cgroup charge for each profile. The IS-Net model uses
the Apache-2.0 upstream checkpoint exported by rembg.

### Translation

Each model translates one direction; its catalog `languages` are
`[source, target]`, and inference picks the installed model whose primary
language subtags match the request's `source` option and `target`.
`ListLanguagePairs` lists installed directions, then those the verified catalog
offers. With no matching model the request fails with `NotInstalled`.

The worker splits each text at line breaks and sentence ends and encodes each
sentence with the SentencePiece Unigram vocabulary from `tokenizer.json`
(NFKC, highest-scoring segmentation). A sentence exceeding 255 source
tokens returns `TooLarge`. The worker runs the encoder once and decodes
greedily with the merged decoder's key/value cache.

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

`enzimos-ai-onnx --self-test MODEL.onnx` verifies that the runtime can run a
model under confinement and that access outside the worker boundary is refused.

## Speech front end

Piper voices are trained on eSpeak NG phonemes, but eSpeak NG (and
`piper-phonemize`) are GPL-3.0. The worker instead looks words up in
CMUdict (BSD-style, pinned in `models.tsv` as the voice's `lexicon` file)
and maps ARPAbet to the IPA symbols eSpeak's `en` voice produces
(non-rhotic; stress mark before the vowel; LOT/CLOTH split from
PALM/THOUGHT). Unknown words are split into known parts or spelled out;
digits, currency, years, `%` and `&` are expanded to words. Text is split
into sentences and each sentence's audio is resampled to 24 kHz and written
to the pipe as soon as it is ready.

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
