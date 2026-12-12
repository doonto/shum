# ASR adapters (NeMo, Whisper/Transformers, Qwen3-ASR)

A single, self-contained Python CLI adapter (`main.py`) that runs offline,
CPU-only speech-to-text transcription with one of three model families,
selected with `--engine`. It has no dependency on, and is not imported by,
any other adapter or the Rust codebase — it communicates only through its
CLI arguments and the JSON file it writes.

```
python main.py --engine {nemo,whisper,qwen} \
    --model /absolute/local/model/path \
    --input /absolute/16khz/mono.wav \
    --output /absolute/result.json \
    --threads N
```

`--model` is always an absolute path to a *directory* for all three
engines, consistent with how a model manager typically lays out one
directory per local model checkout:

| `--engine` | `--model` expects | Original checkpoint format |
| --- | --- | --- |
| `nemo` | a directory containing exactly one `*.nemo` file | Original NVIDIA NeMo checkpoint (e.g. Parakeet, Conformer) |
| `whisper` | a directory | Local Hugging Face Transformers Whisper checkpoint (e.g. Flix SwissGerman) |
| `qwen` | a directory | Local Hugging Face Qwen3-ASR checkpoint (`Qwen/Qwen3-ASR-*-hf`) |

## Persistent worker mode (`--serve`)

This is the persistent form of the stage protocol in
[../README.md](../README.md), which defines the request, result, error,
progress, cancellation and exit-code rules. This section gives the fields of
this adapter. A caller may add extra request fields such as `index` or
`output` for correlation; this adapter reads `input` only.

Loading a NeMo/Whisper/Qwen3-ASR checkpoint is expensive (seconds, not
milliseconds). A caller that transcribes many short chunks — e.g. a
pipeline splitting long audio into ~28s clips — should **not** invoke
`main.py` once per chunk, since that reloads the model every single time.
Instead, start one persistent worker process per engine/model with
`--serve` and feed it one request per chunk over stdin:

```
python main.py --engine {nemo,whisper,qwen}     --model /absolute/local/model/path     --threads N     --serve
```

* `--input`/`--output` are not used (and are rejected if given) in `--serve`
  mode; there is no single input/output file.
* The model is loaded **exactly once**, immediately after `--model` is
  validated and before the first request is read — not once per request.
* The worker then reads newline-delimited JSON requests from stdin, one
  clip per line:
  ```
  {"input": "/absolute/path/to/clip-0001.wav"}
  ```
  and writes exactly one JSON-lines response per request to stdout, using
  the same `{text, language, segments}` schema as single-clip mode (see
  *Output format* below), e.g.:
  ```
  {"text": "hallo welt", "language": null, "segments": [{"start": 0.0, "end": 1.2, "text": "hallo welt"}]}
  ```
* **stdout carries JSON only** — one compact line per request, flushed
  immediately so a caller reading the pipe sees each response as soon as
  it's ready. All human-readable diagnostics go to stderr instead.
* **On any error** (malformed request line, a request missing/with a
  non-string `"input"`, an input file that fails the 16 kHz mono WAV check,
  or a transcription failure), the worker writes a single
  `{"error": "..."}` JSON line to stdout, logs the same message to stderr,
  and **exits with a non-zero status** — it does not try to keep serving
  after a failure. A caller that wants to keep processing further chunks
  after an error must start a new worker process.
* Blank/whitespace-only stdin lines are ignored (treated as line-protocol
  padding, not requests).
* Closing stdin (EOF) after zero or more successful requests ends the
  worker cleanly with exit code `0`.

Single-clip mode (`--input`/`--output`, no `--serve`) is unchanged and
still supported for one-off transcriptions. It is the one-shot form of the
same contract: one request from arguments, the result in `--output`, the
`wrote <path>` confirmation on stdout and any error on stderr with exit 1.

## Optional CPU/disk offload (`--offload-dir`)

Whisper and Qwen3-ASR can opt in to Accelerate CPU/disk offload. The default
load path is unchanged; NeMo does not support this flag. Explicitly provide
an **absolute, private** cache root outside the original model snapshot:

```bash
SHUM_ROOT=/absolute/path/to/selected/installation
ASR_DIR=/absolute/path/to/installed/runtime/adapters/asr
SHUM_MODELS=/absolute/path/to/selected/models
FLIX_REVISION=your-pinned-model-revision
mkdir -m 700 -p /absolute/private/asr-offload
"$SHUM_ROOT/runtime/environments/flix/bin/python" "$ASR_DIR/main.py" --engine whisper \
    --model "$SHUM_MODELS/flix/$FLIX_REVISION" --threads 4 \
    --offload-dir /absolute/private/asr-offload --serve
```

The same flag works for `--engine qwen` and in single-clip mode. Shum's
Rust scheduler enables it only when `resources.offload_dir` is configured
and its memory policy selects an offloaded worker. The adapter creates a private mode-0700
directory per engine and model revision/path under that root and refuses
symlinks, non-private cache directories, and cache roots inside the source
model snapshot. It never writes into the original checkpoint. Hugging Face
loading remains `local_files_only=True` with the offline environment flags
below. The 2 GiB Accelerate **model placement** budget on CPU is not a
process RSS limit; processors, activations, and temporary weights also use
RAM. Accelerate may read disk-mapped safetensors directly, leaving the cache
directory empty even when `hf_device_map` contains disk-offloaded modules.
Provide enough free disk space for other checkpoint formats.

This mode was checked offline on the pinned original Flix Whisper
(`a9c347a904af5d31b28c537ac732e0618aed6136`) and Qwen3-ASR
(`bcd2b5b7f32b480ab5790554cfa8347f246a14f3`) with Accelerate 1.15,
Transformers 5.17, and CPU PyTorch 2.14. Both generated *exactly* the same
text, language and segments as their existing baseline on the same private
28-second pilot clip; no clip/transcript is included here. With 4 threads:

| Engine | Default peak RSS / total elapsed | Offload peak RSS / total elapsed |
| --- | --- | --- |
| Flix Whisper | ~9.0 GiB / 111 s | ~5.0 GiB / 205 s |
| Qwen3-ASR | ~11.9 GiB / 50 s | ~5.2 GiB / 245 s |

These are single-process peak RSS and wall-clock measurements, not memory
guarantees or parallel-worker benchmarks. Disk offload substantially reduces
resident memory but slows every clip, especially Qwen3-ASR.

## Output format

```json
{
  "text": "full transcription",
  "language": "german",
  "segments": [
    {"start": 0.0, "end": 1.2, "text": "hallo"},
    {"start": 1.2, "end": 2.4, "text": "welt"}
  ]
}
```

* `start`/`end` are seconds relative to the start of the input file.
* `language` is `null` when the model/engine cannot report one (NeMo
  checkpoints are monolingual and expose no language detection).
* `segments` covers the whole file: engines that don't expose sub-segment
  timestamps (Qwen3-ASR on its own, or a NeMo model whose decoder doesn't
  support timestamps) report a single segment spanning `[0, duration]`
  rather than inventing sub-segment timing.

## Guarantees

* **Offline**: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
  `HF_DATASETS_OFFLINE=1` and `HF_HUB_DISABLE_TELEMETRY=1` are set before any
  network-capable library is imported. Hugging Face model and processor
  loading also passes `local_files_only=True` explicitly; NeMo restores
  the given local `.nemo` checkpoint. There is no code path that reaches
  the network to check for or download model updates.
* **CPU-only, PyTorch CPU builds**: `pyproject.toml` pins `torch` to the
  `https://download.pytorch.org/whl/cpu` index for every engine (see
  *Install* below), and each engine explicitly loads its model on
  `"cpu"`/`torch.device("cpu")` by default; in offload mode, Accelerate
  dispatches layers between CPU and local disk (never GPU). Both modes pin
  the intra-op thread count from `--threads` via `torch.set_num_threads`, plus the standard
  `OMP_NUM_THREADS` / `MKL_NUM_THREADS` / `OPENBLAS_NUM_THREADS` /
  `NUMEXPR_NUM_THREADS` environment variables.
* **No silent fallback**: input that isn't 16 kHz mono WAV, a `--model` path
  that doesn't match the selected engine's expected checkpoint shape, or any
  loading/inference failure is reported as a single explicit `error: ...`
  message on stderr with a non-zero exit code. The adapter never resamples,
  downmixes, or substitutes a different model/engine behind your back, and
  never writes a partial/corrupt output file (the JSON is written to a
  temporary file in the same directory and atomically renamed into place).
* **Exact, documented HF/NeMo APIs**: every model-loading and inference call
  below (`ASRModel.restore_from`, `transcribe(..., timestamps=True)`, the
  `automatic-speech-recognition` pipeline's `return_timestamps`/
  `return_language`, `AutoModelForMultimodalLM` +
  `processor.apply_transcription_request` + `processor.decode(...,
  return_format="parsed")`) was verified against the actual `nemo_toolkit`
  and `transformers` source and confirmed importable at runtime; nothing
  here is guessed.

## Install (isolated per-engine `uv` environments)

Requires Python 3.10+ and [`uv`](https://docs.astral.sh/uv/) 0.5.3+.
The Qwen extra retains `librosa>=0.11.0` because librosa 1.0.0 requires
Python 3.12+, while these engines still support Python 3.10.

The three engines pull in large, and sometimes mutually incompatible,
dependency trees (`nemo_toolkit[asr]` bundles its own PyTorch
Lightning/Hydra/OmegaConf stack; `transformers` for Qwen3-ASR requires a
recent `>=5.18.0` release that may not be what `nemo_toolkit` expects).
Run `bash scripts/install.sh` from a source checkout to build the portable
binary and choose its installation, settings, projects, and models directories.
The onboarding wizard offers to prepare separate environments with `uv` after
you consent to the downloads. It writes them under the selected installation
root, **not** under the source checkout:

| Engine | Interpreter after setup |
| --- | --- |
| NeMo | `<installation-root>/runtime/environments/primeline/bin/python` |
| Whisper | `<installation-root>/runtime/environments/flix/bin/python` |
| Qwen3-ASR | `<installation-root>/runtime/environments/qwen/bin/python` |

The active adapter scripts and `pyproject.toml`/`uv.lock` live under
`<installation-root>/runtime/<release-id>/adapters/asr/`. The installed
`config.toml` records their exact paths under `[asr.*].script`. If you
declined environment setup, you can later run `shum --onboarding` and
accept it, or install one environment manually using the shipped manifests.
Run `shum --setup-models` to select supported revisions and confirm each
model download. It leaves custom and experimental adapters unchanged.
Set `ASR_DIR` to the parent of the installed `[asr.flix].script` path:

```bash
SHUM_ROOT=/absolute/path/to/selected/installation
ASR_DIR=/absolute/path/to/installed/runtime/adapters/asr
cd "$ASR_DIR"
uv venv "$SHUM_ROOT/runtime/environments/flix"
VIRTUAL_ENV="$SHUM_ROOT/runtime/environments/flix" uv sync --frozen --no-dev --extra whisper --active
"$SHUM_ROOT/runtime/environments/flix/bin/python" "$ASR_DIR/main.py" --engine whisper \
    --model /absolute/path/to/whisper-checkpoint-dir \
    --input /absolute/path/to/audio.wav --output /absolute/path/to/result.json --threads 4
```

Use `--extra nemo` with `primeline` or `--extra qwen` with `qwen` in the
same commands for the other engines. Set `ASR_DIR` from the current config,
not by sorting runtime release directories: older releases can coexist.

`pyproject.toml` routes `torch`, `torchaudio`, and `torchcodec` to PyTorch's
CPU-only wheel index (`download.pytorch.org/whl/cpu`) for every extra, so a
future transitive audio dependency cannot pull a CUDA wheel from PyPI alongside
CPU Torch. The current NeMo `[asr]` lock contains no TorchAudio or TorchCodec;
on Linux it resolves `torch==2.14.1+cpu`. This checks package provenance, not
NeMo model inference or native imports.

### Obtaining the checkpoints

This adapter never downloads a model itself; obtain each checkpoint ahead
of time with whatever tooling you prefer (`huggingface-cli download`,
`git lfs clone`, NGC, etc.) and point `--model` at the local result:

* **nemo**: a directory containing exactly one original `.nemo` file (a
  single archive), e.g. downloaded from NGC or a Hugging Face NeMo
  checkpoint repository and placed in its own model directory. The
  adapter looks for exactly one `*.nemo` file directly inside `--model`
  and fails explicitly (rather than guessing) if there are zero or more
  than one.
* **whisper**: a full local Transformers checkpoint directory (must contain
  `config.json`, model weights, and the processor/tokenizer files), e.g. a
  `Flix-AI/flix-swissgerman-full`-style local checkout.
* **qwen**: a full local `Qwen/Qwen3-ASR-{0.6B,1.7B}-hf` checkpoint
  directory (must contain `config.json`, model weights, and the processor
  files).

## Usage notes per engine

* **nemo**: loads the checkpoint with
  `nemo.collections.asr.models.ASRModel.restore_from(restore_path=..., map_location="cpu")`
  and transcribes with `model.transcribe([...], batch_size=1, timestamps=True)`.
  Segment-level timestamps are currently only produced by NeMo for
  Parakeet-family models (CTC/RNNT/TDT decoders); for other architectures
  (or older NeMo releases that reject the `timestamps` kwarg) the adapter
  falls back to a single segment spanning the whole file instead of
  guessing sub-segment timing. NeMo checkpoints are monolingual, so
  `language` is always `null`.
* **whisper**: loads the local checkpoint and processor, then uses the
  `automatic-speech-recognition` pipeline (with `device="cpu"` by default;
  Accelerate controls placement in offload mode)
  and calls it with `chunk_length_s=30, return_timestamps=True,
  return_language=True`, which yields chunk-level segments plus a per-chunk
  detected/forced language (Whisper is the only architecture the pipeline
  supports language detection for). If the very last chunk's closing
  timestamp is unresolved (a known Whisper decoding edge case), its `end`
  is filled in with the audio's total duration rather than dropped.
* **qwen**: loads the checkpoint with `AutoProcessor`/
  `AutoModelForMultimodalLM.from_pretrained(..., dtype=torch.float32,
  local_files_only=True)` and transcribes with the documented
  `processor.apply_transcription_request(audio=<local wav path>)` →
  `model.generate(...)` → `processor.decode(generated_ids,
  return_format="parsed")` flow, which returns the detected `language` and
  `transcription` directly. Qwen3-ASR alone does not produce sub-segment
  timestamps (that requires a separate `Qwen3-ForcedAligner` checkpoint,
  out of scope for this single-model `--model` contract), so the adapter
  reports one segment spanning the whole file.

## Tests

Unit tests are dependency-free (they do not require `torch`/`nemo`/
`transformers` to be installed): model loading and inference are injected
via factory/pipeline objects passed into `main.run()`, and WAV format
validation is exercised against small real WAV files built with the
standard-library `wave` module. A few tests intentionally call the real
`default_*_model_factory`/`default_whisper_pipeline_factory` functions to
confirm they raise a clear `AdapterError` (not a raw traceback) when the
corresponding extra isn't installed.

```bash
cd adapters/asr
python3 -m pip install pytest   # or: uv run --with pytest pytest tests/
python3 -m pytest tests/
```
