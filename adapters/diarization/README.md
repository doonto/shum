# Diarization backends

## Nemotron V3 CPU (recommended for new installations)

`nemotron_worker.py` uses Python 3.10+ stdlib and a local native executable.
Existing configs without `diarization.engine` retain pyannote. Existing explicit
engines and custom adapters are preserved by onboarding.

Supported artifacts:

* Native source: NVIDIA/NeMo-Speech.cpp commit
  `8c15060bf0a71d7ac4f089931f2de65418b37128`, version `0.1.0`.
* Weights: `nvidia/Nemotron-3-Diarization` revision
  `f667ed73aee57d40cc39428eb768b4fd87a0a29e`,
  `Nemotron-3-Diarization.q8_0.gguf`, SHA256
  `08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1`.
* Preset: `v3-offline`, CPU, four compute threads. This is not `--offline`.
  The pinned runtime fixes its compute thread count; other values are rejected.

Install weights only after explicit download consent, using
`shum models install-pinned --role diarization` with the above repo/revision.
The manager downloads only the GGUF, model card (including OpenMDW-1.1
licensing information), and configuration, not unrelated large checkpoints.
It writes the usual `.shum-manifest.json` and rejects untested revisions/hashes.
Model updates must wait for qualification of a new pinned profile.

Existing verified local weights can be imported without network access,
native inference or configuration changes:

```bash
python3 /LOCAL/runtime/RELEASE/scripts/provision-nemotron.py \
  --model /EXISTING/Nemotron-3-Diarization.q8_0.gguf \
  --import-model-to /MODELS/diarization/f667ed73aee57d40cc39428eb768b4fd87a0a29e \
  --import-model-only
```

The helper verifies the pinned SHA256 before and after copying and atomically
publishes the standard model-manager manifest. It refuses an existing
destination. Set the model spec's path to this revision directory explicitly;
the helper never activates it or edits config.

Provision the native runtime separately, after weights are installed:

```bash
python3 /LOCAL/runtime/RELEASE/scripts/provision-nemotron.py \
  --destination /LOCAL/runtime/native/nemotron \
  --model /MODELS/diarization/f667ed73aee57d40cc39428eb768b4fd87a0a29e/Nemotron-3-Diarization.q8_0.gguf \
  --allow-source-download
```

This explicitly consents to fetching pinned source and its ggml submodule.
Requirements: Linux, Git, CMake 3.26+, C++ compiler, build tools, and native
system C/C++/OpenMP libraries. Use `--jobs` to bound build parallelism.
For a previously tested local build, replace `--allow-source-download` with
`--source /SOURCE --build-dir /BUILD`; neither directory remains a runtime
dependency. The destination must be new; provisioning never overwrites a
running installation. Package first-party/ggml shared libraries beside the
binary, retain Apache-2.0 LICENSE/NOTICE, ggml MIT license, and third-party
notices. Do not redistribute weights without preserving their separate
OpenMDW-1.1 terms. Distribution ships this reproducible helper, not an
unqualified native binary.

Provisioning checks source commit, clean tracked files, resolved packaged
libraries and native version, then runs a one-second local PCM16 probe against
the pinned weights. A version/model-info check alone is insufficient: old
runtime builds failed on `pre_ln` at actual inference. The runtime manifest
records successful inference, model hash, preset and hashes of every packaged
binary/library/license. The adapter verifies this manifest and weights on
each invocation.

Configure `engine = "nemotron"`, `program = "python3"`, the installed
`nemotron_worker.py` script, `threads = 4`, and
`args = ["--native-program", "/LOCAL/runtime/native/nemotron/bin/nemo-speech",
"--preset", "v3-offline"]`. Keep the model directory in configured model
storage, not a checkout/cache/study directory. No adapter invocation downloads
anything or changes config.

The CLI accepts `--model DIR_OR_GGUF --input WAV --output JSON --threads 4`
plus the native program and preset above. It requires mono PCM16, 16 kHz WAV.
Native overlapping turns retain numeric IDs as `speaker_N`;
`exclusive_turns` is empty, never fabricated. Silent input may produce empty
turns. The unmodified native response is saved to `OUTPUT.native.json`.
`OUTPUT.normalization.json` records source-backed centered FFT geometry,
duration-specific frame horizon and each permitted endpoint correction.
Starts at/beyond duration and ends beyond the padded horizon plus JSON
rounding fail. Validated output is published atomically.

The native runtime has no operation counters. The adapter reports their
absence explicitly, never synthesizes percentage, rate or ETA, and logs
normalization only after actual inference. Cancellation stays in the parent's
owned process group and terminates its native child; temporary staging is
removed and no result is published on failure. Native diagnostics are not
echoed into application logs.

Run lightweight coverage without weights or a native build:
`python3 -m unittest discover -s adapters/diarization/tests -p test_nemotron.py`.
Native speed evidence does not establish human-annotated diarization accuracy.

## Pyannote Community-1 (legacy/default when engine is absent)

Isolated, self-contained Python CLI adapter that runs offline speaker
diarization on CPU using a locally installed
[`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1)
pipeline. It has no dependency on, and is not imported by, any other adapter
or the Rust codebase — it communicates only through its CLI arguments and
the JSON file it writes.

## Guarantees

* **Offline**: sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
  `HF_DATASETS_OFFLINE=1` before any network-capable library is imported, so
  any accidental attempt to reach the network fails loudly instead of
  silently downloading a model or falling back to another pipeline.
* **CPU-only**: the pipeline is explicitly moved to `torch.device("cpu")`
  regardless of GPU availability, and thread counts are pinned from
  `--threads` via both `torch.set_num_threads` and the standard
  `OMP_NUM_THREADS` / `MKL_NUM_THREADS` / `OPENBLAS_NUM_THREADS` /
  `NUMEXPR_NUM_THREADS` environment variables.
* **No audio upload**: the adapter only ever calls
  `Pipeline.from_pretrained(<local directory>)` with no API token, so there
  is no code path that can reach pyannoteAI's hosted `precision-2` cloud
  pipeline or upload audio anywhere.
* **No silent fallback**: input that isn't 16 kHz mono WAV, a model
  directory missing `config.yaml`, or any pipeline/network failure is
  reported as an explicit error on stderr with a non-zero exit code. The
  adapter never resamples, downmixes, or substitutes a different model
  behind your back, and never writes a partial/corrupt output file.

## Install

The pinned native stack resolves to CPU wheels on Linux with Python 3.10-3.14.
Torch and TorchAudio are both 2.11.0: TorchAudio 2.11 is the newest
published matching release, even though Torch itself has newer releases.
TorchAudio's stable ABI officially supports Torch 2.11 and later, including
2.14, but this environment deliberately pins the same release on both sides.
TorchCodec 0.17.0 supports Torch 2.11 and later. `--torch-backend cpu` selects
CPU wheels for all three with `uv`; without that option, the default PyPI
install can select CUDA-enabled Torch wheels, although inference still runs
on CPU. These pins and wheel resolutions do not establish model inference
compatibility; verify the native imports and pipeline on a newly provisioned
environment before deployment.

Requires Python 3.10+ and `uv`. Run `bash scripts/install.sh` from the
source checkout and choose the installation, settings, projects, and models
directories. The onboarding wizard offers to create this environment after
you consent to the dependency download:

`<installation-root>/runtime/environments/diarization/bin/python`

The shipped script and manifest are under
`<installation-root>/runtime/<release-id>/adapters/diarization/`; the
installed `[diarization].script` config value gives the exact script path.
If you declined setup, rerun `shum --onboarding` or use the shipped
requirements file to prepare only this environment:

```bash
SHUM_ROOT=/absolute/path/to/selected/installation
DIAR_DIR=/absolute/path/to/installed/runtime/adapters/diarization
uv venv "$SHUM_ROOT/runtime/environments/diarization"
uv pip install --python "$SHUM_ROOT/runtime/environments/diarization/bin/python" \
    --torch-backend cpu \
    -r "$DIAR_DIR/requirements.txt"
```

### Download the model (once, requires network + accepting user conditions)

1. Accept the user conditions on the
   [model page](https://huggingface.co/pyannote/speaker-diarization-community-1)
   with a Hugging Face account.
2. Clone the full pipeline repository to a local directory (this bundles all
   submodel weights so the pipeline can run fully offline afterwards):

   ```bash
   git lfs install
   git clone https://hf.co/pyannote/speaker-diarization-community-1 \
       /absolute/path/to/selected/models/diarization
   ```

No further network access is required to run the standalone adapter after
this step. For Shum-managed models, use `shum --setup-models` instead: it
creates and verifies the model manifest and downloads only after your
explicit latest or pinned-revision choice.

## Usage

```bash
"$SHUM_ROOT/runtime/environments/diarization/bin/python" "$DIAR_DIR/main.py" \
    --model /absolute/path/to/selected/models/diarization \
    --input /absolute/16khz/mono.wav \
    --output /absolute/result.json \
    --threads 4
```

This CLI is the one-shot form of the stage protocol in
[../README.md](../README.md): one request from arguments, the result in
`--output`, a human `wrote <path>` line on stdout, one error object on stderr
and exit 1 on failure. Read the output file, not stdout. This adapter has no
`--serve` mode because the pipeline loads once per run and the Rust side starts
it once per job.

* `--model`: absolute path to the local model directory from the step above
  (must contain `config.yaml`).
* `--input`: absolute path to a 16 kHz mono WAV file. Other formats are
  rejected explicitly (no silent resampling/downmixing).
* `--output`: absolute path to write the result JSON to.
* `--threads`: number of CPU threads to use for inference.
* `--segmentation-batch-size` and `--embedding-batch-size`: optional
  pyannote inference batch sizes (both default to 1 for unchanged behavior).
  Larger batches can improve CPU utilization but need more RAM; benchmark
  them on the target machine rather than assuming they meet a time target.
* `--profile`: log stage duration, ten-percent progress markers for long
  stages, total inference time, and structured profile records (below) to stderr without logging audio or
  transcription text. Even without `--profile`, the adapter emits
  `{"event":"shum.progress","version":1,"phase":"embeddings","completed":N,"total":T}`
  as NDJSON on stderr when pyannote's embedding hook reports a new completed
  batch count. Segmentation counters use the same format if its hook provides
  them. These are measured batches, not an elapsed-time estimate. For a 30-minute
  test through `shum benchmark-diarization`, set `args = [
  "--segmentation-batch-size", "16", "--embedding-batch-size", "32",
  "--profile"]` in the `[diarization]` adapter configuration.
* `--preload-audio`: load the full validated WAV once through `torchaudio`
  and pass one in-memory waveform to Community-1. This avoids decoding the
  same file again for every speaker-embedding crop while preserving one
  global speaker timeline. A 30-minute mono 16-kHz float32 waveform uses
  about 110 MiB, plus the model and intermediate activations. Preloading is
  opt-in until its end-to-end CPU timing and turn quality are validated.

### Structured profiling contract

With `--profile`, stderr includes flushed, single-line JSON records with
`event: "shum.profile"`, `version: 1`, `phase`, and `status`. Other stderr
lines remain human-readable; a parent meter must parse JSON lines and filter
by event/version. Stdout and the result JSON schema are unchanged.

* `parameters`: `status: "requested"` before model loading, then
  `"configured"` after batch configuration. `parameters` contains `threads`,
  `requested_segmentation_batch_size`, `requested_embedding_batch_size`, and
  `preload_audio`. The configured record also contains the effective pipeline
  attributes `segmentation_batch_size` and `embedding_batch_size`; an absent
  attribute is `null`, not an assumed value. The default CLI value of 1
  preserves the loaded pipeline's defaults; only non-default CLI values
  override them. `threads` is the CPU thread count applied to the environment
  and, by the default factory, PyTorch. An injected factory must honor it.
  Preload is the selected mode, not proof that waveform loading succeeded.
* `model_loading`, `batch_configuration`, optional `waveform_loading`,
  `result_conversion`, and `result_writing`: `status: "completed"` with
  `elapsed_seconds` measured using `time.perf_counter()` around the operation.
  Model loading includes lazy imports and CPU placement; result writing
  includes atomic file replacement.
* `segmentation` and `embeddings`: `status: "progress"` contains integer
  `completed`/`total` counters from the hook, with duplicate pairs suppressed.
  These records have no duration. The existing `shum.progress` records remain
  available with or without profiling and retain their schema.
* A segmentation or embeddings hook **without** `total` emits a `"completed"`
  record with measured `elapsed_seconds` and `since`, the preceding hook
  boundary (or `"pipeline_start"`). These are wall-clock hook intervals,
  including preparation between boundaries, not isolated neural-network
  timings. The last observed counters are included if available; completion
  does not fabricate a final counter.
* `clustering_assembly`: `"completed"` measures the interval from the
  embeddings completion hook through pipeline return, with `since: "embeddings"`.
  It includes the pipeline's remaining clustering/reconstruction/assembly,
  not result conversion or file writing. It is omitted without that boundary.
* `pipeline_total`: `"completed"` measures the entire pipeline call and
  overlaps its stage intervals; do not sum it with those intervals.

An operation that raises emits `"failed"` with measured `elapsed_seconds`
for its unfinished interval and re-raises the original error. Pipeline
failures emit a failed `pipeline_total` plus the active hook phase when known,
including its last partial counters and `since` boundary. Without an observed
stage, only the total is reported. Completed records already emitted remain
valid; failure never produces a completed result-writing record or a success
fallback. Hard kills cannot emit failure records, so retain prior progress.
Missing hooks produce missing stage durations, never zero placeholders or
estimated timings. A measured zero duration is valid for a short operation.

Profiling uses the existing Community-1 hook (`total`/`completed` counters and
artifact callbacks); it adds no dependency or inference wrapper. It changes
neither the model, speaker algorithm, precision, decoding, language behavior,
nor offline CPU execution. Batch sizes and preloading remain explicit
experimental options. Hook detail depends on the installed pyannote version;
missing detail is not synthesized.

### Experimental Nemotron 3 CPU engine

The [Nemotron 3 Diarization GGUF](https://huggingface.co/nvidia/Nemotron-3-Diarization)
Q8_0 model at revision `f667ed73aee57d40cc39428eb768b4fd87a0a29e`
(SHA-256 `08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1`)
was tested on the same private 1800-second WAV. Official NeMo-Speech.cpp
**v0.1.0** reports the model as compatible via `model info` but fails at
inference with `sortformer: pre_ln transformer variant is not supported`.
A CPU source build pinned to official commit
[`8c15060`](https://github.com/NVIDIA/NeMo-Speech.cpp/commit/8c15060bf0a71d7ac4f089931f2de65418b37128)
supports this V3 architecture:

```bash
git clone https://github.com/NVIDIA/NeMo-Speech.cpp.git /private/nemo-speech-src
cd /private/nemo-speech-src
git checkout --detach 8c15060bf0a71d7ac4f089931f2de65418b37128
git submodule update --init ggml
scripts/build_sentencepiece_static.sh
scripts/configure.sh cpu-diar
cmake --build --preset cpu-diar --parallel 8
```

On this host, the pinned SentencePiece dependency required
`-DCMAKE_POLICY_VERSION_MINIMUM=3.5` for CMake 4 and a compiler
`-include cstdint` flag for GCC 15; both were set in its local CMake
build cache rather than changing upstream model/runtime source. If
`build_sentencepiece_static.sh` fails for either reason after fetching
its source, configure its cache once, then rerun the script:

```bash
cmake -G Ninja -S .deps/sentencepiece-build/source \
  -B .deps/sentencepiece-build/build \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_CXX_FLAGS='-include cstdint' \
  -DCMAKE_BUILD_TYPE=Release -DSPM_BUILD_TEST=OFF \
  -DSPM_ENABLE_SHARED=OFF -DSPM_ENABLE_TCMALLOC=OFF
scripts/build_sentencepiece_static.sh
```

```bash
/private/nemo-speech-src/build/cpu-diar/bin/nemo-speech \
  diarize /private/1800-second.wav \
  --model /absolute/path/to/Nemotron-3-Diarization.q8_0.gguf \
  --device cpu --preset v3-offline --format json \
  --output /private/nemotron-speakers.json
```

The `v3-streaming` geometry **timed out after 610 seconds**. The
`v3-offline` **geometry preset**, which still streams in chunks, finished
in 60.2 seconds and yielded three labels. Do **not** use the separate
`--offline` full-attention flag on a 30-minute recording: its positional
table is limited to about 6.6 minutes. After best label permutation, the
fast preset agreed with the prior PyTorch output on only 71.7% of the
935.8 seconds where both marked a single speaker. It assigned only 1.5
of the PyTorch output's 13.5 seconds for the shortest speaker to the
corresponding label. These are comparisons between *models*, not DER or
proof of which one is right.

The native CLI returns `{"segments":[{"start", "end", "speaker"}]}` with
numeric speaker IDs, **not** this adapter's `turns`/`exclusive_turns`
schema or its verified model-manager protocol. It cannot be selected by
changing only the configured script path. Keep it experimental pending
audio review and a typed adapter with pinned source/model provenance.

### Output format

```json
{
  "turns": [
    {"start": 0.512, "end": 3.221, "speaker": "SPEAKER_00"}
  ],
  "exclusive_turns": [
    {"start": 0.512, "end": 3.221, "speaker": "SPEAKER_00"}
  ]
}
```

* `turns` mirrors pyannote's regular `speaker_diarization` output (overlap
  between speakers is possible).
* `exclusive_turns` mirrors Community-1's `exclusive_speaker_diarization`
  output (non-overlapping, easier to reconcile with transcript timestamps).
* All `start`/`end` values are in seconds relative to the start of the input
  file, rounded to milliseconds.

## Tests

Unit tests are dependency-free (they do not require `torch`/`pyannote.audio`
to be installed): pipeline loading is injected, and format validation is
exercised with real small WAV files built via the standard-library `wave`
module.

```bash
cd adapters/diarization
python3 -m pip install pytest   # if not already available
python3 -m pytest tests/
```
