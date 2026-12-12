# primeLine FP32 ONNX worker

`primeline_onnx_worker.py` runs the audited primeLine NeMo TDT export with
`onnx-asr` and ONNX Runtime's CPU provider. It does not load NeMo, export
models, download files, or change the standard adapter. It needs `onnx-asr`
and `onnxruntime` in a dedicated Python environment. The measured setup used
six inference threads and one worker/in-flight clip: three complete
67-window corpus passes took 109.219, 112.804, and 112.541 seconds.
The measured worker's peak RSS was about 3.1 GiB; allow memory headroom for
the host and other engines. These are measurements, not a per-machine guarantee.

## Local-attention whole-file export

`--require-local-attention` selects only a verified FP32 derived export with
`rel_pos_local_attn`, context `[256,256]`, zero global tokens and dynamic time.
The source `.nemo` checkpoint remains unchanged. A wrong or global artifact
fails rather than falling back to chunked recognition or another model.

Attention uses fixed 256-query/768-key overlapping compute blocks, not a
full-duration attention square. The convolution frontend processes bounded
2048-feature-frame cores with eight-frame halos after whole-source feature
normalization. The encoder output and TDT decoder remain one complete source
sequence. Internal compute blocking does not split canonical ASR text.

Development export and verification commands (maintainer-only; these scripts
live in the source checkout, are not copied by `scripts/build-dist.sh`, and need
`torch`, `onnx` and `numpy`. NeMo is not a production runtime dependency):

```sh
python scripts/primeline_local_export.py --help
python scripts/primeline_local_verify.py --help
```

The version-2 provenance manifest binds attention, frontend, runtime, license,
source hash, graph inventory and reference-local verification. The exporter
also preserves the original bias-free projections: NeMo's conversion helper
must not introduce randomly initialized projection biases. Legacy version-1
global artifacts stay valid for old projects without the local requirement.

This change enables long inputs; it is not a quality guarantee. On three
120-second BeMaTaC dialogue excerpts, whole-file local decoding produced
142/841 normalized word errors (16.88%), versus 143 with old 28-second windows
and 117 with global 60-second nonoverlapping windows. No model fine-tuning or
paid review ran in this comparison; whole-file local recognition did not prove
better lexical quality.


## Inputs and provenance

Pass `--model` as the absolute **source directory** containing exactly one
original `.nemo` file, and `--onnx-model` as the absolute derived ONNX directory.
The validated export contains `encoder-model.onnx`, `decoder_joint-model.onnx`,
`vocab.txt`, `config.json`, `export-check.json`, and its externally stored
weights. The exporter used NeMo 3.0.0 / torch 2.14.0+cpu. Its original source
revision was `3f1a9bcb611dfeda53fe74fe5f1a3d5701e8023e`, with source
SHA-256 `1b7f6e4f5dcffabd44464a4f8afbb0688f71ea972c960e19efce36e73494c80f`.
The original export is not bundled with the repository. A portable layout
might put it at `$SHUM_ROOT/models-derived/primeline-onnx/` and the source
at `$SHUM_ROOT/models/primeline/3f1a9bcb611dfeda53fe74fe5f1a3d5701e8023e/`.
The measured runtime used Python 3.13, `onnx-asr` 0.12.0, and
`onnxruntime` 1.30.0; an isolated environment could live under
`$XDG_CACHE_HOME/shum/prime-engine-onnx/.venv`.
`primeline_onnx_requirements.txt` pins all seven packages found in that
environment; install it in a new isolated environment if needed.
These are provenance references, **not** defaults embedded in the worker.
Copy the export and model together to other absolute locations if needed.

Generate a manifest **once** after export, in the derived artifact directory,
without overwriting the source checkpoint:

```sh
python adapters/asr/primeline_onnx_worker.py --engine nemo \
  --model "$SOURCE_MODEL_DIR" --onnx-model "$ONNX_ARTIFACT_DIR" \
  --threads 6 --print-manifest > "$ONNX_ARTIFACT_DIR/.shum-primeline-onnx.json"
```

The exporter creates `export-check.json` with original-source SHA-256,
FP32 initializer types, and the inventory of graph and external-weight sizes.
`--print-manifest` checks the source `.shum-manifest.json` against the Rust
model-manager schema (`repo`, `revision`, `files: {relative-path: sha256}`),
hashes every source file, checks the export's original checkpoint digest, and
generates SHA-256 hashes for every inventoried derived artifact and the audit.
At worker startup, the same source inventory, audit, and **all artifact hashes**
are checked before loading ONNX Runtime. This requires reading several GiB
once per worker start. Do not modify the export after generating its manifest.
An optional pointer **beside the source revision directory** (not inside it;
extra files inside a managed revision invalidate Rust's inventory), named
`.shum-primeline-onnx.json`, can contain
`{"artifact_dir": "/absolute/export/directory"}` (or a safe relative child
path, without `.` or `..`); then `--onnx-model` can be omitted. Use explicit
`--onnx-model` to leave the source model tree untouched.

## Bounded whole-source local runtime

`--require-local-attention` requires the verified v3 FP32 export produced by
`scripts/primeline_local_export.py` and published by
`scripts/primeline_local_verify.py`. The source weights and TDT decoder remain
pinned. A v2 local graph is not a bounded-memory whole-source backend.

`primeline_local_features.py` extracts log-mel features in 2048-frame work units
with preemphasis context, then applies the original global masked normalization.
The frontend uses 2048-feature-frame cores with an eight-frame halo. Each of
24 encoder layers reads immutable previous-layer states in 4096-frame cores
with a 260-frame halo: 256 attention frames plus four convolution frames.
These are internal compute windows, not independent ASR requests. The TDT
decoder runs once on the complete encoded sequence, without resetting state.

FFT, convolution and attention scratch are bounded; the waveform, normalized
features and two encoder-state buffers still grow with source duration. No
intermediate audio copies or per-window tensor files are needed at inference.
The export audit binds graph inventories, FP32 dtypes, preprocessing/runtime
hashes, native boundary probes and short decoded v2 regressions. Numerical
parity does not establish final-transcript accuracy or a quality improvement.

stderr includes `primeline_compute` phase/count/RSS diagnostics; stdout remains
protocol JSON. Test preprocessing edges and global statistics with
`pytest -q adapters/asr/tests/test_primeline_local_features.py` in an environment
containing the pinned runtime, `onnx` and `pytest`.

Encoder-window tests cover attention edges and the frames immediately before,
at and after 1024-, 2048- and 4096-frame cores. They check immutable layer
composition, the sum of attention and convolution halos, and clipped valid
lengths through padded tails. Testing alternative cores does not authorize them
at runtime: the export audit must match the worker's exact geometry and hash.

### Measured encoder-core coalescing

On a retained 360-second speech excerpt, all 24 layers processed the same cached
4501-frame frontend embeddings with six CPU threads. After warming every core,
two counterbalanced `1024,2048,4096,4096,2048,1024` cycles gave these four-sample
whole-encoder timings (not single-layer synthetic timings):

| Encoder core | Median seconds | Observed range | Discarded halo fraction |
| --- | ---: | ---: | ---: |
| 1024 | 34.933 | 33.960–36.291 | 31.61% |
| 2048 | 30.469 | 28.593–36.466 | 18.77% |
| 4096 | 28.641 | 27.641–31.071 | 10.36% |

Every 4096-core sample beat every 1024-core sample; the balanced cycles improved
by 13.69% and 20.76%, with an 18.01% median gain. The timed process peaked at
4.27 GB RSS in a 10 GiB systemd scope with swapping disabled. These measurements
describe this source and host, not a general speed or memory guarantee.
Speech decoding retained exact IDs, anchors, text, tokens, timestamps and UTF-8
companion mappings. Hidden tensors were not bit-identical (maximum absolute
difference `1.02e-5`); decoder parity is not evidence of better transcript quality.

`scripts/primeline_core_publish.py` publishes a measured candidate without
re-exporting weights. It validates the original v3 artifact with its original
audited worker, hardlinks immutable graph files into a new sibling staging
directory, and preserves the original audit and manifest as hash-bound lineage.
It then runs the new audited worker on speech and true attention/core-boundary
probes, requires exact decoder and UTF-8 companion parity under the existing
numerical gates, writes a new profile/manifest, and publishes atomically.
The original artifact and runtime remain unchanged for completed checkpoints.
There is no flag that bypasses audit checks or overrides core geometry.

```sh
"$ONNX_PYTHON" scripts/primeline_core_publish.py \
  --model "$SOURCE_MODEL_DIR" --reference-export "$ORIGINAL_V3_DIR" \
  --reference-worker "$ORIGINAL_AUDITED_WORKER" \
  --evidence "$CORE_BENCHMARK_EVIDENCE_DIR" \
  --destination "$NEW_CORE4096_DIR" --threads 6
```

Evidence contains the counterbalanced `benchmark.json`, completed
`boundaries.json`, reference recognition tensors and alignment companions, plus
the original mono PCM16 speech/control WAVs. The publisher refuses an existing
destination and never changes the source checkpoint or original metadata.
Fresh exports use the same worker geometry and add native reference probes
immediately before, at and after the current core boundary.

## Protocol

```sh
python adapters/asr/primeline_onnx_worker.py --engine nemo \
  --model "$SOURCE_MODEL_DIR" --onnx-model "$ONNX_ARTIFACT_DIR" \
  --threads 6 --serve
```

Send one `{"input": "/absolute/mono-pcm16-16khz.wav"}` per stdin line.
The worker loads ONNX once, processes one request at a time, and writes one
JSON result per request. A malformed request, unsupported WAV, or decoder
failure emits `{"error":"request[N]: ..."}` and exits nonzero. stdout contains
only protocol JSON; diagnostics go to stderr. For one clip, replace `--serve`
with `--input /absolute/clip.wav --output /absolute/result.json`. Output uses
`{"text": "...", "language": null, "segments": [{"start": 0,
"end": seconds, "text": "..."}]}`. Silence returns an empty segment list.

`onnx-asr`'s TDT decoder exposes **token-emission timestamps**, but does not
expose reliable token end times or VAD speech boundaries. The measured
implementation emitted one segment spanning the actual WAV duration. This
worker deliberately preserves that coarse, genuine window timing instead of
inventing word or speech-boundary intervals. It does not silently resample,
downmix, or select a different engine.

### Optional alignment companion

Add `--alignment-metadata` to capture already-computed TDT emissions from the
same recognition pass. Default calls perform no companion writes or extra
audio hashing; recognized text and canonical result JSON remain unchanged.
In single-clip mode the companion is `<output>.alignment.json`. In serve mode,
each request must additionally supply an absolute `"output"` path naming the
canonical result destination; only its companion is written by the worker,
while the canonical result remains on stdout.

Shum requests this companion automatically for fresh verified local-attention
whole-file primeLine conversation runs even when `[alignment]` is absent.
The export consumer uses emissions to associate accepted text with original source
bytes and approximate Native speech envelopes, not word endpoints or voice identities.
Companion changes invalidate only export; cached recognition and paid review remain
valid. Historical results without a companion are not recognized again automatically.

The companion has `schema_version: 1` and `kind: "tdt_token_emission_anchors"`.
It records the WAV SHA-256, sample rate and duration; clip-local seconds with
origin `input_wav_start`, window `[0, duration]` and unknown (`null`) global
offset; source model repo/revision, decoder type and validated artifact-manifest
SHA-256; and `source_text_sha256` of the unchanged recognized UTF-8 text.
`tokens` contains original subword strings, `emission_seconds` and nullable
`text_byte_range` values. These are emissions, not word starts or ends.

When concatenating the original subwords reproduces recognized text directly or
through the pinned onnx-asr decoder's known whitespace normalization,
`token_text_mapping.status` is `exact` and ranges are half-open UTF-8 byte offsets.
Normalized entries retain `original_token`; deleted whitespace emissions remain in
`unmapped_emissions`. Other mismatches are `unsupported`, with reason
`original_subword_concatenation_differs_from_recognized_text`; ranges remain `null`
and raw subwords/anchors are retained without guessing.
Missing/mismatched token arrays, nonfinite, decreasing or out-of-window anchors,
or an input WAV changing during recognition fail explicitly when requested.
Equal emission timestamps are allowed.

Companions are flushed and atomically replaced using
`<output>.alignment.json.partial`. An existing partial is not overwritten or
deleted. Cancellation during publication removes only this call's partial and
preserves the prior companion. Companion and canonical-result publication are
not a single filesystem transaction; consumers must validate content hashes.
No model downloads or additional recognitions are performed.

Run isolated tests with `pytest -q adapters/asr/tests/test_primeline_onnx_worker.py`
from the repository root with `adapters/asr` on `PYTHONPATH`.
