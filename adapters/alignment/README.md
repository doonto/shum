# Offline canonical acoustic-support worker

This adapter proposes acoustic support for immutable alternative transcripts.
It does not recognize speech, assign speakers, verify lexical presence, or assert
word starts/ends. Rust owns native actors and utterance construction.
The application can use this worker for legacy windows or bounded selections
from one whole-file ASR source; it never sends unbounded audio to MMS/XLSR.

XLSR character frame ranges must fit between the selected greedy delimiter
frames. Adjacent frames may share 5 ms of receptive-field support; occupying a
delimiter frame rejects the candidate explicitly.

After all backends have contributed, a source-local conservative gate rejects
both endpoints of every conflicting pair if either uncertainty-envelope bound
moves backwards in canonical order. All pairs are compared against the original
candidate snapshot before removal, so rejecting a candidate cannot hide another
conflict. Unresolved units do not reset comparisons. Equal bounds and
forward-moving overlaps remain allowed. Rejections
retain canonical text with empty support and an explicit quality reason; no
coordinates are clamped or units sorted. This additional adapter policy is not
a Rust cross-unit monotonicity requirement and can reject wide valid uncertainty
estimates.

```sh
PYTHONPATH=adapters python -m alignment.worker \
  --request /absolute/request.json \
  --resources /absolute/resources.json \
  --output /absolute/result.alignment.json
PYTHONPATH=adapters pytest -q adapters/alignment/tests
```

## CLI modes

### Opt-in bounded profiling

Add `--profile-output /absolute/new/profile.json` to either CLI mode. The sidecar
contains operation call/failure counts, inclusive and exclusive wall/process CPU
seconds, per-window metadata-only counts, and Linux process-lifetime peak RSS.
It contains no transcript text or source IDs and does not change canonical output
or batch events. Profiling is off by default. The destination must be new and
distinct from canonical outputs.

`--profile-max-windows` defaults to three and accepts 1..16. An oversized batch
is rejected before backend creation. Library callers can use `with Profile(n):`
from `alignment.core`; a later excess window raises explicitly rather than
silently dropping measurements. Audio limits and memory guards still apply.

Sum **exclusive** operation times for a distribution; inclusive parents already
contain their children. Per-window spans cover `run()`, not the subsequent JSON
commit or request read. Global spans include reads and `json_write_fsync`; CLI
`worker` also covers orchestration and stdout. RSS is not stage-local, a delta,
or process-tree memory. CPU includes all process threads. Neither measure is a
quality certificate. Sidecar serialization itself is outside the measurements.
Failures/cancellation retain collected measurements when sidecar writing succeeds;
sidecar write failures remain explicit.

Counts distinguish initial MMS rejects, unresolved units immediately before XLSR,
fallback source calls, additions before the cross-unit gate, and final additions/
unresolved units. These diagnose refinement demand without bypassing gates.

```sh
PYTHONPATH=adapters python -m alignment.worker \
  --batch-request /absolute/batch.json
```

`--request` and `--batch-request` are mutually exclusive. Single mode requires
`--resources` and `--output` and prints the complete schema-1 result. Batch
mode forbids both options: its manifest captures resources and inline requests.

```json
{
  "schema_version": 2,
  "resources": {"schema_version": 1, "mms": {}, "vad": {}},
  "requests": [
    {
      "key": "opaque-window-key",
      "request": {"schema_version": 1, "audio": {}, "sources": []},
      "output": "/absolute/window.alignment.json"
    }
  ]
}
```

The resource/request objects above abbreviate the existing complete schema-1
objects; all their normal model, hash, audio, source and limit fields remain
required. The array is nonempty; entries have exactly three fields. Keys are
nonempty and unique, outputs distinct absolute regular-file destinations with
existing parents. Outputs cannot overwrite the batch or any declared audio,
companion, manifest or model asset. Structural preflight precedes model loading.
Each inline window follows the same schema-1 evidence checks in order; source
text is never truncated. Editing an external resource JSON after capture cannot
change an in-flight batch.

### Persistent mode (`--serve`)

```sh
PYTHONPATH=adapters python -m alignment.worker \
  --resources /absolute/resources.json \
  --serve
```

This is the persistent form of the stage protocol in
[../README.md](../README.md). `--serve`, `--request` and `--batch-request` are
mutually exclusive. Resources come from `--resources` once; `--output` is
forbidden because every request names its own output.

The worker reads one request per stdin line. Each line is one batch entry with
exactly three fields:

```json
{"key": "opaque-window-key", "request": {...}, "output": "/absolute/window.alignment.json"}
```

It writes one flushed line per request to stdout, the same completion object as
batch mode:

```json
{"key":"opaque-window-key","output_sha256":"<SHA256 of committed output-file bytes>"}
```

* The backend is created by the first request that reaches model loading and is
  reused by every later request. One process therefore loads the models once.
  The captured-artifact cache lives for the whole process, not for one request:
  after a captured file changes, every later request that touches it fails with
  `captured source artifact changed` until the worker restarts. Stale output is
  never returned, but the error is session-wide, not request-local.
* A bad line is answered with `{"error": ..., "type": ..., "key": ...}` on
  stdout and the worker keeps serving the next line. A malformed JSON line, an
  entry that fails validation, a model failure on one window, and an output
  write failure are all request errors.
* Blank lines are padding. End of stdin exits 0. SIGTERM or SIGINT exits 130
  and keeps committed outputs.
* Keys are scoped to one request, so the same key can appear on later lines.
  An existing output file is replaced atomically and its hash is reported in
  the result line.
* `--progress-events` works as in batch mode: progress and metrics lines come
  before the result line of the request they describe. `--profile-output` is
  refused with `--serve` because a persistent worker has no window limit.

Structurally invalid input is rejected before model loading, as in batch mode,
and the worker stays alive to answer the next request.

### Whole-source selections

Inline schema-three requests add `selection` while preserving the schema-one
model/evidence rules. The selection binds `source_id`, `source_chunk_index`,
`source_path`, `source_artifact_sha256`, `full_source_text_sha256`,
`text_byte_range`, `source_audio_sha256`, `source_audio_duration`,
`source_audio_global_offset`, integer `sample_range` and `tdt_sha256`.
`audio.path` remains the same full normalized WAV; only the selected samples
are read. Full audio/source/TDT identity is validated before interpreting local
coordinates; UTF-8 ranges must align with complete canonical text units.

Original full-source TDT metadata is validated once, then selected observed
anchors are shifted by the acoustic sample origin. They remain point evidence,
not word starts/ends. Outputs echo the exact selection and retain schema three;
Rust validates it and reconstructs original full-source unit indices/ranges.
No legacy fingerprint alias can admit a source-range output.

The batch captures shared source artifacts once and rejects their mutation.
An exact consecutive full-audio/sample-range/origin/global-window identity hit
reuses MMS/VAD and existing XLSR/Whisper encodings within that backend. It still
decodes each supplied text fragment; encoder/load counters are zero on a hit.
Legacy schema-one requests always keep their original reset/encode behavior.


After each full output is atomically committed, stdout emits exactly one
flushed JSONL event, with no header, complete result, output-path field or
completion footer:

```json
{"key":"opaque-window-key","output_sha256":"<SHA256 of committed output-file bytes>"}
```

Library diagnostics go to stderr. On a window failure, exit is nonzero and the
stderr JSON includes `key`, `error` and `type`. Cancellation exits 130 with
`error: alignment_cancelled` and the current key when known. Already committed
outputs remain intact. Only this process's owned full-filename `.partial`
files are removed; preexisting partials are never deleted.

One backend instance retains MMS and lazily loaded Whisper/XLSR models across
WAVs. All audio emissions, Whisper encoder tensors, waveform/greedy evidence
and per-window metrics are reset before each encode, even for repeated hashes.
VAD and TDT evidence are recomputed/read for each request; transcripts from
different windows or alternative sources are never concatenated. A configured
Whisper encoder artifact remains bound to its declared audio/window identity:
it cannot silently serve a different batch WAV. Omit such a static artifact
for a heterogeneous-audio batch.

Existing available-memory guards run before initial/extra model loads and
window inference, using unchanged resource limits. Batch mode explicitly
retains all loaded models until process exit; it does not unload models or
switch memory policy silently. Per-output `metrics` include
`mms_model_load_calls`, `whisper_model_load_calls`, optional
`xlsr_model_load_calls`, and `resident_models` (`mms`/`whisper`/`xlsr` booleans).
Load counters describe this window: cold loads are one, warm reuse zero.
Encoder counts remain per-WAV, not cumulative; a resident optional model may
have zero encoder calls when that window does not need it.

The bounded public two-WAV check preserved the original 12-source/control
fixture outputs exactly (excluding additive metrics), with 43/43 and 44/44
eligible originals. Its cold completion event arrived at 19.165 seconds;
a distinct 14.160-second single-A WAV completed warm in 2.724 seconds, with
20/21 eligible units in each saved actual hypothesis. All three models were
resident, with zero warm model loads; MMS and XLSR each encoded the second WAV
once, Whisper zero times because compatible single-A TDT was absent. Total
CLI wall time was 22.25 seconds, peak RSS 5,481,632 KiB. Different durations,
source counts and TDT availability mean these timings are not an identical-
workload speedup comparison or a 30-minute throughput certification.

## Bounded CPU bottleneck check (2026-10-04)

Three existing 28-second public windows from the fresh single-PrimeLine
30-minute run were profiled in the existing `alignment-pilot` environment.
Only these three distinct WAVs were used, with pinned local MMS/XLSR weights,
no Whisper, no downloads and no runtime-package changes. Six caller threads
remained the production setting.

The baseline profile measured 18.94 seconds in six encoder forwards: 9.01
seconds in linear layers, 5.03 in convolutions and 2.98 in scaled-dot-product
attention. TorchAudio 2.5.1 already uses scaled-dot-product attention; there
is no manual attention matrix here to replace. Across all three windows,
all-optimal LCS cost 0.197 seconds, VAD 0.129 seconds, forced alignment 0.018
seconds and token merging 0.012 seconds. These are instrumented wall times,
not estimates from recording duration.

Two exact-path changes were retained:

- Construct MMS/XLSR architectures on the meta device and strictly assign the
  unchanged FP32 checkpoint tensors. This avoids initializing random weights
  that are immediately discarded, and avoids copying into a second parameter
  allocation. Missing, mismatched or unmaterialized checkpoint tensors fail.
- Keep one suffix LCS matrix and a rolling prefix row, using the exact LCS
  recurrence. The all-optimal forced matches, possible-source set and cell
  budget remain unchanged. A disjoint 250-by-250 regression measures peak
  Python allocations below 65% of the original two-matrix implementation.

| Window | Baseline wall, seconds | Optimized wall, seconds |
| --- | ---: | ---: |
| 0, cold backend | 16.533 | 15.143 |
| 1, warm backend | 6.642 | 6.444 |
| 2, warm backend | 6.497 | 6.507 |

These comparable cProfile runs preserved the complete saved output exactly,
excluding timing metrics, including floating-point evidence, every source
unit, rejection, proposal and envelope. The cold XLSR load dropped from
1.711 to 0.510 seconds. Warm variation does not establish an encoder speedup.
A final instrumented check also matched all three saved baseline outputs
exactly. Its stage totals were:

| Stage | Wall seconds | Process CPU seconds |
| --- | ---: | ---: |
| MMS forward | 9.421 | 56.050 |
| XLSR forward | 9.437 | 56.320 |
| LCS | 0.088 | 0.243 |
| VAD | 0.129 | 0.327 |
| Forced alignment | 0.019 | 0.103 |
| Token merging | 0.014 | 0.089 |

Process CPU includes all threads; small-stage totals can include concurrent
runtime thread activity. The cold profile also measured 4.35 seconds in
Uroman resource initialization and 1.42 seconds in artifact hashing. These
are mostly one-time costs, not the 67-window throughput bottleneck. Model
identity hashing and package checks remain intact.

A separate three-thread comparison was slower: warm windows took 10.294 and
10.477 seconds. It also changed floating-point output evidence. It was not
adopted; the worker still honors the caller's exact thread count and rejects
counts outside 1..6. Prior FP32/INT8 negative findings remain applicable;
no quantization, attention approximation, threshold change or new model was
introduced.

The measured LCS saving extrapolates to about 2.4 seconds over 67 comparable
windows, plus roughly one second of cold-load savings. These changes cannot
credibly reduce the reported 630-second alignment stage to a roughly
390-second budget. The full 30-minute target remains unmet until the parent
runs a fresh coordinated benchmark against newly derived adapter identities.
No full fixture, deployment, Rust integration or runtime configuration was
changed in this bounded check.

## Runtime dependencies

The explicit runtime manifest is `requirements-cpu.txt`, targeting Linux
x86_64 and CPython 3.14. It selects the matching official Torch 2.11.0 CPU and
torchaudio 2.11.0 CPU wheels with published SHA256 hashes, plus pinned direct
dependencies. This is not a complete transitive lockfile. The earlier mixed
Torch 2.14/torchaudio 2.11 smoke environment was never an installer recipe.
TorchAudio binaries must match Torch's release and CPU build; see the
[official installation guidance](https://docs.pytorch.org/audio/stable/installation.html).

Install only into a dedicated environment, never the personal ASR environment:

```sh
python3.14 -m venv /absolute/new/alignment-environment
/absolute/new/alignment-environment/bin/python -m pip install \
  -r adapters/alignment/requirements-cpu.txt
```

The worker does not install packages or download weights. Resource manifests
must declare the actual package versions and installed VAD asset path/hash.
Missing architecture/API capabilities fail explicitly. Installer compatibility
and application activation remain separate from this standalone adapter.

For targeted tests, install `requirements-test.txt` instead. On CPython 3.14.8
with these wheels all 180 adapter tests pass; six fixtures skip because their
package snapshots are absent. The private helpers the worker imports are still
present in torchaudio 2.11.0: `torchaudio.pipelines._wav2vec2.utils`,
`torchaudio.models.wav2vec2.utils.import_huggingface._get_config` and
`functional.forced_align`. The adapter depends on private architecture
helpers, so a release is verified by running this suite, not assumed.

Runtime parity was measured on the installed private environment. The same
request (30-second German source, saved TDT anchors, the local MMS and XLSR
weights, the frozen calibration) produced 78 units under TorchAudio 2.5.1 and
2.11.0 with identical statuses, proposal intervals and warnings. Character
scores moved by at most 1.4e-05 in absolute value, and the smallest distance
from any score to the decision boundary was 1.23. One source of one language
and one calibration establish compatibility, not general parity: other
languages, longer sources and recalibration remain unmeasured.

Historical CPython 3.11 / TorchAudio 2.5.1 evidence: the approved
24.499-second public German fixture, saved TDT metadata,
frozen calibration and six short controls yielded 42/43 and 44/44 eligible
units, with all six controls rejected. Eligibility and speech-support regions
matched the earlier mixed-runtime baseline across all eight source variants.
One MMS encode, one optional Whisper encode and zero recognitions were used:
13.82 seconds CLI wall time, 2.452 seconds MMS encode, 4,030,484 KiB peak RSS.
This is runtime compatibility evidence, not lexical-presence, native-speaker,
word-timing or deployment certification. Raw floating-point evidence was not
asserted bit-identical, and no threshold was recalibrated.

## Request schema 1

```json
{
  "schema_version": 1,
  "audio": {
    "path": "/absolute/chunk.wav",
    "sha256": "<WAV-file SHA256>",
    "local_window": [0, 24.5],
    "global_offset": 60,
    "global_window": [60, 84.5]
  },
  "sources": [
    {
      "source_id": "opaque-source-identity",
      "source_text_sha256": "<SHA256 of original UTF-8 text>",
      "text": "The original transcript, including formatting.",
      "language": "de"
    }
  ]
}
```

The audio must be mono PCM16 at 16 kHz. Windows describe the whole supplied WAV;
upstream must extract chunks. The WAV hash covers its file bytes. Source IDs
must be unique, the source array nonempty, and canonical source objects must
contain exactly the four fields shown. Empty text is retained with a warning.
Source names never select an engine or imply its role.

Optional `tdt` has `path`, `sha256`, `source_text`, and `model_manifest`
(`path`/`sha256`). Its companion must follow the primeLine schema-1
`tdt_token_emission_anchors` contract, including model provenance,
`token_text_mapping`, audio identity, ordered finite emissions and coordinates.
The model-manifest digest must match the companion. The original source text
need not be one of the requested alternatives.
An optional opaque `source_id` identifies the original TDT producer source.
Self-consistency compares these identities, never engine names or content
equality alone; omitted origin identity is reported as unknown.

Exact raw token concatenation, or exact concatenation after removing only
leading whitespace, supports lexical identity matching. Other reconstructions
produce an explicit unsupported warning and MMS-only behavior. Claimed exact
byte references must cover the source in order without splitting UTF-8.
Emission anchors are never treated as word ends.

Without TDT, the worker reports `tdt_absent_mms_only_limited_coverage_no_asr_backfill`.
It never invokes a recognizer to fill missing metadata. Corrupt requested
companions fail rather than silently falling back.
When optional XLSR is configured, the absence warning instead names
`tdt_absent_mms_xlsr_limited_coverage_no_asr_backfill`; XLSR does not require TDT.

## Resource schema 1

Required fields:

* `schema_version: 1`.
* `mms`: absolute weight `path`, `sha256`, `revision`, `license`, and `manifest`
  (`path`/`sha256`). The pinned manifest contains weight `sha256`, `bytes`,
  `license`, and either `revision` or immutable `source_s3_version`.
* `vad`: absolute path and SHA256 of the installed faster-whisper
  `silero_vad_v6.onnx` asset. The configured file must match the asset the library
  actually uses. VAD is independent and unpadded.
* `runtime_packages`: actual exact versions of `torch`, `torchaudio`, `uroman`,
  `faster-whisper`, and `onnxruntime`; include `ctranslate2` for optional Whisper.
* `language_codes`: explicitly configured uroman language codes, for example
  `{"de":"deu","ru":"rus"}`. Unconfigured languages and unsupported romanizations
  retain their units with rejection reasons. Numbers are not guessed as spoken
  number words.
* `score_boundary`: finite frozen mean-log-character-score boundary.
* `calibration`: object with a nonempty `provenance` description. The worker
  never learns a threshold from the current transcript. A calibration provenance
  is not a claim of independent validation or universal confidence.

Optional `limits` defaults to six threads, 4 GiB minimum available RAM,
30 seconds of audio, and one million LCS cells. Threads cannot exceed six;
available-memory minimum cannot be below 4 GiB; audio cannot exceed 300 seconds;
LCS cells cannot exceed four million. Exceeding a computational limit raises an
error, not a truncated transcript. Linux `/proc/meminfo` supplies the memory
guard. `vad_options.threshold` defaults to the library's 0.5 speech threshold;
`speech_pad_ms` must be zero.

MMS architecture is constructed locally from installed torchaudio's MMS_FA
configuration. Weights are loaded with `weights_only=True` and strict tensor
mapping. No `get_model()` download helper or torch hub is called. One acoustic
encode serves every source in the request.

### Optional German XLSR fallback

The optional resource object `xlsr` has these required fields:

* `directory`: absolute local model directory.
* `model_id`: `jonatasgrosman/wav2vec2-large-xlsr-53-german`.
* `revision`: `4b8a02957378d0f2da2ef74091156b032c485a89`.
* `license`: `Apache-2.0`.
* `languages`: exactly `["de"]`; capability is explicit, not selected by source ID.
* `files`: model asset filename to SHA256 mapping, including
  `pytorch_model.bin`, `config.json`, `vocab.json`, `preprocessor_config.json`
  and every asset listed in the pinned manifest.
* `manifest`: absolute `path` and `sha256`. Its `id`, `revision`, `license`
  and `downloaded_files` array (`name`/`sha256`) must match these resources.
* `score_boundary`: exactly `-8.30246553365141`, the frozen pilot boundary.
* `calibration`: object with a nonempty `provenance`; additional provenance
  fields are retained in output.

The weight SHA256 is
`bff6d75ab89d8ca9cd103df9beb9c10f547501cf5a34aeabea1c8d736c1b81cb`.
Every declared asset is verified even when no fallback is needed. Missing,
corrupt or mismatched requested resources fail explicitly. No assets are
downloaded. The existing CPU runtime manifest supplies all dependencies;
Transformers is not required. Strict local four-submodule mapping permits
only the unused training tensor `wav2vec2.masked_spec_embed`.

Only unresolved units after MMS and optional DTW can receive XLSR proposals.
One lazy XLSR encode per WAV serves all eligible sources; resolved units and
their proposals are untouched. Complete hypotheses are aligned separately to
retain sequence context, never concatenated across alternative sources.
Absent resources, empty sources, resolved sources and unsupported languages
do not trigger this encoder.
The existing available-memory guard is checked again before importing/loading
the extra XLSR backend, using the caller's unchanged `min_available_bytes`.
Insufficient memory fails explicitly. MMS and already-loaded optional Whisper
remain resident during XLSR loading/inference; XLSR is lazily loaded once
and retained for subsequent batch windows. Emissions/greedy
evidence are cached only within a window and reset between WAVs. No allocator
workaround or hidden memory policy is used.

Acceptance requires the frozen score, whole-word identity forced in every
optimal greedy-word LCS, exact character/frame agreement, both observed word
delimiters and independent VAD support. The envelope includes full forced and
greedy character receptive fields and both delimiter receptive fields; VAD
does not shrink it. `Dialogs` and `Dialoges` are not equivalent.

Schema 1 remains actor-agnostic. The added proposal algorithm is
`xlsr_delimited_greedy_ctc_vad`. Its quality includes
`mean_log_character_score`, `forced_character_support`,
`greedy_character_support`, `left_delimiter`, `right_delimiter`,
`phonetic_identity: delimiter_supported_presence_unverified`,
`presenceUnverified: true` and `fullWordPresence: false`. Support arrays and
delimiter intervals use local seconds. Existing evidence references/global
projection apply unchanged; asserted word starts/ends remain null.
The output additionally records `model_provenance.xlsr`,
`metrics.xlsr_encoder_calls`, and, when loaded, `xlsr_load_seconds` and
`xlsr_encode_seconds`. Source IDs, immutable text and formatting are preserved.

The real factory pilot covered two public German hypotheses, six short
controls and four repetition variants: 43/43 and 44/44 eligible, all six short
controls and all eight repeated-word occurrences unresolved. Every previous
accepted proposal was identical. It used one MMS, one Whisper and one XLSR
encode, zero recognitions, 20.22 seconds CLI wall time and 5,611,052 KiB peak RSS.
This validates only the bounded acoustic fallback; no native actor or common
scope proof was performed. The calibration is not independent corpus holdout,
lexical-presence certification, or Swiss-dialect coverage.

### Optional Whisper

Optional `whisper` declares:

* Local `directory`, `revision`, `license`, CPU `compute_type`.
* `files`: every non-hidden model filename and its SHA256, including model,
  tokenizer and config.
* `manifest`: local path/SHA256; its `files` and `revision` must match.

Fallback is evaluated only for unresolved units having forced TDT word matches.
It aligns supplied tokens, with explicit language prefix and leading space,
then uses official timestamp postprocessing. It never calls `transcribe()`.
An acoustic encode is shared across needed alternatives. Whisper is limited to
one input window of at most 30 seconds; upstream must split longer audio.

Optional `whisper.encoder_artifact` supplies a non-pickled float32 `.npy` tensor:
absolute `path`/`sha256`, `shape`, `audio_sha256`, `window` (local),
`num_frames` (samples divided by 160), `ctranslate2` version, `model_files`,
`model_revision`, and `feature_convention` (`faster_whisper_unpadded_v1` or
`faster_whisper_padded_3000_v1`). Cache identity is checked even when no fallback
is needed. CT2 validates model-specific encoder dimensions. No cache is accepted
on audio identity alone.

## Evidence and output

Output schema 1 is `canonical_acoustic_support`. It retains each source's exact
text/hash, lexical UTF-8 byte and Unicode-character references, and ordered
`format_refs` that partition the complete original text, including punctuation
and whitespace. Every lexical unit has null `word_start`/`word_end`, a proposal
array, rejection reasons, local/global support and uncertainty references.
There are no actor fields.

MMS eligibility uses the frozen score boundary and either:

1. Every target character is forced in all optimal greedy-character LCS paths,
   with actual frame intersection; character matches must be contiguous and
   have no adjacent unclaimed greedy characters.
2. A literal word pair is forced in all optimal TDT word LCS paths, with at
   least one real TDT anchor inside the CTC support interval.

The additional greedy-edge guard prevents suffix/prefix evidence, such as
`abhängige` inside `unabhängige` or `не` inside `нет`, from being promoted as
complete word identity. It can lower coverage: the public German fixture's
Turbo `Dialogs` remains unresolved against acoustic `Dialoges` evidence.
Ambiguous repetitions remain unresolved rather than choosing a first match.

Each proposal reports its algorithm, source/audio references, independent VAD
intersection, full uncertainty envelope, and evidence quality. The envelope is
not contracted to VAD support: TDT anchors and raw/post DTW disagreement remain
visible. Support regions are merged by union, not by shifting or uniform
splitting. Degenerate DTW durations remain unresolved; invalid coordinates
fail. Unsupported CTC text exceeding available frames retains every unit.

`presenceUnverified` is always true and `fullWordPresence` always false.
Boundaryless CTC phonetics, TDT self-consistency, model agreement, and returned
forced spans do not prove spoken-word presence. `speech_supported_unit` is not
verified word timing. Actor evaluation belongs outside Python.

Success writes `<full-output-name>.partial`, fsyncs and atomically replaces the
destination; stdout contains one JSON result. Diagnostics and explicit errors
go to stderr. SIGTERM/interrupt exits 130 and removes only an owned partial.
An existing partial from another writer is never removed. WAV mutation during
inference fails. No new fields are sent to an LLM by this standalone adapter.

Public constructed fixtures establish clip ownership, not human word onsets or
biometrically verified speaker identity. Tests of short controls must call this
same factory; constituent pilot control results are not composite certification.
Swiss German, dialects and code-switch accuracy require separate evidence.
Check each resource's model license before deployment; MMS_FA is CC-BY-NC-4.0.
