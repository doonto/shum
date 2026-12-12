# Architecture and data flow

This document maps the process structure of `shum`: what runs where, what is
persisted, and where the boundaries are weak. It describes the current
implementation and its known debt; it is not a specification.

## Shape of the system

Two layers with a process boundary between them:

* **Rust binary** (`src/`): CLI, scheduling, stage fingerprints, retries,
  resource admission, review batching, persistence, export and two programmatic
  front ends. It never links a model framework.
* **Python adapters** (`adapters/`, `scripts/`): one isolated environment per
  model, speaking JSON over stdin/stdout or through a file contract. A model or
  framework change is a configuration and environment change, not a Rust change.

A transcription job is a stage ladder. Each stage has a fingerprint; a stage
whose fingerprint matches and whose output is readable is skipped.

```mermaid
flowchart LR
  CLI[main.rs CLI] --> WF[workflow.rs<br/>stage ladder, fingerprints, project lock]
  WF --> PL[pipeline.rs<br/>audio, ASR, diarization, review, export]
  WF --> EX[execution.rs<br/>attempt journal, budgets, controls]
  WF --> PS[project_storage.rs<br/>compaction and restore]
  CORE[core/*<br/>domain documents, file helpers]
  WF --> CORE
  PL --> CORE
  EX --> CORE
  PS --> CORE
  PL --> AU[audio.rs<br/>ffmpeg/ffprobe]
  PL --> SA[speaker_attribution.rs]
  PL --> UP[utterance_pipeline.rs]
  PL --> CR[conversation_review.rs]
  PL --> MO[models.rs]
  PL --> RE[resources.rs]
  PL --> QC[quality/*]
  PL --> LLM[llm.rs]
  PL --> PR[process.rs]
  PR --> ASR[ASR worker<br/>persistent JSON lines]
  PR --> DIA[diarization worker<br/>one-shot CLI]
  PR --> ALI[alignment worker<br/>batch file or persistent lines]
  PR --> PRV[review provider CLI]
  API[api.rs JSON lines] --> CLI
  HTTP[scripts/shum_headless.py] --> API
  TUI[terminal.rs] --> EX
```

Stage ladder: `audio → chunks → asr:<role>… → diarization →
[alignment → utterances] → review-flags → review → export`.
The alignment and utterance stages exist only when `[alignment]` is configured.

## Data flow

1. **Audio** (`audio.rs`). ffmpeg normalises to 16 kHz mono PCM16. The layout is
   `whole_file` (one ASR source, bounded acoustic windows inside it) or the
   legacy chunk layout (fixed windows with overlap). Clips are hashed by PCM
   samples before a unit is recorded as done.
2. **ASR** (`pipeline.rs`). Up to `resources.max_asr_workers` adapter processes
   run concurrently, each with up to `max_in_flight` requests. Each window is
   written as its own artifact, so a retry never repeats accepted work.
3. **Diarization**. One one-shot CLI per run; the result is stored verbatim and
   also rendered for humans.
4. **Alignment and utterances** (optional). One batch request per block goes to
   the alignment worker; proposals become attributed units, cached by chunk
   fingerprint.
5. **Attribution** (`speaker_attribution.rs`). Units attach to diarization
   activity; review scopes group source-linked fragments for the LLM.
6. **Review flags**. Local heuristics only; they never change text.
7. **Review (paid)**. Batches are sized against a byte budget, sent one request
   per batch to the provider CLI, validated against the requested index set, and
   stored per batch with transport sidecars, so a crash cannot bill the same
   batch twice.
8. **Export**. JSON (schema 2) and text are written to a temporary file, renamed,
   re-read and byte-compared.

## Persisted state

| Path | Owner | Purpose |
| --- | --- | --- |
| `workflow.json` | `workflow.rs` | Stage status, attempts, fingerprint, output hash. |
| `.execution/state.json` | `execution.rs` | Snapshot, attempt graph, control queue, budgets, telemetry and journal counters; atomic write and fsync. |
| `.execution/events.jsonl` | `execution.rs` | Append-only event journal projection, one compact event per line; rebuilt on migration and repaired on damage. |
| `manifest.json` | `pipeline.rs` | Input hash and adapter/model identity used by every fingerprint. |
| `reviews/` | `pipeline.rs` | Accepted and in-flight review results; keeps paid work idempotent. |
| `.quality/` | `quality/` | Advisory diagnostics and a failure marker. |
| `.storage-archive/manifest.json` | `project_storage.rs` | Compaction marker with hashes of archived and removed files. |

Resume is fingerprint matching: the fingerprint hashes model identity, adapter
content, dependency outputs and options. Compaction removes working artifacts
after export while retaining audio, exports and a verified diagnostic archive;
restoring for an explicit review rerun is the only path back.

## Adapter protocols

The process boundary is one contract: JSON on stdout, diagnostics on stderr,
explicit non-zero exit, no network from adapters, no silent fallback. The
contract is in [adapters/README.md](../adapters/README.md). It has one request
shape, one result line per request, one error object, one progress rule, one
cancellation rule and one exit-code table.

The adapters differ only in how they move requests, and each of these modes is
the same contract:

1. **Persistent (`--serve`)**: newline-delimited requests on stdin, one JSON
   line per request on stdout. ASR and alignment use this mode. Rust starts
   ASR this way.
2. **One-shot**: arguments in, the result in a file; alignment also echoes the
   object on stdout. This is a persistent worker with one request and then end
   of input. Diarization and single-clip ASR use this mode, and Rust starts
   diarization this way.
3. **Batch file**: one document with a `requests` array in, one JSON line per
   entry on stdout. This is the persistent request line repeated in one
   document. Rust starts alignment this way.

A request error produces one error object. In persistent mode it is a line on
stdout and the worker may continue; in one-shot and batch mode it is on stderr
with a non-zero exit. A caller counts response objects, not lines, because
optional progress events share stdout. The per-adapter guides ([ASR](../adapters/asr/README.md),
[diarization](../adapters/diarization/README.md), [alignment](../adapters/alignment/README.md))
give that adapter's fields and schemas.

## Programmatic front ends

* `shum api` reads one JSON object per line and answers one line per request.
  Every state-changing method spawns a fresh `shum` subprocess and maps its exit
  code, so the API is a typed RPC shell over the CLI, not an in-process server.
  See [the API guide](API.md).
* `scripts/shum_headless.py` wraps that API in an authenticated loopback HTTP
  transport with a 64 KiB request cap, a 1 MiB response cap and a bearer token
  read from an owner-only file. It is a transport, not a job queue.

## Known structural debt

These are real and visible to contributors; none of them is a correctness bug
today.

* **`pipeline.rs` still holds most stage logic.** The serialized domain
  documents (`WordSpan`, `Hypothesis`, `Turn`, `Diarization`), their validators
  and the generic file helpers (`hash_file`, `read_json`, `write_json`,
  `export_partial_path`, `write_json_with_temporary`) live in `core`, which
  `pipeline` re-exports. `core` depends on no stage module; `workflow`,
  `execution`, `project_storage`, `quality`, `speaker_attribution` and
  `utterance_pipeline` use it directly. `pipeline` keeps the pipeline-specific
  documents (`Transcript`, `FinalSegment`, `JobManifest`, `SpeakerDetails`) and
  the checkpoint policy that writes them, because both are stage policy rather
  than shared weight. `main → workflow → pipeline` is the intended stack.
  `pipeline ↔ workflow` and `workflow ↔ project_storage` remain cycles, and both
  are behavioural, not ownership: `pipeline` writes checkpoints through
  `workflow::Project`, and `project_storage` asks `workflow` which stages to
  compact.
* **Very large functions.** The main transcription routine spans more than a
  thousand lines and contains every stage plus its error paths. Splitting it
  does not remove either remaining cycle, because both edges carry calls, not
  only types.
* **Cache identity comes from embedded bytes.** The alignment package identity
  hashes the adapter modules compiled into the binary, not a constant. For a
  published runtime bundle, a file whose bytes differ from the embedded copy is
  a loud error that names the path, both digests and
  `installation::repair_runtime`; a file inside another bundle is read as it is
  on disk, so saved checkpoints of older bundles still resume. Predecessor
  tables remain, but only as migration data: they list past release identities
  and the exact upgrades that produced identical output, never the current
  identity.
* **Two generations of review code** live side by side: conversation-level and
  legacy per-window prompts and parsers. Both are covered by tests; only the
  conversation path is used for new projects.
* **The event journal no longer grows inside the state document.** Snapshot and
  journal are separate: `state.json` holds the snapshot and is rewritten on a
  transaction, `events.jsonl` is appended in place and never rewritten to add an
  event. Long jobs still append bytes per event, but the state document does not
  grow with event count. The journal is a projection of the state document: a
  damaged file is read as its longest parseable prefix and repaired by the next
  transaction, with one `journal_recovered` event naming what was dropped.
* **Test coverage is uneven.** The pipeline and attribution modules carry most of
  the Rust tests; `main.rs`, `llm.rs`, `process.rs` and `installation.rs` are
  covered mainly through the Python integration suites.

## Testing the architecture

`cargo test --locked` covers the Rust units. `tests/` holds integration suites
that drive the real binary with mock adapters, and each adapter has its own
suite next to the code it tests. The alignment adapter needs its pinned
environment; see `adapters/alignment/requirements-test.txt`.
