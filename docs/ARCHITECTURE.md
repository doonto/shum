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
  PR --> ALI[alignment worker<br/>batch file + event stream]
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
| `.execution/state.json` | `execution.rs` | Attempt graph, control queue, budgets, telemetry, event journal; atomic write and fsync. |
| `manifest.json` | `pipeline.rs` | Input hash and adapter/model identity used by every fingerprint. |
| `reviews/` | `pipeline.rs` | Accepted and in-flight review results; keeps paid work idempotent. |
| `.quality/` | `quality/` | Advisory diagnostics and a failure marker. |
| `.storage-archive/manifest.json` | `project_storage.rs` | Compaction marker with hashes of archived and removed files. |

Resume is fingerprint matching: the fingerprint hashes model identity, adapter
content, dependency outputs and options. Compaction removes working artifacts
after export while retaining audio, exports and a verified diagnostic archive;
restoring for an explicit review rerun is the only path back.

## Adapter protocols

The process boundary is sound — JSON on stdout, diagnostics on stderr, explicit
non-zero exit, no network from adapters, no silent fallback — but there are
three protocol shapes under one name:

1. **Persistent ASR**: `--serve`, newline-delimited `{"input": path}` on stdin,
   optional pipelining with `{"index": N}`, one JSON line per clip on stdout.
2. **One-shot CLI**: diarization and single-clip ASR, arguments plus an output
   file.
3. **Batch alignment**: a request file in, a JSON-lines event stream out.

Progress, cancellation and error semantics therefore differ per adapter, and a
new adapter has to imitate one of the three shapes. [ASR adapter
protocol](../adapters/asr/README.md), [diarization adapter
protocol](../adapters/diarization/README.md) and [alignment adapter
protocol](../adapters/alignment/README.md) describe each in full.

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

* **`pipeline.rs` is the workflow and the shared core.** It holds the orchestrator,
  the domain types (`Hypothesis`, `Turn`, `Diarization`) and generic IO helpers,
  and is imported by most other modules. `main → workflow → pipeline` is the
  intended stack; `pipeline ↔ execution` and `workflow ↔ project_storage` are
  cycles.
* **Very large functions.** The main transcription routine spans more than a
  thousand lines and contains every stage plus its error paths. Extracting a
  `core`/`model` module would remove both the cycle and the god module, but it is
  a refactor with a large blast radius in fingerprints and checkpoints.
* **Cache identity is partly hand-maintained.** Some fingerprints contain
  hardcoded SHA-256 values for adapter packages and historical model pins, while
  adapter sources are compiled into the binary. Editing an adapter therefore
  requires updating a constant; a newcomer has no way to verify that the
  constant matches the intended change.
* **Two generations of review code** live side by side: conversation-level and
  legacy per-window prompts and parsers. Both are covered by tests; only the
  conversation path is used for new projects.
* **The event journal grows without bound inside the state document**, which is
  re-validated and rewritten on every transaction. Long jobs therefore do
  quadratic write work; the cost has not been measured.
* **Test coverage is uneven.** The pipeline and attribution modules carry most of
  the Rust tests; `main.rs`, `llm.rs`, `process.rs` and `installation.rs` are
  covered mainly through the Python integration suites.

## Testing the architecture

`cargo test --locked` covers the Rust units. `tests/` holds integration suites
that drive the real binary with mock adapters, and each adapter has its own
suite next to the code it tests. The alignment adapter needs its pinned
environment; see `adapters/alignment/requirements-test.txt`.
