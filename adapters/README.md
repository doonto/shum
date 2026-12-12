# Adapter stage protocol

The Rust binary starts every model stage as a separate process. This document
is the contract for those processes. Each adapter guide gives the fields, the
model paths and the output schema of that adapter. The contract below gives the
transport, the error rules, the progress rules, cancellation and exit codes.

The contract has one request shape, one result rule and one error rule. The
invocation modes are three ways to move requests. They are not three protocols.

## Modes

| Mode | Requests enter | Results leave | Adapters |
| --- | --- | --- | --- |
| `--serve` (persistent) | newline-delimited JSON on stdin | one JSON line on stdout per request | ASR, alignment |
| one-shot | command-line arguments | result file; stdout is not the result | diarization, ASR, alignment |
| batch file | one JSON file with a `requests` array | one JSON line on stdout per request | alignment |

One-shot is a degenerate persistent worker: one request, then end of input.
A batch file is the same requests in one document, in one process. An adapter
with `--serve` also has a one-shot form (ASR, alignment). Alignment adds the
batch file. An adapter that loads its model once per run needs only one-shot.

### Persistent mode (`--serve`)

* The model loads at most once per process, before the first result that needs
  it. A model load per request defeats the purpose of the mode.
* The worker reads one JSON object per line until stdin closes. A blank line is
  padding, not a request.
* The worker writes exactly one JSON object per request line to stdout and
  flushes it. No header line, no footer line, no summary line.
* `stdout` carries JSON only. All human-readable diagnostics go to stderr.

ASR request line: `{"input": "/absolute/clip.wav"}`.
Alignment request line: `{"key": "...", "request": {...}, "output": "/absolute/out.json"}`,
the same three fields as one alignment batch entry.

Request fields are adapter-specific. A caller sends only fields that the guide
documents, unless the adapter says that it ignores others. ASR ignores extras
such as `index` and `output`, which a caller may add for correlation. Alignment
batch entries are exact: three fields, no more.

### One-shot and batch modes

These modes use the same request objects.

* One-shot reads the request from a file (alignment `--request`) or from
  arguments (ASR and diarization `--input`). The result is the `--output` file.
  The caller reads that file, not stdout: ASR and diarization print a human
  `wrote <path>` line on stdout, and alignment also echoes the result object.
  This mode loads the model once for its one request.
* Batch mode reads `{"schema_version": 2, "resources": ..., "requests": [...]}`
  once and answers every entry on stdout.

A caller of a one-shot adapter reads the output file. A caller of a batch
worker reads one response line per entry.

## Result

* One JSON object per request. The schema is the schema of that adapter and
  does not change between modes.
* One compact line, flushed, so a reader of the pipe sees the response as soon
  as it is ready.
* A result line never reports a failure. A failure is an error object.

## Errors

A failed request is reported exactly once. The machine-readable form is one
error object:

```json
{"error": "human-readable reason", "type": "ExceptionName", "key": "request key when known"}
```

`error` is always present. `type` and `key` are optional.

* In persistent mode the error object is a line on stdout, because the caller
  waits for one response per request.
* In one-shot and batch mode the failure goes to stderr and the process exits
  non-zero. Alignment writes this object. ASR and diarization write a human
  `error: <reason>` line; no caller parses their stderr, so the exit code
  carries the failure.

After a request error the worker either continues with the next request or
stops with a non-zero exit. Both are permitted. The caller reads the pipe until
it has one response object per request or until EOF, and treats an error object
as the failed request. A caller must not require the worker to continue.

Choose the behaviour from the model session, not from convenience:

* Continue when one failed request leaves the loaded model usable. Alignment
  does this in persistent mode, so one bad window does not stop the worker; in
  batch mode the first failing entry ends the batch.
* Stop when the failure can leave the model or the process unusable. ASR does
  this today.

## Progress

Progress is optional and never on by default.

* The caller asks for it (`--progress-events` for alignment). An adapter that
  cannot report progress emits none.
* Each progress line is a JSON object with an `event` field (`progress`,
  `metrics`). It appears before the result line of the request it describes.
* Progress lines contain operations and counters only. They never contain
  transcript text, audio paths or source identifiers.
* A progress line is not a result. A caller counts result and error objects,
  not all lines.

The diarization adapter writes `{"event":"shum.progress",...}` records on
stderr under its own profiling contract. That channel is a diagnostic
sidecar, not stage progress on stdout, and it stays as it is.

## Cancellation

* SIGTERM and SIGINT stop the worker at a point where no output is
  half-written.
* The worker exits 130 and keeps every committed output.
* The worker removes only its own `.partial` files. It never removes a partial
  file that another writer owns.

The alignment adapter implements these rules: it installs a handler for both
signals and returns 130. The ASR and diarization entry points install none, so
SIGTERM ends them through the default disposition: the process is killed by the
signal (shell status 143), not with 130. Their result writes are atomic, so a
committed output is never truncated.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | End of input after zero or more answered requests, or a completed batch. |
| 1 | Startup failure, or a request failure that stopped the worker. |
| 2 | Command-line misuse. `argparse` rejects the invocation; no model loads. |
| 130 | Cancellation by SIGINT, or by SIGTERM for a worker that handles it (alignment). |
| 143 | SIGTERM on a worker with the default signal disposition (ASR, diarization). |

An error line and an exit code both describe the same failure. A caller that
already received an error object does not need the exit code, and a non-zero
exit without an error object means the worker died before it answered.

## Invariants for every adapter

* No network access. A missing model or artifact fails explicitly.
* Absolute paths for every input and output. A model path is a directory or a
  file as that adapter documents.
* Hashes and provenance are verified before use and are not rewritten.
* No silent fallback: no resampling, no substituted model, no invented text,
  speakers or timestamps.
* Editing an external file after the worker read it cannot change the current
  request.

## Current adapters

| Adapter | Entry point | Modes | Guide |
| --- | --- | --- | --- |
| ASR (NeMo, Whisper, Qwen3-ASR) | `adapters/asr/main.py` | `--serve`, one-shot | [asr/README.md](asr/README.md) |
| Diarization (Nemotron, pyannote) | `adapters/diarization/main.py` | one-shot | [diarization/README.md](diarization/README.md) |
| Alignment | `adapters/alignment/worker.py` | `--serve`, one-shot, batch file | [alignment/README.md](alignment/README.md) |

The Rust side currently starts ASR with `--serve` and alignment with
`--batch-request`. The other modes exist for one-off runs, profiling and tests,
and they obey this same contract.
