# shum

`shum` turns long recorded conversations into reviewed, speaker-attributed
text on the CPU. It is a Rust CLI that orchestrates local ASR and diarization
workers, assembles utterances and speaker turns, optionally has an LLM CLI
review the resulting text, and exports the transcript with source links and
explicit uncertainty.

It targets long German, Swiss German and occasional Russian recordings, keeps
the original text beside the reviewed text, and never invents words: gaps and
uncertain speakers stay marked.

**Status:** early implementation, pre-1.0. The unit and adapter tests do not
establish transcription accuracy or throughput on your recordings. Run a short
representative recording before relying on the output, and check uncertain
passages against the audio.

## What it does

* **Whole-file or bounded ASR** on CPU through persistent JSON-lines workers
  (primeLine ONNX by default; NeMo, Whisper and Qwen engines are configurable).
* **Diarization** through a native Nemotron worker or the pyannote adapter.
* **Utterance assembly and speaker attribution** from verified decoder
  emissions and diarization intervals, without inventing word endpoints.
* **Optional LLM review** through Codex CLI, GitHub Copilot CLI or a custom
  program, with crash-safe transport files and idempotent paid work.
* **Resumable projects**: per-stage fingerprints, bounded retries, compaction
  that keeps the exports, and an explicit rerun path.
* **Two programmatic front ends**: a versioned JSON-lines API and an
  authenticated loopback HTTP transport.

## Install

1. Install `ffmpeg`, Rust (`cargo`) and `uv` through their normal package channels.
2. Run `bash scripts/install.sh` from the checkout. It builds the release program, then starts onboarding. Plain `cargo build` only builds: it never prompts or changes your home directory.
3. Choose the local installation directory, then the locations for binaries, settings, projects and models. The suggested layout keeps them together, but they can be separate. An existing directory with `projects/` and `models/` can be adopted without overwriting its data. The interactive wizard registers `shum` in a directory already on `PATH` when possible (usually `~/.local/bin`, or `~/bin` if it is already on `PATH`). If needed, it asks before changing your Bash or Zsh startup files.
4. Configure the isolated adapter environments and model snapshots. Downloads may take several gigabytes and require confirmation. If using pyannote, accept the conditions at [speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) and authenticate `hf`. See [ASR installation](adapters/asr/README.md) and [diarization installation](adapters/diarization/README.md).
5. Choose Codex CLI, GitHub Copilot CLI or a custom LLM CLI, or skip this step. Shum checks the selected tool, not just `gh auth status`. Authentication remains managed by that CLI: Shum does not copy its tokens.

Use `shum` for subsequent commands after registration. Adapter environments are created with the interpreter `[runtime] python` names (default `3.14`). The value applies only when an environment is created: an existing environment keeps its interpreter, so delete its directory and rerun setup to change it. The checkout is source code, not the installation: runtime adapters, environments, model snapshots, personal settings and projects belong in the chosen locations. A first launch without settings starts onboarding in a terminal; a non-interactive launch gives explicit setup instructions instead of waiting for input. The current shell cannot inherit a `PATH` change made by its child; follow the printed `export PATH=...` instruction for this terminal or open a new one. Changing directories never makes a command available by name: `./shum` runs a file in the current directory, while `shum` searches `PATH`.

For a non-interactive layout, pass explicit locations to the installer:

```bash
bash scripts/install.sh --storage-dir /srv/shum \
  --bin-dir /srv/shum/bin --settings-dir /srv/shum/config \
  --projects-dir /srv/shum-projects --models-dir /srv/shum-models
```

Headless layout setup does **not** register a command or edit shell files by default. To opt in, add `--command-dir /absolute/directory` (a directory on `PATH` is convenient). Add `--setup-shell` only together with `--command-dir` to persist a missing `PATH` entry in supported Bash or Zsh startup files. If `shum` is installed but not found by name, repair command registration without reinstalling, downloading models, or probing an LLM:

```bash
/absolute/installed/bin/shum setup-command --command-dir /absolute/directory
```

Omit `--command-dir` to use the installed binary's directory if it is already on `PATH`, otherwise `~/.local/bin` (or `~/bin` when it is already on `PATH`). Add `--installation /absolute/installation/root` before `setup-command` if installation discovery needs help. Add `--setup-shell` with an explicit `--command-dir` to request persistent shell setup. Existing unrelated `shum` files or links are not overwritten.

`--install-dir` is an alias for `--storage-dir`. `SHUM_SETTINGS=/absolute/path/settings.toml` selects an installation explicitly; otherwise Shum uses metadata beside its executable or the small XDG installation locator. The chosen settings directory holds personal configuration. Re-run `shum --setup-llm` to change only the review provider, model or access settings.

## Updating an installation

Run `scripts/install.sh` again with the existing layout. Without a terminal,
provide all five locations and redirect stdin from `/dev/null`:

```bash
ROOT="$HOME/shum"
bash scripts/install.sh --storage-dir "$ROOT" \
  --bin-dir "$ROOT/bin" --settings-dir "$ROOT/config" \
  --projects-dir "$ROOT/projects" --models-dir "$ROOT/models" < /dev/null
```

Use the actual directories if your layout differs. The installer publishes
the runtime bundled with the new binary before replacing the executable,
backs up configuration, and retains model revisions, provider settings,
projects and Python environments. Custom adapters remain custom; managed
adapters are updated to the new runtime. This non-interactive command does not
download models or dependencies or change shell files.

Older bundled adapters are recognized by verifying their runtime directory's
content fingerprint, not by comparing them with the new adapter source.
Locally modified or unrecognized older runtimes remain unchanged; their
adapter paths are preserved rather than overwritten.

Do not update by copying only a newly built executable: each binary expects
its matching runtime version, and startup rejects missing or damaged files.
Do not reinstall while a transcription or other Shum task is running.

`shum models check` reports available newer Hugging Face commits. `shum models update --role qwen` downloads the current revision separately and activates it only after validation. `shum models install-pinned --role qwen` installs the exact immutable revision already configured. Models are never automatically updated on startup.

`shum --setup-models` reopens only model setup and saves each successful choice immediately. The guided download flow uses the four supported production model/adapter combinations; it can keep, install a pinned revision or explicitly resolve the latest revision. Custom and experimental engines remain manual opt-ins and are not silently converted to production defaults.

`shum transcribe recording.mp3` creates a project under the chosen projects directory. `--output my-recording` selects its name; an absolute output path must be inside that directory. Preserve the entire project directory when moving a job: it contains checkpoints and provenance, not just the final text.

## Review provider

The LLM receives **transcript text**, never the audio file. Do not enable it without permission to share the text with its provider. A readiness probe sends only a fixed technical request, not project data, and may consume provider quota. Local login status alone does not prove that a token or model access is still valid.

You can finish onboarding without an LLM. Local ASR and diarization results remain available, but the project waits for review; it does not claim to have produced a reviewed final transcript. A missing CLI, authentication problem, network failure or quota error produces an explicit warning and preserves completed work. Reconfigure the LLM or restore its access, then resume the project. Authentication repair does not repeat path selection or model downloads.

## Projects: status, resume and rerun

```bash
shum project status my-recording
shum project resume my-recording
shum project resume my-recording --input /new/location/recording.mp3
shum project rerun my-recording --step review
shum project rerun my-recording --step asr:flix
shum project rerun my-recording --step diarization
shum project rerun my-recording --step export
shum project run my-recording --step asr:flix
shum project run new-recording --step audio --input recording.mp3
```

Completed workflows compact automatically by default. Their source audio, final
exports, small read-only state and verified `diagnostics.tar.gz` remain; decoded
WAVs, clips and acoustic intermediates are removed. `resume` on a complete
compacted project verifies and returns its retained exports without ASR/LLM
calls. An incomplete conversation review or explicit review rerun can restore
archived checkpoints and reuse ASR/diarization when the required original audio
and checkpoints are available; recovery can send new provider requests. Other stage reruns and controls require a new
project. To retain editable checkpoints after completion, set
`[storage] keep_working_data = true` **before completion**. See the
[recovery conditions](docs/USAGE.ru.md#полная-расшифровка-и-сохранение-проекта).

```sh
shum project compact PROJECT  # explicit cleanup of a completed working project
```

Compaction preserves original filenames and exact raw ASR/paid review bytes in
the compressed diagnostic package. The original MP3 is retained through a hard
link (copied only across filesystems). For old projects whose MP3 is unavailable,
the remaining PCM16 WAV is preserved as verified lossless FLAC, not a fabricated
MP3. Unknown user files are left in place. An interrupted cleanup can be resumed
with the same compact command; incomplete projects are never finalized.

`resume` continues missing work using valid checkpoints. `rerun` starts a new attempt of the selected stage and makes its downstream results stale. Stages include audio preparation, each ASR role, diarization, optional alignment and utterances, review flags, LLM review and export. Bounded/legacy layouts also have chunks; whole-file layouts do not. Rerunning Flix does not repeat primeLine or Qwen; rerunning diarization does not repeat ASR; changing the LLM does not invalidate audio or ASR. An export rerun uses existing review results without calling an LLM.

`project run --step` runs only that stage and its missing prerequisites,
not its descendants. A new project requires `--input`; an existing
project can use its original recording or rebind identical content.
For example, `--step asr:flix` prepares audio and, in bounded layouts, chunks if needed, runs Flix
only, then stops before diarization or review. `--step diarization`
requires audio only, not ASR. Exit 0 for a selected stage means its
checkpoints are ready, not that a final transcript exists. Local
stage-only execution does not run LLM readiness probes.

If the original recording was moved, `resume --input` rebinds its path only after verifying the original input hash. It cannot replace the recording with different audio in the same project.

Previous attempts are retained for inspection, but a stale transcript is not presented as the current result. Review failure leaves accepted responses available for `resume`; use `rerun --step review` when you intentionally want a fresh review. Project state records waiting and failed stages explicitly, and concurrent writers to the same project are rejected.

Workflow commands exit with `0` for a complete transcript, `2` when local results are saved but LLM review is pending, and `1` on an error. Inspect `project status` for the persistent per-stage state; a pending review is not a completed transcript.

The scheduler reads available RAM and cgroup v2 limits before each batch. It selects up to `max_asr_workers` ASR processes using the configurable `[resources]` reserve and per-active-ID peak estimates in the private `config.toml`; these are **estimates, not memory limits or guarantees**. Historical estimates for inactive IDs may remain in the map. Optional `max_parallel_asr_models` caps distinct models at once; `sequential_asr_roles` serializes distinct models without limiting replicas within one ID. Defaults (6000/10500/13500 MiB for primeLine/Flix/Qwen, plus 4096 MiB reserved) come from short CPU runs on one machine. By default one process handles each role. To use multiple independent processes of the same model in a normal job, set `[resources.asr_worker_counts]` (for example `flix = 3`) **and** a measured per-process RAM estimate in `[resources.asr_worker_peak_mib]` (for example `flix = 2600`); the total is capped by `max_asr_workers`. The scheduler assigns disjoint windows to those processes, falls back to one when the requested replicas do not fit RAM, and retains completed windows if interrupted. This is opt-in: the faster Flix CT2 decode has not passed audio-grounded quality review. When even one estimated peak exceeds available RAM, it tries that process with a warning; Linux swap is a last resort and OOM remains possible. Use `--sequential-asr` to force at most one ASR process irrespective of the estimates. Selected hypotheses are inputs to review; the final text can differ, and single-source accuracy remains unverified.

To opt in to verified Accelerate CPU/disk offload, set `resources.offload_dir` to a private directory outside model snapshots (for example an absolute path outside the model snapshots, such as `/srv/shum-offload`). Shum creates it with mode 0700 if missing and requires at least `offload_min_free_mib` free disk space before starting an offloaded worker; the default is 8192 MiB. Once the scheduler has reduced a batch to one worker and that worker's standard RAM estimate exceeds the available budget, it starts Flix or Qwen in offload mode. After a confirmed OOM it also retries either of those workers with offload, if configured. The `resources.offload_roles` list identifies compatible adapters; remove `flix` when selecting an alternative Flix engine without Accelerate support. primeLine and pyannote do **not** support this mode; their processes rely on serial execution and available RAM/swap. Offload estimates (`resources.offload_estimated_peak_mib`, default 6500/7000 MiB) derive from short trials, **not** safe maximum RSS. Flix and Qwen used about 5.0/5.2 GiB peak RSS on one 28-second clip, versus roughly 9.0/11.9 GiB without offload; they ran about 1.8/4.9 times slower. The cache is kept outside pinned model directories, and each newly generated hypothesis records its mode and model revision. A missing or full offload volume fails explicitly without publishing an incomplete window. See [adapter measurements](adapters/asr/README.md).

On Ubuntu, set `resources.supervise_asr_with_systemd = true` to run each ASR adapter as an isolated `systemd --user` service. The CLI then distinguishes a **confirmed** `Result=oom-kill` from timeouts and other errors. After an OOM it retains completed windows, retries up to `oom_retries` times with only one worker and a short backoff, then writes `waiting-resources.json` and stops. A later invocation resumes once available RAM rises by over 512 MiB or `[resources]` changes. When a hard memory limit was set, changing `[resources]` is required: more free RAM cannot raise the cgroup limit. If systemd supervision is disabled or unavailable, worker death is an error and resumption requires a new invocation; the program does not infer OOM from an exit code. The optional `systemd_memory_limit_mib` imposes a hard per-worker cgroup RAM limit; set it only after measuring peaks. A too-small limit **causes** OOM; it does not offload model weights. Neither a systemd service nor the scheduler guarantees that the main CLI survives a global OOM or full swap.

For automatic recovery if **the CLI itself** is killed, run the CLI under a separately configured `systemd --user` service with `Restart=on-failure` and bounded `StartLimitBurst`. Point it at the **same** input, config and output directory so it can resume completed windows. Do not automatically restart jobs left in `waiting-resources.json` without freeing RAM or adjusting the configuration. Windows service integration is not implemented.

While a project is unfinished, its output directory retains decoded audio, adapter responses, stderr, reviews, resource decisions in `resource-events.jsonl` and a manifest so it can resume. Bounded layouts also retain clips. The resource log records worker mode, duration and, where systemd exposes it, peak cgroup memory use (`null` if unavailable); it is not a guaranteed peak-RSS profile. `review-flags.json` records advisory suspicious windows, not silence or permission to delete speech. Successful default finalization moves diagnostic inputs into a verified compressed package and removes redundant working data. Final filenames use the original audio stem: `recording.mp3` produces `recording.txt` and versioned `recording.json` with timestamps, speakers, source-linked text, uncertainty and provenance. Do not publish the project directory: it contains private audio and text.

The source stem is stored in workflow state and survives moving/renaming the
input with `--input`. Files normally live in the project root; names
colliding with internal JSON files (such as `workflow.json`) use its
`exports/` subdirectory instead. CLI completion prints the text path; API
workflow/status responses expose both paths in `exports`. Resuming an old
project archives its generic `transcript.*` files and rebuilds only export
when upstream checkpoints are valid.

To run the historical per-model benchmark without an LLM call, run `cargo run --release -- benchmark-asr recording.mp3 --role flix --output bench-flix`. Repeat with a **new output directory** for `primeline` and `qwen`; for the speaker model run `cargo run --release -- benchmark-diarization recording.mp3 --output bench-dia`. These names resolve under the selected `projects/` folder. For an alternate ASR engine supply both `--program /absolute/path/to/python` and `--script /absolute/path/to/worker.py`. Both benchmarks accept `--threads N` and repeatable `--adapter-arg=VALUE` to override adapter settings for that benchmark only; `benchmark-asr` also accepts `--in-flight N` for an indexed concurrent adapter. For example, to investigate pyannote batch sizes: `benchmark-diarization recording.mp3 --output bench-dia-batched --adapter-arg=--segmentation-batch-size --adapter-arg=16 --adapter-arg=--embedding-batch-size --adapter-arg=32 --adapter-arg=--profile`. `--workers N` runs up to four independent processes of the **same** ASR model on disjoint windows; for multiple workers you must provide a measured `--worker-peak-mib N`. The ASR benchmark rejects the run when `workers × peak + reserve` exceeds available RAM; estimates cannot guarantee safety. To opt in to a successful and quality-checked benchmark's process count in `transcribe`, set the matching `[resources.asr_worker_counts]` and `[resources.asr_worker_peak_mib]` values. The input must be at least 30 minutes long. Shum decodes and prepares the first 1800 seconds, then times model loading plus all 67 overlapping ASR windows (or one diarization pass). `benchmark.json` records elapsed seconds, real-time factor, threads, process count and requests in flight (ASR), adapter hash, pinned revision and `under_ten_minutes`; the command exits non-zero when elapsed time is **600 seconds or more**, or if the model fails. This built-in benchmark threshold is historical, not a workflow acceptance criterion. Preparation is outside model timing; a full job also includes review. Resource events record every completed ASR window's duration and audio length without writing speech into the log. Use `--offload` only to measure the explicitly configured disk mode; results from an incomplete or reused benchmark directory do not count.

## Selecting ASR roles

Select ASR roles for a new or existing project:

```sh
shum transcribe recording.mp3 --output meeting --asr primeline,flix
shum project resume meeting --asr primeline,flix
```

Each invocation without `--asr` uses every ASR role in the **current**
private config, including resume, run and rerun. An explicit `--asr` applies
only to that invocation. The project records the roles used for that run;
it does not save a default for later invocations. One role is supported.
Inactive roles are not launched, verified or sent to LLM
review, and their cached output is retained. Re-enabling a role runs only
missing recognition work and invalidates dependent review/export results.
`flix` names the configured workflow role (Turbo in the optimized profile).
An already-running command is not changed by another invocation: interrupt
it first, then resume its project with the desired selection.

The `[asr.ID]` tables in the private config define the available roles.
Each needs exactly one matching `[[models]]` record; keep exactly one
`diarization` model. Remove both entries to disable a model. IDs use ASCII
letters, digits, `_` or `-` and cannot conflict with project directories
such as `clips`, `reviews` or `exports`. Legacy `primeline`, `flix` and
`qwen` infer their engine; new IDs need `engine = "nemo"`, `"whisper"` or
`"qwen"`. The engine must support the chosen weights: the standard
`adapters/asr/main.py` loads NeMo, Transformers Whisper or Qwen3-ASR,
not arbitrary Hugging Face checkpoints. Keep private config and weights
outside the source checkout; [shum.example.toml](./shum.example.toml)
shows two distinct IDs sharing a Whisper engine. For a personal one-model
installation, keep one ASR `[asr.ID]` and matching `[[models]]` entry,
the diarization model, and an estimate for that ID in
`[resources.estimated_peak_mib]`. No other ASR entry is required.

## Execution plan and operator controls

An execution plan shows known steps, dependencies, attempts and their
current state. Progress measures completed *planned work*, not the
accuracy or completeness of a transcript. A missing duration estimate
must remain unknown; it must not become an invented percentage or ETA.
Parallel work can complete out of order, and adding a check or retrying
work changes the plan and any estimate. A failed or blocked prerequisite
is not a completed transcript even if all scheduled attempts have ended.

Read a project's plan and event journal with `shum project plan PROJECT`
and `shum project events PROJECT --after SEQUENCE`. The journal retains
the history of attempts and artifact selections; reconnecting clients
can request events after their last sequence. Operator controls are
explicit requests, not automatic retries based on diagnostic findings.
Preview a control request before confirming it. A confirmed skip can
leave required preparation or final verification unavailable; inspect
the resulting plan and exports rather than treating a progress percentage
as proof of success. Controls apply to a project, not to the user's
personal model or provider configuration.

Execution limits bound retries and graph extensions. They do not form a
smart controller and cannot establish which hypothesis matches the
audio. The [API reference](docs/API.md) describes the request format and
the [Russian usage guide](docs/USAGE.ru.md) explains terminal operation.

## Quality diagnostics

The workflow produces a private `.quality/report.json` sidecar as artifacts
become available. It measures audio levels and flags suspicious ASR output,
timestamp defects and recorded resource failures. These checks do **not**
prove transcription accuracy, choose text, change audio, invoke another
model or automatically retry recognition. An incomplete report explicitly
lists missing inputs; unavailable telemetry is not treated as a passing check.
Each window's text analysis records `source_status` as `no_sources`,
`single_asr_source` or `multiple_asr_sources_unverified`; accuracy stays
`unverified` in every case. A single hypothesis has no cross-model
corroboration. Agreement among several models does not prove accuracy or
independence. The LLM review prompt states both limitations.
Diagnostic computation budgets, such as `quality.max_chunks` and
`quality.text.max_hypotheses`, limit the offline report only; they do not
cap the number of models in the workflow or discard hypotheses from
review and export. Text diagnostics compute per-role metrics for every
available hypothesis. The default `quality.text.max_hypotheses = 8`
limits only pairwise comparisons: with 12 sources the report contains
12 role metrics and 28 pairs, and lists the other four IDs in
`pairwise_omitted_roles` with a `pairwise_hypothesis_budget` info finding.

```sh
shum project check-quality PROJECT
shum --no-quality transcribe recording.mp3 --output PROJECT
```

Explicit `check-quality` rescans existing prepared audio offline without
re-running project stages. Automatic audio checks use a metadata-based fast
cache; the report records that limitation. Thresholds are configurable
preliminary heuristics, not calibrated accuracy scores. Set
`quality.enabled = false` to disable automatic checks persistently.
The agent API exposes `project.check_quality` and paginated
`project.quality_report`; the existing headless transport forwards both.
Old ASR, review and export checkpoints remain valid when diagnostics are added.
After compaction, read the saved report through `project.quality_report`; explicit
`check-quality` cannot rescan removed working artifacts. Enable working-data
retention before completion when later rescans or stage reruns are required.

## Choosing models

The default profile is primeLine FP32 ONNX with one six-thread worker, and
`[asr.*]` can name NeMo, Whisper/Transformers or Qwen engines with their own
environments. Speed, repetition and speaker-disagreement trials for the
alternative profiles are recorded in [measurement notes](docs/BENCHMARKS.md);
they are one-host results, not acceptance criteria, and several of the
experimental workers they describe are no longer bundled.

`resources.sequential_asr_roles = true` runs different models one after
another; `--sequential-asr` forces one worker. Keep original model snapshots,
derived artifacts and environments in the installation, not the checkout, and
re-provision the whole profile when a source revision changes.

## Adapter protocol

Each persistent ASR process receives `--engine nemo|whisper|qwen --model PATH --threads N --serve`. It reads newline-delimited `{"input":"/absolute/clip.wav"}` requests on stdin and sends one JSON line per clip on stdout: `{"text":"…","language":"de","segments":[{"start":0.0,"end":1.0,"text":"…"}]}`. Times are clip-relative seconds. Optional `max_in_flight = 2..4` on an ASR adapter sends `{"index":N,"input":"…"}` requests concurrently; that adapter **must** return the same integer `index` with each response, including errors, so out-of-order completions are saved against the correct window. Existing adapters default to one in-flight request. A model is loaded once per process (additional same-role processes load their own copy). The diarization process receives `--model PATH --input AUDIO.wav --output RESULT.json --threads N` and writes `{"turns":[…],"exclusive_turns":[{"start":0.0,"end":1.0,"speaker":"SPEAKER_00"}]}` with absolute times. Non-zero exits fail the job; no subprocess may silently fetch a model.

The LLM receives a JSON prompt on stdin and must return JSON `{"segments":[{"index":0,"text":"…","language":"de|ru|mixed|unknown","gap":false}]}` for every requested index. For gaps, set `gap:true` and include `[пропуск]` in text. The example uses the `codex exec` `--output-last-message` option, replacing `{output}` in its arguments with the batch result path. Alternative authorized CLI programs may be configured; authentication and model choice belong to the CLI.

To add subject-specific spelling or formatting rules, set `review_rules = "/absolute/private/rules.txt"` at the **top level** of the per-user `config.toml`. The file is read as text, capped at 64 KiB and included in each LLM request. Rules must not override the no-invention requirement.

The process boundary keeps the Rust scheduler independent from model frameworks. Changing a model within a compatible engine requires a different repo/revision/path in the config, not a Rust change. FFmpeg, Python adapters and the LLM CLI remain independent installations. HTTP API, voice enrollment and Windows setup are later work.

## Architecture

The Rust process owns scheduling, checkpoints and export; each model runs in
its own Python worker, so a model or framework change does not need a Rust
change. [Architecture and data flow](docs/ARCHITECTURE.md) maps the modules,
the stage pipeline, the adapter protocols and the persistence model, and lists
the known layering problems.

## Models and their licenses

Models are downloaded separately and are not distributed with shum. Their
licenses are set upstream; the MIT license here covers the source code only.

| Role | Default repository | License |
| --- | --- | --- |
| ASR | `primeline/parakeet-primeline` | CC-BY-4.0 |
| ASR (optional) | `Flix-AI/flix-swissgerman-full` | Apache-2.0 |
| ASR (optional) | `Qwen/Qwen3-ASR-1.7B-hf` | Apache-2.0 |
| Diarization | `pyannote/speaker-diarization-community-1` | CC-BY-4.0, gated |
| Diarization (optional) | `nvidia/Nemotron-3-Diarization` | OpenMDW-1.1 |
| Alignment (optional) | MMS forced-alignment weights | CC-BY-NC-4.0, non-commercial |

See [NOTICE](NOTICE) for the full list, including the Rust and Python
dependency positions. The optional alignment adapter needs non-commercial
weights; do not redistribute them with a commercial build.

## Development

```bash
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
python -m pytest -q adapters/asr/tests adapters/diarization/tests
python -m pytest -q tests/test_api_integration.py tests/test_execution_integration.py \
  tests/test_headless.py tests/test_conversation_review_integration.py \
  tests/test_project_storage_integration.py tests/test_review_context_integration.py
```

The alignment adapter has its own pinned environment and test manifest under
`adapters/alignment/`. Project policy lives in [AGENTS.md](AGENTS.md):
measure before asserting, keep private data local, and never claim quality
that no ablation established. Documentation rules are in
[docs/document-writing.md](docs/document-writing.md).

## Security

The API token grants full local CLI access, including shell-profile edits
through `installation.setup`. Read [SECURITY.md](SECURITY.md) before exposing
the loopback frontend to anything else on the machine.

## License

MIT, see [LICENSE](LICENSE). Third-party components and model terms are listed
in [NOTICE](NOTICE). No model weights, audio or transcripts are stored in this
repository.

## Documentation

* [Usage guide (Russian)](docs/USAGE.ru.md): installation, complete workflow,
  stage-only execution, recovery.
* [API and headless frontend](docs/API.md): versioned JSON lines and the
  authenticated loopback transport.
* [Architecture and data flow](docs/ARCHITECTURE.md).
* [Measurement notes](docs/BENCHMARKS.md): one-host timings and their limits.
* [Research summary](docs/RESEARCH.md): tested approaches, rejected options
  and missing evidence.
