# Agent API and headless frontend

Shum exposes a local, non-interactive JSON-lines API. The CLI and HTTP
frontend use the same workflow checkpoints, project locks and path
boundaries as interactive Shum. These are synchronous operations, not a
durable HTTP job queue. Models and provider authentication are never
installed or repaired implicitly by a read-only request.

## JSON-lines transport

Build/install Shum first, then select the installation or configuration:

```bash
printf '%s\n' \
  '{"version":1,"id":"status-1","method":"installation.status","params":{}}' \
  | shum --installation "$HOME/shum-local" api
```

One UTF-8 JSON object per line; each line produces one response on stdout.
Diagnostics go to stderr. A request has `version: 1`, a nonempty string
`id` of at most 128 UTF-8 bytes, a `method`, and an object `params`.
Unexpected request/parameter fields fail explicitly. Include `params`
even when empty for compatibility with the headless frontend.

Success:

```json
{"version":1,"id":"status-1","result":{"state":"configured"}}
```

The example omits additional diagnostic fields. `configured` means the
configuration and installation layout can be loaded, **not** that ASR,
all model files or external LLM access are ready.

Failure:

```json
{"version":1,"id":"status-1","error":{"code":"invalid_params","message":"unknown configured model role","data":null}}
```

Inspect `result` or `error`, not just process status. The API process exits
1 if any line fails, but keeps accepting later lines. An oversized or
unparseable line has `id: null` because correlation cannot be trusted.
Requests are limited to 64 KiB including the line ending; responses to
1 MiB. A single workflow operation may take hours.

## Methods

| Method | Parameters | Effect |
| --- | --- | --- |
| `installation.status` | `{}` | Read configuration/layout state; no network or LLM probe |
| `installation.setup` | `installation`, `bin`, `settings`, `projects`, `models`: absolute directory strings; optional `command_dir`: absolute directory string, `setup_shell`: boolean (requires `command_dir`) | Explicit non-interactive layout setup; no model downloads/provider login |
| `models.verify` | Optional `role` | Offline pinned-revision/file-integrity verification; inspect `all_verified` and each model |
| `project.status` | `project`: name or path under configured projects root | Read workflow stages |
| `project.plan` | `project` | Read known execution graph, attempts and progress without starting work |
| `project.events` | `project`, optional `after` (last seen event sequence), `limit` (page size) | Read durable events after a sequence; use `next_after` to reconnect |
| `project.compact` | `project` | Finalize a completed working project offline; returns `storage` with `before_bytes`, `after_bytes`, `reclaimed_bytes`, `already_compacted` |
| `workflow.control_preview` | `project`, `request`: versioned control request | Validate and preview its effects without applying them |
| `workflow.control` | `project`, `request`: versioned control request | Submit an explicitly confirmed control request |
| `project.check_quality` | `project` | Rescan existing project artifacts offline; returns a compact advisory summary, never invokes ASR/LLM |
| `project.quality_report` | `project`, optional `offset` (default 0), `limit` (default 10, 1–50) | Read a page of saved per-window diagnostics without recomputing |
| `workflow.start` | `input`: MP3 path, `project`, optional `sequential_asr`, `language` | Start or continue complete workflow |
| `workflow.resume` | `project`, optional `input`, `sequential_asr`, `language` | Resume valid checkpoints; replacement input must have identical content |
| `workflow.rerun` | `project`, `step`, optional `sequential_asr`, `language` | Invalidate selected stage and descendants, then continue complete workflow |
| `workflow.step` | `project`, `step`, optional `input`, `sequential_asr`, `language` | Run selected stage and missing prerequisites only |

Successful full exports compact projects automatically unless
`[storage] keep_working_data = true` is configured before completion. Incomplete,
failed, interrupted and pending-review projects retain their working checkpoints.
`project.status` and workflow results expose `storage.compacted`. Finalization
does not invoke ASR, alignment, diarization or a provider and never changes final
TXT/JSON bytes or original export filenames.

Compacted projects keep exact source audio under `retained-audio/`, final exports,
independent diarization exports, small workflow/manifest/execution state and saved
quality reports. `diagnostics.tar.gz` stores exact raw ASR/paid-review files and
provenance under original relative paths; `index.json` contains member SHA-256s.
The marker `.storage-archive/manifest.json` is committed before removing the
hash-bound working-file inventory. Unknown user files are preserved. Repeating
`project.compact` verifies retained data and finishes interrupted deletion;
incomplete projects, lock conflicts, name collisions and integrity failures use
`compaction_failed` without deleting unverified data.

An available original MP3 is hard-linked, or verified/copied across filesystems.
Legacy projects missing it can retain the remaining PCM16 WAV as verified
lossless FLAC; the marker explicitly distinguishes this from the original MP3.
WAVs/clips, acoustic intermediates and obsolete known working artifacts are then
removed. Changing storage retention does not invalidate ASR/review fingerprints.

`workflow.resume` and `workflow.step` with `step: "export"` on a complete compacted
project verify and return retained exports without model/provider calls. Optional
input must still match the original input hash. An incomplete conversation review
or explicit `workflow.rerun` with `step: "review"` can restore archived checkpoints
from verified retained-original audio and retry review, as described below.
Language or explicit ASR-selection changes, other reruns and other stages require
a new project. Plans/events/status and saved quality pages stay readable; controls
and acoustic quality rescans are rejected while the project remains compacted.
The following selection/invalidation rules apply to working projects.

`language` accepts `de`, `ru` or `mixed`; invalid values return
`invalid_params`. The project stores the explicit recording language and
resume reuses it. Alignment requires a choice when ASR has no known
language; it never guesses German from installed resources. A language
change invalidates alignment and downstream results, not ASR or diarization.
Mixed recordings currently retain unresolved text rather than claiming
single-language alignment. With optional alignment enabled, `alignment`
and `utterances` are selectable stages; these local stage targets do not
probe the LLM provider. A disabled LLM leaves final review/export pending.

Supported steps: `audio`, `asr:<role>` for each configured ASR role,
`diarization`, optional `alignment` and `utterances`, `review-flags`,
`review`, `export`. Bounded/legacy processing also exposes `chunks`.
Whole-file processing has no `chunks` stage; explicitly targeting, rerunning
or controlling it returns an unsupported-step error, not an alias for `audio`.
Query `installation.status` for the configured `steps` list and `project.plan`
for the saved project graph.
New projects created with `workflow.step` require `input`.
Workflow methods also accept optional `no_quality: true` to disable automatic
advisory diagnostics for that invocation. They never perform diagnostic-driven
ASR retries. `project.status` includes an optional `quality` summary; saved
reports are marked `not_revalidated`, not asserted to be current.

Workflow methods accept optional `asr: ["meeting", "interview"]`: a nonempty
array of unique configured ASR IDs. Each ID needs one `[asr.ID]` adapter and
exactly one matching `[[models]]` entry. There may be one, two, five or more
ASR IDs, including multiple IDs using the same engine; the engine and
adapter must support each model's weights. Keep one diarization model.
New IDs must specify `engine = "nemo"`, `"whisper"` or `"qwen"`; the legacy
`primeline`, `flix` and `qwen` IDs may omit it.

Without `asr`, **every invocation** (start, resume, step or rerun) selects
all ASR IDs in the current config, ordered `primeline`, `flix`, `qwen`
when present, then other IDs alphabetically. An explicit selection applies
only to that invocation. Project status records the selection actually used,
not a default for later runs, including when reading old checkpoints.
Changing the selection preserves cached ASR outputs and invalidates
dependent review and export results. Inactive IDs are absent from LLM
hypotheses and exported models; quality reports list them as `skipped_roles`
rather than `missing_roles`. New status files always include `asr_roles`
with the roles used on the last run. Older files without that field are
read as the legacy `primeline`, `flix`, `qwen` selection. Inactive stages
are `skipped`. A requested `asr:ID` step outside an explicit
selection fails; include that ID in `asr` to run it.

Execution stage views may include an optional `detail` string describing
a warning, failure or reason a saved result must run again. Older records
without it remain valid; clients must not infer a reason when it is absent.
Successful recomputation clears the previous invalidation explanation.
Execution metadata includes ordered `asr_roles` and `sequential_asr`, the
effective combination of the configured policy and invocation override.
An unset `max_parallel_asr_models` means no separate model cap, not disabled
parallelism; worker slots and available memory still limit admission.

For example, the same API project can run only the `meeting` model now
and return to all configured models on its next invocation:

```json
{"version":1,"id":"one","method":"workflow.start","params":{"project":"meeting","input":"/absolute/path/recording.mp3","asr":["meeting"]}}
```

Set `[resources].max_asr_workers` for the total ASR process cap and optional
`max_parallel_asr_models` for the maximum number of distinct active IDs.
`sequential_asr_roles` serializes distinct models. Supply
`[resources.estimated_peak_mib]` for each active ID; estimates for removed
or inactive historical IDs may remain in the map. These memory figures are
admission estimates, not hard RAM limits.

`[resources].overlap_diarization` opts into overlapping diarization with one
selected single-worker ASR. It defaults to `false` and requires a positive
`resources.estimated_peak_mib.diarization` estimate. Both stages must need
fresh output; an ASR role configured for offload is not eligible. Admission
requires available RAM to cover both estimates plus `reserve_mib`, and the
sum of configured thread counts must fit `available_parallelism`. Otherwise
execution remains serial. Stage-only requests do not start an unselected
branch. Both owned workers join before downstream processing; utterances
retain their alignment and diarization attempt dependencies.

Alignment reads normalized mono PCM16/16 kHz WAV durations from exact sample
counts, without per-window `ffprobe` subprocesses. This preserves acoustic
coordinates and semantic cache identities. Existing duration sidecars are
not required or rewritten; existing inference and review results stay valid.

Alignment batches capture validated resources/package identity once and send
schema-1 windows inline in one schema-2 manifest. Fresh windows no longer
create individual request JSON files or a duplicate stdout protocol log.
Output bytes are hashed, decoded, checked and converted once at admission;
the pipeline consumes those retained units/digests. Per-window output and
identity files remain the durable recovery authority. Existing trusted caches
are accepted only through exact directed package-identity compatibility.

With `[processing.processing].mode = "whole_file"`, verified primeLine local
attention receives the normalized `audio.wav` as one ASR request and one
canonical source `{source_id: "primeline", chunk_index: 0}`. The `audio` stage
prepares this input; ASR depends directly on `audio`, with no `chunks` stage.
Fresh whole-file projects create no `clips/`, `chunks.json` or unused
`processing-layout.json`. The adapter must specify `--require-local-attention`
and a validated local `[256,256]` export; a global graph is rejected for this mode.

Acoustic alignment stays bounded and uses schema-three selections over integer
sample ranges of the same WAV. Selections bind full audio/source/TDT hashes,
source origin/duration, canonical source ID/chunk and UTF-8 byte range. Original
TDT emissions select source ownership, never word endpoints. Returned units are
mapped back to full canonical source ranges/indices. Words without valid source
partition evidence remain explicit unresolved units; no text is discarded.

Duration/layout reconstruction does not reserve ASR RAM again on a cached
continuation. Whole-file ASR memory admission applies when a new recognition
worker is launched; alignment retains its own bounded-window memory guard.

The range fingerprint is distinct and never accepts legacy whole-window aliases.
Consecutive fragments with the same complete acoustic range identity reuse
already computed encodings; per-request encoder/load counters are zero on reuse.

Old projects retain saved processing plans and historical layout files.
Old whole-file graphs remove the synthetic `chunks` stage and rebind ASR
dependencies to `audio`, preserving valid ASR, paid-review and downstream
fingerprints. The whole-file audio identity deliberately carries the prior
layout fingerprint; diarization keeps its normalized-audio identity.
Migration does not launch models or a provider, change original export names
or require incidental chunk files, including during archived checkpoint recovery.
Bounded/legacy graphs retain real chunks.
During the known pinned global-to-local managed adapter upgrade, ready,
validated old ASR checkpoints keep their old recognition arguments/script identity.
Explicit `audio`, bounded/legacy `chunks` or `asr:primeline` rerun adopts
current settings and invalidates appropriate descendants. A processing-plan
change retains the explicit paid-review authorization requirement;
ordinary new-project review behavior is unchanged.


Aligned workflows use `review-flags.json` as the canonical source scope mapping.
New reviews do not create a second `reviews/scopes.json` copy. Existing copies
inside old review trees remain unchanged and are checked against the canonical
mapping; their bytes may be covered by a paid-review stage hash. The review
context digest is unchanged, so this storage cutover does not authorize another
provider call.

Quality reports always mark transcription accuracy `unverified`.
Each window's text `analysis.value.source_status` distinguishes
`no_sources`, `single_asr_source` and
`multiple_asr_sources_unverified`; none establishes correctness.
One hypothesis has no cross-model corroboration. Agreement between
multiple hypotheses does not establish accuracy or model independence.
The review prompt tells the LLM both limitations and contains only the
selected IDs' hypotheses.
Its transport projection sends each hypothesis as `source`, `language` and
`text`, with interpretation warnings where needed. Each interval retains its
local `index` and advisory `review_flags`; user `review_rules` remain separate.
It does not send duplicate segment text, raw text, absolute interval times,
model revisions, paths or hashes. Equal text from different sources remains
separate. This changes neither stored ASR results nor review coverage: every
selected interval and source is retained, including long and empty hypotheses.
Verified cached replies remain reusable; changing the transport projection
alone does not require another provider request.
Quality computation budgets (including `quality.max_chunks` and
`quality.text.max_hypotheses`) bound diagnostics, **not** the number of
models a workflow can run. Text analysis keeps per-role metrics for
every available source; `quality.text.max_hypotheses` (default 8) limits
only pairwise comparisons. `analysis.value.pairwise_omitted_roles` names
sources outside that comparison budget, and the
`pairwise_hypothesis_budget` info finding explains the reduced pairwise
coverage. For 12 sources at the default budget, the report has 12 role
metrics, 28 pairwise comparisons, and four omitted pairwise roles.
Review and export still receive all 12 hypotheses.
`execution_status` describes diagnostics only (`complete`, `partial`, `failed`);
missing inputs and optional telemetry are explicit. `project.check_quality`
forces a fresh prepared-audio scan even if automatic diagnostics are disabled.
It does not run missing prerequisites, contact the network or rewrite ASR,
review, workflow checkpoints or source-named exports. Diagnostic failures use
`diagnostics_failed`; suspicious-output findings are advisory, not API failures.
Report schema/rules versions, numerical evidence and policy/source fingerprints
are stored in a private project `.quality/` sidecar. Automatic audio cache
validation uses file metadata; explicit checks bypass it.
`workflow.rerun` does not accept `input`: rebind through resume first.

### Plans, progress and manual controls

`project.plan` returns `{"project": "...", "plan": {...}}`. The plan
contains `schema_version`, `revision`, `stages`, `attempts`, `decisions`,
`skipped`, `budget`, `queued`, `metadata` and `project_root`.

New immutable ASR snapshots contain canonical fragment JSON and its paired
TDT metadata, not worker logs or unrelated role files. A private
`.asr-version.json` manifest binds attempt, role, stage fingerprint, base
version and per-fragment content hashes, including explicit companion absence.
Its execution artifact digest is separate from the workflow stage-tree digest.
Legacy immutable snapshots retain their original aggregate digest checks.

Checks read the declared fragments directly from validated immutable storage
when they resolve to one folder. Only a check spanning base/retry folders
materializes a reusable scoped JSON-only view; it does not copy TDT or logs.
Selected-result publication still constructs and validates a complete candidate
before swapping the canonical role directory. An overridden fragment without
new TDT metadata cannot inherit the base companion. New supplied companions
must declare the selected hypothesis text hash; legacy JSON-only retry digests
never authorize unhashed companions.
Metadata lists the selected engines, external services and concurrency settings.
`metadata.llm` records provider and requested `model`/`reasoning_effort`.
The optional `review` field on the review stage records the last completed
request's requested and provider-reported identity and `usage`. The optional
`review_requests` map persists these records by unique response filename;
the `llm_usage` event signals a new record. Records survive resumes and
reruns; loading cached replies never adds token usage. Failed requests are
included when the provider reports usage before exiting.
Usage includes `input_tokens`, `output_tokens`, and optional
`cached_input_tokens`, `cache_write_input_tokens`, `reasoning_output_tokens`.
Cache tokens are input components, not additional tokens; reasoning tokens
are an output component. Missing telemetry is unknown, never estimated as
zero. Coverage is limited to recorded requests; access probes and requests
interrupted before usage export are not part of this ledger.

New aligned reviews and new single-source `whole_file` reviews without
`[alignment]` use `review_contract: "conversation-v2"`. A fresh review sends
one request for the entire recording, with every text source once in order.
Each `sources` entry contains only `id`, original `text`, `speakers` and
`language`; it does not contain flags or acoustic evidence bounds. There is
no separate `context_sources` list. `known_speakers` and existing `review_rules`
support interpretation. Consecutive links are advisory; completion requires every
supplied source ID to occur in the accepted turns. Review input and reply have
no application byte budgets and are not split into batches.
The workflow does not send a preliminary `SHUM_READY` inference request.
Copilot receives the full prompt through stdin, not a command-line argument.
Whole-recording generation has no fixed five-minute cutoff; cancellation remains
available. A single request does not imply a faster model response.

Without alignment, exact UTF-8 byte ranges partition the original ASR text at
textual boundaries. These parts are not acoustic intervals or speaker turns.
Part-level `speakers` is empty; Native IDs populate only the global advisory
`known_speakers` inventory. The model infers stable conversational participants
and individual turns, preserving questions, short replies and interruptions.
Inferred labels do not certify a mapping to Native voices. Several turns may
share a source ID. Without usable decoder timing evidence, `timing` and
`start_hint` are null and TXT uses `[Unknown time]`. Verified primeLine decoder
companions can instead supply approximate timing as described below;
`alignment_sha256`/`utterances_sha256` remain null.
No alignment worker/artifacts or utterances stage is required. Returned
text-only turns remain separate TXT lines rather than merging by source part.

Replies use this independent review schema:

```json
{"schema_version":2,"turns":[{"source_ids":[76,77,78],"speakers":["speaker_2"],"text":"Wahrscheinlich schon.","language":"de","speaker_basis":"Answer to the preceding question","issues":[]}]}
```

The model decides text, speakers, language, grouping and reported issues.
Semantic decisions alone do not block response acceptance: unknown, repeated,
reordered and nonconsecutive IDs, arbitrary speaker IDs and an absent
`speaker_basis` are retained. Unknown IDs do not count toward coverage; missing
supplied IDs trigger recovery, which can send another provider request.
Code does not withdraw speaker assignments or add model issues. Speaker choices
remain contextual hypotheses, not certified acoustic identities.

Each incoming reply supersedes older accepted **whole turns** sharing any source
ID with it. The system retains every incoming turn, including duplicates, then
stable-sorts all retained turns by their first source ID; turns without IDs come
last. It does not splice an older turn to preserve its nonoverlapping IDs.
Every supplied source ID must remain represented after replacement. Missing IDs
leave review pending and block export; duplicates and shared IDs are allowed.

`issues` contains model-defined string labels; `uncertain_text`,
`unrecoverable_text` and `uncertain_speaker` are recommended, not an allowlist.
Their source links, reasons and consistency with the text are model decisions.
An omitted `issues` field is read as an empty report,
not verified audio accuracy; output includes the array and original provider bytes
remain unchanged. Invalid JSON, unsupported schema versions, malformed typed
fields and file/provider failures remain technical errors. Empty text does not
require an issue as an acceptance condition.
Number/negation/capitalized-name changes and incorrect source links can produce
separate advisory `diagnostics`, never semantic rejection. Source-ID coverage is
a structural completion check, not a claim about text accuracy or word count.

The checkpoint retains request identities and source IDs for recovery. Resume
first replays saved paid replies, including manually corrected saved responses.
A saved reply can supersede overlapping accepted turns; exact unchanged replay
is a no-op. Incomplete replies remain saved, with a warning reporting covered,
total and missing source IDs. Review progress counts valid IDs in accepted turns,
not the legacy `processed` list of requested scopes. Missing coverage restarts
the review stage through existing automatic recovery, reusing cached ASR and
diarization and retaining previous paid artifacts. The existing automatic retry
count/runtime budgets apply; exhaustion leaves an explicit pending-review warning,
never a complete transcript. Corrected saved replies are replayed before retrying;
complete corrections require no provider call. Explicit `workflow.rerun` step
`review` remains available. Existing ready checkpoints are checked too, and
incomplete review prevents dependent export/compaction until recovery succeeds.
Compacted schema-4 exports are checked from retained scopes and reviewed IDs.
Incomplete review restores archived ASR, diarization and paid checkpoints under
the project lock, then uses the same bounded review recovery. Shum verifies the
retained original audio and recreates normalized audio/clips, not model output.
The previous diagnostics, marker, retained exports and metadata remain byte-identical
in an owned `.storage-archive/restored-*/` archive snapshot. Explicit review rerun
also supports recovery. If only FLAC remains, the original is unavailable, decoded
PCM differs, or required alignment/utterance checkpoints were discarded, recovery
fails with an exact prerequisite error before replacing the archive marker.
Completed projects resume without a provider call.

Conversation transcript exports use schema 4: raw `scopes`, source/provenance
metadata, `reviewed: {schema_version:2,turns:[...]}`, derived `turns` with timing
and issues, and advisory `diagnostics`. Valid `turns[].source_ids` link to canonical
`scopes[id].source_units`; source units are not duplicated in every turn.
The LLM cannot supply timestamps. Recorded verified-word bounds, acoustic
support envelopes and observed TDT emission hints remain distinguished; `~`
marks approximate TXT timing. Without decoder evidence, unknown, missing, repeated,
reordered or nonconsecutive source links cannot establish turn timing: `timing`
and `start_hint` are null. Verified whole-file primeLine decoder companions add
citation-constrained, order-preserving lexical associations to unchanged source bytes,
including shared source IDs; only pairs present in every optimal association are used.
Native intervals containing the first and last usable emissions provide an approximate
`decoder_emission_native_speech_envelope`. Overlapping native labels contribute a union,
not a semantic-to-voice identity assignment. Without an end boundary, only `start_hint`
is available; an emission-only hint is not a word onset. Missing or ambiguous evidence
remains unknown. `decoder_timing_evidence` records matched source/reviewed lexical
ranges, unmatched reviewed ranges and native interval indices, with word-boundary
and speaker-identity verification false. Model text and speakers remain intact;
edited words never acquire invented timestamps. Companion audio/text/model hashes,
UTF-8 ranges and original-audio coordinates are validated; malformed present evidence
fails export. Companion changes invalidate only export, not ASR or paid review;
absent historical companions never trigger automatic recognition.

For aligned exports, TXT joins compatible consecutive single-speaker turns into
monologue paragraphs with one start/end range. Text-only whole-file conversation
turns remain separate. TXT normalizes whitespace and does not insert `[Gap]`.
Recoverable uncertain text is retained; a contiguous run of explicitly
unrecoverable empty groups renders one `[неразборчиво]`. All issues remain in JSON.

Existing aligned scope-review checkpoints continue as `legacy-protected-scopes`
(export schema 3); numeric legacy exports use schema 2. Their original
`reviewed.segments`, raw source assignments and paid replies remain valid.
Boolean `gap` becomes `legacy_uncertainty` with unknown text recoverability,
never proof of missing words. Export changes need no new provider request.
Legacy scope-review checkpoints retain their existing protocol; the full-recording
resume rule above applies to partial `conversation-v2` checkpoints. An explicit
review rerun archives previous results and starts conversation-v2 for aligned
projects and no-alignment single-source whole-file projects. Ordinary resume
preserves previously paid numeric interval replies without a new provider call.
Conversation checkpoints use `reviews/conversation-transport.json`; response IDs
are `conversation-v2-NNNNN`, separate from `turn-v1` replies. Pending raw replies
are recovered using their exact request identity and technical schema validation.
The original audio stem, checkpoint provenance and acoustic gates are unchanged.

The optional `stages.review.review_timing` describes only the current workflow
invocation, separately from that historical usage ledger. It contains `attempt`,
`context` and planned `requests`. Each request has
`plan: {id, fragments, input_bytes}`, `started_at_millis`, `elapsed_seconds` and
`succeeded`. Fragment entries are local indices; input size is UTF-8 bytes,
not tokens. Cached replies are absent from the request plan.
An unfinished duration is unknown. Provider or response-validation failures
have `succeeded: false`; validation does not extend the measured provider
duration. A new invocation clears old timing, while retaining usage records.
ETA is derived from these measurements, not serialized as a guaranteed
completion deadline. It uses comparable completed requests, not rapid
fragment-saving events; insufficient or stale observations leave it unknown.
Every remaining request requires three successful observations comparable in
both fragment count and input bytes (ratios 0.5–2). An unmeasured short final
batch suppresses whole-stage ETA rather than inheriting full-batch latency.
Typical latency for a comparable current request can still be displayed.
Measured CLI wall duration ends before usage parsing/persistence or reply
validation. It is not token-generation speed. ASR estimates use work intervals
after the first valid inference response; later workers' overlapping lazy
loading is not independently observable.

One-time measurement, not a general benchmark:

Local serialization of the same saved 122 fragments in 16 batches measured
225,153 legacy bytes versus 102,141 compact bytes, including the new explicit
omission safeguard: 123,012 fewer bytes (54.6%). With identical clarified
instructions on both transports, the isolated projection comparison was
231,809 versus 102,141 bytes (55.9%). These are byte measurements, not inferred
token savings. No private transcript text was sent for this comparison.

A small synthetic German/Russian provider comparison initially exposed silent
loss of a disputed time in the compact reply. The shared instruction now
explicitly preserves meaning-bearing details and marks unresolved conflicts
with `gap: true` and `[пропуск]`, rather than dropping them or inventing an
alternative. A repeated old/compact pair returned identical complete replies.
The provider reported `claude-sonnet-5` for both, with unchanged CLI defaults;
reasoning effort was not reported. Usage was 4,234 versus 3,823 input tokens
and 93 output tokens each; both included 1,462 cache-read tokens. Four total
synthetic calls, including the failed-quality comparison, consumed 16,881
reported tokens and four reported premium requests. This small comparison
does not establish general quality, cost savings or confirmed effort equality.

The saved request sequence had 16 reconstructed full-call wall durations,
roughly 10–32 seconds for full batches; its last two calls took 18.821 and
3.695 seconds, plus local processing between calls. Replay used all 48 fixed
checkpoints (request start, halfway and 90% elapsed), actual legacy input
bytes and observed inter-call gaps. All forecasts were unavailable because
the two-fragment tail had no comparable measurements. Error is undefined,
not zero: this does not demonstrate ±20% accuracy. Uniform-size deterministic fixtures used 90 fixed checkpoints: the stable
22-second sequence had 0% error on available forecasts; the 10–32-second
sequence reached 8.8% in the middle and 57.1% in the short tail. Startup
estimates and the unseen smaller-batch fixture were unavailable. These tests
separate insufficient measurements from prediction errors; they do not
establish a general ±20% guarantee. Unreliable or unmatched work never
receives a fabricated ETA.
Each stage has `status`,
`selected_attempt`, `active_attempt`, `units`, `done`, `unit`,
`numeric_done`, `numeric_total` and `operation`. Progress covers
computation in the *current known plan*, not transcription accuracy.
A revised plan or an added check may
change the denominator; a missing estimate is unknown, not zero remaining
time or a fabricated ETA. A completed attempt does not make blocked
prerequisites or an unverified final transcript complete.
The ASR stages follow the selected project roles rather than a fixed
three-model list: one or five configured roles produce different plans.
For diarization, `numeric_done` and `numeric_total` reflect the existing
pyannote embedding hook's completed and total batches when reported.
The adapter emits
`{"event":"shum.progress","version":1,"phase":"embeddings","completed":N,"total":T}`
as one JSON line on stderr. If it has not reported a total, Shum cannot
calculate embedding completion; elapsed time is not evidence that the
speaker model has stalled. The progress signal measures inference
batches, not the quality of speaker assignments. Segmentation may report
the same event shape with `"phase":"segmentation"` when its hook supplies
counts; absent counts must remain unknown.

The plan metadata also identifies `diarization.engine`, configured `threads`,
adapter `args` and the pinned model specification. Missing engine in a legacy
configuration selects Pyannote. The pinned Nemotron native runtime does not
provide measured audio/block counters. Its inference therefore exposes the
active operation and elapsed time, but no inferred percentage, rate or phase
ETA. Ordinary CPU usage, log growth and screen redraws are not progress.
No new progress phase is fabricated as `embeddings` for native inference.

`project.status` and workflow replies also include `diarization_exports`:
`{"available":true,"txt":"...","json":"..."}`. These source-named files under
the project's `exports/` directory are independent of LLM completion and
remain accessible while review is pending or failed. An early failed launch
before project initialization reports `available:false` with the reason
`project_not_initialized`; paths alone do not imply availability.

Transcript segments may include backward-compatible `speaker_details`
containing actual intersecting turns, participants and change/overlap/ambiguity
flags. Multiple participants are not collapsed into a midpoint speaker.
Native Nemotron supplies overlapping `turns`, not `exclusive_turns`; the
adapter does not invent an exclusive timeline. Without alignment, conversation
turns are inferred from text. Validated decoder emissions can locate approximate
native speech envelopes, but do not establish word endpoints or speaker identities.
Text is never distributed over Native intervals proportionally or by midpoint speaker.

`project.events` returns `{"project":"...","after":0,"next_after":5,
"events":[...]}`. Each event has `version: 1`, `sequence`, `kind`,
`step`, `attempt_id`, `message` and `payload` (the three identifiers/text
fields may be null). Payloads carry compact affected-stage/attempt summaries,
including status, progress counts and active/selected IDs, plus event-specific
request metrics, decisions and provenance. They do not repeat unit/done arrays,
full review timing or operation history. `project.plan` holds current detailed
recovery state. Legacy journals normalize on read and persist that normalization
on their next transaction without changing event sequence numbers or snapshot
revision. To reconnect, fetch a plan, then events after its `revision`.
Default `after` is 0 and `limit` is 100; `limit` must be 1–500.
After processing a page, pass its `next_after` as `after` when
reconnecting. Events record attempts and selections so history is not
silently replaced when work is retried. A short or empty page is normal;
for an empty page `next_after` equals the requested `after`.

Controls use a nested `request` object. Its version is independent of
the API envelope version:

```json
{"version":1,"id":"preview-1","method":"workflow.control_preview","params":{"project":"meeting","request":{"version":1,"request_id":"retry-window-3","expected_revision":4,"initiator":{"kind":"user"},"reason":"Inspect window 3 again","evidence":[{"window":3}],"confirmed":false,"action":{"action":"retry","step":"asr:flix","fragments":[3],"parameters":{"threads":2,"max_in_flight":1}}}}}
```

Take `expected_revision` from `project.plan.plan.revision` and choose a
unique `request_id` (ASCII letters, digits, `-` or `_`, at most 128 bytes).
`reason` must be nonempty; `evidence` is a list of JSON values.
`initiator.kind` is `user`, `rule` (with `rule`) or `model` (with `model`,
`policy_version`, optional probability `confidence`). Supported tagged
actions are `retry` (`step`, nonempty `fragments`, `parameters` with
optional positive `threads` and `max_in_flight` of 1–4), `skip` (`step`),
`cancel_attempt` (`attempt_id`), `restore` (`step`), `add_check` (`step`,
`dependencies` of attempt IDs, `fragments`), `select` (`attempt_id`) and
`invalidate` (`step`), plus `dependencies` (`attempt_id`, `dependencies`).
Dependencies can change only while an attempt is pending and may reference
only earlier attempts, so execution dependencies remain acyclic.
Retry currently supports ASR fragments only. `add_check` targets an ASR
stage or `review-flags` and creates a separate `check:asr-ID` or
`check:review-flags` logical stage. Repeated checks create new attempts
of that stage; skipping it prevents automatic recreation until restored.
Its inputs are frozen ASR artifact versions; changing the selected result
does not silently change an already scheduled check's inputs.
Empty check `fragments` means all known target fragments.
The `confirmed` flag is required when *submitting* a user `skip` or
`cancel_attempt`; previews can show those consequences before confirmation.
The preview returns `preview.revision`,
`affected_steps`, `fragments` and `parameters`. Submit the same request
with method `workflow.control` to receive a `receipt` containing
`request_id`, `revision` and `state`; a queued receipt is not proof the
action has finished. Applied or rejected receipts may also include
`error`. Re-read plan and events to observe its application.

Control is operator-initiated. Preview first, then submit a confirmed
request at the expected graph revision. A stale revision, invalid/cyclic
dependencies or an exhausted work budget must fail explicitly rather than
modify the graph. Retry scopes its invalidation to requested work;
cancelling an attempt is not the same as skipping the logical step.
Skipping required preparation can block downstream work. Skipping
diarization leaves a documented limitation, while skipping LLM review
cannot assert a verified final transcript. Restore is an explicit
operator action; resume alone must not undo an explicit skip. A request
changes project execution state, not private model/provider settings.
The default automatic work budget is three attempts and 600 seconds across
all rule/model retries and supplementary checks. Measured elapsed time is
charged once per attempt and retained across resume. Existing OOM recovery
records a `resource-recovery` rule decision and restarts only missing
fragments; it does not reset the failed attempt's history. Exhaustion stops
automatic work even if a decision model requests another attempt.
This mechanism does not enable a quality controller or establish audio
accuracy. User requests still require explicit confirmation where applicable.

Neither progress nor advisory diagnostics establish which words were
spoken. The local ASR and diarization adapters use project audio; review
may transmit selected transcript text to the configured external
provider. Source-named exports retain the original audio stem and
legacy `transcript.*` files migrate on resume/export without discarding
valid upstream checkpoints.

Review responses accept pure JSON or exactly one complete triple-backtick
JSON block (labelled `json` or unlabelled), optionally wrapped in `<final>…</final>`
or followed by the provider's closing `</final>` marker. Arbitrary surrounding
prose, a second JSON document, unmatched opening markers and repeated closing
markers remain invalid. Removing the transport wrapper does not relax schema
or batch validation. The original UTF-8 response is retained in a private
`*.response-*.txt` file alongside the review response, including on
validation failure. The API still returns one JSON response per request;
provider Markdown never leaks into stdout.
Resume accepts this same form in saved review batches from older versions.
After all batch checks pass, it preserves the fenced original and atomically
replaces the cache with normalized JSON, without repeating ASR or the
provider request. Invalid saved responses remain unchanged.
For a pending turn whose normalized reply is missing, resume looks for the
unique original `REQUEST.partial.response-TIMESTAMP-SEQUENCE.txt` bound to that
pending request ID, normalizes its transport envelope, and validates pending
indices and source/speaker constraints before accepting entries. Multiple
originals are rejected rather than guessed; raw originals remain unchanged.
Scope-response `gap` normalization is conservative: an omitted flag means
unknown certainty and becomes `true`; repeated boolean `gap` values are ORed,
so any declared uncertainty survives. Every value must still be boolean.
Duplicate index/text/language/correction fields, unknown fields and invalid
ownership remain errors. Normalization never changes reviewed text; original
raw bytes provide the audit trail, including omitted/conflicting flags.

For `installation.setup`, omit global `--config`/`--installation`
selectors. Supply all five independent paths, outside the source tree.
Existing foreign layouts, orphan configurations and conflicting binary
metadata fail rather than being overwritten. Fully explicit setup ignores
ambient installation discovery, including inherited `SHUM_SETTINGS`.
Existing global installations remain selected in their global locator.
By default API setup does not register `shum`, create a command in a user
directory, or edit shell startup files. Set `command_dir` explicitly to
register it; set `setup_shell: true` only with `command_dir` to add a missing
`PATH` entry to supported Bash/Zsh startup files. After setup use the
returned settings/config path or installed executable:

```json
{
  "version": 1,
  "id": "install-1",
  "method": "installation.setup",
  "params": {
    "installation": "/srv/shum-local",
    "bin": "/srv/shum-local/bin",
    "settings": "/srv/shum-local/config",
    "projects": "/srv/shum-projects",
    "models": "/srv/shum-models"
  }
}
```

This establishes a layout, **not** a ready transcription installation.
Configure environments, pinned models and optional review provider using
the [usage guide](USAGE.ru.md). API setup does not prompt, accept model
terms, authenticate providers or infer consent to downloads.
To repair command registration for an existing installation without
reinstalling or probing models/providers, run
`/absolute/installed/bin/shum setup-command --command-dir /absolute/directory`.
Pass `--installation /absolute/installation/root` before `setup-command`
when needed. The CLI prints the command path and an `export PATH=...`
instruction if the directory is absent from the current terminal's `PATH`;
a child process cannot update its parent shell. A command named `shum`
resolves through `PATH`, not the current working directory (`./shum`
explicitly names a file in that directory).

## Workflow outcomes and errors

Workflow results and `project.status` include `exports: {"txt": "...",
"json": "..."}` with expected final paths. These filenames preserve the
original audio stem: `recording.mp3` produces `recording.txt` and
`recording.json`, not the project name. Rebinding identical audio under a
different filename does not rename the exports. Files normally live in
the project root; names colliding with internal JSON files use its
`exports/` subdirectory. Paths alone do not mean files are ready: inspect
the export stage and outcome. Legacy projects retain old paths until
resume/rerun migrates their export; valid upstream checkpoints are reused.

Workflow responses contain `outcome`, child `exit_code`, project path,
workflow `status`, and a private `log_directory` containing stdout/stderr.
These local diagnostic logs are not a public endpoint. Retain or remove
them according to your local policy; project checkpoints are separate.

- `complete`, child exit 0: full workflow completed.
- `stage_complete`, child exit 0: requested operation completed; it does
  **not** imply a final transcript. Check stage status when requesting export.
- `pending_review`, child exit 2: local results saved; external review is
  unavailable/disabled or a saved conversation reply omits supplied source IDs.
  API transport exits 0 because this is an explicit waiting outcome. Incomplete
  review does not produce a final transcript or trigger automatic compaction.
- `workflow_failed`: child failed; error data contains child exit code,
  project/log locations. Inspect checkpoints before resuming.

Core error codes include `invalid_request`, `unsupported_version`,
`request_too_large`, `response_too_large`, `invalid_params`,
`method_not_found`, `setup_required`, `invalid_project`, `control_rejected`,
`execution_failed`, and `workflow_failed`. Transport errors use uppercase
codes such as `UNAUTHORIZED`, `INVALID_JSON`, `TIMEOUT`, and
`INVALID_RESPONSE`. Clients should preserve unknown future codes.

Read-only calls never test external LLM access. Workflow review can call
the configured provider and transmit transcript text; enable it only with
permission to share that text. Stage-only local ASR/audio calls do not run
LLM startup probes. Full workflow planning and local stages also defer any
provider readiness request until review actually needs the provider; a
plan read cannot transmit project text. The API offers no arbitrary shell,
configuration-edit,
model-update or file-read endpoint.

## Headless CLI frontend

The bundled stdlib Python frontend requires Linux and Python 3.11+.
Use the copy under the installed versioned runtime, or run from source:

```bash
python3 scripts/shum_headless.py --shum "$HOME/shum-local/bin/shum" \
  --config "$HOME/shum-local/config/config.toml" call \
  --request '{"version":1,"id":"p1","method":"project.status","params":{"project":"meeting"}}'
```

`call --request-file request.json` reads a file; plain `call` reads one JSON
request from stdin. JSON is the only stdout output. Exit 0 means a valid
result; exit 1 means a core or transport error. `--timeout SECONDS` is
optional: no short default is imposed on long transcription. An explicit
timeout stops the owned API process group; use project status/resume to
recover checkpoints. External systemd-managed adapters require separate
supervision and are not durable frontend jobs.

## Authenticated loopback HTTP frontend

Create an owner-only token directory, then run:

```bash
mkdir -m 700 "$HOME/shum-headless-auth"
python3 scripts/shum_headless.py --shum "$HOME/shum-local/bin/shum" \
  --config "$HOME/shum-local/config/config.toml" \
  serve --host 127.0.0.1 --port 8765 \
  --token-file "$HOME/shum-headless-auth/token"
```

The token file is created with mode 0600 and contains 64 lowercase hex
characters. Existing token files must be owner-only regular files, not
symlinks. The frontend does not print the token. Only loopback IPv4 binds
are accepted; never expose this service through a public reverse proxy.
Every route requires `Authorization: Bearer TOKEN`, including health.
Tokens in URLs/cookies are not accepted; browser `Origin` requests and
CORS are not supported.

```bash
TOKEN="$(cat "$HOME/shum-headless-auth/token")"
curl --fail-with-body http://127.0.0.1:8765/v1/requests \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  --data '{"version":1,"id":"h1","method":"installation.status","params":{}}'
```

`POST /v1/requests` takes one envelope. A valid core error envelope uses
HTTP 200: inspect `error`. Malformed/auth/transport requests use HTTP
4xx/5xx. `GET /health` reports transport readiness only; it does not
verify installation, models or login. There is no audio upload, browser
UI, server-side job listing or persistent background queue.
