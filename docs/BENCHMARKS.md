# Measurement notes

These are one-host measurements recorded while the adapters were developed.
Each table names its own limits. They are not acceptance criteria, not a
portable benchmark and not a claim about accuracy on other recordings: the
audio came from one private recording and cannot be shipped, so the numbers
cannot be reproduced from this repository alone.

Several engines and worker scripts named here were experiments. Where a
worker is no longer bundled, the numbers remain as evidence for the decision
to reject or keep that profile, not as an installation recipe.

## CPU engine comparison on one recording

One 1800-second recording were split into 67 windows
(up to 28 seconds, 0.8-second overlap) on one 24-thread x86-64 host with
about 30 GiB RAM. Times include loading the model and processing all
windows, but exclude MP3 decoding, window preparation, LLM review and output
assembly. Each row used a separate output directory. The primeLine and Flix
rows are Rust `benchmark-asr` reports; Turbo and Parakeet were standalone
local CPU trials using **the same WAV windows**; Qwen was a standalone
shared-server trial. These are not full-job times.

| ASR model / engine | CPU settings | Seconds | Completed | Observed quality flags |
| --- | --- | ---: | ---: | --- |
| primeLine / NeMo | 1 process, 6 threads | 124.6 | 67/67 | 6 empty windows; no repeated four-grams above 0.5 |
| primeLine / ONNX Runtime FP32, guarded fresh repeats | 1 process, 6 threads, one window in flight | 109.2 / 112.8 / 112.5 | 67/67 in each of 3 runs | Identical full hypotheses across runs; 6 empty windows; no repeated four-grams above 0.5 |
| Flix / CTranslate2 int8 | 3 processes x 6 threads, Silero VAD, fast greedy | 573.5 | 67/67 | Repetition fraction 0.57 in window 52 |
| Flix / CTranslate2 int8 | As above, beam 2 | 461.0 | 67/67 | Window 52 improved, but window 8 repeated (0.58) |
| Flix / CTranslate2 int8 | As above, beam 3 | 489.2 | 67/67 | Window 8 still repeated (0.58) |
| Swiss German Turbo / CTranslate2 int8 | 3 x 6 threads, VAD, beam 2, no fallback | 269.1 | 67/67 | Severe repetition in windows 3, 22 and 24 (0.81/0.80/0.57) |
| Swiss German Turbo / CTranslate2 int8 | 3 x 6 threads, VAD, beam 3, default decoding fallback | 282.9 | 67/67 | No four-gram repetition above 0.5; 5 empty windows |
| Swiss German Turbo / CTranslate2 int8, guarded fresh repeats | 3 x 6 threads, VAD, beam 3, standard fallback | 329.7 / 344.6 / 362.1 | 67/67 in each of 3 runs | No four-gram repetition above 0.5; same 5 empty windows; text varies across runs |
| Swiss German Turbo / ONNX Runtime FP32, optimized cached decoder | 1 process, ORT 16 threads, Torch 1, beam 3, no VAD/fallback | 64.2 (decode error) | 3/67 | Window 3 hit 400 new tokens without EOS; window 1 repeated |
| Swiss German Turbo / ONNX Runtime FP32, native timestamp/fallback profile | 1 process, ORT 16 threads, Torch 1, beam 3, same Silero VAD | 600.3 (timeout) | 29/67 | Failed strict speed gate; window 20 repetition fraction 0.56 |
| Parakeet TDT 0.6B v3 / NeMo-Speech.cpp Q8_0 | 1 shared CPU model, concurrency 1 (observed ~4 cores, 10 OS threads) | 213.2 | 67/67 | No four-gram repetition above 0.5; 5 empty windows; differs from primeLine on windows 1, 23, 46 |
| Qwen3-ASR 1.7B original / llama.cpp Q8_0 | 16 threads, 4 slots, German prefix, repetition penalty 1.15 | 401.2 | 67/67 | No truncation; 117 characters on apparently silent window 45 |
| Qwen3-ASR 1.7B original / llama.cpp Q8_0, guarded fresh repeats | 16 threads, 4 slots, German prefix | 473.2 / 434.0 / 427.7 | 67/67 in each of 3 runs | Text varies across runs; window 45 has 116/116/117 characters |
| Qwen3-ASR 1.7B original / native C, BF16 source weights | 16 threads, German, model reloaded per clip | 600.0 (timeout) | 19/67 | No full speed pass; separate four-window pilot completed in 105.5 s |
| Qwen3-ASR 1.7B-hf / Transformers FP32, guarded fresh load | 1 process, 6 threads | 6.8 (resource stop) | 0/67 | New system swap-out plus memory PSI full avg10 1.26%; not a throughput result |
| Qwen3-ASR 1.7B-hf / Transformers CPU/disk offload | 1 process, 6 threads | 600.2 (timeout) | 6/67 | Lower memory, but failed the full-corpus speed gate |
| Same Qwen / llama.cpp, automatic language | 16 threads, 4 slots | 353.3 | 66/67 usable | One answer hit token limit; several German windows identified as other languages |
| Flix / CTranslate2 int8, guarded fallback rerun | 1 process x 6 threads, VAD, beam 2, seed 0 | 600.1 (timeout) | 59/67 | Failed the strict speed gate |
| Flix / CTranslate2 int8, guarded fallback rerun | 2 processes x 3 threads, VAD, beam 2, seed 0 | 600.2 (timeout) | 66/67 | Window 66 missing; failed the strict speed gate |

The fresh primeLine ONNX repeats used the recorded export of
`primeline/parakeet-primeline` revision
`3f1a9bcb611dfeda53fe74fe5f1a3d5701e8023e`. All graph files,
external weights and worker/runtime fingerprints were unchanged before
and after the repeats. This is recorded export provenance, **not a fresh
independent numerical graph-to-checkpoint audit**. Peak worker RSS was
3095/3096/3096 MiB. Each fresh process completed all 67 frozen windows
strictly below 600 seconds, including worker loading; corpus verification
and preparation remained outside that deadline.

The whole ONNX benchmark ran in a user-systemd scope with a 12 GiB hard
memory limit and zero swap, retaining the existing 4 GiB effective
headroom reserve and own-swap/PSI guards. An initial 9 GiB scope failed
admission before worker launch after source hashing charged page cache
to the scope; it is not a completed run. A separate fresh NeMo attempt
stopped during loading at 17.5 seconds, with zero results, when new system
swap-out coincided with memory PSI full avg10 of 1.2%. These stops do not
prove causal attribution to the workers.

At the time of this comparison, the ONNX worker was a standalone experiment
with fixed graph paths, not a production adapter. Raw Rust reports label its role as `nemo`;
the actual runtime here was ONNX Runtime 1.30.0 CPU, not NeMo. The six
empty windows were 0, 32, 40, 42, 44 and 45. Reproducibility and a speed
pass do not establish correctness; audio-grounded quality review remains
pending, and no installation defaults were changed.

The fresh Qwen GGUF repeats started a new shared server each time and
passed the strict 67/67, less-than-600-seconds gate in all three runs.
Peak worker-plus-server RSS was approximately 6.92 GiB. Runs were
sequential, with an actual 24 GiB user-systemd scope cap, zero scope swap
and the unchanged 4 GiB reserve/own-swap/PSI guards. Original source
shards matched their recorded LFS hashes; small source files matched
recorded Git blob hashes. Source/backend/derived-weight checksums were
checked before and after execution. The native C backend uses that same
recorded original source; it reloads the model for each window. Its
19/67 timeout is measured, not extrapolated from the short pilot.

This is **not** a same-weight comparison with the separately pinned
`Qwen/Qwen3-ASR-1.7B-hf` baseline: the repositories/layouts and language
controls differ. An independent numerical GGUF-to-source conversion
audit has not been performed. Quantization changes numerical values.
GGUF produced nonempty answers for every window, including windows
discarded by Flix VAD, and some answers changed across fresh runs.
Neither VAD nor agreement establishes silence or hallucination. Quality
remains unverified; no model was promoted to a production default.

A follow-up Qwen ONNX/OpenVINO experiment, whose tools are no longer
bundled, added a bounded source-weight audit. All 708 original BF16 tensors match
the 707 HF-packaged tensors bitwise after name mapping (the original
tied LM head maps to the HF embedding table). This resolves the source
parameter-identity question for those two pinned snapshots, not the
GGUF/ONNX quantization or preprocessing/decoding equivalence. The
historical language-control difference remains.

The alternative-engine round is complete. Published ONNX INT4 completed
5/67 windows in 93.702 seconds with forced German, then 1/67 in 58.862
seconds with automatic language and 16 threads; both stopped on missing
EOS, with repetitive generation confirmed by token diagnostics, not a
600-second timeout. Local OpenVINO audio/layerwise INT8 exports were
produced, but both inference pilots stopped under memory-pressure guards
before decoding a window. These profiles are rejected for this corpus
and resource budget. Qwen itself is not excluded on speed because the
original llama.cpp Q8_0 profile already passed three full fresh runs.
See the linked experiment guide for provenance, timings and limitations.
Application tests and builds were not evaluated in this round.


## Same-weight primeLine CPU engine comparison

The original pinned `primeline/parakeet-primeline` revision
`3f1a9bcb611dfeda53fe74fe5f1a3d5701e8023e` was run on the **same
67 prepared WAV windows** from the first 1800 seconds above. Its original
`.nemo` checkpoint has SHA-256
`1b7f6e4f5dcffabd44464a4f8afbb0688f71ea972c960e19efce36e73494c80f`
and FP32 weights. NeMo exported that exact checkpoint to two
FP32 ONNX graphs without quantization; the export contained only FLOAT
floating-point initializers. `onnx-asr` supplied TDT decoding to both
ONNX runs. The source checkpoint and the WAV windows were not modified.
GGUF conversion was excluded because the available converter does not
support FP32 for ASR; the GGUF result above uses a *different model*.
The engines used NeMo 3.0.0 / CPU PyTorch 2.14.0, `onnx-asr` 0.12.0,
ONNX Runtime CPU 1.30.0, and ONNX Runtime OpenVINO 1.24.1.

Each row below shows **three sequential, complete CPU runs** per ONNX
backend and two NeMo baseline runs on this machine. A persistent worker
loaded the model once and processed all
windows in order, with a hard 600-second deadline per run. Times include
worker startup and loading, but exclude the one-time ONNX export and
earlier audio preparation. Each worker requested six inference threads;
the CPU-seconds/wall-time ratio confirms multi-core execution but is
not an exact thread count. Peak RSS was sampled about twice per second,
not measured with a guaranteed high-water-mark facility.

| Same primeLine weights / CPU backend | Seconds (successive runs) | Windows | Approximate CPU cores active | Sampled peak RSS | Text vs NeMo |
| --- | ---: | ---: | ---: | ---: | --- |
| Original `.nemo` / NeMo + PyTorch | 159.7 / 171.3 | 67/67 each | 5.3 | 5.5 GiB | Baseline |
| FP32 ONNX / ONNX Runtime CPU EP | 146.3 / 128.9 / 144.5 | 67/67 each | 8.3–8.4 | 3.0 GiB | 65/67 windows identical; two small differences |
| Same FP32 ONNX / OpenVINO CPU EP | 125.1 / 104.7 / 129.5 | 67/67 each | 7.3 | 5.5 GiB | 67/67 windows identical |

OpenVINO was requested with FP32 precision and CPU fallback disabled.
A profiling probe attributed encoder and decoder execution to the
OpenVINO provider, not the CPU provider. The previous NeMo benchmark
finished in 124.6 seconds using the same windows but a different
benchmark harness and machine conditions; these times should not be
interpreted as a controlled throughput guarantee. All eight runs met the historical `<600 s` per-model benchmark gate.
Across the three ONNX repeats, OpenVINO took 104.7–129.5 s (mean 119.8 s);
the CPU provider took 128.9–146.3 s (mean 139.9 s). OpenVINO was faster
in each of the three paired rounds, but used about 2.4 GiB more sampled
peak RSS: roughly 5.5 GiB versus 3.0 GiB. The extra memory matters when
other local ASR models must run concurrently, whereas both primeLine
backends have ample headroom under the per-model time limit. For future
primeLine integration at that time, **ONNX Runtime CPU FP32 was the selected candidate**:
its roughly 2.4 GiB lower sampled RSS leaves more room for the other
ASR models, and its slowest measured run still finished in 146.3 s.
This is a resource/throughput decision, not a claim that its two
different words are more accurate than NeMo's.

I read every window's transcript to check coherence as well as
machine-detectable repetition. Across all three backends, the broad
conversation remains followable, but several windows contain
ungrammatical phrases, implausible word choices, or abrupt incomplete
thoughts; names and medical terminology are especially uncertain.
None of the 67 windows exceeded a 0.3 repeated-four-gram fraction.
Each backend repeated its own text exactly across all three ONNX runs;
the same six windows were empty with every backend. Independent
diarization marked short speech-like intervals in three of those six,
so they need audio review rather than automatic deletion or an
assertion that words were missed. In one of the two ONNX Runtime
differences it omitted a short, seemingly incoherent tail; in the
other it chose a different word. Without listening to the audio we
cannot tell whether either change helped or removed real speech.
These judgments measure textual plausibility, **not WER or verified
completeness**. The experimental ONNX workers returned one
window-level segment each; their TDT decoder does produce token
timestamps, but segment-level alignment and integration into the
normal Shum adapter had not yet been validated. The active primeLine
configuration at the time remained NeMo; later whole-file ONNX work is
described in the [primeLine guide](../adapters/asr/primeline_onnx_README.md).

### Same-checkpoint Flix CPU precision trials

The pinned Flix checkpoint `a9c347a904af5d31b28c537ac732e0618aed6136`
contains **BF16** weights (1,259 BF16 tensors), not FP32 weights.
The test host exposes AVX2 and AVX-VNNI, but no AVX-512 BF16 or
AMX BF16. Its original BF16 snapshot was left untouched. Separately
derived CTranslate2 FP32 and INT8 copies have the *same pinned source
manifest and model file hash*; the FP32 copy preserves the BF16 numeric
values without recovering any lost precision, while INT8 changes them.
The CTranslate2 CPU build here supports FP32 and INT8, not native BF16.

These additional trials used the exact **same 67 WAV windows** as the
primeLine comparison. Runs had a 600-second cutoff including worker
loading, except the clearly labelled FP32/PyTorch preliminary probe,
which was stopped after 571 seconds. Incomplete runs cannot establish
30-minute quality or compliance with the `<600 s` target. BF16/PyTorch used the
original BF16 weights and FP32 audio features; the installed
Transformers feature extractor cannot convert BF16 features to NumPy.
The regular Shum Transformers adapter instead loads this checkpoint
into FP32. CTranslate2 runs kept their converted weights outside the
source snapshot. VAD was enabled **only** in the explicitly marked
rows; it may discard faint speech and is not a quality-preserving
speed optimization until checked against audio.

| Flix CPU backend / precision | Processes × threads | VAD / decode | Completed by 600 s | Sampled RSS | Observed issue |
| --- | ---: | --- | ---: | ---: | --- |
| Transformers/PyTorch, original BF16 | 1 × 6 | No VAD, default | 4/67 | 5.1 GiB | Too slow; long suspect output on quiet window 0 |
| Transformers/PyTorch, FP32 load | 1 × 6 | No VAD, default | 5/67 by 571 s, then stopped | 8.8 GiB | Too slow; preliminary run stopped before its deadline |
| CTranslate2 FP32 derived from BF16 | 1 × 6 | No VAD, beam 1 | 20/67 | 12.2 GiB | Too slow, high RAM |
| CTranslate2 INT8 derived from BF16 | 3 × 6 | No VAD, beam 1 | 51/67 | 8.3 GiB combined | Incomplete |
| Same INT8 | 4 × 5 | No VAD, beam 1 | 52/67 | 11.1 GiB combined | More processes did not fix throughput |
| Same INT8, three identical trials | 3 × 6 | Silero VAD, beam 2, fast decode | **61 / 62 / 65 of 67** | **8.4 / 8.4 / 8.2 GiB combined** | All timed out; same repeating output in window 23 |
| Same INT8, normal decoding | 3 × 6 | Silero VAD, beam 2, fallback enabled | 59/67 | 8.6 GiB combined | Timed out; window 23 did not repeat |

The three VAD trials ran on identical input hashes, used about 16.2–16.4
CPU cores in aggregate, and returned exactly the same text on all 61
windows common to all runs. In every run window 23 contained a
four-gram repetition fraction of about 0.71. Five windows were empty;
independent diarization marked about 2.8 seconds of possible speech
in one of them and 1.1 seconds in another. Another low-speech window
yielded much shorter text with VAD than without it. These are
**audio-review candidates**, not proof of VAD omissions or correctness
of the unfiltered text. No human reference transcript exists, so no
WER was measured. Earlier CT2 INT8/VAD beam-2 trials passed in 461.0
seconds but repeated a different window. The new three-run failure
means that single result does not establish reliable throughput or
quality; high CPU package temperatures were observed after some of
the new runs, but their effect was not isolated. **Do not adopt any
Flix engine from these trials yet.** A further normal-decoding trial
removed the obvious text loop in window 23 (156 characters, no
repeated four-grams versus 160 characters, 0.71 with fast decode)
but produced awkward wording there and finished only 59 windows. It retained the same five empty
windows, so the VAD-completeness question remains open. That mode
also fails the speed gate; two more full repeats would not make it
eligible under the present hardware and deadline.

A later hash-verified diagnostic reproduced window 23's **exact** historical
fast-decode answer in a fresh single six-thread worker (INT8, VAD, beam 2):
four-gram repetition remained 0.71. That one-window run took 10.85 seconds,
including startup, and about 2.6 GiB peak RSS; it is not a full-corpus speed
result. The loop does not require concurrent workers. A persistent
sequence was stopped by an overly strict system-swap-out-only guard.
The revised guard retains the reserve and own-worker-swap checks, while
requiring memory PSI full avg10 at least 1.0% alongside system swap-out.
Short experiments then resumed: the three repeated suspect windows took
120.26 seconds with fast decode and 140.94 seconds with fallback.
Fast decode consistently looped on window 23; fallback avoided the loop
but varied its text and final temperature within a persistent worker,
even with requested seed resets. Three fresh seeded workers returned the
same fallback hypothesis instead. These are diagnostic observations,
not verified quality or full-corpus performance. The diagnostic helper kept
these failures visible instead of counting them as successes; it is no longer
bundled.

`benchmark-asr --corpus-manifest CORPUS.json` can reuse the same verified
67 clips without renormalizing them. For a manifest made by the helper,
pass its `audio_path` WAV as the positional input. Timeout, worker failure
and resource-stop reports retain completed/missing indices, window/worker
timing and sampled memory. The 600-second clock starts before worker
launch; first-result timing is not model-readiness timing. At least 4 GiB
of reserve is enforced; estimated worker peak remains an admission
estimate, not a memory limit.
Benchmarks verify the selected model locally before inference; they do
not query remote revisions or require unrelated role models to be
installed. Use a separate benchmark config with LLM disabled for local
engine experiments; the normal installation config remains unchanged.

The next same-checkpoint engine candidate is ONNX Runtime through Optimum
ONNX. A read-only feasibility probe, whose code is no longer bundled, found
existing graphs without source-revision/precision provenance and
insufficient headroom under conservative export/load estimates. A bounded
streaming audit subsequently verified numerical BF16-to-FP32 identity
for all 1,259 source parameters represented in the existing graphs.
Runtime/generation compatibility is tested separately under a kernel RAM
limit and zero swap; no ONNX full-corpus speed or accuracy result is
claimed. Production defaults are unchanged.

Whisper may report text with timestamps beyond the end of a clip. Such segments are excluded from the text sent to the LLM, while the unmodified hypothesis is retained in `raw_text` and the original intervals in `out_of_bounds_segments` for manual inspection.
The JSON quality status is `needs_audio_review` when gaps or advisory review flags remain, otherwise `text_reviewed_audio_not_verified`; neither claims the LLM has checked the recording itself.

## Speed-qualified profile trials

The measured local profile used primeLine FP32 ONNX with one six-thread
worker. Swiss German Turbo CTranslate2 and the Qwen3-ASR GGUF server were
experiments: their workers are no longer bundled and no automated role
selects them. This is an explicit local configuration, not a claim of
verified accuracy.

The portable runtime bundles primeLine's ONNX worker with its pinned
requirements. Keep original source snapshots, derived model assets,
native backend libraries and Python environments in the installation, not
the source checkout. Their guides explain required provenance manifests.
Use `resources.sequential_asr_roles = true` to run different models
sequentially without disabling Turbo's measured three-worker profile.
`--sequential-asr` still deliberately forces one worker.

Before replacing an existing installation, back up its binary and private
configuration; retain the previous immutable runtime and environments for
rollback. Preserve LLM, diarization and project settings. Do not update only
an original source revision while retaining older derived artifacts:
re-export/re-provision and validate the complete profile together.
Production Turbo retains individual utterance onsets, logs WAV-end
clipping and rejects invalid intervals; it does not use the benchmark
bridge's whole-window timestamp workaround. primeLine's decoder exposes
only coarse window timing, which is reported explicitly.

Fresh Swiss German Turbo CTranslate2 repeats (experimental code removed)
passed the three-run speed gate with effective `int8_float32` and approximately
6.10 GiB peak aggregate worker RSS. Empty windows were 0, 32, 40, 44 and 45
in every run. Text differed from run 1 in 23 windows in run 2 and 19 in run 3;
standard fallback selected nonzero sampling temperatures, so speed
repeatability is not deterministic-text or accuracy acceptance. An initial
protocol attempt rejected a raw decoder timestamp beyond its WAV bounds.
The experimental bridge now reports honest whole-window intervals while
retaining raw timing defects in diagnostics, not production utterance timing.

The Turbo ONNX comparison, from the same pinned repository revision, used
locally exported FP32 encoder, decoder and cached-decoder graphs. Separating graph tracing from bounded external-weight
streaming succeeded after guarded monolithic export failures. Proper ORT
optimization/prepacking and nonspinning pools reduced runtime overhead.
The beam-only profile still failed decoding, not the 600-second timeout.
The closer native Whisper timestamp/fallback plus Silero VAD profile then
completed only windows 0-28 before the actual 600-second deadline.

Keep Turbo/CTranslate2 INT8 with beam 3 and standard fallback as the measured
speed candidate; do not repeat unchanged failed ONNX profiles. This is not
exact decoder parity: HF and faster-whisper calculate compression ratios over
different byte representations, so the shared threshold 2.4 can trigger
different retries. Guarded decoder INT8 preprocessing did not produce a ready
model or inference measurement. Reject the tested FP32 ONNX profiles, not all
ONNX Runtime configurations. Quality acceptance and production integration
remain separate; application tests and builds were deferred as requested.

The Flix rows use the **same** pinned `Flix-AI/flix-swissgerman-full`
revision `a9c347a904af5d31b28c537ac732e0618aed6136`. The
[MIT-licensed Swiss German Turbo model](https://huggingface.co/gcoli/whisper-large-v3-turbo-swiss-german-mit)
uses revision `540fb2e7a9135048963c5de9822579c96f8962e5` (CT2 weights
verified with SHA-256 `baecb116482ebb80a434d4a71ab50d6642808b258b5ce0f82cfde571aca3dfa2`).
The [Parakeet v3 GGUF](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
uses revision `541d1f99c6b0c3cd0b11a95167540bb8edefd82b`. The Qwen
GGUF was converted from **original** `Qwen/Qwen3-ASR-1.7B` revision
`7278e1e70fe206f11671096ffdd38061171dd6e5`, not the configured `-hf`
repository. Qwen's 401.2 seconds include server startup; its 353.3-second
automatic-language run used an already running server. The old Transformers
Flix run took about 185 minutes on **35** minutes of audio, so it is not a
like-for-like row here.

| Diarization engine / setting | Seconds on 1800 seconds | Speakers | Observed disagreement |
| --- | ---: | ---: | --- |
| Community-1 ONNX, default clustering, 8 threads | 121.3 | 2 | PyTorch output had a third, short speaker |
| Community-1 ONNX, threshold 0.60, 8 threads | 259.3 | 2 | Still merges the short speaker |
| Community-1 ONNX, threshold 0.65, 8 threads | 205.4 | 3 | 91.9% mapped-label agreement on shared single-speaker speech with PyTorch, but only 1.5 of its 13.5 seconds for the shortest speaker |
| Community-1 ONNX, forced 3 speakers, 8 threads | 234.0 | 3 | 84.9% agreement on comparable shared speech; short speaker still uncertain |
| Nemotron 3 Q8_0 / NeMo-Speech.cpp V3 streaming preset | >610 (timed out) | Unknown | Did not meet the strict speed target |
| Nemotron 3 Q8_0 / NeMo-Speech.cpp V3 **offline geometry preset** | 60.2 | 3 | Only 71.7% mapped-label agreement on 935.8 seconds of speech common to both outputs; just 1.5 of 13.5 seconds of PyTorch's shortest speaker |

The Nemotron "offline geometry preset" (`--preset v3-offline`) still
**streams in chunks**; do not pass `--offline` on 30-minute audio, since
full-attention mode has an approximately 6.6-minute positional-table
limit. This comparison used the
[Nemotron 3 GGUF](https://huggingface.co/nvidia/Nemotron-3-Diarization)
revision `f667ed73aee57d40cc39428eb768b4fd87a0a29e` and an official
NeMo-Speech.cpp CPU **source build** pinned to commit
`8c15060bf0a71d7ac4f089931f2de65418b37128`. The v0.1.0 binary
reports this GGUF as compatible but fails inference with
`pre_ln transformer variant is not supported`; the later source commit
supports V3 pre-LN. The older PyTorch/pyannote CPU diarizer exceeded 600
seconds on 30 minutes. For the ONNX adapter's configuration, see
[diarization setup](../adapters/diarization/README.md).

**None of these quality proxies is WER or DER.** There is no human
transcript or speaker annotation for this recording. Model-to-model
character similarity (median to primeLine, with case/punctuation ignored)
was 0.78 for Turbo beam 3 and 0.87 for Parakeet v3; primeLine itself is
another Parakeet-family model, not a ground truth. Repeated four-grams
measure a specific failure, not completeness. Flix window 8 transcribes
without repetition in three consecutive single-worker passes **and**
with three simultaneous workers, but repeats in the complete beam-2/3
runs on an identical WAV; the cause remains unknown, so short probes do
not clear the full-run failure. Inspect audio in disputed windows 1, 3,
8, 22, 23, 24, 45, 46 and 52, especially possible omissions and the
short speaker. Never delete speech because ASR or diarization disagrees.
These faster engines are not production defaults; the complete
three-ASR-plus-diarization job has **not** been shown to finish within
10 minutes.

