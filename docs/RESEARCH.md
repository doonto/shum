# Transcription research and open questions

This summary preserves results and limitations, not private recordings,
transcripts, model files or personal configuration. Measurements describe the
tested inputs and implementations, not guarantees for other recordings.

## Architecture and quality

The current checkout supports whole-file primeLine with local attention,
local diarization and conversation-v2 review, with acoustic alignment optional.
Whole-file processing does not require a separate chunks stage. The LLM sees
text, not audio: conversational speaker assignments are hypotheses, and
decoder emissions with Native intervals can provide approximate turn timing
without certifying word boundaries or speaker identities.

On three German dialogue excerpts from [BeMaTaC](https://www.linguistik.hu-berlin.de/de/institut/professuren/korpuslinguistik/forschung/bematac)
with 841 normalized reference words,
whole-file local attention produced 142 errors; historical fixed 28-second
windows with overlap produced 143, and fixed 60-second windows without overlap
produced 117. This reused exploratory sample does not establish a quality gain
from local attention or an optimal segmentation.

An independent pre-LLM attribution study on three speaker-disjoint dialogues
from the same corpus measured speaker-attributed edit rates of 33.77% for
MMS+XLSR, 39.24% for MMS alone and 23.66% for a research-only TDT-point
baseline. The point baseline left fewer output tokens unresolved (78 versus
218) but had 8–9 wrong-speaker exact matches versus 4. XLSR added 62.81 s of
encoder time to 61.15 s of MMS work. This metric is not DER; standalone
variant wall time, memory and post-LLM quality were not measured. The sample
does not justify unconditional use or removal of either alignment model.

A separate small alignment-off pilot measured final WER of 17.12% with
alignment and 17.95% without, versus 17.00% for raw ASR. A single response per
variant and a small sample do not establish the final-quality contribution of
alignment. Alignment was disabled in the tested personal profile as a
time/quality tradeoff, not because equal quality was proved.

## Other approaches

- Pause-bounded 60-second primeLine input produced 120 errors on the
  841-word exploratory reference, versus 117 with fixed 60-second windows.
  Four 28-second pause-boundary cuts crossed annotated words. Pause/turn
  boundaries did not beat matched fixed controls.
- An older dual-ASR/LLM synthesis pilot used only 44 words, with zero errors
  already in the single-edit baseline and unequal editing permissions. It
  showed failures of that synthesis, not that dual-ASR synthesis cannot help.
  A reference-informed oracle is not an operational selector.
- A local audio-conditioned Voxtral pilot on three clips saved two errors on
  a 203-word normalized reference versus primeLine, but did not improve the
  verbatim score and sometimes deleted repetitions or violated the format.
  It did not qualify acoustic review for production.

## Review and recovery

A historical resumed review made 83 sequential requests for 1538 reported
scopes in 23m55s. A later fresh review of the recording used one request for
1588 reported scopes in 2m, with 53,408 input/output tokens. The old counters
measured requested scopes, not verified output coverage. These observations
do not establish equal transcript quality or predict provider latency.

In another recording, a response represented only 44 of 596 sources while an
old checkpoint recorded all as processed. Current conversation-v2 completion
counts IDs present in accepted turns. Missing IDs trigger bounded review
recovery while preserving responses and reusing ASR/diarization when valid.
This structural check does not prove that the linked text is complete or
correct. The actual provider-side cause of that partial response is unknown.

## Local history archive

The original session's event log (`events.json.gz`) and a text rendering of it
(`source-thread.log`) are retained outside this repository under
`the private session archive` for historical recovery, with the
documentation audit thread exported as
`the private audit export`. They may contain
private material and must not be committed. The first copy of the session
archive was lost; it was rebuilt on 2026-12-12 from the predecessor thread's
storage, and both source threads were deleted afterwards, so these directories
are the only copies. The two text attachments of the original session are no
longer present on this machine, so only their quoted content in the event log
survives. Six tool outputs were truncated before archiving and no copy restores
them. The archive is neither portable nor a complete experiment dataset.

## Evidence needed next

Evaluate final text, speaker and turn errors, omissions, negations and timing
against independent human references, including German dialect, Russian,
language switches, short replies and overlap. Compare models and adapters on
matched data, full elapsed time, memory and cost. Cached resumes, source-ID
coverage, model agreement and the historical 600-second benchmark threshold
do not establish final quality or workflow optimality.

Operational details and recovery conditions are in the
[usage guide](USAGE.ru.md) and [API guide](API.md); project-wide optimization
principles are in [AGENTS.md](../AGENTS.md).
