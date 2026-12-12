use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::config::Alignment;
use crate::core::Hypothesis;
use crate::process::{self, TaskContext};
use crate::speaker_attribution::{
    AcousticInterval, AlignedTextUnit, AsrSource, SourceRef, WorkerAlignmentOutput,
    WorkerExpectedIdentity, convert_worker_alignment,
};

pub(crate) const CANONICAL_ASSEMBLY_CACHE_VERSION: &str = "regular-activity-actor-barriers-v2";

// Recorded release identities. They are migration data for the predecessor
// table below, not inputs to the current identity: that identity is derived
// from the adapter bytes compiled into the binary (installation::artifact_sha256).
pub(crate) const CONTRACT_FIXED_PACKAGE: &str =
    "0f47cfcef688f173c2250e9e084a11b41d28778c2fc8d92c2fce88c16987c1d1";
pub(crate) const PROFILE_PACKAGE: &str =
    "5660b64fe29ae5bd0126a3262c9d3e9eb62097d27ec76247cb3323e64156eb81";
pub(crate) const PROGRESS_PACKAGE: &str =
    "9638b215df734e5392ee017af3362b799406f3bdf32b2fa8f30049ca373967ee";
pub(crate) const TELEMETRY_PACKAGE: &str =
    "b2b6477fedaa9d4f567cc936a05f63d8459384490931c59df068e194bba3fc1c";
pub(crate) const INLINE_BATCH_PACKAGE: &str =
    "d821dbed6c7826858acdd980e03a31d9376d4a4c6e75fa6f9f210ee864e470b1";
pub(crate) const SOURCE_RANGE_PACKAGE: &str =
    "caa2ffab35f39c955019b417c74da20e4d74542b30f3c03c6a08c06bb1647bae";
pub(crate) const EXACT_RANGE_EDGE_PACKAGE: &str =
    "c749d6e16bea3a2cb62dbf0ecfe4802a66ef81cfc6a5ee74e2b0f07404d37b41";
// Produced by the stage-protocol release: alignment `--serve` plus the session split.
pub(crate) const PROTOCOL_PERSISTENT_PACKAGE: &str =
    "44f6749427688fe5ea5609e626c429b4ed1c1f1458bfebeb46e5fd742d5c6276";

// Only exact, directed upgrades with checked canonical-output parity preserve saved results.
pub(crate) fn alignment_package_predecessors(current: &str) -> &'static [&'static str] {
    match current {
        PROFILE_PACKAGE => &[CONTRACT_FIXED_PACKAGE],
        PROGRESS_PACKAGE => &[CONTRACT_FIXED_PACKAGE, PROFILE_PACKAGE],
        TELEMETRY_PACKAGE => &[CONTRACT_FIXED_PACKAGE, PROFILE_PACKAGE, PROGRESS_PACKAGE],
        INLINE_BATCH_PACKAGE => &[
            CONTRACT_FIXED_PACKAGE,
            PROFILE_PACKAGE,
            PROGRESS_PACKAGE,
            TELEMETRY_PACKAGE,
        ],
        SOURCE_RANGE_PACKAGE => &[
            CONTRACT_FIXED_PACKAGE,
            PROFILE_PACKAGE,
            PROGRESS_PACKAGE,
            TELEMETRY_PACKAGE,
            INLINE_BATCH_PACKAGE,
        ],
        EXACT_RANGE_EDGE_PACKAGE => &[SOURCE_RANGE_PACKAGE],
        PROTOCOL_PERSISTENT_PACKAGE => &[
            CONTRACT_FIXED_PACKAGE,
            PROFILE_PACKAGE,
            PROGRESS_PACKAGE,
            TELEMETRY_PACKAGE,
            INLINE_BATCH_PACKAGE,
            SOURCE_RANGE_PACKAGE,
            EXACT_RANGE_EDGE_PACKAGE,
        ],
        _ => &[],
    }
}

/// The range-selection cache contract started at the edge release. A later
/// release inherits it only through a proven predecessor edge, never by naming
/// the live package here.
fn inherits_selection_cache_contract(package: &str) -> bool {
    package == EXACT_RANGE_EDGE_PACKAGE
        || alignment_package_predecessors(package).contains(&EXACT_RANGE_EDGE_PACKAGE)
}

fn compatible_chunk_fingerprint(value: &Value, saved: &str) -> Result<bool> {
    let current = value["alignment"]["package_sha256"]
        .as_str()
        .context("alignment fingerprint lacks package identity")?;
    for predecessor in alignment_package_predecessors(current) {
        let mut candidate = value.clone();
        candidate["alignment"]["package_sha256"] = json!(predecessor);
        if digest(&serde_json::to_vec(&candidate)?) == saved {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
#[test]
fn alignment_package_compatibility_is_exact_directed_and_resource_bound() -> Result<()> {
    let original = json!({
        "alignment": {"package_sha256": CONTRACT_FIXED_PACKAGE,
            "resources": {"mms": {"sha256": "weights"}, "score_boundary": -4.0},
            "capture_tdt_roles": ["primeline"]},
        "request": {"audio": {"sha256": "audio"}, "sources": ["canonical"]},
        "chunk_index": 0, "recording_language": "de", "vad_options": {"threshold": 0.5}
    });
    let saved = digest(&serde_json::to_vec(&original)?);
    for package in [
        PROFILE_PACKAGE,
        PROGRESS_PACKAGE,
        TELEMETRY_PACKAGE,
        INLINE_BATCH_PACKAGE,
        SOURCE_RANGE_PACKAGE,
    ] {
        let mut current = original.clone();
        current["alignment"]["package_sha256"] = json!(package);
        assert!(compatible_chunk_fingerprint(&current, &saved)?);
        for (pointer, replacement) in [
            ("/alignment/resources/mms/sha256", json!("other weights")),
            ("/alignment/resources/score_boundary", json!(-3.0)),
            ("/alignment/capture_tdt_roles", json!([])),
            ("/request/audio/sha256", json!("other audio")),
            ("/request/sources", json!(["changed text"])),
            ("/recording_language", json!("ru")),
            ("/vad_options/threshold", json!(0.6)),
            ("/chunk_index", json!(1)),
        ] {
            let mut changed = current.clone();
            *changed.pointer_mut(pointer).unwrap() = replacement;
            assert!(
                !compatible_chunk_fingerprint(&changed, &saved)?,
                "{pointer}"
            );
        }
    }
    let mut profiled = original.clone();
    profiled["alignment"]["package_sha256"] = json!(PROFILE_PACKAGE);
    let profile_saved = digest(&serde_json::to_vec(&profiled)?);
    let mut progress = profiled.clone();
    progress["alignment"]["package_sha256"] = json!(PROGRESS_PACKAGE);
    assert!(compatible_chunk_fingerprint(&progress, &profile_saved)?);
    assert!(!compatible_chunk_fingerprint(&original, &profile_saved)?);
    let mut telemetry = progress.clone();
    telemetry["alignment"]["package_sha256"] = json!(TELEMETRY_PACKAGE);
    assert!(compatible_chunk_fingerprint(
        &telemetry,
        &digest(&serde_json::to_vec(&progress)?)
    )?);
    assert!(!compatible_chunk_fingerprint(
        &progress,
        &digest(&serde_json::to_vec(&telemetry)?)
    )?);
    let mut inline = telemetry.clone();
    inline["alignment"]["package_sha256"] = json!(INLINE_BATCH_PACKAGE);
    assert!(compatible_chunk_fingerprint(
        &inline,
        &digest(&serde_json::to_vec(&telemetry)?)
    )?);
    assert!(!compatible_chunk_fingerprint(
        &telemetry,
        &digest(&serde_json::to_vec(&inline)?)
    )?);
    for excluded in [
        "522ceba82f0792361797a880327b477cac5fa1083c467501c00bd22b30b93f26",
        "ca0cae40ee9af8cb6f5a29e73e243de3afe031f32bc5c283517c39c8059b93a1",
        "unknown",
        "76ea79c3ddb002dd4cdef13f76f39c9a9fba714b6a6721c8ae4839faa64d8440",
    ] {
        assert!(alignment_package_predecessors(excluded).is_empty());
        let mut earlier = original.clone();
        earlier["alignment"]["package_sha256"] = json!(excluded);
        assert!(!compatible_chunk_fingerprint(
            &progress,
            &digest(&serde_json::to_vec(&earlier)?)
        )?);
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn exact_range_edge_upgrade_preserves_only_bound_predecessor() -> Result<()> {
    let previous = json!({"alignment":{"package_sha256":SOURCE_RANGE_PACKAGE,"resources":{"mms":"weights"}},
        "schema_version":3,"request":{"selection":{"source_audio_sha256":"audio","tdt_sha256":"tdt","sample_range":[16102400,16550400]}}});
    let saved = digest(&serde_json::to_vec(&previous)?);
    let mut current = previous.clone();
    current["alignment"]["package_sha256"] = json!(EXACT_RANGE_EDGE_PACKAGE);
    assert!(compatible_chunk_fingerprint(&current, &saved)?);
    assert!(!compatible_chunk_fingerprint(
        &previous,
        &digest(&serde_json::to_vec(&current)?)
    )?);
    for pointer in [
        "/alignment/resources/mms",
        "/request/selection/source_audio_sha256",
        "/request/selection/tdt_sha256",
    ] {
        let mut changed = current.clone();
        *changed.pointer_mut(pointer).unwrap() = json!("changed");
        assert!(!compatible_chunk_fingerprint(&changed, &saved)?);
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn a_saved_edge_fingerprint_is_accepted_by_the_protocol_release() -> Result<()> {
    let mut value = json!({
        "alignment": {"package_sha256": PROTOCOL_PERSISTENT_PACKAGE,
            "resources": {"mms": {"sha256": "weights"}, "score_boundary": -4.0},
            "capture_tdt_roles": ["primeline"]},
        "request": {"audio": {"sha256": "audio"}, "sources": ["canonical"]},
        "chunk_index": 0, "recording_language": "de", "vad_options": {"threshold": 0.5}
    });
    let mut edge = value.clone();
    edge["alignment"]["package_sha256"] = json!(EXACT_RANGE_EDGE_PACKAGE);
    let saved = digest(&serde_json::to_vec(&edge)?);
    assert!(compatible_chunk_fingerprint(&value, &saved)?);
    let chain = alignment_package_predecessors(PROTOCOL_PERSISTENT_PACKAGE);
    assert_eq!(
        chain,
        &[
            CONTRACT_FIXED_PACKAGE,
            PROFILE_PACKAGE,
            PROGRESS_PACKAGE,
            TELEMETRY_PACKAGE,
            INLINE_BATCH_PACKAGE,
            SOURCE_RANGE_PACKAGE,
            EXACT_RANGE_EDGE_PACKAGE,
        ]
    );
    assert_eq!(chain.last(), Some(&EXACT_RANGE_EDGE_PACKAGE));
    for earlier in [
        PROTOCOL_PERSISTENT_PACKAGE,
        SOURCE_RANGE_PACKAGE,
        INLINE_BATCH_PACKAGE,
    ] {
        assert!(
            alignment_package_predecessors(earlier).last() != Some(&PROTOCOL_PERSISTENT_PACKAGE)
        );
        assert!(!alignment_package_predecessors(earlier).contains(&PROTOCOL_PERSISTENT_PACKAGE));
    }
    value["alignment"]["package_sha256"] = json!(PROTOCOL_PERSISTENT_PACKAGE);
    assert!(!compatible_chunk_fingerprint(
        &edge,
        &digest(&serde_json::to_vec(&value)?)
    )?);
    Ok(())
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum AlignmentOperation {
    RuntimeLoad,
    MmsLoad,
    MmsEncoder,
    Vad,
    MmsDecode,
    XlsrLoad,
    XlsrEncoder,
    XlsrDecode,
    WhisperLoad,
    WhisperEncoder,
    WhisperDtw,
    Lcs,
    MmsGate,
    XlsrGate,
    CrossUnitGate,
    ReuseAcousticWindow,
}

impl AlignmentOperation {
    fn detail(&self) -> &'static str {
        match self {
            Self::RuntimeLoad => "Loading alignment runtime",
            Self::MmsLoad => "Loading MMS model",
            Self::MmsEncoder => "MMS acoustic inference",
            Self::Vad => "VAD speech detection",
            Self::MmsDecode => "MMS forced decoding",
            Self::XlsrLoad => "German XLSR fallback: loading model",
            Self::XlsrEncoder => "German XLSR fallback: acoustic inference",
            Self::XlsrDecode => "German XLSR fallback: forced decoding",
            Self::WhisperLoad => "Loading Whisper fallback model",
            Self::WhisperEncoder => "Whisper fallback acoustic inference",
            Self::WhisperDtw => "Whisper fallback forced alignment",
            Self::Lcs => "Deterministic LCS validation",
            Self::MmsGate => "Deterministic MMS evidence validation",
            Self::XlsrGate => "Deterministic XLSR evidence validation",
            Self::CrossUnitGate => "Deterministic cross-unit validation",
            Self::ReuseAcousticWindow => "Reusing checked acoustic window encodings",
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum AlignmentProgressKind {
    Progress,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AlignmentProgress {
    event: AlignmentProgressKind,
    key: String,
    operation: AlignmentOperation,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AlignmentCompletion {
    key: String,
    output_sha256: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum AlignmentBatchEvent {
    Progress(AlignmentProgress),
    Metrics(AlignmentMetrics),
    Completion(AlignmentCompletion),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AlignmentMetrics {
    event: AlignmentMetricsKind,
    key: String,
    operations: std::collections::BTreeMap<String, crate::execution::OperationMetrics>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum AlignmentMetricsKind {
    Metrics,
}

fn parse_batch_event(line: &str, expected_key: &str) -> Result<AlignmentBatchEvent> {
    let event: AlignmentBatchEvent =
        serde_json::from_str(line).context("invalid alignment batch event schema or operation")?;
    let key = match &event {
        AlignmentBatchEvent::Progress(progress) => &progress.key,
        AlignmentBatchEvent::Metrics(metrics) => &metrics.key,
        AlignmentBatchEvent::Completion(completion) => &completion.key,
    };
    ensure!(
        key == expected_key,
        "alignment event key is not the active expected request"
    );
    if let AlignmentBatchEvent::Metrics(metrics) = &event {
        for (name, row) in &metrics.operations {
            ensure!(
                [
                    "hash",
                    "artifact_validation",
                    "backend_initialize",
                    "uroman_load",
                    "mms_load",
                    "xlsr",
                    "xlsr_encoder",
                    "xlsr_load",
                    "xlsr_decode",
                    "encode",
                    "audio_pcm_conversion",
                    "mms_encoder",
                    "vad",
                    "mms_decode",
                    "mms_forced_path",
                    "whisper_dtw",
                    "lcs",
                    "xlsr_gate",
                    "tdt_mapping",
                    "mms_gate",
                    "json_read",
                    "window",
                    "audio_read",
                    "tdt_read",
                    "text_units",
                    "cross_unit_gate",
                    "json_write_fsync",
                    "worker",
                ]
                .contains(&name.as_str()),
                "unknown alignment timing operation"
            );
            row.validate()?;
        }
    }
    Ok(event)
}

#[cfg(test)]
#[test]
fn alignment_batch_progress_contract() -> Result<()> {
    let progress = r#"{"event":"progress","key":"2","operation":"mms_encoder"}"#;
    assert!(matches!(
        parse_batch_event(progress, "2")?,
        AlignmentBatchEvent::Progress(_)
    ));
    assert!(matches!(
        parse_batch_event(
            r#"{"event":"progress","key":"2","operation":"reuse_acoustic_window"}"#,
            "2"
        )?,
        AlignmentBatchEvent::Progress(_)
    ));
    let metrics = r#"{"event":"metrics","key":"2","operations":{"mms_encoder":{"calls":1,"failed_calls":0,"inclusive_wall_seconds":2.0,"exclusive_wall_seconds":1.0,"inclusive_cpu_seconds":4.0,"exclusive_cpu_seconds":3.0}}}"#;
    assert!(matches!(
        parse_batch_event(metrics, "2")?,
        AlignmentBatchEvent::Metrics(_)
    ));
    assert!(parse_batch_event(metrics, "1").is_err());
    assert!(parse_batch_event(&metrics.replace("mms_encoder", "invented"), "2").is_err());
    assert!(
        parse_batch_event(
            &metrics.replace("\"failed_calls\":0", "\"failed_calls\":2"),
            "2"
        )
        .is_err()
    );
    assert!(parse_batch_event(progress, "1").is_err());
    for invalid in [
        r#"{"event":"unknown","key":"2","operation":"mms_encoder"}"#,
        r#"{"event":"progress","key":"2","operation":"invented"}"#,
        r#"{"event":"progress","key":"02","operation":"mms_encoder"}"#,
        r#"{"event":"progress","key":"2","operation":"mms_encoder","output_sha256":"hash"}"#,
        r#"{"key":"2","output_sha256":"hash","completed":1}"#,
    ] {
        assert!(parse_batch_event(invalid, "2").is_err(), "{invalid}");
    }
    assert!(matches!(
        parse_batch_event(r#"{"key":"2","output_sha256":"hash"}"#, "2")?,
        AlignmentBatchEvent::Completion(_)
    ));
    Ok(())
}

pub struct TdtInput<'a> {
    pub path: &'a Path,
    pub source_id: &'a str,
    pub source_text: &'a str,
    pub model_manifest: &'a Path,
}

pub struct AlignedChunk {
    pub identity: WorkerExpectedIdentity,
    pub window: AcousticInterval,
    pub units: Vec<AlignedTextUnit>,
    pub output_sha256: String,
    pub cached: bool,
}

pub struct ChunkInput<'a> {
    pub directory: &'a Path,
    pub chunk_index: usize,
    pub wav: &'a Path,
    pub global_offset: f64,
    pub hypotheses: &'a [(String, Hypothesis)],
    pub tdt: Option<&'a TdtInput<'a>>,
    pub recording_language: Option<crate::config::RecordingLanguage>,
}
/// Schema-three selections retain the complete source and original sample coordinate system.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RangeSelection {
    pub source_id: String,
    pub source_chunk_index: usize,
    pub source_path: std::path::PathBuf,
    pub source_artifact_sha256: String,
    pub full_source_text_sha256: String,
    pub text_byte_range: [usize; 2],
    pub source_audio_sha256: String,
    pub source_audio_duration: f64,
    pub source_audio_global_offset: f64,
    pub sample_range: [u64; 2],
    pub tdt_sha256: String,
}
/// Lexical/format runs matching the worker's Unicode word/apostrophe tokenizer.
pub(crate) fn canonical_text_ranges(
    text: &str,
) -> Vec<(
    std::ops::Range<usize>,
    crate::speaker_attribution::TextUnitKind,
)> {
    use crate::speaker_attribution::TextUnitKind;
    let characters: Vec<_> = text.char_indices().collect();
    let mut result = Vec::new();
    let mut cursor = 0;
    let mut index = 0;
    while index < characters.len() {
        if !characters[index].1.is_alphanumeric() {
            index += 1;
            continue;
        }
        let start = characters[index].0;
        if cursor < start {
            result.push((cursor..start, TextUnitKind::Formatting));
        }
        index += 1;
        while index < characters.len() {
            let character = characters[index].1;
            if character.is_alphanumeric() {
                index += 1;
            } else if matches!(character, '\'' | '’')
                && index + 1 < characters.len()
                && characters[index + 1].1.is_alphanumeric()
            {
                index += 2;
            } else {
                break;
            }
        }
        cursor = characters.get(index).map_or(text.len(), |row| row.0);
        result.push((start..cursor, TextUnitKind::Lexical));
    }
    if cursor < text.len() {
        result.push((cursor..text.len(), TextUnitKind::Formatting));
    }
    result
}

pub(crate) fn anchor_partition(
    text: &str,
    metadata: &Value,
    audio_sha256: &str,
    duration: f64,
    windows: &[crate::audio::ProcessingInterval],
) -> Result<Vec<(std::ops::Range<usize>, Option<usize>)>> {
    ensure!(
        metadata["schema_version"] == 1
            && metadata["kind"] == "tdt_token_emission_anchors"
            && metadata["source_text_sha256"] == digest(text.as_bytes())
            && metadata["audio"]["sha256"] == audio_sha256
            && metadata["audio"]["sample_rate"] == 16000
            && metadata["audio"]["duration_seconds"].as_f64() == Some(duration)
            && metadata["coordinates"]["unit"] == "seconds"
            && metadata["coordinates"]["origin"] == "input_wav_start"
            && metadata["coordinates"]["window_start"].as_f64() == Some(0.0)
            && metadata["coordinates"]["window_end"].as_f64() == Some(duration)
            && metadata["coordinates"]
                .get("global_offset")
                .is_none_or(|offset| offset.is_null() || offset.as_f64() == Some(0.0)),
        "TDT partition source/audio/coordinate identity mismatch"
    );
    let ranges = canonical_text_ranges(text);
    if metadata["token_text_mapping"]["status"] != "exact" {
        ensure!(
            metadata["token_text_mapping"]["status"] == "unsupported",
            "invalid TDT mapping status"
        );
        return Ok(ranges.into_iter().map(|(range, _)| (range, None)).collect());
    }
    ensure!(
        metadata["token_text_mapping"]["range_unit"] == "utf8_bytes",
        "TDT mapping is not UTF8"
    );
    let tokens = metadata["tokens"]
        .as_array()
        .context("TDT tokens missing")?;
    let mut cursor = 0;
    let mut previous = 0.0;
    let mut anchors = Vec::with_capacity(tokens.len());
    for token in tokens {
        let spelling = token["token"].as_str().context("TDT token missing")?;
        let end = cursor + spelling.len();
        let point = token["emission_seconds"]
            .as_f64()
            .context("TDT emission anchor missing")?;
        ensure!(
            point.is_finite()
                && point >= previous
                && point <= duration
                && token["text_byte_range"] == json!([cursor, end])
                && text.get(cursor..end) == Some(spelling),
            "TDT anchor mapping changed or is incomplete/nonmonotonic"
        );
        anchors.push((cursor..end, point));
        cursor = end;
        previous = point;
    }
    ensure!(
        cursor == text.len(),
        "TDT mapping omitted canonical source bytes"
    );
    let mut owners = Vec::with_capacity(ranges.len());
    let mut token_index = 0;
    for (range, kind) in &ranges {
        if *kind == crate::speaker_attribution::TextUnitKind::Formatting {
            owners.push(None);
            continue;
        }
        while token_index < anchors.len() && anchors[token_index].0.end <= range.start {
            token_index += 1;
        }
        let points: Vec<_> = anchors[token_index..]
            .iter()
            .take_while(|(token, _)| token.start < range.end)
            .filter(|(token, _)| token.end > range.start)
            .map(|(_, point)| *point)
            .collect();
        let owner = points.first().and_then(|point| {
            windows.iter().position(|window| {
                window.core.start <= *point
                    && (*point < window.core.end
                        || (*point == duration && window.core.end == duration))
            })
        });
        owners.push(owner.filter(|&index| {
            points.iter().all(|point| {
                windows[index].context.start <= *point && *point <= windows[index].context.end
            })
        }));
    }
    for i in 0..ranges.len() {
        if ranges[i].1 == crate::speaker_attribution::TextUnitKind::Formatting {
            owners[i] = if i > 0 {
                owners[i - 1]
            } else {
                owners.get(i + 1).copied().flatten()
            };
        }
    }
    Ok(ranges
        .into_iter()
        .zip(owners)
        .map(|((range, _), owner)| (range, owner))
        .collect())
}

pub(crate) fn projected_language(
    canonical: Option<&str>,
    recording: Option<crate::config::RecordingLanguage>,
) -> Result<String> {
    use crate::config::RecordingLanguage;
    if recording == Some(RecordingLanguage::Mixed) {
        return Ok("unknown".into());
    }
    let canonical =
        canonical.filter(|language| !language.trim().is_empty() && *language != "unknown");
    if let Some(canonical) = canonical {
        if let Some(recording) = recording {
            ensure!(
                canonical == recording.as_str(),
                "recording language {} conflicts with canonical ASR language {canonical}; no language was overridden",
                recording.as_str()
            );
        }
        return Ok(canonical.to_owned());
    }
    recording.map(|language| language.as_str().to_owned()).context(
        "ASR did not report a language; choose --language de, --language ru or --language mixed (API: language). The choice is persisted per recording; no language is inferred from resources."
    )
}

/// Exact UTF-8 text runs only; these are not acoustically verified words.
pub(crate) fn retain_unaligned_sources(
    sources: &[AsrSource<'_>],
) -> Vec<crate::speaker_attribution::AlignedTextUnit> {
    use crate::speaker_attribution::{AlignedTextUnit, TextUnitKind, UnitRef};
    let mut units = Vec::new();
    for source in sources {
        let text = &source.hypothesis.text;
        let mut start = 0;
        let mut previous = None;
        let mut index = 0;
        for (offset, character) in text.char_indices() {
            let kind = if character.is_alphanumeric() {
                TextUnitKind::Lexical
            } else {
                TextUnitKind::Formatting
            };
            if let Some(previous_kind) = previous
                && previous_kind != kind
            {
                units.push(AlignedTextUnit {
                    reference: UnitRef {
                        source: source.reference.clone(),
                        unit_index: index,
                        token_byte_range: start..offset,
                    },
                    timing: None,
                    acoustic_support: None,
                    quality_rejections: if previous_kind == TextUnitKind::Lexical {
                        vec!["mixed_requires_per_unit_language_evidence".into()]
                    } else {
                        Vec::new()
                    },
                    kind: previous_kind,
                });
                index += 1;
                start = offset;
            }
            previous = Some(kind);
        }
        if let Some(kind) = previous {
            units.push(AlignedTextUnit {
                reference: UnitRef {
                    source: source.reference.clone(),
                    unit_index: index,
                    token_byte_range: start..text.len(),
                },
                timing: None,
                acoustic_support: None,
                quality_rejections: if kind == TextUnitKind::Lexical {
                    vec!["mixed_requires_per_unit_language_evidence".into()]
                } else {
                    Vec::new()
                },
                kind,
            });
        }
    }
    units
}

#[derive(Serialize, Deserialize)]
struct CacheIdentity {
    schema_version: u32,
    fingerprint: String,
    output_sha256: String,
}

fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn file_digest(path: &Path) -> Result<String> {
    Ok(digest(&fs::read(path).with_context(|| {
        format!("cannot read {}", path.display())
    })?))
}

fn without_artifact_locations(value: &mut Value) {
    if let Some(object) = value.as_object_mut() {
        object.remove("path");
        object.remove("directory");
        for key in ["manifest", "encoder_artifact"] {
            if let Some(artifact) = object.get_mut(key) {
                without_artifact_locations(artifact);
            }
        }
    }
}

fn declared_model_identity(resources: &Value) -> Result<Value> {
    ensure!(
        resources.is_object(),
        "alignment resources must be an object"
    );
    let mut declaration = json!({});
    for key in [
        "mms",
        "vad",
        "whisper",
        "xlsr",
        "runtime_packages",
        "calibration",
    ] {
        let mut value = resources.get(key).cloned().unwrap_or(Value::Null);
        if matches!(key, "mms" | "vad" | "whisper" | "xlsr") {
            without_artifact_locations(&mut value);
        }
        declaration[key] = value;
    }
    Ok(declaration)
}

pub fn align_chunk(
    settings: &Alignment,
    input: ChunkInput<'_>,
    context: Option<&TaskContext>,
) -> Result<AlignedChunk> {
    align_chunks(settings, &[input], context, |_, _| Ok(()))?
        .pop()
        .context("alignment returned no chunk")
}

struct BatchContext {
    resources: Value,
    alignment: Value,
    declared_models: Value,
    range_manifest_hashes:
        std::cell::RefCell<std::collections::BTreeMap<std::path::PathBuf, String>>,
}

impl BatchContext {
    fn capture(settings: &Alignment) -> Result<Self> {
        let resources: Value = serde_json::from_slice(
            &fs::read(&settings.resources).context("cannot read alignment resources")?,
        )
        .context("invalid alignment resources JSON")?;
        let alignment = serde_json::to_value(crate::workflow::AlignmentIdentity::from_resources(
            settings, &resources,
        )?)?;
        let declared_models = declared_model_identity(&resources)?;
        Ok(Self {
            resources,
            alignment,
            declared_models,
            range_manifest_hashes: std::cell::RefCell::new(std::collections::BTreeMap::new()),
        })
    }
}

// Lexicographic field order preserves the schema-one JSON fingerprint bytes.
#[derive(Serialize)]
struct ChunkFingerprint<'a> {
    alignment: &'a Value,
    chunk_index: usize,
    declared_models: &'a Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    recording_language: Option<crate::config::RecordingLanguage>,
    request: &'a Value,
    schema_version: u32,
    vad_options: Option<&'a Value>,
}

struct PreparedChunk {
    request: Value,
    output_path: std::path::PathBuf,
    cache_path: std::path::PathBuf,
    fingerprint: String,
    identity: WorkerExpectedIdentity,
    window: AcousticInterval,
    cached_output_sha256: Option<String>,
    selection: Option<RangeSelection>,
}

fn prepare_chunk(
    batch: &BatchContext,
    input: &ChunkInput<'_>,
    context: Option<&TaskContext>,
    selection: Option<&RangeSelection>,
) -> Result<PreparedChunk> {
    let ChunkInput {
        directory,
        chunk_index,
        wav,
        global_offset,
        hypotheses,
        tdt,
        recording_language,
    } = *input;
    ensure!(
        global_offset.is_finite() && global_offset >= 0.0,
        "alignment global offset must be finite and nonnegative"
    );
    ensure!(!hypotheses.is_empty(), "alignment needs an ASR source");
    fs::create_dir_all(directory)?;
    let directory = directory.canonicalize()?;
    if let Some(context) = context {
        context.check_cancelled()?;
    }
    let duration = if let Some(selection) = selection {
        ensure!(
            selection.sample_range[0] < selection.sample_range[1],
            "empty alignment sample range"
        );
        (selection.sample_range[1] - selection.sample_range[0]) as f64 / 16000.0
    } else {
        crate::audio::normalized_wav_duration(wav)?
    };
    let window = AcousticInterval {
        start: global_offset,
        end: global_offset + duration,
    };
    ensure!(window.end.is_finite(), "alignment window overflows");
    let audio_sha256 = if let Some(selection) = selection {
        ensure!(
            global_offset
                == selection.source_audio_global_offset
                    + selection.sample_range[0] as f64 / 16000.0,
            "range sample origin disagrees with alignment offset"
        );
        selection.source_audio_sha256.clone()
    } else {
        file_digest(wav)?
    };
    let mut source_ids = std::collections::BTreeSet::new();
    let source_requests = hypotheses
        .iter()
        .map(|(role, hypothesis)| {
            ensure!(
                !role.is_empty() && source_ids.insert(role),
                "duplicate or empty alignment source ID: {role:?}"
            );
            Ok(json!({
                "source_id": role,
                "source_text_sha256": digest(hypothesis.text.as_bytes()),
                "text": hypothesis.text,
                "language": projected_language(hypothesis.language.as_deref(), recording_language)?,
            }))
        })
        .collect::<Result<Vec<_>>>()?;
    let tdt_request = tdt
        .map(|input| {
            let mut value = json!({
                "path": input.path.canonicalize()?,
                "sha256": selection.map_or_else(|| file_digest(input.path), |s| Ok(s.tdt_sha256.clone()))?,
                "source_id": input.source_id,
                "model_manifest": {
                    "path": input.model_manifest.canonicalize()?,
                    "sha256": if selection.is_some() {
                        let mut hashes = batch.range_manifest_hashes.borrow_mut();
                        if !hashes.contains_key(input.model_manifest) {
                            hashes.insert(input.model_manifest.to_owned(), file_digest(input.model_manifest)?);
                        }
                        hashes[input.model_manifest].clone()
                    } else { file_digest(input.model_manifest)? },
                },
            });
            if selection.is_none() { value["source_text"] = json!(input.source_text); }
            Ok::<_, anyhow::Error>(value)
        })
        .transpose()?;
    let mut request = json!({
        "schema_version": 1,
        "audio": {
            "path": wav.canonicalize()?,
            "sha256": audio_sha256,
            "local_window": [0.0, duration],
            "global_offset": global_offset,
            "global_window": [window.start, window.end],
        },
        "sources": source_requests,
    });
    if let Some(value) = tdt_request {
        request["tdt"] = value;
    }
    if let Some(selection) = selection {
        request["schema_version"] = json!(3);
        request["selection"] = serde_json::to_value(selection)?;
    }
    let mut semantic_request = request.clone();
    without_artifact_locations(&mut semantic_request["audio"]);
    if let Some(value) = semantic_request.get_mut("tdt") {
        without_artifact_locations(value);
        if let Some(manifest) = value.get_mut("model_manifest") {
            without_artifact_locations(manifest);
        }
    }
    if selection.is_some() {
        semantic_request["selection"]
            .as_object_mut()
            .unwrap()
            .remove("source_path");
    }
    let fingerprint_value = ChunkFingerprint {
        alignment: &batch.alignment,
        chunk_index,
        declared_models: &batch.declared_models,
        recording_language,
        request: &semantic_request,
        schema_version: if selection.is_some() { 3 } else { 1 },
        vad_options: batch.resources.get("vad_options"),
    };
    let mut fingerprint = digest(&serde_json::to_vec(&fingerprint_value)?);
    let mut identity = WorkerExpectedIdentity {
        audio_sha256,
        tdt_source_text_sha256: selection.map_or_else(
            || tdt.map_or_else(String::new, |input| digest(input.source_text.as_bytes())),
            |selection| selection.full_source_text_sha256.clone(),
        ),
        output_revision: fingerprint.clone(),
    };
    let output_path = directory.join(format!("{chunk_index:05}.alignment.json"));
    let cache_path = directory.join(format!("{chunk_index:05}.identity.json"));
    let cached_output_sha256 = if cache_path.exists() {
        let cache: CacheIdentity = serde_json::from_slice(&fs::read(&cache_path)?)
            .context("invalid alignment cache identity")?;
        ensure!(
            cache.schema_version == 1,
            "unsupported alignment cache schema"
        );
        if cache.fingerprint == fingerprint
            || ((selection.is_none()
                || inherits_selection_cache_contract(
                    batch.alignment["package_sha256"]
                        .as_str()
                        .unwrap_or_default(),
                ))
                && compatible_chunk_fingerprint(
                    &serde_json::to_value(&fingerprint_value)?,
                    &cache.fingerprint,
                )?)
        {
            fingerprint = cache.fingerprint;
            identity.output_revision = fingerprint.clone();
            Some(cache.output_sha256)
        } else {
            None
        }
    } else {
        None
    };
    if cached_output_sha256.is_some() {
        request = Value::Null;
    }
    Ok(PreparedChunk {
        request,
        output_path,
        cache_path,
        fingerprint,
        identity,
        window,
        cached_output_sha256,
        selection: selection.cloned(),
    })
}

fn finish_chunk(
    input: &ChunkInput<'_>,
    prepared: &PreparedChunk,
    batch: &BatchContext,
    bytes: &[u8],
    output_sha256: String,
) -> Result<AlignedChunk> {
    let mut wire: Value =
        serde_json::from_slice(bytes).context("invalid alignment worker result")?;
    if let Some(selection) = &prepared.selection {
        let mut expected_selection = serde_json::to_value(selection)?;
        let mut actual_selection = wire["selection"].clone();
        expected_selection
            .as_object_mut()
            .unwrap()
            .remove("source_path");
        actual_selection
            .as_object_mut()
            .context("range identity missing")?
            .remove("source_path");
        ensure!(
            wire["schema_version"] == 3 && actual_selection == expected_selection,
            "alignment source range/origin identity changed"
        );
        wire["schema_version"] = json!(1);
    } else {
        ensure!(
            wire["schema_version"] == 1 && wire.get("selection").is_none(),
            "legacy alignment schema changed"
        );
    }
    let output: WorkerAlignmentOutput = serde_json::from_value(wire)?;
    ensure!(
        declared_model_identity(&output.model_provenance)? == batch.declared_models,
        "alignment model provenance differs from configured resources"
    );
    let sources = input
        .hypotheses
        .iter()
        .map(|(role, hypothesis)| AsrSource {
            reference: SourceRef {
                source_id: role.clone(),
                chunk_index: input.chunk_index,
            },
            hypothesis,
            window: prepared.window,
        })
        .collect::<Vec<_>>();
    let mut units: Vec<_> = convert_worker_alignment(&output, &sources, &prepared.identity)?
        .into_iter()
        .flat_map(|mapping| mapping.units)
        .collect();
    if let Some(selection) = &prepared.selection {
        for unit in &mut units {
            unit.reference.source.chunk_index = selection.source_chunk_index;
            unit.reference.token_byte_range.start += selection.text_byte_range[0];
            unit.reference.token_byte_range.end += selection.text_byte_range[0];
        }
    }
    let cached = prepared.cached_output_sha256.is_some();
    if !cached {
        crate::core::write_json(
            &prepared.cache_path,
            &CacheIdentity {
                schema_version: 1,
                fingerprint: prepared.fingerprint.clone(),
                output_sha256: output_sha256.clone(),
            },
        )?;
    }
    Ok(AlignedChunk {
        identity: prepared.identity.clone(),
        window: prepared.window,
        units,
        output_sha256,
        cached,
    })
}

/// Completed batch entries are checked and checkpointed before the next window runs.
pub fn align_chunks(
    settings: &Alignment,
    inputs: &[ChunkInput<'_>],
    context: Option<&TaskContext>,
    completed: impl FnMut(usize, bool) -> Result<()>,
) -> Result<Vec<AlignedChunk>> {
    align_selected_chunks(settings, inputs, &[], context, completed)
}

pub fn align_selected_chunks(
    settings: &Alignment,
    inputs: &[ChunkInput<'_>],
    selections: &[RangeSelection],
    context: Option<&TaskContext>,
    mut completed: impl FnMut(usize, bool) -> Result<()>,
) -> Result<Vec<AlignedChunk>> {
    ensure!(
        selections.is_empty() || selections.len() == inputs.len(),
        "range batch size mismatch"
    );
    ensure!(
        inputs
            .iter()
            .map(|input| input.chunk_index)
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            == inputs.len(),
        "alignment batch contains duplicate chunk indices"
    );
    if inputs.is_empty() {
        return Ok(Vec::new());
    }
    let batch = BatchContext::capture(settings)?;
    let prepared = inputs
        .iter()
        .enumerate()
        .map(|(i, input)| prepare_chunk(&batch, input, context, selections.get(i)))
        .collect::<Result<Vec<_>>>()?;
    let mut results: Vec<Option<AlignedChunk>> =
        std::iter::repeat_with(|| None).take(inputs.len()).collect();
    for (index, chunk) in prepared
        .iter()
        .enumerate()
        .filter(|(_, chunk)| chunk.cached_output_sha256.is_some())
    {
        if let Some(context) = context {
            context.check_cancelled()?;
        }
        let bytes = fs::read(&chunk.output_path)?;
        let output_sha256 = digest(&bytes);
        ensure!(
            Some(&output_sha256) == chunk.cached_output_sha256.as_ref(),
            "alignment cache output was modified"
        );
        results[index] = Some(finish_chunk(
            &inputs[index],
            chunk,
            &batch,
            &bytes,
            output_sha256,
        )?);
        completed(inputs[index].chunk_index, true)?;
    }
    if results.iter().any(Option::is_none) {
        let previous_outputs = prepared
            .iter()
            .map(|chunk| {
                if chunk.cached_output_sha256.is_none() && chunk.output_path.exists() {
                    file_digest(&chunk.output_path).map(Some)
                } else {
                    Ok(None)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let directory = inputs
            .first()
            .context("alignment has no windows")?
            .directory;
        let batch_path = directory.join("batch.request.json");
        #[derive(Serialize)]
        struct BatchEntry<'a> {
            key: String,
            request: &'a Value,
            output: &'a Path,
        }
        #[derive(Serialize)]
        struct BatchRequest<'a> {
            schema_version: u32,
            resources: &'a Value,
            requests: Vec<BatchEntry<'a>>,
        }
        let requests = prepared
            .iter()
            .enumerate()
            .filter(|(_, chunk)| chunk.cached_output_sha256.is_none())
            .map(|(index, chunk)| BatchEntry {
                key: index.to_string(),
                request: &chunk.request,
                output: &chunk.output_path,
            })
            .collect();
        crate::core::write_json(
            &batch_path,
            &BatchRequest {
                schema_version: 2,
                resources: &batch.resources,
                requests,
            },
        )?;
        let mut command = Command::new(&settings.program);
        command
            .args(["-m", "alignment.worker", "--batch-request"])
            .arg(batch_path.canonicalize()?)
            .arg("--progress-events")
            .env("PYTHONPATH", settings.package_root.canonicalize()?);
        let run = process::run_observed_lines(
            &mut command,
            &directory.join("batch.stderr.log"),
            Duration::from_secs(4 * 3600),
            context,
            |line| {
                let expected = results
                    .iter()
                    .position(Option::is_none)
                    .context("alignment event after all requests completed")?;
                let event = parse_batch_event(line, &expected.to_string())
                    .with_context(|| format!("invalid alignment worker event: {line}"))?;
                let event = match event {
                    AlignmentBatchEvent::Metrics(metrics) => {
                        let AlignmentMetricsKind::Metrics = metrics.event;
                        if let Some(context) = context {
                            context.report_operation(&format!(
                                "alignment_metrics:{}",
                                serde_json::to_string(&metrics.operations)?
                            ))?;
                        }
                        return Ok(());
                    }
                    AlignmentBatchEvent::Progress(progress) => {
                        let AlignmentProgressKind::Progress = progress.event;
                        if let Some(context) = context {
                            context.report_operation(&format!(
                                "Window {}: {}",
                                progress.key,
                                progress.operation.detail()
                            ))?;
                        }
                        return Ok(());
                    }
                    AlignmentBatchEvent::Completion(completion) => completion,
                };
                let index: usize = event.key.parse().context("invalid alignment batch key")?;
                let chunk = prepared
                    .get(index)
                    .context("unexpected alignment batch key")?;
                ensure!(
                    chunk.cached_output_sha256.is_none() && results[index].is_none(),
                    "duplicate alignment batch key"
                );
                let bytes = fs::read(&chunk.output_path)?;
                let output_sha256 = digest(&bytes);
                ensure!(
                    output_sha256 == event.output_sha256,
                    "alignment batch output hash mismatch for key {}: expected {}, got {}",
                    event.key,
                    event.output_sha256,
                    output_sha256
                );
                results[index] = Some(finish_chunk(
                    &inputs[index],
                    chunk,
                    &batch,
                    &bytes,
                    output_sha256,
                )?);
                completed(inputs[index].chunk_index, false)?;
                Ok(())
            },
        )
        .context("local alignment batch worker failed");
        if run
            .as_ref()
            .is_err_and(|error| error.is::<process::TaskCancelled>())
        {
            for (index, chunk) in prepared.iter().enumerate() {
                if results[index].is_none() && chunk.output_path.exists() {
                    let bytes = fs::read(&chunk.output_path)?;
                    let output_sha256 = digest(&bytes);
                    if previous_outputs[index].as_deref() != Some(output_sha256.as_str()) {
                        finish_chunk(&inputs[index], chunk, &batch, &bytes, output_sha256)?;
                    }
                }
            }
        }
        run?;
    }
    results
        .into_iter()
        .map(|result| result.context("alignment worker omitted windows"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    #[ignore = "requires read-only SHUM_PROFILE_ALIGNMENT_CACHE_FIXTURE_DIR and SHUM_ALIGNMENT_RESOURCES"]
    fn saved_profiling_public_cache_reuses_without_worker_or_checkpoint_rewrite() -> Result<()> {
        let fixture =
            std::path::PathBuf::from(std::env::var("SHUM_PROFILE_ALIGNMENT_CACHE_FIXTURE_DIR")?);
        let workflow: Value = serde_json::from_slice(&fs::read(fixture.join("workflow.json"))?)?;
        ensure!(
            workflow["alignment"]["package_sha256"] == PROFILE_PACKAGE,
            "fixture must be from the exact profiling predecessor"
        );
        let original = fixture.join("alignments");
        let request: Value =
            serde_json::from_slice(&fs::read(original.join("00000.request.json"))?)?;
        let temp = tempfile::tempdir()?;
        for name in [
            "00000.request.json",
            "00000.alignment.json",
            "00000.identity.json",
        ] {
            fs::copy(original.join(name), temp.path().join(name))?;
        }
        let checkpoint = fs::read(temp.path().join("00000.identity.json"))?;
        let saved: CacheIdentity = serde_json::from_slice(&checkpoint)?;
        let hypotheses = request["sources"]
            .as_array()
            .context("public fixture lacks sources")?
            .iter()
            .map(|source| {
                Ok((
                    source["source_id"]
                        .as_str()
                        .context("missing source ID")?
                        .to_owned(),
                    Hypothesis {
                        text: source["text"].as_str().context("missing text")?.to_owned(),
                        language: source["language"].as_str().map(str::to_owned),
                        segments: Vec::new(),
                        raw_text: None,
                        out_of_bounds_segments: Vec::new(),
                        processing_mode: None,
                        model_revision: None,
                    },
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let wav = Path::new(request["audio"]["path"].as_str().context("missing WAV")?);
        let companion = &request["tdt"];
        let tdt = TdtInput {
            path: Path::new(companion["path"].as_str().context("missing TDT")?),
            source_id: companion["source_id"]
                .as_str()
                .context("missing TDT source ID")?,
            source_text: companion["source_text"]
                .as_str()
                .context("missing TDT source text")?,
            model_manifest: Path::new(
                companion["model_manifest"]["path"]
                    .as_str()
                    .context("missing TDT manifest")?,
            ),
        };
        let settings = Alignment {
            program: temp.path().join("worker-must-not-launch"),
            package_root: Path::new(env!("CARGO_MANIFEST_DIR")).join("adapters"),
            resources: std::env::var("SHUM_ALIGNMENT_RESOURCES")?.into(),
            capture_tdt_roles: serde_json::from_value(
                workflow["alignment"]["capture_tdt_roles"].clone(),
            )?,
        };
        let result = align_chunk(
            &settings,
            ChunkInput {
                directory: temp.path(),
                chunk_index: 0,
                wav,
                global_offset: request["audio"]["global_offset"]
                    .as_f64()
                    .context("missing offset")?,
                hypotheses: &hypotheses,
                tdt: Some(&tdt),
                recording_language: serde_json::from_value(workflow["recording_language"].clone())?,
            },
            None,
        )?;
        assert!(result.cached);
        assert_eq!(result.identity.output_revision, saved.fingerprint);
        assert_eq!(
            file_digest(&temp.path().join("00000.alignment.json"))?,
            saved.output_sha256
        );
        assert_eq!(
            fs::read(temp.path().join("00000.identity.json"))?,
            checkpoint
        );
        assert_eq!(fs::read(original.join("00000.identity.json"))?, checkpoint);
        assert_eq!(
            file_digest(&original.join("00000.alignment.json"))?,
            saved.output_sha256
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires checked public cache fixture, resources and frozen progress package root"]
    fn checked_public_payload_reuses_exact_progress_identity_without_executor() -> Result<()> {
        let fixture =
            std::path::PathBuf::from(std::env::var("SHUM_PROFILE_ALIGNMENT_CACHE_FIXTURE_DIR")?);
        let workflow: Value = serde_json::from_slice(&fs::read(fixture.join("workflow.json"))?)?;
        let original = fixture.join("alignments");
        let request: Value =
            serde_json::from_slice(&fs::read(original.join("00000.request.json"))?)?;
        let original_bytes = fs::read(original.join("00000.alignment.json"))?;
        let original_checkpoint = fs::read(original.join("00000.identity.json"))?;
        let temp = tempfile::tempdir()?;
        fs::write(temp.path().join("00000.alignment.json"), &original_bytes)?;
        let hypotheses = request["sources"]
            .as_array()
            .context("missing sources")?
            .iter()
            .map(|source| {
                Ok((
                    source["source_id"]
                        .as_str()
                        .context("missing source ID")?
                        .to_owned(),
                    Hypothesis {
                        text: source["text"].as_str().context("missing text")?.to_owned(),
                        language: source["language"].as_str().map(str::to_owned),
                        segments: Vec::new(),
                        raw_text: None,
                        out_of_bounds_segments: Vec::new(),
                        processing_mode: None,
                        model_revision: None,
                    },
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let companion = &request["tdt"];
        let tdt = TdtInput {
            path: Path::new(companion["path"].as_str().context("missing TDT path")?),
            source_id: companion["source_id"]
                .as_str()
                .context("missing TDT source")?,
            source_text: companion["source_text"]
                .as_str()
                .context("missing TDT text")?,
            model_manifest: Path::new(
                companion["model_manifest"]["path"]
                    .as_str()
                    .context("missing TDT manifest")?,
            ),
        };
        let input = ChunkInput {
            directory: temp.path(),
            chunk_index: 0,
            wav: Path::new(request["audio"]["path"].as_str().context("missing WAV")?),
            global_offset: request["audio"]["global_offset"]
                .as_f64()
                .context("missing offset")?,
            hypotheses: &hypotheses,
            tdt: Some(&tdt),
            recording_language: serde_json::from_value(workflow["recording_language"].clone())?,
        };
        let mut settings = Alignment {
            program: temp.path().join("executor-does-not-exist"),
            package_root: std::env::var("SHUM_PROGRESS_ALIGNMENT_PACKAGE_ROOT")?.into(),
            resources: std::env::var("SHUM_ALIGNMENT_RESOURCES")?.into(),
            capture_tdt_roles: serde_json::from_value(
                workflow["alignment"]["capture_tdt_roles"].clone(),
            )?,
        };
        assert_eq!(
            crate::workflow::AlignmentIdentity::from_config(&settings)?.package_sha256,
            workflow["alignment"]["package_sha256"]
                .as_str()
                .context("fixture workflow lacks the alignment package identity")?
        );
        // Bind unchanged checked bytes to the exact old request without executing a model.
        let old_batch = BatchContext::capture(&settings)?;
        let old = prepare_chunk(&old_batch, &input, None, None)?;
        assert!(old.cached_output_sha256.is_none());
        let saved = CacheIdentity {
            schema_version: 1,
            fingerprint: old.fingerprint,
            output_sha256: digest(&original_bytes),
        };
        crate::core::write_json(&old.cache_path, &saved)?;
        let old_checkpoint = fs::read(&old.cache_path)?;
        let old_request_path = temp.path().join("00000.request.json");
        crate::core::write_json(&old_request_path, &old.request)?;
        let old_request = fs::read(&old_request_path)?;
        settings.package_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("adapters");
        // The developer tree provides the bytes compiled into this build; derive
        // the expected identity from `installation::FILES`, never from a literal.
        assert_eq!(
            crate::workflow::AlignmentIdentity::from_config(&settings)?.package_sha256,
            crate::installation::embedded_alignment_digest()?
        );
        let result = align_chunk(&settings, input, None)?;
        assert!(result.cached);
        assert_eq!(result.identity.output_revision, saved.fingerprint);
        assert_eq!(fs::read(&old.output_path)?, original_bytes);
        assert_eq!(fs::read(&old.cache_path)?, old_checkpoint);
        assert_eq!(fs::read(&old_request_path)?, old_request);
        assert_eq!(
            fs::read(original.join("00000.identity.json"))?,
            original_checkpoint
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires checked public project fixture and alignment resources"]
    fn public_parent_and_downstream_checkpoints_survive_inline_batch_upgrade() -> Result<()> {
        fn copy_tree(source: &Path, destination: &Path) -> Result<()> {
            fs::create_dir_all(destination)?;
            for entry in fs::read_dir(source)? {
                let entry = entry?;
                let kind = entry.file_type()?;
                ensure!(!kind.is_symlink(), "public fixture contains a symlink");
                if kind.is_dir() {
                    copy_tree(&entry.path(), &destination.join(entry.file_name()))?;
                } else {
                    fs::copy(entry.path(), destination.join(entry.file_name()))?;
                }
            }
            Ok(())
        }
        let fixture =
            std::path::PathBuf::from(std::env::var("SHUM_PROFILE_ALIGNMENT_CACHE_FIXTURE_DIR")?);
        let saved = crate::workflow::status(&fixture)?;
        let manifest: crate::pipeline::JobManifest =
            serde_json::from_slice(&fs::read(fixture.join("manifest.json"))?)?;
        let old_identity = saved.alignment.clone().context("missing saved alignment")?;
        let mut current = old_identity.clone();
        current.package_sha256 = INLINE_BATCH_PACKAGE.into();
        let old_fingerprints =
            crate::workflow::fingerprints_for_mode(&manifest, Some(&old_identity))?;
        for predecessor in alignment_package_predecessors(INLINE_BATCH_PACKAGE) {
            let mut candidate = current.clone();
            candidate.package_sha256 = (*predecessor).into();
            if *predecessor == old_identity.package_sha256 {
                assert_eq!(
                    crate::workflow::fingerprints_for_mode(&manifest, Some(&candidate))?,
                    old_fingerprints
                );
            }
        }
        for predecessor in [
            old_identity.package_sha256.as_str(),
            PROGRESS_PACKAGE,
            TELEMETRY_PACKAGE,
        ] {
            let temp = tempfile::tempdir()?;
            copy_tree(&fixture, temp.path())?;
            let mut predecessor_status = saved.clone();
            let mut identity = old_identity.clone();
            identity.package_sha256 = predecessor.into();
            let fingerprints = crate::workflow::fingerprints_for_mode(&manifest, Some(&identity))?;
            predecessor_status.alignment = Some(identity);
            for (step, stage) in &mut predecessor_status.stages {
                stage.fingerprint = fingerprints[step].clone();
            }
            crate::core::write_json(&temp.path().join("workflow.json"), &predecessor_status)?;
            let project = crate::workflow::Project::open_with_alignment(
                temp.path(),
                &saved.input,
                &manifest,
                None,
                None,
                Some(current.clone()),
            )?;
            for (step, stage) in &predecessor_status.stages {
                let restored = &project.status.stages[step];
                assert_eq!(
                    restored.fingerprint, stage.fingerprint,
                    "{predecessor}: {step}"
                );
                assert_eq!(restored.status, stage.status, "{predecessor}: {step}");
                assert_eq!(
                    restored.output_sha256, stage.output_sha256,
                    "{predecessor}: {step}"
                );
            }
        }
        assert_eq!(
            crate::workflow::status(&fixture)?
                .alignment
                .unwrap()
                .package_sha256,
            old_identity.package_sha256
        );
        Ok(())
    }

    #[test]
    fn recording_language_projection_is_explicit_and_never_overrides_known_asr() {
        use crate::config::RecordingLanguage::{De, Mixed, Ru};
        assert_eq!(projected_language(None, Some(De)).unwrap(), "de");
        assert_eq!(projected_language(Some("unknown"), Some(Ru)).unwrap(), "ru");
        assert!(
            projected_language(None, None)
                .unwrap_err()
                .to_string()
                .contains("--language")
        );
        assert!(projected_language(Some("de"), Some(Ru)).is_err());
        assert_eq!(projected_language(Some("de"), None).unwrap(), "de");
        assert_eq!(projected_language(None, Some(Mixed)).unwrap(), "unknown");
        assert!(serde_json::from_str::<crate::config::RecordingLanguage>("\"en\"").is_err());
    }

    #[test]
    fn mixed_retention_preserves_utf8_spacing_and_punctuation_without_alignment_claims() {
        let hypothesis = Hypothesis {
            text: "Grüezi, привет!  DE/RU.".into(),
            language: None,
            segments: Vec::new(),
            raw_text: None,
            out_of_bounds_segments: Vec::new(),
            processing_mode: None,
            model_revision: None,
        };
        let source = AsrSource {
            reference: SourceRef {
                source_id: "opaque-source".into(),
                chunk_index: 7,
            },
            hypothesis: &hypothesis,
            window: AcousticInterval {
                start: 2.0,
                end: 3.0,
            },
        };
        let units = retain_unaligned_sources(&[source]);
        let reconstructed = units
            .iter()
            .map(|unit| &hypothesis.text[unit.reference.token_byte_range.clone()])
            .collect::<String>();
        assert_eq!(reconstructed, hypothesis.text);
        assert!(
            units
                .iter()
                .all(|unit| unit.timing.is_none() && unit.acoustic_support.is_none())
        );
        assert!(
            units
                .windows(2)
                .all(|pair| pair[0].reference.token_byte_range.end
                    == pair[1].reference.token_byte_range.start)
        );
        assert!(
            units
                .iter()
                .filter(|unit| unit.kind == crate::speaker_attribution::TextUnitKind::Formatting)
                .all(|unit| unit.quality_rejections.is_empty())
        );
    }

    #[test]
    fn alignment_coordinates_preserve_nonzero_offset_float_roundtrip() -> Result<()> {
        let coordinates: Value = serde_json::from_str(
            r#"{"offset":27.2,"local":[15.82,16.005],"global":[43.019999999999996,43.205]}"#,
        )?;
        let offset = coordinates["offset"].as_f64().unwrap();
        for index in 0..2 {
            assert_eq!(
                coordinates["local"][index].as_f64().unwrap() + offset,
                coordinates["global"][index].as_f64().unwrap(),
                "worker coordinates must round-trip exactly before strict proof validation"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires SHUM_NONZERO_ALIGNMENT_FIXTURE_DIR with saved public window-one artifacts"]
    fn actual_single_primeline_nonzero_offset_worker_contract() -> Result<()> {
        let directory = std::path::PathBuf::from(
            std::env::var("SHUM_NONZERO_ALIGNMENT_FIXTURE_DIR")
                .context("SHUM_NONZERO_ALIGNMENT_FIXTURE_DIR is required")?,
        );
        let request: Value =
            serde_json::from_slice(&fs::read(directory.join("00001.request.json"))?)?;
        let output_path = directory.join("00001.alignment.json");
        let output: WorkerAlignmentOutput = serde_json::from_slice(&fs::read(&output_path)?)?;
        ensure!(
            output.audio.global_offset > 0.0,
            "fixture must have an offset"
        );
        let originals = request["sources"]
            .as_array()
            .context("fixture sources missing")?;
        ensure!(
            originals.len() == 1,
            "fixture must have one recognition source"
        );
        let text = originals[0]["text"]
            .as_str()
            .context("source text missing")?;
        let hypothesis = Hypothesis {
            text: text.to_owned(),
            language: None,
            segments: Vec::new(),
            raw_text: None,
            out_of_bounds_segments: Vec::new(),
            processing_mode: None,
            model_revision: None,
        };
        let sources = [AsrSource {
            reference: SourceRef {
                source_id: originals[0]["source_id"]
                    .as_str()
                    .context("source ID missing")?
                    .to_owned(),
                chunk_index: 1,
            },
            hypothesis: &hypothesis,
            window: AcousticInterval {
                start: output.audio.global_window[0],
                end: output.audio.global_window[1],
            },
        }];
        let identity = WorkerExpectedIdentity {
            audio_sha256: request["audio"]["sha256"]
                .as_str()
                .context("audio identity missing")?
                .to_owned(),
            tdt_source_text_sha256: digest(text.as_bytes()),
            output_revision: file_digest(&output_path)?,
        };
        let mappings = convert_worker_alignment(&output, &sources, &identity)?;
        ensure!(
            mappings
                .iter()
                .flat_map(|mapping| &mapping.units)
                .any(|unit| {
                    unit.kind == crate::speaker_attribution::TextUnitKind::Lexical
                        && unit.acoustic_support.is_some()
                }),
            "saved nonzero-offset support must survive strict validation"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires SHUM_SINGLE_PRIMELINE_FIXTURE_DIR with saved public schema-one artifacts"]
    fn actual_single_primeline_saved_worker_native_scopes() -> Result<()> {
        saved_single_primeline_native_scopes("result.alignment.json", 43, true)
    }

    #[test]
    #[ignore = "requires SHUM_SINGLE_PRIMELINE_FIXTURE_DIR with saved public MMS/XLSR artifacts"]
    fn actual_single_primeline_xlsr_native_scopes() -> Result<()> {
        saved_single_primeline_native_scopes("result-xlsr.json", 44, false)
    }

    fn saved_single_primeline_native_scopes(
        result_name: &str,
        expected_eligible: usize,
        unresolved: bool,
    ) -> Result<()> {
        use crate::speaker_attribution as attribution;
        let directory = std::path::PathBuf::from(
            std::env::var("SHUM_SINGLE_PRIMELINE_FIXTURE_DIR")
                .context("SHUM_SINGLE_PRIMELINE_FIXTURE_DIR is required")?,
        );
        let request: Value = serde_json::from_slice(&fs::read(directory.join("request.json"))?)?;
        let original = request["sources"]
            .as_array()
            .context("fixture sources missing")?
            .iter()
            .find(|source| source["source_id"] == "de:sequential:primeline")
            .context("original single primeLine source missing")?;
        let text = original["text"].as_str().context("original text missing")?;
        ensure!(
            digest(text.as_bytes()) == original["source_text_sha256"],
            "original source content identity changed"
        );
        let wav = std::path::PathBuf::from(
            request["audio"]["path"]
                .as_str()
                .context("WAV path missing")?,
        );
        ensure!(
            file_digest(&wav)? == request["audio"]["sha256"],
            "public WAV identity changed"
        );
        let metadata = std::path::PathBuf::from(
            request["tdt"]["path"]
                .as_str()
                .context("TDT path missing")?,
        );
        ensure!(
            file_digest(&metadata)? == request["tdt"]["sha256"],
            "saved TDT identity changed"
        );
        ensure!(
            request["tdt"]["source_text"] == text,
            "TDT canonical text changed"
        );
        let hypothesis = Hypothesis {
            text: text.to_owned(),
            language: None,
            segments: Vec::new(),
            raw_text: None,
            out_of_bounds_segments: Vec::new(),
            processing_mode: None,
            model_revision: None,
        };
        ensure!(
            projected_language(
                hypothesis.language.as_deref(),
                Some(crate::config::RecordingLanguage::De)
            )? == original["language"],
            "saved fixture language must be explicitly selected"
        );
        let mut output: WorkerAlignmentOutput =
            serde_json::from_slice(&fs::read(directory.join(result_name))?)?;
        output
            .sources
            .retain(|source| source.source_id == "de:sequential:primeline");
        ensure!(
            output.sources.len() == 1,
            "fixture must have one original source"
        );
        let sources = [AsrSource {
            reference: SourceRef {
                source_id: "de:sequential:primeline".into(),
                chunk_index: 0,
            },
            hypothesis: &hypothesis,
            window: AcousticInterval {
                start: 0.0,
                end: output.audio.global_window[1],
            },
        }];
        let identity = WorkerExpectedIdentity {
            audio_sha256: file_digest(&wav)?,
            tdt_source_text_sha256: digest(text.as_bytes()),
            output_revision: file_digest(&directory.join(result_name))?,
        };
        let mappings = convert_worker_alignment(&output, &sources, &identity)?;
        let aligned: Vec<_> = mappings
            .into_iter()
            .flat_map(|mapping| mapping.units)
            .collect();
        let native_path = directory
            .parent()
            .context("public fixture has no parent")?
            .join("de/native.turns.json");
        let native: crate::core::Diarization = serde_json::from_slice(&fs::read(&native_path)?)?;
        let assembly = attribution::assemble(
            &sources,
            &aligned,
            &native,
            attribution::Provenance {
                audio_id: identity.audio_sha256.clone(),
                alignment_revision: identity.output_revision,
                activity_revision: file_digest(&native_path)?,
            },
            attribution::GroupingPolicy::default(),
        )?;
        let lexical: Vec<_> = assembly
            .units
            .iter()
            .filter(|unit| unit.kind == attribution::TextUnitKind::Lexical)
            .collect();
        assert_eq!(lexical.len(), 44);
        assert_eq!(
            lexical
                .iter()
                .filter(|unit| unit.eligibility_support().is_some())
                .count(),
            expected_eligible
        );
        assert!(lexical.iter().all(|unit| unit.acoustic_interval.is_none()));
        let actor_supported = lexical
            .iter()
            .filter(|unit| unit.actor_supported_speech().is_some())
            .count();
        assert_eq!(actor_supported, expected_eligible);
        let reconstructed = assembly
            .units
            .iter()
            .map(|unit| &hypothesis.text[unit.reference.token_byte_range.clone()])
            .collect::<String>();
        assert_eq!(reconstructed, hypothesis.text);
        assembly.persisted().validate_sources(&sources)?;
        let assemblies = [assembly];
        let scopes = attribution::assemble_review_scopes_with_activity(&assemblies, &native)?;
        let projections = scopes
            .scopes
            .iter()
            .map(|scope| scope.protected_projection())
            .collect::<std::result::Result<Vec<_>, _>>()?;
        assert!(
            projections
                .iter()
                .all(|scope| scope.alternatives.len() == 1)
        );
        let reconstructed = projections
            .iter()
            .map(|scope| scope.alternatives[0].text)
            .collect::<String>();
        assert_eq!(reconstructed, hypothesis.text);
        if unresolved {
            assert!(
                projections
                    .iter()
                    .any(|scope| scope.alternatives[0].text.trim() == "ein")
            );
        } else {
            assert_eq!(scopes.scopes.len(), 2);
            assert!(
                scopes
                    .scopes
                    .iter()
                    .all(|scope| scope.activity_island.is_some())
            );
        }
        eprintln!(
            "Saved single-primeLine fixture: 44 lexical units retained, {expected_eligible} eligible, {actor_supported} accepted native actor units, {} review scopes, zero certified word bounds",
            scopes.scopes.len()
        );
        Ok(())
    }

    #[test]
    fn declared_provenance_checks_weights_and_explicit_unknown_backends() {
        let resources = json!({"mms": {"path": "/model", "sha256": "first"}});
        let output = json!({"mms": {"path": "/moved", "sha256": "first"},
            "whisper": null, "xlsr": null});
        assert_eq!(
            declared_model_identity(&resources).unwrap(),
            declared_model_identity(&output).unwrap()
        );
        let mut changed = output;
        changed["mms"]["sha256"] = json!("second");
        assert_ne!(
            declared_model_identity(&resources).unwrap(),
            declared_model_identity(&changed).unwrap()
        );
    }

    struct AlignmentFixture {
        temp: tempfile::TempDir,
        settings: Alignment,
        wav: std::path::PathBuf,
        hypotheses: Vec<(String, Hypothesis)>,
    }

    impl AlignmentFixture {
        fn input<'a>(&'a self, directory: &'a Path, index: usize) -> ChunkInput<'a> {
            ChunkInput {
                directory,
                chunk_index: index,
                wav: &self.wav,
                global_offset: index as f64,
                hypotheses: &self.hypotheses,
                tdt: None,
                recording_language: Some(crate::config::RecordingLanguage::De),
            }
        }
    }

    fn alignment_fixture() -> Result<AlignmentFixture> {
        let temp = tempfile::tempdir()?;
        let package = temp.path().join("packages/alignment");
        fs::create_dir_all(&package)?;
        for name in ["__init__.py", "core.py", "backends.py"] {
            fs::write(package.join(name), "")?;
        }
        fs::write(
            package.join("worker.py"),
            r#"import argparse, json, hashlib, pathlib, time
p = argparse.ArgumentParser()
p.add_argument("--batch-request", required=True)
p.add_argument("--progress-events", action="store_true")
a = p.parse_args()
with open(a.batch_request) as f:
    batch = json.load(f)
assert batch["schema_version"] == 2
resources, entries = batch["resources"], batch["requests"]
mode = resources.get("test_events")
if mode == "out_of_order":
    entries.reverse()
def source(s):
    if not s["text"]:
        return dict(s, format_refs=[], units=[])
    ref = dict(kind="lexical", text=s["text"], char_range=[0, len(s["text"])],
               byte_range=[0, len(s["text"].encode())])
    unit = dict(ref, index=0, word_start=None, word_end=None, candidate_proposals=[],
                speech_support_regions=[], global_speech_support_regions=[],
                uncertainty_envelope=None, global_uncertainty_envelope=None,
                quality_rejections=["synthetic_unresolved"], presenceUnverified=True,
                timestamp_precision="unresolved")
    return dict(s, format_refs=[ref], units=[unit])
for ordinal, entry in enumerate(entries):
    if mode == "omitted" and ordinal == len(entries)-1:
        break
    print(json.dumps({"event": "progress", "key": entry["key"],
                      "operation": "mms_encoder"}), flush=True)
    r = entry["request"]
    result = {
    "schema_version": 1, "kind": "canonical_acoustic_support",
    "audio": r["audio"],
    "coordinates": {"unit": "seconds", "origin": "input_wav_start",
                    "global_offset": r["audio"]["global_offset"]},
    "warnings": ["Empty hypothesis retained."],
    "presenceUnverified": True, "certified_word_timing_count": 0,
    "sources": [source(s) for s in r["sources"]],
    "metrics": {"mms_encoder_calls": 0, "whisper_encoder_calls": 0,
                "recognition_calls": 0, "mms_encode_seconds": 0},
    "model_provenance": {key: resources.get(key) for key in
        ("mms", "vad", "whisper", "xlsr", "runtime_packages", "calibration")}
    }
    if mode == "provenance":
        result["model_provenance"]["mms"]["sha256"] = "d"*64
    encoded = json.dumps(result)
    pathlib.Path(entry["output"]).write_text(encoded)
    if mode == "cancel_unreported":
        print(json.dumps({"event": "progress", "key": entry["key"],
                          "operation": "mms_decode"}), flush=True)
        time.sleep(60)
        continue
    event = {"key": entry["key"], "output_sha256": hashlib.sha256(encoded.encode()).hexdigest()}
    if mode == "digest":
        event["output_sha256"] = "0"*64
    print(json.dumps(event), flush=True)
    if mode == "duplicate":
        print(json.dumps(event), flush=True)
    time.sleep(0.2)
"#,
        )?;
        let resources_path = temp.path().join("resources.json");
        fs::write(
            &resources_path,
            serde_json::to_vec(&json!({
                "schema_version": 1,
                "mms": {
                    "sha256": "a".repeat(64),
                    "revision": "synthetic",
                    "license": "synthetic",
                    "manifest": {"sha256": "b".repeat(64)}
                },
                "vad": {"sha256": "c".repeat(64)},
                "whisper": null,
                "xlsr": null,
                "score_boundary": -8.0,
                "language_codes": {},
                "runtime_packages": {},
                "calibration": {"provenance": "synthetic cache test"}
            }))?,
        )?;
        let wav = temp.path().join("audio.wav");
        let mut file = fs::File::create(&wav)?;
        file.write_all(b"RIFF")?;
        file.write_all(&32038u32.to_le_bytes())?;
        file.write_all(b"WAVEfmt ")?;
        file.write_all(&16u32.to_le_bytes())?;
        file.write_all(&1u16.to_le_bytes())?;
        file.write_all(&1u16.to_le_bytes())?;
        file.write_all(&16000u32.to_le_bytes())?;
        file.write_all(&32000u32.to_le_bytes())?;
        file.write_all(&2u16.to_le_bytes())?;
        file.write_all(&16u16.to_le_bytes())?;
        file.write_all(b"data")?;
        file.write_all(&32002u32.to_le_bytes())?;
        file.write_all(&vec![0; 32002])?;
        drop(file);
        let settings = Alignment {
            program: "python3".into(),
            package_root: package.parent().context("missing package parent")?.into(),
            resources: resources_path,
            capture_tdt_roles: Vec::new(),
        };
        let hypotheses = vec![(
            "arbitrary-source".to_owned(),
            Hypothesis {
                text: String::new(),
                language: None,
                segments: Vec::new(),
                raw_text: None,
                out_of_bounds_segments: Vec::new(),
                processing_mode: None,
                model_revision: None,
            },
        )];
        Ok(AlignmentFixture {
            temp,
            settings,
            wav,
            hypotheses,
        })
    }

    fn live_alignment_settings() -> (tempfile::TempDir, Alignment) {
        let temp = tempfile::tempdir().unwrap();
        let resources = temp.path().join("resources.json");
        fs::write(
            &resources,
            serde_json::to_vec(&json!({
                "schema_version": 1,
                "mms": {"sha256": "a".repeat(64), "revision": "pinned", "files": {}},
                "vad": {"sha256": "b".repeat(64), "revision": "pinned", "files": {}},
                "score_boundary": -4.0,
                "calibration": {"provenance": "frozen controls"},
                "language_codes": {},
                "runtime_packages": {}
            }))
            .unwrap(),
        )
        .unwrap();
        let settings = Alignment {
            program: "python3".into(),
            package_root: std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("adapters"),
            resources,
            capture_tdt_roles: Vec::new(),
        };
        (temp, settings)
    }

    #[test]
    fn selection_contract_follows_the_predecessor_table() {
        assert!(super::inherits_selection_cache_contract(
            EXACT_RANGE_EDGE_PACKAGE
        ));
        assert!(!super::inherits_selection_cache_contract(
            SOURCE_RANGE_PACKAGE
        ));
        assert!(!super::inherits_selection_cache_contract(&"f".repeat(64)));
    }

    #[test]
    fn live_package_inherits_the_selection_contract() {
        // The live package must reach the edge release through the predecessor
        // table; otherwise a future adapter edit silently disarms the rule.
        let (_temp, settings) = live_alignment_settings();
        let package = crate::workflow::AlignmentIdentity::from_config(&settings)
            .unwrap()
            .package_sha256;
        assert!(
            super::inherits_selection_cache_contract(&package),
            "live package {package} must inherit the range-selection cache contract"
        );
    }

    #[test]
    fn checked_chunk_cache_reuses_results_and_rejects_corruption() -> Result<()> {
        let AlignmentFixture {
            temp,
            mut settings,
            wav,
            hypotheses,
        } = alignment_fixture()?;
        let directory = temp.path().join("results");
        let input = || ChunkInput {
            directory: &directory,
            chunk_index: 0,
            wav: &wav,
            global_offset: 5.0,
            hypotheses: &hypotheses,
            tdt: None,
            recording_language: Some(crate::config::RecordingLanguage::De),
        };
        let first = align_chunk(&settings, input(), None)?;
        assert!(!first.cached);
        assert_eq!(
            first.window,
            AcousticInterval {
                start: 5.0,
                end: 6.0000625
            }
        );
        assert_eq!(first.identity.audio_sha256, file_digest(&wav)?);
        settings.program = temp.path().join("must-not-launch");
        let second = align_chunk(&settings, input(), None)?;
        assert!(second.cached);
        assert_eq!(
            first.identity.output_revision,
            second.identity.output_revision
        );
        fs::write(directory.join("00000.alignment.json"), "{}")?;
        let error = align_chunk(&settings, input(), None)
            .err()
            .context("modified cached output was accepted")?;
        assert!(error.to_string().contains("was modified"));
        settings.program = "python3".into();
        let cancelled_directory = temp.path().join("cancelled-results");
        let inputs: Vec<_> = (0..2)
            .map(|chunk_index| ChunkInput {
                directory: &cancelled_directory,
                chunk_index,
                wav: &wav,
                global_offset: chunk_index as f64,
                hypotheses: &hypotheses,
                tdt: None,
                recording_language: Some(crate::config::RecordingLanguage::De),
            })
            .collect();
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        let stop = Arc::new(AtomicBool::new(false));
        let cancel = stop.clone();
        let operations = Arc::new(std::sync::Mutex::new(Vec::new()));
        let observed = operations.clone();
        let context = TaskContext::new(
            Some(Arc::new(move || Ok(cancel.load(Ordering::SeqCst)))),
            None,
            Some(Arc::new(move |detail| {
                observed.lock().unwrap().push(detail.to_owned());
                Ok(())
            })),
        );
        let error = align_chunks(&settings, &inputs, Some(&context), |index, _| {
            if index == 0 {
                stop.store(true, Ordering::SeqCst);
            }
            Ok(())
        })
        .err()
        .context("batch ignored cancellation")?;
        assert!(error.is::<process::TaskCancelled>());
        assert_eq!(
            *operations.lock().unwrap(),
            ["Window 0: MMS acoustic inference"]
        );
        assert!(cancelled_directory.join("00000.identity.json").is_file());
        assert!(cancelled_directory.join("00000.alignment.json").is_file());
        let resumed = align_chunks(&settings, &inputs, None, |_, _| Ok(()))?;
        assert!(resumed[0].cached);
        assert!(!resumed[1].cached);
        // Cancellation must also interrupt validated cache replay between callbacks.
        stop.store(false, Ordering::SeqCst);
        settings.program = temp.path().join("must-not-launch-cached-batch");
        let mut cached_completed = Vec::new();
        let error = align_chunks(&settings, &inputs, Some(&context), |index, cached| {
            assert!(cached);
            cached_completed.push(index);
            stop.store(true, Ordering::SeqCst);
            Ok(())
        })
        .err()
        .context("cached batch ignored cancellation after its first completion")?;
        assert!(error.is::<process::TaskCancelled>());
        assert_eq!(cached_completed, [0]);
        Ok(())
    }

    #[test]
    fn completed_windows_retain_conversion_and_publish_identity_only_once() -> Result<()> {
        let mut fixture = alignment_fixture()?;
        fixture.hypotheses[0].1.text = "ein".into();
        let directory = fixture.temp.path().join("retained");
        let inputs = [fixture.input(&directory, 4), fixture.input(&directory, 1)];
        let mut completed_ids = Vec::new();
        let mut first_digest = String::new();
        let aligned = align_chunks(&fixture.settings, &inputs, None, |index, cached| {
            assert!(!cached);
            completed_ids.push(index);
            if index == 4 {
                let saved: CacheIdentity =
                    serde_json::from_slice(&fs::read(directory.join("00004.identity.json"))?)?;
                first_digest = saved.output_sha256;
                fs::remove_file(directory.join("00004.alignment.json"))?;
                fs::write(directory.join("00004.identity.json"), b"consumer sentinel")?;
                fs::remove_file(&fixture.settings.resources)?;
            }
            Ok(())
        })?;
        assert_eq!(completed_ids, [4, 1]);
        assert_eq!(aligned[0].output_sha256, first_digest);
        assert_eq!(aligned[0].units.len(), 1);
        assert_eq!(aligned[0].units[0].reference.source.chunk_index, 4);
        assert_eq!(aligned[1].units[0].reference.source.chunk_index, 1);
        assert_eq!(
            fs::read(directory.join("00004.identity.json"))?,
            b"consumer sentinel"
        );
        assert!(!directory.join("00004.alignment.json").exists());
        assert!(!directory.join("00004.request.json").exists());
        assert!(!directory.join("batch.stdout.jsonl").exists());
        let batch: Value =
            serde_json::from_slice(&fs::read(directory.join("batch.request.json"))?)?;
        assert_eq!(batch["schema_version"], 2);
        assert_eq!(batch["resources"]["mms"]["sha256"], "a".repeat(64));
        assert_eq!(batch["requests"][0]["request"]["schema_version"], 1);
        Ok(())
    }

    #[test]
    fn captured_batch_declarations_do_not_reopen_package_or_resources_per_window() -> Result<()> {
        let fixture = alignment_fixture()?;
        let batch = BatchContext::capture(&fixture.settings)?;
        fs::remove_file(&fixture.settings.resources)?;
        fs::remove_file(fixture.settings.package_root.join("alignment/core.py"))?;
        let directory = fixture.temp.path().join("captured");
        let first = prepare_chunk(&batch, &fixture.input(&directory, 0), None, None)?;
        let second = prepare_chunk(&batch, &fixture.input(&directory, 1), None, None)?;
        assert_ne!(first.fingerprint, second.fingerprint);
        assert_eq!(first.identity.audio_sha256, second.identity.audio_sha256);
        assert!(first.cached_output_sha256.is_none());
        assert!(second.cached_output_sha256.is_none());
        Ok(())
    }

    #[test]
    fn resource_and_input_changes_invalidate_only_the_exact_matching_cache() -> Result<()> {
        let fixture = alignment_fixture()?;
        let directory = fixture.temp.path().join("invalidation");
        let original = align_chunk(&fixture.settings, fixture.input(&directory, 0), None)?;
        let resources: Value = serde_json::from_slice(&fs::read(&fixture.settings.resources)?)?;
        let prepare = || -> Result<PreparedChunk> {
            let batch = BatchContext::capture(&fixture.settings)?;
            prepare_chunk(&batch, &fixture.input(&directory, 0), None, None)
        };
        assert!(prepare()?.cached_output_sha256.is_some());
        for (pointer, replacement) in [
            ("/mms/sha256", json!("d".repeat(64))),
            ("/mms/manifest/sha256", json!("e".repeat(64))),
            ("/vad/sha256", json!("f".repeat(64))),
            ("/score_boundary", json!(-7.0)),
            ("/language_codes", json!({"de": "deu"})),
            ("/runtime_packages", json!({"torch": "changed"})),
            ("/calibration/provenance", json!("changed calibration")),
        ] {
            let mut changed = resources.clone();
            *changed.pointer_mut(pointer).unwrap() = replacement;
            crate::core::write_json(&fixture.settings.resources, &changed)?;
            let prepared = prepare()?;
            assert!(prepared.cached_output_sha256.is_none(), "{pointer}");
            assert_ne!(
                prepared.fingerprint, original.identity.output_revision,
                "{pointer}"
            );
        }
        let mut moved = resources.clone();
        moved["mms"]["path"] = json!("/relocated/weights.pt");
        moved["mms"]["manifest"]["path"] = json!("/relocated/manifest.json");
        crate::core::write_json(&fixture.settings.resources, &moved)?;
        assert!(prepare()?.cached_output_sha256.is_some());
        let mut bytes = fs::read(&fixture.wav)?;
        *bytes.last_mut().unwrap() = 1;
        fs::write(&fixture.wav, bytes)?;
        assert!(prepare()?.cached_output_sha256.is_none());
        Ok(())
    }

    #[test]
    fn captured_tdt_companion_and_manifest_hashes_remain_fingerprint_inputs() -> Result<()> {
        let fixture = alignment_fixture()?;
        let batch = BatchContext::capture(&fixture.settings)?;
        let directory = fixture.temp.path().join("tdt-inputs");
        let companion = fixture.temp.path().join("tdt.json");
        let manifest = fixture.temp.path().join("tdt-model.json");
        fs::write(&companion, b"original companion")?;
        fs::write(&manifest, b"original manifest")?;
        let tdt = TdtInput {
            path: &companion,
            source_id: "arbitrary-source",
            source_text: "original text",
            model_manifest: &manifest,
        };
        let prepare = || -> Result<PreparedChunk> {
            let mut input = fixture.input(&directory, 0);
            input.tdt = Some(&tdt);
            prepare_chunk(&batch, &input, None, None)
        };
        let original = prepare()?.fingerprint;
        fs::write(&companion, b"changed companion")?;
        assert_ne!(prepare()?.fingerprint, original);
        fs::write(&companion, b"original companion")?;
        fs::write(&manifest, b"changed manifest")?;
        assert_ne!(prepare()?.fingerprint, original);
        Ok(())
    }

    #[test]
    fn batch_rejects_missing_duplicate_out_of_order_hash_and_provenance_failures() -> Result<()> {
        for (mode, expected) in [
            ("omitted", "omitted windows"),
            ("duplicate", "key"),
            ("out_of_order", "key"),
            ("digest", "output hash mismatch"),
            ("provenance", "model provenance differs"),
        ] {
            let fixture = alignment_fixture()?;
            let mut resources: Value =
                serde_json::from_slice(&fs::read(&fixture.settings.resources)?)?;
            resources["test_events"] = json!(mode);
            crate::core::write_json(&fixture.settings.resources, &resources)?;
            let directory = fixture.temp.path().join("protocol");
            let inputs = [fixture.input(&directory, 0), fixture.input(&directory, 1)];
            let mut completed = Vec::new();
            let error = align_chunks(&fixture.settings, &inputs, None, |index, _| {
                completed.push(index);
                Ok(())
            })
            .err()
            .context("invalid batch was accepted")?;
            assert!(format!("{error:#}").contains(expected), "{mode}: {error:#}");
            if matches!(mode, "omitted" | "duplicate") {
                assert_eq!(completed, [0]);
                assert!(directory.join("00000.identity.json").is_file());
            } else {
                assert!(completed.is_empty());
                assert!(!directory.join("00000.identity.json").exists());
            }
            assert!(!directory.join("00001.identity.json").exists());
        }
        Ok(())
    }

    #[test]
    fn cancellation_admits_committed_output_without_a_completion_event() -> Result<()> {
        let fixture = alignment_fixture()?;
        let mut resources: Value = serde_json::from_slice(&fs::read(&fixture.settings.resources)?)?;
        resources["test_events"] = json!("cancel_unreported");
        crate::core::write_json(&fixture.settings.resources, &resources)?;
        let directory = fixture.temp.path().join("unreported");
        let input = fixture.input(&directory, 0);
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        let stop = Arc::new(AtomicBool::new(false));
        let cancelled = stop.clone();
        let observed = stop.clone();
        let context = TaskContext::new(
            Some(Arc::new(move || Ok(cancelled.load(Ordering::SeqCst)))),
            None,
            Some(Arc::new(move |detail| {
                if detail.contains("MMS forced decoding") {
                    observed.store(true, Ordering::SeqCst);
                }
                Ok(())
            })),
        );
        let error = align_chunks(&fixture.settings, &[input], Some(&context), |_, _| {
            anyhow::bail!("unreported output must not send a completion callback")
        })
        .err()
        .context("batch ignored cancellation")?;
        assert!(error.is::<process::TaskCancelled>());
        assert!(directory.join("00000.identity.json").is_file());
        let cached = align_chunk(&fixture.settings, fixture.input(&directory, 0), None)?;
        assert!(cached.cached);
        assert_eq!(
            cached.output_sha256,
            file_digest(&directory.join("00000.alignment.json"))?
        );
        Ok(())
    }

    #[test]
    fn borrowed_fingerprint_serialization_preserves_saved_schema_one_bytes() -> Result<()> {
        let fixture = alignment_fixture()?;
        let batch = BatchContext::capture(&fixture.settings)?;
        let request =
            json!({"schema_version": 1, "sources": ["original"], "audio": {"sha256": "audio"}});
        for language in [None, Some(crate::config::RecordingLanguage::De)] {
            for vad_options in [None, Some(json!({"threshold": 0.5}))] {
                let borrowed = ChunkFingerprint {
                    alignment: &batch.alignment,
                    chunk_index: 7,
                    declared_models: &batch.declared_models,
                    recording_language: language,
                    request: &request,
                    schema_version: 1,
                    vad_options: vad_options.as_ref(),
                };
                let mut original = json!({
                    "schema_version": 1,
                    "chunk_index": 7,
                    "request": request,
                    "alignment": batch.alignment,
                    "declared_models": batch.declared_models,
                    "vad_options": vad_options,
                });
                if let Some(language) = language {
                    original["recording_language"] = json!(language);
                }
                assert_eq!(
                    serde_json::to_vec(&borrowed)?,
                    serde_json::to_vec(&original)?
                );
            }
        }
        Ok(())
    }
    #[test]
    fn whole_source_partition_conserves_utf8_and_uses_observed_anchors_only() -> Result<()> {
        let text = "да ein!";
        let metadata = json!({"schema_version": 1, "kind": "tdt_token_emission_anchors",
            "source_text_sha256": digest(text.as_bytes()),
            "audio": {"sha256": "audio", "sample_rate": 16000, "duration_seconds": 4.0},
            "coordinates": {"unit": "seconds", "origin": "input_wav_start", "window_start": 0.0, "window_end": 4.0},
            "token_text_mapping": {"status": "exact", "range_unit": "utf8_bytes"},
            "tokens": [{"token": "да ", "text_byte_range": [0, 5], "emission_seconds": 0.1},
                {"token": "ein!", "text_byte_range": [5, 9], "emission_seconds": 2.25}]});
        let windows =
            crate::audio::plan_intervals(4.0, crate::audio::BlockSettings::new(2.0, 0.4)?)?;
        let partition = anchor_partition(text, &metadata, "audio", 4.0, &windows)?;
        assert_eq!(
            partition,
            vec![
                (0..4, Some(0)),
                (4..5, Some(0)),
                (5..8, Some(1)),
                (8..9, Some(1))
            ]
        );
        assert_eq!(
            partition
                .iter()
                .map(|(range, _)| &text[range.clone()])
                .collect::<String>(),
            text
        );
        let mut unknown_offset = metadata.clone();
        unknown_offset["coordinates"]["global_offset"] = Value::Null;
        assert_eq!(
            anchor_partition(text, &unknown_offset, "audio", 4.0, &windows)?,
            partition
        );
        unknown_offset["coordinates"]["global_offset"] = json!(1.0);
        assert!(anchor_partition(text, &unknown_offset, "audio", 4.0, &windows).is_err());
        for (pointer, value) in [
            ("/source_text_sha256", json!("foreign")),
            ("/audio/sha256", json!("foreign")),
            ("/tokens/1/text_byte_range", json!([4, 9])),
            ("/tokens/1/emission_seconds", json!(-1.0)),
        ] {
            let mut changed = metadata.clone();
            *changed.pointer_mut(pointer).unwrap() = value;
            assert!(anchor_partition(text, &changed, "audio", 4.0, &windows).is_err());
        }
        let mut unavailable = metadata.clone();
        unavailable["token_text_mapping"]["status"] = json!("unsupported");
        let retained = anchor_partition(text, &unavailable, "audio", 4.0, &windows)?;
        assert!(retained.iter().all(|(_, owner)| owner.is_none()));
        assert_eq!(
            retained
                .iter()
                .map(|(range, _)| &text[range.clone()])
                .collect::<String>(),
            text
        );
        Ok(())
    }

    #[test]
    fn emission_points_straddling_bounded_context_remain_unresolved() -> Result<()> {
        let text = "ein!";
        let metadata = json!({"schema_version": 1, "kind": "tdt_token_emission_anchors",
            "source_text_sha256": digest(text.as_bytes()),
            "audio": {"sha256": "audio", "sample_rate": 16000, "duration_seconds": 4.0},
            "coordinates": {"unit": "seconds", "origin": "input_wav_start", "window_start": 0.0, "window_end": 4.0},
            "token_text_mapping": {"status": "exact", "range_unit": "utf8_bytes"},
            "tokens": [{"token": "e", "text_byte_range": [0, 1], "emission_seconds": 1.5},
                {"token": "in!", "text_byte_range": [1, 4], "emission_seconds": 2.1}]});
        let windows =
            crate::audio::plan_intervals(4.0, crate::audio::BlockSettings::new(2.0, 0.4)?)?;
        assert_eq!(
            anchor_partition(text, &metadata, "audio", 4.0, &windows)?,
            vec![(0..3, None), (3..4, None)]
        );
        assert_eq!(
            canonical_text_ranges("don't, да!"),
            vec![
                (0..5, crate::speaker_attribution::TextUnitKind::Lexical),
                (5..7, crate::speaker_attribution::TextUnitKind::Formatting),
                (7..11, crate::speaker_attribution::TextUnitKind::Lexical),
                (11..12, crate::speaker_attribution::TextUnitKind::Formatting)
            ]
        );
        Ok(())
    }
}
