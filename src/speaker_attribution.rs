//! Conservative attribution of independently aligned source units to regular activity turns.
//! ASR hypotheses remain owned by the caller. This module neither aligns text nor reviews it.

use crate::pipeline::{Diarization, Hypothesis};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SourceRef {
    pub source_id: String,
    pub chunk_index: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitRef {
    pub source: SourceRef,
    pub unit_index: usize,
    /// UTF-8 byte coordinates in the original Hypothesis.text, not edited text.
    pub token_byte_range: Range<usize>,
}

#[derive(Debug)]
pub struct AsrSource<'a> {
    pub reference: SourceRef,
    pub hypothesis: &'a Hypothesis,
    pub window: AcousticInterval,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AcousticInterval {
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeSpace {
    Global,
    /// Offset from the original audio origin; must equal the source window start.
    Local {
        offset: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimingGranularity {
    /// Certification by the independent alignment stage, not a claim proved by attribution.
    VerifiedWord,
    CoarsePhrase,
    /// Observed speech support associated by a separately validated lexical mapping.
    /// Never a word onset/offset. Represented by AcousticSupport, not UnitTiming.
    SpeechSupportedUnit,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UnitTiming {
    pub interval: AcousticInterval,
    pub space: TimeSpace,
    pub granularity: TimingGranularity,
}

/// Mapping supplied by the separate alignment stage. No transcript text is copied.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignedTextUnit {
    pub reference: UnitRef,
    pub timing: Option<UnitTiming>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acoustic_support: Option<AcousticSupport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quality_rejections: Vec<String>,
    #[serde(default)]
    pub kind: TextUnitKind,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextUnitKind {
    #[default]
    Lexical,
    /// Source punctuation/spacing only; carries no acoustic or actor claim.
    Formatting,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SupportEligibility {
    /// Caller attests lexical matching, monotonic TDT anchors, and wrong-word controls passed.
    /// VAD alone cannot establish this eligibility or word identity.
    ValidatedAgainstMonotonicReference,
    /// Provisional joint proposal, not certified lexical presence or calibrated composite controls.
    /// Requires one actor throughout supported regions and no other actor anywhere in the envelope.
    ActorOnlyCompositeProposal,
    Unvalidated,
    Rejected {
        reason: String,
    },
}

impl SupportEligibility {
    fn permits_actor_evaluation(&self) -> bool {
        matches!(
            self,
            Self::ValidatedAgainstMonotonicReference | Self::ActorOnlyCompositeProposal
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupportProvenance {
    pub vad_revision: String,
    pub lexical_validation_revision: String,
    pub anchor_source_id: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcousticSupport {
    /// Conservative uncertainty envelope, not estimated word timing.
    pub uncertainty_envelope: AcousticInterval,
    /// Observed VAD regions in increasing order, disjoint and inside the envelope.
    pub regions: Vec<AcousticInterval>,
    pub coordinate_space: TimeSpace,
    pub provenance: SupportProvenance,
    pub eligibility: SupportEligibility,
}

/// Wire-only schema-one worker input. Text is validated against borrowed canonical hypotheses;
/// conversion returns reference mappings, not another transcript storage schema.
#[derive(Debug, Clone, Deserialize)]
pub struct WorkerAlignmentOutput {
    pub schema_version: u32,
    pub kind: String,
    pub audio: WorkerAudio,
    pub coordinates: WorkerCoordinates,
    #[serde(rename = "presenceUnverified")]
    pub presence_unverified: bool,
    pub certified_word_timing_count: usize,
    pub sources: Vec<WorkerSource>,
    pub model_provenance: serde_json::Value,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WorkerAudio {
    pub sha256: String,
    pub local_window: [f64; 2],
    pub global_offset: f64,
    pub global_window: [f64; 2],
}

#[derive(Debug, Clone, Deserialize)]
pub struct WorkerCoordinates {
    pub unit: String,
    pub origin: String,
    pub global_offset: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WorkerSource {
    pub source_id: String,
    pub source_text_sha256: String,
    pub text: String,
    #[serde(default)]
    pub language: Option<String>,
    pub format_refs: Vec<WorkerTextRef>,
    pub units: Vec<WorkerUnit>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WorkerTextRef {
    pub kind: String,
    pub text: String,
    pub char_range: [usize; 2],
    pub byte_range: [usize; 2],
}

#[derive(Debug, Clone, Deserialize)]
pub struct WorkerUnit {
    #[serde(flatten)]
    pub text_ref: WorkerTextRef,
    pub index: usize,
    pub word_start: Option<f64>,
    pub word_end: Option<f64>,
    pub candidate_proposals: Vec<WorkerProposal>,
    pub speech_support_regions: Vec<AcousticInterval>,
    pub global_speech_support_regions: Vec<AcousticInterval>,
    pub uncertainty_envelope: Option<[f64; 2]>,
    pub global_uncertainty_envelope: Option<[f64; 2]>,
    pub quality_rejections: Vec<String>,
    #[serde(rename = "presenceUnverified")]
    pub presence_unverified: bool,
    pub timestamp_precision: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WorkerProposal {
    pub algorithm: String,
    pub speech_support_regions: Vec<AcousticInterval>,
    pub uncertainty_envelope: [f64; 2],
    pub quality: WorkerProposalQuality,
    pub evidence: WorkerProposalEvidence,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WorkerProposalQuality {
    #[serde(rename = "presenceUnverified")]
    pub presence_unverified: bool,
    #[serde(rename = "fullWordPresence")]
    pub full_word_presence: bool,
    pub mean_log_character_score: Option<f64>,
    pub tdt_forced_anchors: Option<Vec<f64>>,
    pub raw_interval: Option<[f64; 2]>,
    pub post_interval: Option<[f64; 2]>,
    pub phonetic_identity: Option<String>,
    pub forced_character_support: Option<Vec<[f64; 2]>>,
    pub greedy_character_support: Option<Vec<[f64; 2]>>,
    pub left_delimiter: Option<[f64; 2]>,
    pub right_delimiter: Option<[f64; 2]>,
    #[serde(flatten)]
    pub additional_evidence: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WorkerProposalEvidence {
    pub source_id: String,
    pub source_text_sha256: String,
    pub text_byte_range: [usize; 2],
    pub audio_sha256: String,
    pub tdt_source_text_sha256: Option<String>,
}

#[derive(Debug, Clone)]
pub struct WorkerExpectedIdentity {
    pub audio_sha256: String,
    pub tdt_source_text_sha256: String,
    /// Hash/revision of the exact worker output, covering all candidate/quality provenance.
    pub output_revision: String,
}

#[derive(Debug)]
pub struct WorkerSourceMapping {
    pub source: SourceRef,
    pub units: Vec<AlignedTextUnit>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewScopeStatus {
    CommonSupported,
    SourceSupported,
    LocalUnresolved,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewIntegrationIssue {
    DifferentAudioIdentity,
    DifferentActivityProvenance,
    ConflictingActivityEvidence,
    NonContiguousAlternative,
    InsufficientSharedSupport,
    UncertainCrossWindowDuplication,
    IncompleteSourceCoverage,
    CrossSourceOrderConflict,
    NoSharedAcousticEvidence,
    NoUniqueActivityIsland,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewIntegrationState {
    Ready,
    /// Source-linked scopes are conserved, but common-scope integration is incomplete.
    Limited,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReviewIntegrationLimitation {
    pub issue: ReviewIntegrationIssue,
    pub source_refs: Vec<SourceRef>,
}

#[derive(Debug)]
pub struct ReviewAlternative<'a> {
    pub source: &'a AsrSource<'a>,
    pub provenance: &'a Provenance,
    pub units: Vec<&'a AttributedUnit>,
}

#[derive(Debug, Serialize)]
pub struct ReviewAssociationEvidence<'a> {
    pub left_unit_id: &'a str,
    pub right_unit_id: &'a str,
    /// Shared observed acoustic coverage, not proof of matching word identity.
    pub intersections: Vec<AcousticInterval>,
}

#[derive(Debug)]
pub struct ReviewScope<'a> {
    pub id: String,
    pub status: ReviewScopeStatus,
    pub alternatives: Vec<ReviewAlternative<'a>>,
    pub association_evidence: Vec<ReviewAssociationEvidence<'a>>,
    /// Continuous regular activity, not a word interval or evidence of lexical agreement.
    pub activity_island: Option<ReviewActivityIsland>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReviewActivityIsland {
    pub id: String,
    pub speakers: Vec<String>,
    pub interval: AcousticInterval,
    pub native_turn_indices: Vec<usize>,
}

fn regular_activity_islands(
    native: &Diarization,
) -> Result<Vec<ReviewActivityIsland>, AttributionError> {
    let mut boundaries = Vec::new();
    for (index, turn) in native.turns.iter().enumerate() {
        if !valid_interval(AcousticInterval {
            start: turn.start,
            end: turn.end,
        }) {
            return Err(AttributionError::InvalidInterval {
                context: format!("review regular turn {index}"),
            });
        }
        if turn.speaker.is_empty() {
            return Err(AttributionError::EmptySpeaker { turn_index: index });
        }
        boundaries.extend([turn.start, turn.end]);
    }
    let identity =
        serde_json::to_vec(&native.turns).map_err(|_| AttributionError::InvalidCacheProjection)?;
    let revision = hex::encode(Sha256::digest(identity));
    boundaries.sort_by(f64::total_cmp);
    boundaries.dedup();
    let mut islands: Vec<ReviewActivityIsland> = Vec::new();
    for pair in boundaries.windows(2) {
        let turns: Vec<_> = native
            .turns
            .iter()
            .enumerate()
            .filter(|(_, turn)| turn.start <= pair[0] && turn.end >= pair[1])
            .map(|(index, _)| index)
            .collect();
        let speakers: Vec<_> = turns
            .iter()
            .map(|index| native.turns[*index].speaker.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if speakers.is_empty() {
            continue;
        }
        if let Some(previous) = islands.last_mut()
            && previous.interval.end == pair[0]
            && previous.speakers == speakers
        {
            previous.interval.end = pair[1];
            previous.native_turn_indices.extend(turns);
            previous.native_turn_indices.sort_unstable();
            previous.native_turn_indices.dedup();
        } else {
            islands.push(ReviewActivityIsland {
                id: format!("native-island:{revision}:{}", islands.len()),
                speakers,
                interval: AcousticInterval {
                    start: pair[0],
                    end: pair[1],
                },
                native_turn_indices: turns,
            });
        }
    }
    Ok(islands)
}

fn unit_activity_island(
    unit: &AttributedUnit,
    native: &Diarization,
    islands: &[ReviewActivityIsland],
) -> Option<usize> {
    let (_, speakers) = review_signature(unit)?;
    let regions = review_regions(unit);
    if regions.is_empty() || regions.iter().any(|region| !valid_interval(*region)) {
        return None;
    }
    let envelope = unit.acoustic_interval.or_else(|| {
        unit.eligibility_support()
            .map(|support| support.support.uncertainty_envelope)
    })?;
    if !valid_interval(envelope)
        || regions
            .iter()
            .any(|region| region.start < envelope.start || region.end > envelope.end)
    {
        return None;
    }
    let (_, envelope_speakers, _, _) = attribution(envelope, native);
    if envelope_speakers != speakers {
        return None;
    }
    islands.iter().position(|island| {
        island.speakers == speakers
            && regions.iter().all(|region| {
                island.interval.start <= region.start && region.end <= island.interval.end
            })
    })
}

#[derive(Debug)]
pub struct ReviewScopeAssembly<'a> {
    pub integration_state: ReviewIntegrationState,
    pub scopes: Vec<ReviewScope<'a>>,
    pub exclusions: Vec<&'a Exclusion>,
    pub limitations: Vec<ReviewIntegrationLimitation>,
}

/// Protected review input deliberately has no activity, timing or rewrite-coordinate fields.
#[derive(Debug, Serialize)]
pub struct ProtectedReviewScope<'a> {
    pub scope_id: &'a str,
    pub alternatives: Vec<ProtectedReviewAlternative<'a>>,
}

#[derive(Debug, Serialize)]
pub struct ProtectedReviewAlternative<'a> {
    pub source_ref: &'a SourceRef,
    pub unit_ids: Vec<&'a str>,
    pub text: &'a str,
}

#[derive(Debug)]
pub struct ReviewedTextLink<'a> {
    pub scope_id: &'a str,
    pub edited_text: &'a str,
    pub source_units: Vec<&'a UnitRef>,
}

impl ReviewScope<'_> {
    pub fn protected_projection(&self) -> Result<ProtectedReviewScope<'_>, AttributionError> {
        let mut alternatives = Vec::new();
        for alternative in &self.alternatives {
            let first = alternative
                .units
                .first()
                .ok_or(AttributionError::InvalidCacheProjection)?;
            let last = alternative
                .units
                .last()
                .ok_or(AttributionError::InvalidCacheProjection)?;
            if alternative.units.windows(2).any(|pair| {
                pair[0].reference.token_byte_range.end != pair[1].reference.token_byte_range.start
            }) {
                return Err(AttributionError::ReviewScopeContract(
                    ReviewIntegrationIssue::NonContiguousAlternative,
                ));
            }
            let text = alternative
                .source
                .hypothesis
                .text
                .get(first.reference.token_byte_range.start..last.reference.token_byte_range.end)
                .ok_or_else(|| AttributionError::InvalidTextRange(first.reference.clone()))?;
            alternatives.push(ProtectedReviewAlternative {
                source_ref: &alternative.source.reference,
                unit_ids: alternative
                    .units
                    .iter()
                    .map(|unit| unit.id.as_str())
                    .collect(),
                text,
            });
        }
        Ok(ProtectedReviewScope {
            scope_id: &self.id,
            alternatives,
        })
    }

    /// Links a separately owned rewrite to original source units; never creates word timings.
    pub fn reviewed_text_link<'a>(&'a self, edited_text: &'a str) -> ReviewedTextLink<'a> {
        ReviewedTextLink {
            scope_id: &self.id,
            edited_text,
            source_units: self
                .alternatives
                .iter()
                .flat_map(|alternative| alternative.units.iter().map(|unit| &unit.reference))
                .collect(),
        }
    }
}

fn review_signature(unit: &AttributedUnit) -> Option<(AttributionStatus, Vec<String>)> {
    let has_evidence = unit.acoustic_interval.is_some() || unit.eligibility_support().is_some();
    match unit.status {
        AttributionStatus::Single
            if has_evidence
                && unit.speakers.len() == 1
                && matches!(
                    unit.actor_attribution,
                    ActorAttribution::VerifiedWord { .. }
                        | ActorAttribution::SpeechSupportedUnit { .. }
                ) =>
        {
            Some((unit.status, unit.speakers.clone()))
        }
        AttributionStatus::Simultaneous if has_evidence && unit.speakers.len() > 1 => {
            Some((unit.status, unit.speakers.clone()))
        }
        _ => None,
    }
}

fn review_regions(unit: &AttributedUnit) -> &[AcousticInterval] {
    if let Some(interval) = &unit.acoustic_interval {
        std::slice::from_ref(interval)
    } else if let Some(support) = unit.eligibility_support() {
        &support.support.regions
    } else {
        &[]
    }
}

fn review_intersections(left: &AttributedUnit, right: &AttributedUnit) -> Vec<AcousticInterval> {
    review_regions(left)
        .iter()
        .flat_map(|left| {
            review_regions(right).iter().filter_map(move |right| {
                let interval = AcousticInterval {
                    start: left.start.max(right.start),
                    end: left.end.min(right.end),
                };
                (interval.start < interval.end).then_some(interval)
            })
        })
        .collect()
}

fn review_scope_id(alternatives: &[ReviewAlternative<'_>]) -> String {
    let seed: Vec<_> = alternatives
        .iter()
        .map(|alternative| {
            (
                &alternative.source.reference,
                text_sha256(&alternative.source.hypothesis.text),
                &alternative.provenance.audio_id,
                &alternative.provenance.alignment_revision,
                &alternative.provenance.activity_revision,
                alternative
                    .units
                    .iter()
                    .map(|unit| &unit.id)
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    // Serialization is infallible for this tuple of identities/strings, without floating coordinates.
    let encoded = serde_json::to_vec(&("strict-shared-support-v1", seed))
        .expect("review identity serialization contains only strings and indices");
    format!("review-scope:{}", hex::encode(Sha256::digest(encoded)))
}

/// Associates contiguous source runs only through actual shared acoustic coverage. Every
/// supported lexical unit must intersect evidence in every participating alternative.
/// Unsupported units always stay local. Incompatible/non-contiguous candidate components remain
/// source-only with explicit limitations; impossible cross-source ordering returns an error.
pub fn assemble_review_scopes<'a>(
    assemblies: &'a [AttributionAssembly<'a>],
) -> Result<ReviewScopeAssembly<'a>, AttributionError> {
    assemble_review_scopes_internal(assemblies, None)
}

/// Associates independently supported text through exact regular activity islands, without
/// requiring cross-source word-estimate overlap. Every unit's support must be fully inside one
/// continuous island and its whole uncertainty envelope must contain no other actor. Envelopes
/// may extend into silence; silence is not word evidence. Source gaps/unknown words stay local.
pub fn assemble_review_scopes_with_activity<'a>(
    assemblies: &'a [AttributionAssembly<'a>],
    native: &Diarization,
) -> Result<ReviewScopeAssembly<'a>, AttributionError> {
    assemble_review_scopes_internal(assemblies, Some(native))
}

fn assemble_review_scopes_internal<'a>(
    assemblies: &'a [AttributionAssembly<'a>],
    native: Option<&Diarization>,
) -> Result<ReviewScopeAssembly<'a>, AttributionError> {
    if assemblies.is_empty() {
        return Err(AttributionError::InvalidCacheProjection);
    }
    let mut sources = BTreeMap::new();
    let mut units_by_source: BTreeMap<&SourceRef, Vec<&AttributedUnit>> = BTreeMap::new();
    let mut exclusions = Vec::new();
    let mut limitations = Vec::new();
    let islands = native
        .map(regular_activity_islands)
        .transpose()?
        .unwrap_or_default();
    for assembly in assemblies {
        assembly.persisted().validate_sources(assembly.sources)?;
        for source in assembly.sources {
            if sources
                .insert(&source.reference, (source, &assembly.provenance))
                .is_some()
            {
                return Err(AttributionError::DuplicateSource(source.reference.clone()));
            }
        }
        for unit in &assembly.units {
            units_by_source
                .entry(&unit.reference.source)
                .or_default()
                .push(unit);
        }
        exclusions.extend(&assembly.exclusions);
        for warning in &assembly.warnings {
            if let Warning::DuplicationCandidate {
                retained,
                candidate,
            } = warning
            {
                limitations.push(ReviewIntegrationLimitation {
                    issue: ReviewIntegrationIssue::UncertainCrossWindowDuplication,
                    source_refs: vec![retained.source.clone(), candidate.source.clone()],
                });
            }
        }
    }
    let mut runs: Vec<ReviewAlternative<'a>> = Vec::new();
    for (reference, (source, provenance)) in &sources {
        let mut units = units_by_source.remove(reference).unwrap_or_default();
        if units.windows(2).any(|pair| {
            pair[0].reference.token_byte_range.start >= pair[1].reference.token_byte_range.start
                || pair[0].reference.unit_index >= pair[1].reference.unit_index
        }) {
            return Err(AttributionError::ReviewScopeContract(
                ReviewIntegrationIssue::CrossSourceOrderConflict,
            ));
        }
        units.sort_by_key(|unit| unit.reference.token_byte_range.start);
        let mut coverage: Vec<_> = units
            .iter()
            .map(|unit| &unit.reference)
            .chain(
                exclusions
                    .iter()
                    .filter(|exclusion| &exclusion.excluded.source == *reference)
                    .map(|exclusion| &exclusion.excluded),
            )
            .collect();
        coverage.sort_by_key(|reference| reference.token_byte_range.start);
        let mut cursor = 0;
        for reference in coverage {
            if reference.token_byte_range.start != cursor {
                return Err(AttributionError::ReviewScopeContract(
                    ReviewIntegrationIssue::IncompleteSourceCoverage,
                ));
            }
            cursor = reference.token_byte_range.end;
        }
        if cursor != source.hypothesis.text.len() {
            return Err(AttributionError::ReviewScopeContract(
                ReviewIntegrationIssue::IncompleteSourceCoverage,
            ));
        }
        let mut source_runs: Vec<ReviewAlternative<'a>> = Vec::new();
        let mut signature = None;
        let mut has_lexical = false;
        let mut previous_island = None;
        for unit in units {
            let adjacent = source_runs
                .last()
                .and_then(|run| run.units.last())
                .is_some_and(|previous| {
                    previous.reference.token_byte_range.end == unit.reference.token_byte_range.start
                });
            if unit.kind == TextUnitKind::Formatting && adjacent {
                source_runs
                    .last_mut()
                    .expect("adjacent run exists")
                    .units
                    .push(unit);
                continue;
            }
            let current = review_signature(unit);
            let current_island =
                native.and_then(|native| unit_activity_island(unit, native, &islands));
            if native.is_some()
                && current.is_some()
                && unit.kind == TextUnitKind::Lexical
                && current_island.is_none()
            {
                limitations.push(ReviewIntegrationLimitation {
                    issue: ReviewIntegrationIssue::NoUniqueActivityIsland,
                    source_refs: vec![source.reference.clone()],
                });
            }
            if adjacent
                && (!has_lexical || (current == signature && current_island == previous_island))
            {
                source_runs
                    .last_mut()
                    .expect("adjacent run exists")
                    .units
                    .push(unit);
            } else {
                source_runs.push(ReviewAlternative {
                    source,
                    provenance,
                    units: vec![unit],
                });
                has_lexical = false;
            }
            if unit.kind == TextUnitKind::Lexical {
                signature = current;
                has_lexical = true;
                previous_island = current_island;
            }
        }
        runs.extend(source_runs);
    }
    let signatures: Vec<_> = runs
        .iter()
        .map(|run| {
            run.units
                .iter()
                .find(|unit| unit.kind == TextUnitKind::Lexical)
                .and_then(|unit| review_signature(unit))
        })
        .collect();
    let run_islands: Vec<_> = runs
        .iter()
        .map(|run| {
            run.units
                .iter()
                .find(|unit| unit.kind == TextUnitKind::Lexical)
                .and_then(|unit| {
                    native.and_then(|native| unit_activity_island(unit, native, &islands))
                })
        })
        .collect();
    let mut edges = vec![BTreeSet::new(); runs.len()];
    for left in 0..runs.len() {
        for right in left + 1..runs.len() {
            let a = &runs[left];
            let b = &runs[right];
            if a.source.reference.source_id == b.source.reference.source_id
                || signatures[left].is_none()
                || signatures[right].is_none()
            {
                continue;
            }
            let intersects = if native.is_some() {
                run_islands[left].is_some() && run_islands[left] == run_islands[right]
            } else {
                a.units.iter().any(|a| {
                    b.units
                        .iter()
                        .any(|b| !review_intersections(a, b).is_empty())
                })
            };
            if !intersects {
                continue;
            }
            let issue = if a.provenance.audio_id != b.provenance.audio_id {
                Some(ReviewIntegrationIssue::DifferentAudioIdentity)
            } else if a.provenance.activity_revision != b.provenance.activity_revision {
                Some(ReviewIntegrationIssue::DifferentActivityProvenance)
            } else if signatures[left] != signatures[right] {
                Some(ReviewIntegrationIssue::ConflictingActivityEvidence)
            } else {
                None
            };
            if let Some(issue) = issue {
                limitations.push(ReviewIntegrationLimitation {
                    issue,
                    source_refs: vec![a.source.reference.clone(), b.source.reference.clone()],
                });
            } else {
                edges[left].insert(right);
                edges[right].insert(left);
            }
        }
    }
    let mut components = Vec::new();
    let mut visited = BTreeSet::new();
    for start in 0..runs.len() {
        if !visited.insert(start) {
            continue;
        }
        let mut component = vec![start];
        let mut pending = vec![start];
        while let Some(current) = pending.pop() {
            for next in &edges[current] {
                if visited.insert(*next) {
                    component.push(*next);
                    pending.push(*next);
                }
            }
        }
        component.sort_unstable();
        let identities: BTreeSet<_> = component
            .iter()
            .map(|index| &runs[*index].source.reference.source_id)
            .collect();
        let issue = if identities.len() != component.len() {
            Some(ReviewIntegrationIssue::NonContiguousAlternative)
        } else if native.is_none()
            && component.len() > 1
            && component.iter().any(|left| {
                component.iter().any(|right| {
                    left != right
                        && runs[*left]
                            .units
                            .iter()
                            .filter(|unit| unit.kind == TextUnitKind::Lexical)
                            .any(|unit| {
                                !runs[*right]
                                    .units
                                    .iter()
                                    .any(|other| !review_intersections(unit, other).is_empty())
                            })
                })
            })
        {
            Some(ReviewIntegrationIssue::InsufficientSharedSupport)
        } else {
            None
        };
        if let Some(issue) = issue {
            limitations.push(ReviewIntegrationLimitation {
                issue,
                source_refs: component
                    .iter()
                    .map(|index| runs[*index].source.reference.clone())
                    .collect(),
            });
            components.extend(component.into_iter().map(|index| vec![index]));
        } else {
            components.push(component);
        }
    }
    let mut run_scope = vec![0; runs.len()];
    let mut scopes = Vec::new();
    for component in components {
        let mut evidence = Vec::new();
        for (position, left) in component.iter().enumerate() {
            for right in &component[position + 1..] {
                for left_unit in &runs[*left].units {
                    for right_unit in &runs[*right].units {
                        let intersections = review_intersections(left_unit, right_unit);
                        if !intersections.is_empty() {
                            evidence.push(ReviewAssociationEvidence {
                                left_unit_id: &left_unit.id,
                                right_unit_id: &right_unit.id,
                                intersections,
                            });
                        }
                    }
                }
            }
        }
        let alternatives: Vec<_> = component
            .iter()
            .map(|index| ReviewAlternative {
                source: runs[*index].source,
                provenance: runs[*index].provenance,
                units: runs[*index].units.clone(),
            })
            .collect();
        let status = if component.len() > 1 {
            ReviewScopeStatus::CommonSupported
        } else if signatures[component[0]].is_some() {
            ReviewScopeStatus::SourceSupported
        } else {
            ReviewScopeStatus::LocalUnresolved
        };
        for index in &component {
            run_scope[*index] = scopes.len();
        }
        let activity_island = run_islands[component[0]].map(|index| islands[index].clone());
        let base_id = review_scope_id(&alternatives);
        let id = if native.is_some() {
            let seed = serde_json::to_vec(&(
                "regular-activity-island-v1",
                &base_id,
                activity_island.as_ref().map(|island| &island.id),
            ))
            .map_err(|_| AttributionError::InvalidCacheProjection)?;
            format!("review-scope:{}", hex::encode(Sha256::digest(seed)))
        } else {
            base_id
        };
        scopes.push(ReviewScope {
            id,
            status,
            alternatives,
            association_evidence: evidence,
            activity_island,
        });
    }
    let mut order_edges = vec![BTreeSet::new(); scopes.len()];
    let mut incoming = vec![0; scopes.len()];
    let mut last_scope = BTreeMap::new();
    for (index, run) in runs.iter().enumerate() {
        let scope = run_scope[index];
        if let Some(previous) = last_scope.insert(&run.source.reference.source_id, scope)
            && previous != scope
            && order_edges[previous].insert(scope)
        {
            incoming[scope] += 1;
        }
    }
    let mut ready: BTreeSet<_> = scopes
        .iter()
        .enumerate()
        .filter(|(index, _)| incoming[*index] == 0)
        .map(|(index, scope)| (scope.id.clone(), index))
        .collect();
    let mut ordered = Vec::new();
    while let Some((_, index)) = ready.pop_first() {
        ordered.push(index);
        for next in &order_edges[index] {
            incoming[*next] -= 1;
            if incoming[*next] == 0 {
                ready.insert((scopes[*next].id.clone(), *next));
            }
        }
    }
    if ordered.len() != scopes.len() {
        return Err(AttributionError::ReviewScopeContract(
            ReviewIntegrationIssue::CrossSourceOrderConflict,
        ));
    }
    let mut indexed: BTreeMap<_, _> = scopes.into_iter().enumerate().collect();
    let scopes: Vec<_> = ordered
        .into_iter()
        .map(|index| indexed.remove(&index).expect("scope order is unique"))
        .collect();
    let retained_ids: Vec<_> = scopes
        .iter()
        .flat_map(|scope| &scope.alternatives)
        .flat_map(|alternative| alternative.units.iter().map(|unit| &unit.id))
        .collect();
    if retained_ids.len()
        != assemblies
            .iter()
            .map(|assembly| assembly.units.len())
            .sum::<usize>()
        || retained_ids.iter().copied().collect::<BTreeSet<_>>().len() != retained_ids.len()
    {
        return Err(AttributionError::InvalidCacheProjection);
    }
    let distinct_sources: BTreeSet<_> = sources.keys().map(|source| &source.source_id).collect();
    let no_shared_scope = distinct_sources.len() > 1
        && !scopes
            .iter()
            .any(|scope| scope.status == ReviewScopeStatus::CommonSupported);
    if no_shared_scope && limitations.is_empty() {
        limitations.push(ReviewIntegrationLimitation {
            issue: ReviewIntegrationIssue::NoSharedAcousticEvidence,
            source_refs: sources.keys().map(|source| (*source).clone()).collect(),
        });
    }
    Ok(ReviewScopeAssembly {
        integration_state: if limitations.is_empty() {
            ReviewIntegrationState::Ready
        } else {
            ReviewIntegrationState::Limited
        },
        scopes,
        exclusions,
        limitations,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerContractViolation {
    Schema,
    AudioIdentity,
    Coordinates,
    SourceIdentity,
    SourcePartition,
    UnitMapping,
    TimingClaim,
    UnmatchedEvidence,
    ProposalConsistency,
    Provenance,
}

fn worker_error(violation: WorkerContractViolation) -> AttributionError {
    AttributionError::WorkerContract(violation)
}

fn union_support_regions(
    regions: &[AcousticInterval],
) -> Result<Vec<AcousticInterval>, AttributionError> {
    if regions.iter().any(|region| !valid_interval(*region)) {
        return Err(worker_error(WorkerContractViolation::Coordinates));
    }
    let mut sorted = regions.to_vec();
    sorted.sort_by(|left, right| {
        left.start
            .total_cmp(&right.start)
            .then(left.end.total_cmp(&right.end))
    });
    let mut union: Vec<AcousticInterval> = Vec::new();
    for region in sorted {
        if let Some(previous) = union
            .last_mut()
            .filter(|previous| region.start <= previous.end)
        {
            previous.end = previous.end.max(region.end);
        } else {
            union.push(region);
        }
    }
    Ok(union)
}

fn worker_span(text: &str, reference: &WorkerTextRef) -> Result<(), AttributionError> {
    let [start, end] = reference.byte_range;
    let [char_start, char_end] = reference.char_range;
    let offsets: Vec<_> = text
        .char_indices()
        .map(|(offset, _)| offset)
        .chain(std::iter::once(text.len()))
        .collect();
    if start >= end
        || char_start >= char_end
        || offsets.get(char_start) != Some(&start)
        || offsets.get(char_end) != Some(&end)
        || text.get(start..end) != Some(reference.text.as_str())
    {
        return Err(worker_error(WorkerContractViolation::UnitMapping));
    }
    Ok(())
}

fn validate_xlsr_proposal(
    proposal: &WorkerProposal,
    text: &str,
    window: AcousticInterval,
    provenance: &serde_json::Value,
) -> Result<(), AttributionError> {
    let invalid = || worker_error(WorkerContractViolation::ProposalConsistency);
    let model = provenance
        .get("xlsr")
        .ok_or_else(|| worker_error(WorkerContractViolation::Provenance))?;
    let hash_valid = |value: &serde_json::Value| {
        value.as_str().is_some_and(|hash| {
            hash.len() == 64 && hash.bytes().all(|byte| byte.is_ascii_hexdigit())
        })
    };
    if model["model_id"] != "jonatasgrosman/wav2vec2-large-xlsr-53-german"
        || model["revision"] != "4b8a02957378d0f2da2ef74091156b032c485a89"
        || model["license"] != "Apache-2.0"
        || model["score_boundary"].as_f64() != Some(-8.30246553365141)
        || model["languages"] != serde_json::json!(["de"])
        || !model["directory"]
            .as_str()
            .is_some_and(|path| std::path::Path::new(path).is_absolute())
        || !model["manifest"]["path"]
            .as_str()
            .is_some_and(|path| std::path::Path::new(path).is_absolute())
        || !hash_valid(&model["manifest"]["sha256"])
        || !model["calibration"]["provenance"]
            .as_str()
            .is_some_and(|value| !value.trim().is_empty())
        || !model["files"].as_object().is_some_and(|files| {
            !files.is_empty()
                && files.values().all(hash_valid)
                && files.get("pytorch_model.bin").is_some_and(|hash| {
                    hash == "bff6d75ab89d8ca9cd103df9beb9c10f547501cf5a34aeabea1c8d736c1b81cb"
                })
        })
    {
        return Err(worker_error(WorkerContractViolation::Provenance));
    }
    let quality = &proposal.quality;
    if quality.phonetic_identity.as_deref() != Some("delimiter_supported_presence_unverified")
        || !quality
            .mean_log_character_score
            .is_some_and(|score| score.is_finite() && score > -8.30246553365141 && score <= 0.0)
        || quality.tdt_forced_anchors.is_some()
        || quality.raw_interval.is_some()
        || quality.post_interval.is_some()
        || !quality
            .additional_evidence
            .get("tdt_self_consistency")
            .is_some_and(|value| value.is_null() || value.is_boolean())
    {
        return Err(invalid());
    }
    let forced = quality
        .forced_character_support
        .as_ref()
        .ok_or_else(invalid)?;
    let greedy = quality
        .greedy_character_support
        .as_ref()
        .ok_or_else(invalid)?;
    let left = quality.left_delimiter.ok_or_else(invalid)?;
    let right = quality.right_delimiter.ok_or_else(invalid)?;
    let character_count = text.to_lowercase().replace('ß', "ss").chars().count();
    if forced.len() != character_count || greedy.len() != character_count || forced.is_empty() {
        return Err(invalid());
    }
    // Recover integer half-open frame ranges, allowing only floating-point roundoff.
    let frames = |interval: [f64; 2]| -> Result<(f64, f64), AttributionError> {
        let [start, end] = interval;
        let first = start / 0.02;
        let last = (end - 0.025) / 0.02 + 1.0;
        if !valid_interval(AcousticInterval { start, end })
            || start < window.start
            || end > window.end
            || (first - first.round()).abs() > 1e-9
            || (last - last.round()).abs() > 1e-9
            || first.round() < 0.0
            || last.round() <= first.round()
        {
            return Err(invalid());
        }
        Ok((first.round(), last.round()))
    };
    let left_frames = frames(left)?;
    let right_frames = frames(right)?;
    for supports in [forced, greedy] {
        let mut previous_end = left_frames.1;
        for support in supports {
            let (start, end) = frames(*support)?;
            if start < previous_end || end > right_frames.0 {
                return Err(invalid());
            }
            previous_end = end;
        }
    }
    for (a, b) in forced.iter().zip(greedy) {
        let a = frames(*a)?;
        let b = frames(*b)?;
        if a.0.max(b.0) >= a.1.min(b.1) {
            return Err(invalid());
        }
    }
    let intervals = forced.iter().chain(greedy).chain([&left, &right]);
    let envelope = intervals.fold([f64::INFINITY, f64::NEG_INFINITY], |bounds, interval| {
        [bounds[0].min(interval[0]), bounds[1].max(interval[1])]
    });
    if envelope != proposal.uncertainty_envelope {
        return Err(invalid());
    }
    Ok(())
}

/// Checks the complete worker scope against the original canonical sources. Alternatives stay
/// separate, rejected units survive, and neither emission anchors nor support become word times.
/// XLSR validates declared pinned provenance and frame geometry, not the omitted greedy token
/// stream, all-optimal LCS proof, resource bytes, or acoustic/lexical accuracy.
pub fn convert_worker_alignment(
    output: &WorkerAlignmentOutput,
    sources: &[AsrSource<'_>],
    expected: &WorkerExpectedIdentity,
) -> Result<Vec<WorkerSourceMapping>, AttributionError> {
    if output.schema_version != 1 || output.kind != "canonical_acoustic_support" {
        return Err(worker_error(WorkerContractViolation::Schema));
    }
    if !output.presence_unverified || output.certified_word_timing_count != 0 {
        return Err(worker_error(WorkerContractViolation::TimingClaim));
    }
    if output.audio.sha256 != expected.audio_sha256 || expected.audio_sha256.is_empty() {
        return Err(worker_error(WorkerContractViolation::AudioIdentity));
    }
    let local_window = AcousticInterval {
        start: output.audio.local_window[0],
        end: output.audio.local_window[1],
    };
    let global_window = AcousticInterval {
        start: output.audio.global_window[0],
        end: output.audio.global_window[1],
    };
    let offset = output.audio.global_offset;
    if !valid_interval(local_window)
        || !valid_interval(global_window)
        || !offset.is_finite()
        || offset < 0.0
        || output.coordinates.global_offset != offset
        || output.coordinates.unit != "seconds"
        || output.coordinates.origin != "input_wav_start"
        || local_window.start + offset != global_window.start
        || local_window.end + offset != global_window.end
    {
        return Err(worker_error(WorkerContractViolation::Coordinates));
    }
    let vad_revision = output
        .model_provenance
        .get("vad")
        .and_then(|vad| vad.get("sha256"))
        .and_then(serde_json::Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| worker_error(WorkerContractViolation::Provenance))?;
    if expected.output_revision.is_empty() {
        return Err(worker_error(WorkerContractViolation::Provenance));
    }
    let to_global = |interval: AcousticInterval| -> Result<AcousticInterval, AttributionError> {
        let global = AcousticInterval {
            start: interval.start + offset,
            end: interval.end + offset,
        };
        if !valid_interval(interval)
            || interval.start < local_window.start
            || interval.end > local_window.end
            || !valid_interval(global)
            || global.start < global_window.start
            || global.end > global_window.end
        {
            return Err(worker_error(WorkerContractViolation::Coordinates));
        }
        Ok(global)
    };
    let mut canonical = BTreeMap::new();
    for source in sources {
        if source.window != global_window
            || canonical
                .insert(source.reference.source_id.as_str(), source)
                .is_some()
        {
            return Err(worker_error(WorkerContractViolation::SourceIdentity));
        }
    }
    if sources.is_empty() || output.sources.len() != canonical.len() {
        return Err(worker_error(WorkerContractViolation::SourceIdentity));
    }
    let mut seen = BTreeSet::new();
    let mut converted = Vec::new();
    for source in &output.sources {
        let original = canonical
            .get(source.source_id.as_str())
            .ok_or_else(|| worker_error(WorkerContractViolation::SourceIdentity))?;
        if !seen.insert(&source.source_id)
            || original.hypothesis.text != source.text
            || text_sha256(&source.text) != source.source_text_sha256
            || source
                .language
                .as_deref()
                .is_some_and(|language| language.trim().is_empty())
            || original
                .hypothesis
                .language
                .as_deref()
                .is_some_and(|language| source.language.as_deref() != Some(language))
        {
            return Err(worker_error(WorkerContractViolation::SourceIdentity));
        }
        let mut cursor = 0;
        let mut lexical_index = 0;
        let mut mapped = Vec::new();
        for span in &source.format_refs {
            worker_span(&source.text, span)?;
            if span.byte_range[0] != cursor {
                return Err(worker_error(WorkerContractViolation::SourcePartition));
            }
            cursor = span.byte_range[1];
            let reference = UnitRef {
                source: original.reference.clone(),
                unit_index: mapped.len(),
                token_byte_range: span.byte_range[0]..span.byte_range[1],
            };
            let mut unit = AlignedTextUnit {
                reference,
                timing: None,
                acoustic_support: None,
                quality_rejections: Vec::new(),
                kind: TextUnitKind::Formatting,
            };
            match span.kind.as_str() {
                "format" if !span.text.chars().any(char::is_alphanumeric) => {}
                "lexical" => {
                    let lexical = source
                        .units
                        .get(lexical_index)
                        .ok_or_else(|| worker_error(WorkerContractViolation::SourcePartition))?;
                    if lexical.index != lexical_index
                        || lexical.text_ref.kind != "lexical"
                        || lexical.text_ref.text != span.text
                        || lexical.text_ref.byte_range != span.byte_range
                        || lexical.text_ref.char_range != span.char_range
                    {
                        return Err(worker_error(WorkerContractViolation::UnitMapping));
                    }
                    lexical_index += 1;
                    unit.kind = TextUnitKind::Lexical;
                    if lexical.word_start.is_some()
                        || lexical.word_end.is_some()
                        || !lexical.presence_unverified
                    {
                        return Err(worker_error(WorkerContractViolation::TimingClaim));
                    }
                    match lexical.timestamp_precision.as_str() {
                        "unresolved" => {
                            if lexical.quality_rejections.is_empty()
                                || lexical
                                    .quality_rejections
                                    .iter()
                                    .any(|reason| reason.trim().is_empty())
                                || !lexical.candidate_proposals.is_empty()
                                || !lexical.speech_support_regions.is_empty()
                                || !lexical.global_speech_support_regions.is_empty()
                                || lexical.uncertainty_envelope.is_some()
                                || lexical.global_uncertainty_envelope.is_some()
                            {
                                return Err(worker_error(
                                    WorkerContractViolation::UnmatchedEvidence,
                                ));
                            }
                            unit.quality_rejections = lexical.quality_rejections.clone();
                        }
                        "speech_supported_unit" => {
                            if !lexical.quality_rejections.is_empty()
                                || lexical.candidate_proposals.is_empty()
                                || lexical.speech_support_regions.is_empty()
                            {
                                return Err(worker_error(
                                    WorkerContractViolation::ProposalConsistency,
                                ));
                            }
                            let mut all_regions = Vec::new();
                            let mut envelopes = Vec::new();
                            for proposal in &lexical.candidate_proposals {
                                let evidence = &proposal.evidence;
                                if proposal.algorithm.is_empty()
                                    || evidence.source_id != source.source_id
                                    || evidence.source_text_sha256 != source.source_text_sha256
                                    || evidence.text_byte_range != span.byte_range
                                    || evidence.audio_sha256 != expected.audio_sha256
                                    || evidence.tdt_source_text_sha256.as_deref().is_some_and(
                                        |identity| identity != expected.tdt_source_text_sha256,
                                    )
                                {
                                    return Err(worker_error(WorkerContractViolation::Provenance));
                                }
                                if proposal.algorithm == "xlsr_delimited_greedy_ctc_vad" {
                                    validate_xlsr_proposal(
                                        proposal,
                                        &span.text,
                                        local_window,
                                        &output.model_provenance,
                                    )?;
                                } else if evidence.tdt_source_text_sha256.as_deref()
                                    != Some(expected.tdt_source_text_sha256.as_str())
                                    || proposal.quality.tdt_forced_anchors.is_none()
                                    || expected.tdt_source_text_sha256.is_empty()
                                {
                                    return Err(worker_error(WorkerContractViolation::Provenance));
                                }
                                if !proposal.quality.presence_unverified
                                    || proposal.quality.full_word_presence
                                {
                                    return Err(worker_error(WorkerContractViolation::TimingClaim));
                                }
                                if proposal
                                    .quality
                                    .mean_log_character_score
                                    .is_some_and(|score| !score.is_finite())
                                    || proposal.quality.tdt_forced_anchors.iter().flatten().any(
                                        |anchor| {
                                            !anchor.is_finite()
                                                || *anchor < local_window.start
                                                || *anchor > local_window.end
                                        },
                                    )
                                    || proposal
                                        .quality
                                        .tdt_forced_anchors
                                        .as_deref()
                                        .unwrap_or_default()
                                        .windows(2)
                                        .any(|pair| pair[0] > pair[1])
                                {
                                    return Err(worker_error(WorkerContractViolation::Coordinates));
                                }
                                let envelope = AcousticInterval {
                                    start: proposal.uncertainty_envelope[0],
                                    end: proposal.uncertainty_envelope[1],
                                };
                                to_global(envelope)?;
                                for [start, end] in proposal
                                    .quality
                                    .raw_interval
                                    .into_iter()
                                    .chain(proposal.quality.post_interval)
                                {
                                    let estimate = AcousticInterval { start, end };
                                    to_global(estimate)?;
                                    if estimate.start < envelope.start
                                        || estimate.end > envelope.end
                                    {
                                        return Err(worker_error(
                                            WorkerContractViolation::ProposalConsistency,
                                        ));
                                    }
                                }
                                if proposal.speech_support_regions.is_empty()
                                    || proposal
                                        .speech_support_regions
                                        .windows(2)
                                        .any(|pair| pair[0].end > pair[1].start)
                                {
                                    return Err(worker_error(
                                        WorkerContractViolation::ProposalConsistency,
                                    ));
                                }
                                for region in &proposal.speech_support_regions {
                                    to_global(*region)?;
                                    if region.start < envelope.start || region.end > envelope.end {
                                        return Err(worker_error(
                                            WorkerContractViolation::ProposalConsistency,
                                        ));
                                    }
                                }
                                envelopes.push(envelope);
                                all_regions.extend(&proposal.speech_support_regions);
                            }
                            let envelope = AcousticInterval {
                                start: envelopes
                                    .iter()
                                    .map(|region| region.start)
                                    .min_by(f64::total_cmp)
                                    .ok_or_else(|| {
                                        worker_error(WorkerContractViolation::ProposalConsistency)
                                    })?,
                                end: envelopes
                                    .iter()
                                    .map(|region| region.end)
                                    .max_by(f64::total_cmp)
                                    .ok_or_else(|| {
                                        worker_error(WorkerContractViolation::ProposalConsistency)
                                    })?,
                            };
                            let regions = union_support_regions(&all_regions)?;
                            let global_regions = regions
                                .iter()
                                .map(|region| to_global(*region))
                                .collect::<Result<Vec<_>, _>>()?;
                            let global_envelope = to_global(envelope)?;
                            if lexical.speech_support_regions != regions
                                || lexical.global_speech_support_regions != global_regions
                                || lexical.uncertainty_envelope
                                    != Some([envelope.start, envelope.end])
                                || lexical.global_uncertainty_envelope
                                    != Some([global_envelope.start, global_envelope.end])
                            {
                                return Err(worker_error(
                                    WorkerContractViolation::ProposalConsistency,
                                ));
                            }
                            unit.acoustic_support = Some(AcousticSupport {
                                uncertainty_envelope: global_envelope,
                                regions: global_regions,
                                coordinate_space: TimeSpace::Global,
                                provenance: SupportProvenance {
                                    vad_revision: vad_revision.to_owned(),
                                    lexical_validation_revision: expected.output_revision.clone(),
                                    anchor_source_id: expected.tdt_source_text_sha256.clone(),
                                },
                                eligibility: SupportEligibility::ActorOnlyCompositeProposal,
                            });
                        }
                        _ => return Err(worker_error(WorkerContractViolation::Schema)),
                    }
                }
                _ => return Err(worker_error(WorkerContractViolation::SourcePartition)),
            }
            mapped.push(unit);
        }
        if cursor != source.text.len() || lexical_index != source.units.len() {
            return Err(worker_error(WorkerContractViolation::SourcePartition));
        }
        converted.push(WorkerSourceMapping {
            source: original.reference.clone(),
            units: mapped,
        });
    }
    Ok(converted)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttributionStatus {
    Single,
    Simultaneous,
    SequentialBoundary,
    Missing,
    Unaligned,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
    pub audio_id: String,
    pub alignment_revision: String,
    pub activity_revision: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Warning {
    Untimed(UnitRef),
    CoarseTiming(UnitRef),
    NoSpeechSupport(UnitRef),
    IneligibleSpeechSupport {
        reference: UnitRef,
        eligibility: SupportEligibility,
    },
    AlignmentRejected {
        reference: UnitRef,
        reasons: Vec<String>,
    },
    DuplicationCandidate {
        retained: UnitRef,
        candidate: UnitRef,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum AttributionError {
    InvalidInterval { context: String },
    InvalidLocalOffset(UnitRef),
    OutsideSourceWindow(UnitRef),
    UnknownSource(UnitRef),
    InvalidTextRange(UnitRef),
    DuplicateSource(SourceRef),
    DuplicateUnit(UnitRef),
    InvalidPauseBound,
    EmptyProvenance,
    EmptySpeaker { turn_index: usize },
    ConflictingTimingEvidence(UnitRef),
    SupportRequiresRegions(UnitRef),
    InvalidSupportRegions(UnitRef),
    InvalidSupportProvenance(UnitRef),
    InvalidActorBracketingPolicy,
    InvalidOrderedSourceMapping(SourceRef),
    ConflictingQualityEvidence(UnitRef),
    InvalidQualityRejection(UnitRef),
    InvalidCacheSource(SourceRef),
    UnsupportedCacheSchema(u32),
    InvalidCacheMapping(UnitRef),
    InvalidCacheProjection,
    InvalidFormattingUnit(UnitRef),
    WorkerContract(WorkerContractViolation),
    ReviewScopeContract(ReviewIntegrationIssue),
}

impl std::fmt::Display for AttributionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "speaker attribution input error: {self:?}")
    }
}

impl std::error::Error for AttributionError {}

/// No default pause beautification. A bound must be calibrated by the caller.
#[derive(Debug, Clone, Copy, Default)]
pub struct GroupingPolicy {
    pub calibrated_max_gap_seconds: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceTextOrder {
    /// Explicit caller attestation; translations, summaries and rephrasings are ineligible.
    LiteralMonotonicRecognizedText,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrderedSource {
    pub reference: SourceRef,
    pub text_order: SourceTextOrder,
}

/// Disabled by default. Requires calibration and literal source-order attestation.
/// This is conditional actor inference, not evidence that an unresolved word was spoken.
/// The caller must use actual native regular turns, not fixture clip ownership.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActorBracketingPolicy {
    pub calibration_revision: String,
    pub ordered_sources: Vec<OrderedSource>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrderedAnchorConstraint {
    pub speaker: String,
    pub bracketing_unit_ids: Vec<String>,
    /// Possible region, not word timing. Speech-supported anchors contribute their whole
    /// uncertainty envelopes rather than treating VAD edges as word onsets or ends.
    pub uncertainty_window: AcousticInterval,
    pub calibration_revision: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActorAttribution {
    #[default]
    Unresolved,
    VerifiedWord {
        speaker: String,
    },
    SpeechSupportedUnit {
        speaker: String,
    },
    OrderedAnchorConstraint(OrderedAnchorConstraint),
}

impl ActorAttribution {
    pub fn speaker(&self) -> Option<&str> {
        match self {
            Self::Unresolved => None,
            Self::VerifiedWord { speaker } | Self::SpeechSupportedUnit { speaker } => Some(speaker),
            Self::OrderedAnchorConstraint(constraint) => Some(&constraint.speaker),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PresenceStatus {
    #[default]
    UnverifiedRecognition,
    VerifiedWord,
    LexicallySupported,
    RejectedByAlignment,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActivityIntersection {
    /// Index in Diarization.turns (never exclusive_turns).
    pub turn_index: usize,
    pub interval: AcousticInterval,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttributedUnit {
    pub id: String,
    pub reference: UnitRef,
    /// Only verified word timing is admitted here.
    pub acoustic_interval: Option<AcousticInterval>,
    /// Explicit precision; support bounds must never populate acoustic_interval.
    pub timing_granularity: Option<TimingGranularity>,
    /// Normalized global regions, including rejected evidence for audit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acoustic_support: Option<AcousticSupport>,
    pub status: AttributionStatus,
    pub speakers: Vec<String>,
    pub activity: Vec<ActivityIntersection>,
    pub coverage_gaps: Vec<AcousticInterval>,
    #[serde(default)]
    pub actor_attribution: ActorAttribution,
    #[serde(default)]
    pub presence_status: PresenceStatus,
    #[serde(default)]
    pub kind: TextUnitKind,
}

/// Lexically eligible support, still provisional with respect to actor attribution.
#[derive(Debug)]
pub struct EligibilitySupport<'a> {
    pub reference: &'a UnitRef,
    pub support: &'a AcousticSupport,
}

/// Accepted only against the regular turns supplied to assemble, not word timing.
/// The parent must supply native activity for production; fixture clip ownership is not native
/// evidence and must remain isolated from production exports and cache fingerprints.
#[derive(Debug)]
pub struct ActorSupportedSpeech<'a> {
    pub eligibility_support: EligibilitySupport<'a>,
    pub speaker: &'a str,
    pub activity: &'a [ActivityIntersection],
}

impl AttributedUnit {
    pub fn eligibility_support(&self) -> Option<EligibilitySupport<'_>> {
        let support = self.acoustic_support.as_ref()?;
        (support.eligibility.permits_actor_evaluation()
            && !support.regions.is_empty()
            && self.timing_granularity == Some(TimingGranularity::SpeechSupportedUnit))
        .then_some(EligibilitySupport {
            reference: &self.reference,
            support,
        })
    }

    pub fn actor_supported_speech(&self) -> Option<ActorSupportedSpeech<'_>> {
        let eligibility_support = self.eligibility_support()?;
        let [speaker] = self.speakers.as_slice() else {
            return None;
        };
        (self.status == AttributionStatus::Single && self.coverage_gaps.is_empty()).then_some(
            ActorSupportedSpeech {
                eligibility_support,
                speaker,
                activity: &self.activity,
            },
        )
    }
}

/// Export-only utterance bounds; never lexical word timing or actor evidence.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct PresentationTime {
    pub start: f64,
    pub end: f64,
    pub provenance: String,
    /// True only when the first lexical reference verifies the returned start boundary.
    pub start_is_scope_boundary: bool,
    /// True only when the last lexical reference verifies the returned end boundary.
    pub end_is_scope_boundary: bool,
}

/// Build once for an export. Duplicate exact references are ambiguous and excluded.
pub(crate) struct PresentationTimeIndex<'a> {
    units: BTreeMap<(&'a SourceRef, usize, usize, usize), Option<&'a AttributedUnit>>,
}

impl<'a> PresentationTimeIndex<'a> {
    pub(crate) fn new(units: &'a [AttributedUnit]) -> Self {
        let mut indexed = BTreeMap::new();
        for unit in units {
            let reference = &unit.reference;
            indexed
                .entry((
                    &reference.source,
                    reference.unit_index,
                    reference.token_byte_range.start,
                    reference.token_byte_range.end,
                ))
                .and_modify(|entry| *entry = None)
                .or_insert(Some(unit));
        }
        Self { units: indexed }
    }
}

/// Union recorded evidence for exact source references, skipping missing/invalid evidence.
/// Eligible speech-support envelopes locate an utterance, not individual words. Activity
/// intersections alone cannot locate source text and are deliberately not a fallback.
pub(crate) fn presentation_scope_time(
    refs: &[UnitRef],
    units: &PresentationTimeIndex<'_>,
) -> Option<PresentationTime> {
    let mut bounds: Option<AcousticInterval> = None;
    let mut verified = false;
    let mut supported = false;
    let mut first_boundary: Option<Option<AcousticInterval>> = None;
    let mut last_boundary: Option<AcousticInterval> = None;
    for reference in refs {
        let Some(Some(unit)) = units.units.get(&(
            &reference.source,
            reference.unit_index,
            reference.token_byte_range.start,
            reference.token_byte_range.end,
        )) else {
            first_boundary.get_or_insert(None);
            last_boundary = None;
            continue;
        };
        if unit.kind != TextUnitKind::Lexical {
            continue;
        }
        let word_boundary = (unit.timing_granularity == Some(TimingGranularity::VerifiedWord))
            .then_some(unit.acoustic_interval)
            .flatten()
            .filter(|interval| valid_interval(*interval));
        first_boundary.get_or_insert(word_boundary);
        last_boundary = word_boundary;
        let interval = match unit.timing_granularity {
            Some(TimingGranularity::VerifiedWord) => {
                let Some(interval) = unit.acoustic_interval.filter(|span| valid_interval(*span))
                else {
                    continue;
                };
                verified = true;
                interval
            }
            Some(TimingGranularity::SpeechSupportedUnit) => {
                let Some(evidence) = unit.eligibility_support() else {
                    continue;
                };
                let support = evidence.support;
                let envelope = support.uncertainty_envelope;
                if support.coordinate_space != TimeSpace::Global
                    || !valid_interval(envelope)
                    || support.regions.iter().any(|region| {
                        !valid_interval(*region)
                            || region.start < envelope.start
                            || region.end > envelope.end
                    })
                    || support
                        .regions
                        .windows(2)
                        .any(|pair| pair[0].end > pair[1].start)
                {
                    continue;
                }
                supported = true;
                envelope
            }
            _ => continue,
        };
        bounds = Some(bounds.map_or(interval, |previous| AcousticInterval {
            start: previous.start.min(interval.start),
            end: previous.end.max(interval.end),
        }));
    }
    let bounds = bounds?;
    Some(PresentationTime {
        start: bounds.start,
        end: bounds.end,
        start_is_scope_boundary: first_boundary
            .flatten()
            .is_some_and(|word| word.start == bounds.start),
        end_is_scope_boundary: last_boundary.is_some_and(|word| word.end == bounds.end),
        provenance: match (verified, supported) {
            (true, true) => "mixed_verified_word_and_speech_support_envelope",
            (true, false) => "verified_word_bounds",
            _ => "speech_support_envelope",
        }
        .into(),
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Exclusion {
    pub excluded: UnitRef,
    pub retained: UnitRef,
    pub same_acoustic_interval: AcousticInterval,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Utterance {
    pub id: String,
    pub status: AttributionStatus,
    pub speakers: Vec<String>,
    /// Formatting is retained with the preceding lexical group (leading formatting with the
    /// following group). Its unit actor/presence status is unchanged by this presentation grouping.
    pub unit_ids: Vec<String>,
    pub timing_granularity: Option<TimingGranularity>,
}

#[derive(Debug)]
pub struct AttributionAssembly<'a> {
    pub provenance: Provenance,
    pub sources: &'a [AsrSource<'a>],
    pub units: Vec<AttributedUnit>,
    pub utterances: Vec<Utterance>,
    pub exclusions: Vec<Exclusion>,
    pub warnings: Vec<Warning>,
    pub actor_bracketing_policy: ActorBracketingPolicy,
}

/// Cache projection only. ASR text remains in canonical source storage.
/// On cache load the parent must validate its stage fingerprint and source references.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersistedAttribution {
    pub schema_version: u32,
    pub provenance: Provenance,
    pub source_refs: Vec<SourceRef>,
    pub units: Vec<AttributedUnit>,
    pub utterances: Vec<Utterance>,
    pub exclusions: Vec<Exclusion>,
    pub warnings: Vec<Warning>,
    #[serde(default)]
    pub actor_bracketing_policy: ActorBracketingPolicy,
    #[serde(default)]
    pub source_content: Vec<SourceContentIdentity>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceContentIdentity {
    pub reference: SourceRef,
    pub text_sha256: String,
}

fn text_sha256(text: &str) -> String {
    hex::encode(Sha256::digest(text.as_bytes()))
}

impl PersistedAttribution {
    /// Checks source identity/content and checked reference mappings, not backend accuracy.
    /// The parent must additionally validate audio, activity and alignment stage fingerprints.
    pub fn validate_sources(&self, sources: &[AsrSource<'_>]) -> Result<(), AttributionError> {
        if self.schema_version != 4 {
            return Err(AttributionError::UnsupportedCacheSchema(
                self.schema_version,
            ));
        }
        let mut source_map = BTreeMap::new();
        for source in sources {
            if source_map.insert(&source.reference, source).is_some() {
                return Err(AttributionError::DuplicateSource(source.reference.clone()));
            }
        }
        let references: BTreeSet<_> = self.source_refs.iter().collect();
        if references.len() != self.source_refs.len()
            || references != source_map.keys().copied().collect()
            || self.source_content.len() != sources.len()
        {
            return Err(AttributionError::InvalidCacheProjection);
        }
        let mut seen = BTreeSet::new();
        for identity in &self.source_content {
            let source = source_map
                .get(&identity.reference)
                .ok_or_else(|| AttributionError::InvalidCacheSource(identity.reference.clone()))?;
            if !seen.insert(&identity.reference)
                || identity.text_sha256 != text_sha256(&source.hypothesis.text)
            {
                return Err(AttributionError::InvalidCacheSource(
                    identity.reference.clone(),
                ));
            }
        }
        let check_ref = |reference: &UnitRef| -> Result<(), AttributionError> {
            let source = source_map
                .get(&reference.source)
                .ok_or_else(|| AttributionError::UnknownSource(reference.clone()))?;
            if source
                .hypothesis
                .text
                .get(reference.token_byte_range.clone())
                .is_none_or(str::is_empty)
            {
                return Err(AttributionError::InvalidTextRange(reference.clone()));
            }
            Ok(())
        };
        let mut units = BTreeMap::new();
        let mut identities = BTreeSet::new();
        for unit in &self.units {
            check_ref(&unit.reference)?;
            if unit.id != stable_id(&self.provenance.audio_id, &unit.reference)
                || units.insert(&unit.id, &unit.reference).is_some()
                || !identities.insert((&unit.reference.source, unit.reference.unit_index))
            {
                return Err(AttributionError::InvalidCacheMapping(
                    unit.reference.clone(),
                ));
            }
        }
        let mut utterance_units = BTreeSet::new();
        for utterance in &self.utterances {
            for id in &utterance.unit_ids {
                let reference = units
                    .get(id)
                    .ok_or(AttributionError::InvalidCacheProjection)?;
                if !utterance_units.insert(id) {
                    return Err(AttributionError::InvalidCacheMapping((*reference).clone()));
                }
            }
        }
        if utterance_units.len() != units.len() {
            return Err(AttributionError::InvalidCacheProjection);
        }
        for exclusion in &self.exclusions {
            check_ref(&exclusion.excluded)?;
            check_ref(&exclusion.retained)?;
            if !identities.insert((&exclusion.excluded.source, exclusion.excluded.unit_index))
                || !self.units.iter().any(|unit| {
                    unit.reference == exclusion.retained
                        && unit.acoustic_interval == Some(exclusion.same_acoustic_interval)
                })
            {
                return Err(AttributionError::InvalidCacheMapping(
                    exclusion.excluded.clone(),
                ));
            }
        }
        Ok(())
    }
}

impl AttributionAssembly<'_> {
    pub fn persisted(&self) -> PersistedAttribution {
        PersistedAttribution {
            schema_version: 4,
            provenance: self.provenance.clone(),
            source_refs: self
                .sources
                .iter()
                .map(|source| source.reference.clone())
                .collect(),
            units: self.units.clone(),
            utterances: self.utterances.clone(),
            exclusions: self.exclusions.clone(),
            warnings: self.warnings.clone(),
            actor_bracketing_policy: self.actor_bracketing_policy.clone(),
            source_content: self
                .sources
                .iter()
                .map(|source| SourceContentIdentity {
                    reference: source.reference.clone(),
                    text_sha256: text_sha256(&source.hypothesis.text),
                })
                .collect(),
        }
    }
}

fn valid_interval(interval: AcousticInterval) -> bool {
    interval.start.is_finite()
        && interval.end.is_finite()
        && interval.start >= 0.0
        && interval.start < interval.end
}

fn global_interval(
    interval: AcousticInterval,
    space: TimeSpace,
    window: AcousticInterval,
    reference: &UnitRef,
) -> Result<AcousticInterval, AttributionError> {
    if !valid_interval(interval) {
        return Err(AttributionError::InvalidInterval {
            context: format!("unit {reference:?}"),
        });
    }
    let offset = match space {
        TimeSpace::Global => 0.0,
        TimeSpace::Local { offset } => {
            if !offset.is_finite() || offset < 0.0 || offset != window.start {
                return Err(AttributionError::InvalidLocalOffset(reference.clone()));
            }
            offset
        }
    };
    let global = AcousticInterval {
        start: interval.start + offset,
        end: interval.end + offset,
    };
    if !valid_interval(global) {
        return Err(AttributionError::InvalidInterval {
            context: format!("global unit {reference:?}"),
        });
    }
    if global.start < window.start || global.end > window.end {
        return Err(AttributionError::OutsideSourceWindow(reference.clone()));
    }
    Ok(global)
}

fn normalize_support(
    support: &AcousticSupport,
    window: AcousticInterval,
    reference: &UnitRef,
) -> Result<AcousticSupport, AttributionError> {
    if support.provenance.vad_revision.is_empty()
        || (support.eligibility.permits_actor_evaluation()
            && (support.provenance.lexical_validation_revision.is_empty()
                || support.provenance.anchor_source_id.is_empty()))
        || matches!(&support.eligibility, SupportEligibility::Rejected { reason } if reason.is_empty())
    {
        return Err(AttributionError::InvalidSupportProvenance(
            reference.clone(),
        ));
    }
    let envelope = global_interval(
        support.uncertainty_envelope,
        support.coordinate_space,
        window,
        reference,
    )?;
    let mut regions: Vec<AcousticInterval> = Vec::new();
    for region in &support.regions {
        let global = global_interval(*region, support.coordinate_space, window, reference)?;
        if global.start < envelope.start
            || global.end > envelope.end
            || regions
                .last()
                .is_some_and(|previous| previous.end > global.start)
        {
            return Err(AttributionError::InvalidSupportRegions(reference.clone()));
        }
        regions.push(global);
    }
    Ok(AcousticSupport {
        uncertainty_envelope: envelope,
        regions,
        coordinate_space: TimeSpace::Global,
        provenance: support.provenance.clone(),
        eligibility: support.eligibility.clone(),
    })
}

fn grouping_extent(unit: &AttributedUnit) -> Option<AcousticInterval> {
    unit.acoustic_interval.or_else(|| {
        let support = unit.acoustic_support.as_ref()?;
        if unit.timing_granularity != Some(TimingGranularity::SpeechSupportedUnit) {
            return None;
        }
        Some(AcousticInterval {
            start: support.regions.first()?.start,
            end: support.regions.last()?.end,
        })
    })
}

fn attribution_envelope(unit: &AttributedUnit) -> Option<AcousticInterval> {
    unit.acoustic_interval.or_else(|| {
        unit.eligibility_support()
            .map(|evidence| evidence.support.uncertainty_envelope)
    })
}

fn shared_acoustic_support(
    previous: &AttributedUnit,
    current_interval: Option<AcousticInterval>,
    current_support: Option<&AcousticSupport>,
) -> bool {
    let previous_regions = previous.acoustic_interval.as_slice();
    let previous_regions = if previous_regions.is_empty() {
        previous
            .eligibility_support()
            .map_or(&[][..], |evidence| evidence.support.regions.as_slice())
    } else {
        previous_regions
    };
    let current_regions = current_interval.as_slice();
    let current_regions = if current_regions.is_empty() {
        current_support.map_or(&[][..], |support| support.regions.as_slice())
    } else {
        current_regions
    };
    previous_regions.iter().any(|previous| {
        current_regions
            .iter()
            .any(|current| previous.start < current.end && current.start < previous.end)
    })
}

fn stable_id(audio_id: &str, reference: &UnitRef) -> String {
    // Length-prefixed source identities avoid delimiter collisions without process-local hashes.
    format!(
        "unit:{}:{}:{}:{}:{}:{}:{}:{}",
        audio_id.len(),
        audio_id,
        reference.source.source_id.len(),
        reference.source.source_id,
        reference.source.chunk_index,
        reference.unit_index,
        reference.token_byte_range.start,
        reference.token_byte_range.end
    )
}

fn normalized_token(text: &str) -> String {
    text.trim_matches(|character: char| !character.is_alphanumeric())
        .to_lowercase()
}

fn attribution(
    interval: AcousticInterval,
    diarization: &Diarization,
) -> (
    AttributionStatus,
    Vec<String>,
    Vec<ActivityIntersection>,
    Vec<AcousticInterval>,
) {
    let activity: Vec<_> = diarization
        .turns
        .iter()
        .enumerate()
        .filter_map(|(index, turn)| {
            let clipped = AcousticInterval {
                start: interval.start.max(turn.start),
                end: interval.end.min(turn.end),
            };
            (clipped.start < clipped.end).then_some(ActivityIntersection {
                turn_index: index,
                interval: clipped,
            })
        })
        .collect();
    let speakers: Vec<_> = activity
        .iter()
        .map(|hit| diarization.turns[hit.turn_index].speaker.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut boundaries = vec![interval.start, interval.end];
    for hit in &activity {
        boundaries.extend([hit.interval.start, hit.interval.end]);
    }

    boundaries.sort_by(f64::total_cmp);
    boundaries.dedup();
    let mut gaps = Vec::new();
    let mut simultaneous = false;
    for pair in boundaries.windows(2) {
        let active: BTreeSet<_> = activity
            .iter()
            .filter(|hit| hit.interval.start <= pair[0] && hit.interval.end >= pair[1])
            .map(|hit| diarization.turns[hit.turn_index].speaker.as_str())
            .collect();
        if active.is_empty() {
            gaps.push(AcousticInterval {
                start: pair[0],
                end: pair[1],
            });
        }
        simultaneous |= active.len() > 1;
    }
    let status = if simultaneous {
        AttributionStatus::Simultaneous
    } else if !gaps.is_empty() {
        AttributionStatus::Missing
    } else if speakers.len() == 1 {
        AttributionStatus::Single
    } else {
        AttributionStatus::SequentialBoundary
    };
    (status, speakers, activity, gaps)
}

fn support_attribution(
    support: &AcousticSupport,
    diarization: &Diarization,
) -> (
    AttributionStatus,
    Vec<String>,
    Vec<ActivityIntersection>,
    Vec<AcousticInterval>,
) {
    let mut speakers = BTreeSet::new();
    let mut activity = Vec::new();
    let mut gaps = Vec::new();
    let mut simultaneous = false;
    for region in &support.regions {
        let (status, region_speakers, region_activity, region_gaps) =
            attribution(*region, diarization);
        simultaneous |= status == AttributionStatus::Simultaneous;
        speakers.extend(region_speakers);
        activity.extend(region_activity);
        gaps.extend(region_gaps);
    }
    if support.eligibility == SupportEligibility::ActorOnlyCompositeProposal {
        let (envelope_status, possible_speakers, _, _) =
            attribution(support.uncertainty_envelope, diarization);
        simultaneous |= envelope_status == AttributionStatus::Simultaneous;
        speakers.extend(possible_speakers);
    }
    let status = if simultaneous {
        AttributionStatus::Simultaneous
    } else if !gaps.is_empty() {
        AttributionStatus::Missing
    } else if speakers.len() == 1 {
        AttributionStatus::Single
    } else {
        AttributionStatus::SequentialBoundary
    };
    (status, speakers.into_iter().collect(), activity, gaps)
}

fn infer_ordered_actors(
    result: &mut AttributionAssembly<'_>,
    diarization: &Diarization,
) -> Result<(), AttributionError> {
    let policy = &result.actor_bracketing_policy;
    if policy.ordered_sources.is_empty() {
        return Ok(());
    }
    if policy.calibration_revision.is_empty() {
        return Err(AttributionError::InvalidActorBracketingPolicy);
    }
    let mut inferred = Vec::new();
    let mut seen_sources = BTreeSet::new();
    for ordered_source in &policy.ordered_sources {
        let source_ref = &ordered_source.reference;
        if !seen_sources.insert(source_ref) {
            return Err(AttributionError::InvalidActorBracketingPolicy);
        }
        let source = result
            .sources
            .iter()
            .find(|source| &source.reference == source_ref)
            .ok_or(AttributionError::InvalidActorBracketingPolicy)?;
        let indices: Vec<_> = result
            .units
            .iter()
            .enumerate()
            .filter(|(_, unit)| &unit.reference.source == source_ref)
            .map(|(index, _)| index)
            .collect();
        if indices.windows(2).any(|pair| {
            let left = &result.units[pair[0]].reference;
            let right = &result.units[pair[1]].reference;
            left.unit_index >= right.unit_index
                || left.token_byte_range.end > right.token_byte_range.start
        }) {
            return Err(AttributionError::InvalidOrderedSourceMapping(
                source_ref.clone(),
            ));
        }
        // Only original observed anchors participate; inferred words can never bootstrap others.
        let anchors: Vec<_> = indices
            .iter()
            .enumerate()
            .filter_map(|(position, index)| {
                let unit = &result.units[*index];
                if unit.status != AttributionStatus::Single {
                    return None;
                }
                let [speaker] = unit.speakers.as_slice() else {
                    return None;
                };
                let envelope = match unit.timing_granularity {
                    Some(TimingGranularity::VerifiedWord) => unit.acoustic_interval?,
                    Some(TimingGranularity::SpeechSupportedUnit) => {
                        let support = unit.eligibility_support()?.support;
                        if support.eligibility
                            != SupportEligibility::ValidatedAgainstMonotonicReference
                        {
                            return None;
                        }
                        support.uncertainty_envelope
                    }
                    _ => return None,
                };
                Some((position, *index, speaker.as_str(), envelope))
            })
            .collect();
        for (position, index) in indices.iter().enumerate() {
            let unit = &result.units[*index];
            if unit.status != AttributionStatus::Unaligned
                || unit.presence_status != PresenceStatus::UnverifiedRecognition
                || unit.kind != TextUnitKind::Lexical
            {
                continue;
            }
            let left = anchors.iter().rev().find(|anchor| anchor.0 < position);
            let right = anchors.iter().find(|anchor| anchor.0 > position);
            let speaker = match (left, right) {
                (Some(left), Some(right)) if left.2 == right.2 => left.2,
                (Some(anchor), None) | (None, Some(anchor)) => anchor.2,
                _ => continue,
            };
            let window = AcousticInterval {
                start: left.map_or(source.window.start, |anchor| {
                    if result.units[anchor.1].acoustic_interval.is_some() {
                        anchor.3.end
                    } else {
                        anchor.3.start
                    }
                }),
                end: right.map_or(source.window.end, |anchor| {
                    if result.units[anchor.1].acoustic_interval.is_some() {
                        anchor.3.start
                    } else {
                        anchor.3.end
                    }
                }),
            };
            if !valid_interval(window) {
                continue;
            }
            let (_, possible_speakers, _, _) = attribution(window, diarization);
            if possible_speakers.as_slice() != [speaker] {
                continue;
            }
            inferred.push((
                *index,
                OrderedAnchorConstraint {
                    speaker: speaker.to_owned(),
                    bracketing_unit_ids: left
                        .into_iter()
                        .chain(right)
                        .map(|anchor| result.units[anchor.1].id.clone())
                        .collect(),
                    uncertainty_window: window,
                    calibration_revision: policy.calibration_revision.clone(),
                },
            ));
        }
    }
    for (index, constraint) in inferred {
        result.units[index].actor_attribution =
            ActorAttribution::OrderedAnchorConstraint(constraint);
    }
    Ok(())
}

/// Assemble references, not export text. All supplied source units appear exactly once in
/// an utterance or an explicit exclusion. The caller must supply mappings for every token,
/// including punctuation and unmatched tokens. Coarse phrase timings are never word evidence.
///
/// Input order is canonical transcript order, including unresolved tokens. Only identical
/// verified acoustic intervals can prove a duplicate; approximate matches remain warnings.
/// Speech support requires separately certified lexical eligibility. Silence between support
/// regions is not speaker evidence, and neither regions nor envelopes are word boundaries.
/// ActorOnlyCompositeProposal instead preserves unverified presence and checks other actors
/// throughout the whole envelope. Shared support regions do not split same-actor groups;
/// configured pause splitting still uses observed support gaps, never estimated word bounds.
/// Other regular actors anywhere in the joined uncertainty envelope block same-actor grouping.
/// Duplicate warnings require intersecting independent acoustic support, not window overlap alone.
pub fn assemble<'a>(
    sources: &'a [AsrSource<'a>],
    aligned: &[AlignedTextUnit],
    diarization: &Diarization,
    provenance: Provenance,
    grouping: GroupingPolicy,
) -> Result<AttributionAssembly<'a>, AttributionError> {
    assemble_with_actor_constraints(
        sources,
        aligned,
        diarization,
        provenance,
        grouping,
        ActorBracketingPolicy::default(),
    )
}

/// Opt-in actor inference for literal ordered sources. Acoustic attribution and presence remain
/// unchanged; consumers may group by actor_attribution without presenting inferred word times.
/// Include this policy and its calibration revision in the parent's cache stage fingerprint.
pub fn assemble_with_actor_constraints<'a>(
    sources: &'a [AsrSource<'a>],
    aligned: &[AlignedTextUnit],
    diarization: &Diarization,
    provenance: Provenance,
    grouping: GroupingPolicy,
    actor_bracketing_policy: ActorBracketingPolicy,
) -> Result<AttributionAssembly<'a>, AttributionError> {
    if provenance.audio_id.is_empty()
        || provenance.alignment_revision.is_empty()
        || provenance.activity_revision.is_empty()
    {
        return Err(AttributionError::EmptyProvenance);
    }
    if grouping
        .calibrated_max_gap_seconds
        .is_some_and(|gap| !gap.is_finite() || gap < 0.0)
    {
        return Err(AttributionError::InvalidPauseBound);
    }
    let mut source_map = BTreeMap::new();
    for source in sources {
        if !valid_interval(source.window) {
            return Err(AttributionError::InvalidInterval {
                context: format!("source {:?}", source.reference),
            });
        }
        if source_map.insert(&source.reference, source).is_some() {
            return Err(AttributionError::DuplicateSource(source.reference.clone()));
        }
    }
    for (index, turn) in diarization.turns.iter().enumerate() {
        if !valid_interval(AcousticInterval {
            start: turn.start,
            end: turn.end,
        }) {
            return Err(AttributionError::InvalidInterval {
                context: format!("regular turn {index}"),
            });
        }
        if turn.speaker.is_empty() {
            return Err(AttributionError::EmptySpeaker { turn_index: index });
        }
    }
    let mut result = AttributionAssembly {
        provenance,
        sources,
        units: Vec::new(),
        utterances: Vec::new(),
        exclusions: Vec::new(),
        warnings: Vec::new(),
        actor_bracketing_policy,
    };
    let mut identities = BTreeSet::new();
    let mut tokens: Vec<String> = Vec::new();
    // Each source-pair map is strictly monotonic and one-to-one in original unit coordinates.
    let mut duplicate_maps: BTreeMap<(SourceRef, SourceRef), (usize, usize)> = BTreeMap::new();
    for input in aligned {
        let reference = &input.reference;
        if !identities.insert((reference.source.clone(), reference.unit_index)) {
            return Err(AttributionError::DuplicateUnit(reference.clone()));
        }
        let source = source_map
            .get(&reference.source)
            .ok_or_else(|| AttributionError::UnknownSource(reference.clone()))?;
        let text = source
            .hypothesis
            .text
            .get(reference.token_byte_range.clone())
            .filter(|text| !text.is_empty())
            .ok_or_else(|| AttributionError::InvalidTextRange(reference.clone()))?;
        let token = normalized_token(text);
        if input.kind == TextUnitKind::Formatting
            && (text.chars().any(char::is_alphanumeric)
                || input.timing.is_some()
                || input.acoustic_support.is_some()
                || !input.quality_rejections.is_empty())
        {
            return Err(AttributionError::InvalidFormattingUnit(reference.clone()));
        }
        if input.timing.is_some() && input.acoustic_support.is_some() {
            return Err(AttributionError::ConflictingTimingEvidence(
                reference.clone(),
            ));
        }
        let support = input
            .acoustic_support
            .as_ref()
            .map(|support| normalize_support(support, source.window, reference))
            .transpose()?;
        let eligible_support = support.as_ref().filter(|support| {
            support.eligibility.permits_actor_evaluation() && !support.regions.is_empty()
        });
        if input
            .quality_rejections
            .iter()
            .any(|reason| reason.trim().is_empty())
        {
            return Err(AttributionError::InvalidQualityRejection(reference.clone()));
        }
        if !input.quality_rejections.is_empty() {
            if eligible_support.is_some()
                || input
                    .timing
                    .is_some_and(|timing| timing.granularity == TimingGranularity::VerifiedWord)
            {
                return Err(AttributionError::ConflictingQualityEvidence(
                    reference.clone(),
                ));
            }
            result.warnings.push(Warning::AlignmentRejected {
                reference: reference.clone(),
                reasons: input.quality_rejections.clone(),
            });
        }
        if let Some(support) = &support {
            if support.regions.is_empty() {
                result
                    .warnings
                    .push(Warning::NoSpeechSupport(reference.clone()));
            }
            if !support.eligibility.permits_actor_evaluation() {
                result.warnings.push(Warning::IneligibleSpeechSupport {
                    reference: reference.clone(),
                    eligibility: support.eligibility.clone(),
                });
            }
        }
        let interval = match input.timing {
            None => {
                if support.is_none() && input.kind == TextUnitKind::Lexical {
                    result.warnings.push(Warning::Untimed(reference.clone()));
                }
                None
            }
            Some(timing) => {
                // Do not clamp inaccurate alignment to a plausible-looking source boundary.
                let global =
                    global_interval(timing.interval, timing.space, source.window, reference)?;
                match timing.granularity {
                    TimingGranularity::VerifiedWord => Some(global),
                    TimingGranularity::CoarsePhrase => {
                        result
                            .warnings
                            .push(Warning::CoarseTiming(reference.clone()));
                        None
                    }
                    TimingGranularity::SpeechSupportedUnit => {
                        return Err(AttributionError::SupportRequiresRegions(reference.clone()));
                    }
                }
            }
        };
        let mut duplicate = None;
        for (index, prior) in result.units.iter().enumerate() {
            if (interval.is_none() || prior.acoustic_interval.is_none())
                && prior.reference.source.source_id == reference.source.source_id
                && prior.reference.source.chunk_index != reference.source.chunk_index
                && !token.is_empty()
                && tokens[index] == token
            {
                let previous_window = source_map[&prior.reference.source].window;
                if previous_window.start < source.window.end
                    && source.window.start < previous_window.end
                    && shared_acoustic_support(prior, interval, eligible_support)
                {
                    result.warnings.push(Warning::DuplicationCandidate {
                        retained: prior.reference.clone(),
                        candidate: reference.clone(),
                    });
                }
            }
        }
        if let Some(current) = interval {
            for (index, prior) in result.units.iter().enumerate() {
                if prior.reference.source.source_id != reference.source.source_id
                    || prior.reference.source.chunk_index == reference.source.chunk_index
                    || token.is_empty()
                    || tokens[index] != token
                {
                    continue;
                }
                let Some(previous) = prior.acoustic_interval else {
                    continue;
                };
                if previous.start >= current.end || current.start >= previous.end {
                    continue;
                }
                let key = (prior.reference.source.clone(), reference.source.clone());
                let monotonic = duplicate_maps.get(&key).is_none_or(|(old, new)| {
                    prior.reference.unit_index > *old && reference.unit_index > *new
                });
                if previous == current && monotonic {
                    duplicate_maps.insert(key, (prior.reference.unit_index, reference.unit_index));
                    duplicate = Some(Exclusion {
                        excluded: reference.clone(),
                        retained: prior.reference.clone(),
                        same_acoustic_interval: current,
                    });
                    break;
                }
                result.warnings.push(Warning::DuplicationCandidate {
                    retained: prior.reference.clone(),
                    candidate: reference.clone(),
                });
            }
        }
        if let Some(exclusion) = duplicate {
            result.exclusions.push(exclusion);
            continue;
        }
        let (status, speakers, activity, coverage_gaps) = interval
            .map(|span| attribution(span, diarization))
            .or_else(|| eligible_support.map(|support| support_attribution(support, diarization)))
            .unwrap_or((
                AttributionStatus::Unaligned,
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ));
        let actor_attribution = if status == AttributionStatus::Single {
            match (interval, eligible_support) {
                (Some(_), _) => ActorAttribution::VerifiedWord {
                    speaker: speakers[0].clone(),
                },
                (_, Some(_)) => ActorAttribution::SpeechSupportedUnit {
                    speaker: speakers[0].clone(),
                },
                _ => ActorAttribution::Unresolved,
            }
        } else {
            ActorAttribution::Unresolved
        };
        let presence_status = if interval.is_some() {
            PresenceStatus::VerifiedWord
        } else if eligible_support.is_some_and(|support| {
            support.eligibility != SupportEligibility::ActorOnlyCompositeProposal
        }) {
            PresenceStatus::LexicallySupported
        } else if !input.quality_rejections.is_empty()
            || support.as_ref().is_some_and(|support| {
                matches!(support.eligibility, SupportEligibility::Rejected { .. })
            })
        {
            PresenceStatus::RejectedByAlignment
        } else {
            PresenceStatus::UnverifiedRecognition
        };
        result.units.push(AttributedUnit {
            id: stable_id(&result.provenance.audio_id, reference),
            reference: reference.clone(),
            acoustic_interval: interval,
            timing_granularity: if interval.is_some() {
                Some(TimingGranularity::VerifiedWord)
            } else {
                eligible_support.map(|_| TimingGranularity::SpeechSupportedUnit)
            },
            acoustic_support: support,
            status,
            speakers,
            activity,
            coverage_gaps,
            actor_attribution,
            presence_status,
            kind: input.kind,
        });
        tokens.push(token);
    }
    infer_ordered_actors(&mut result, diarization)?;
    let mut previous_lexical: Option<usize> = None;
    for (index, unit) in result.units.iter().enumerate() {
        if unit.kind == TextUnitKind::Formatting {
            if let Some(group) = result.utterances.last_mut() {
                group.unit_ids.push(unit.id.clone());
            } else {
                result.utterances.push(Utterance {
                    id: format!("utterance:{}", unit.id),
                    status: AttributionStatus::Unaligned,
                    speakers: Vec::new(),
                    unit_ids: vec![unit.id.clone()],
                    timing_granularity: None,
                });
            }
            continue;
        }
        if previous_lexical.is_none()
            && let Some(group) = result.utterances.last_mut()
        {
            group.status = unit.status;
            group.speakers = unit.speakers.clone();
            group.timing_granularity = unit.timing_granularity;
            group.unit_ids.push(unit.id.clone());
            previous_lexical = Some(index);
            continue;
        }
        let gap_allows_grouping = previous_lexical.is_some_and(|previous_index| {
            let previous_unit = &result.units[previous_index];
            if unit.status == AttributionStatus::Single {
                let (Some(previous), Some(current)) = (
                    attribution_envelope(previous_unit),
                    attribution_envelope(unit),
                ) else {
                    return false;
                };
                let start = previous.start.min(current.start);
                let end = previous.end.max(current.end);
                if diarization.turns.iter().any(|turn| {
                    !unit.speakers.contains(&turn.speaker) && turn.start < end && start < turn.end
                }) {
                    return false;
                }
            }
            match (grouping_extent(previous_unit), grouping_extent(unit)) {
                (Some(previous), Some(current)) => {
                    // Support regions can overlap because they are not exclusive word intervals.
                    (previous.end <= current.start
                        || (previous_unit.timing_granularity
                            == Some(TimingGranularity::SpeechSupportedUnit)
                            && unit.timing_granularity
                                == Some(TimingGranularity::SpeechSupportedUnit)))
                        && grouping
                            .calibrated_max_gap_seconds
                            .is_none_or(|bound| current.start - previous.end <= bound)
                }
                _ => false,
            }
        });
        if let Some(group) = result.utterances.last_mut()
            && gap_allows_grouping
            && group.status == unit.status
            && group.speakers == unit.speakers
            && group.timing_granularity == unit.timing_granularity
        {
            group.unit_ids.push(unit.id.clone());
        } else {
            result.utterances.push(Utterance {
                id: format!("utterance:{}", unit.id),
                status: unit.status,
                speakers: unit.speakers.clone(),
                unit_ids: vec![unit.id.clone()],
                timing_granularity: unit.timing_granularity,
            });
        }
        previous_lexical = Some(index);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::Turn;

    mod actual_pilot {
        use super::*;
        use anyhow::{Context, Result, ensure};
        use serde::de::DeserializeOwned;
        use std::path::{Path, PathBuf};

        #[derive(Debug, Deserialize, PartialEq)]
        struct PilotWindow {
            local_start: f64,
            duration: f64,
            global_offset: f64,
        }

        #[derive(Deserialize)]
        struct InputSource {
            source_id: String,
            source_content_sha256: String,
            text: String,
        }

        #[derive(Deserialize)]
        struct InputCase {
            name: String,
            language: String,
            audio: PathBuf,
            audio_sha256: String,
            window: PilotWindow,
            sources: Vec<InputSource>,
            speech_support: Vec<AcousticInterval>,
            tdt_provenance: String,
        }

        #[derive(Deserialize)]
        struct Segment {
            kind: String,
            text: String,
            char_range: [usize; 2],
            byte_range: [usize; 2],
        }

        #[derive(Deserialize)]
        struct PilotUnit {
            text: String,
            source_id: String,
            source_content_sha256: String,
            char_range: [usize; 2],
            byte_range: [usize; 2],
            word_start: Option<f64>,
            word_end: Option<f64>,
            support_regions: Vec<AcousticInterval>,
            actor: Option<String>,
            timestamp_precision: Option<String>,
            reasons: Vec<String>,
            raw_post_envelope: Option<AcousticInterval>,
            tdt_emission_anchors: Option<Vec<f64>>,
        }

        #[derive(Deserialize)]
        struct Evaluation {
            variant: String,
            units: Vec<PilotUnit>,
        }

        #[derive(Deserialize)]
        struct MetricSource {
            source_id: String,
            source_content_sha256: String,
            original_utf8_text: String,
            original_segments: Vec<Segment>,
            evaluations: Vec<Evaluation>,
        }

        #[derive(Deserialize)]
        struct MetricCase {
            name: String,
            language: String,
            audio_sha256: String,
            window: PilotWindow,
            actor_region_provenance: String,
            sources: Vec<MetricSource>,
        }

        #[derive(Deserialize)]
        struct CompositeProposal {
            backend: String,
            support_regions: Vec<AcousticInterval>,
            uncertainty_envelope: [f64; 2],
        }

        #[derive(Deserialize)]
        struct CompositeUnit {
            index: usize,
            byte_range: [usize; 2],
            support_regions: Vec<AcousticInterval>,
            uncertainty_envelope: [f64; 2],
            evidence_sources: Vec<String>,
            evidence_candidates: Vec<CompositeProposal>,
            word_start: Option<f64>,
            word_end: Option<f64>,
            presence_status: String,
            quality_rejections: Vec<String>,
            // Deliberately do not deserialize native_actor or any gold labels.
        }

        #[derive(Deserialize)]
        struct CompositeSource {
            source_id: String,
            source_content_sha256: String,
            units: Vec<CompositeUnit>,
        }

        #[derive(Deserialize)]
        struct CompositeCase {
            schema_version: u32,
            audio_sha256: String,
            policy: String,
            window: PilotWindow,
            word_timing_certified: bool,
            sources: Vec<CompositeSource>,
        }

        #[derive(Deserialize)]
        struct WorkerRequestSource {
            source_id: String,
            source_text_sha256: String,
            text: String,
        }

        #[derive(Deserialize)]
        struct WorkerRequestAudio {
            #[serde(flatten)]
            identity: WorkerAudio,
            path: PathBuf,
        }

        #[derive(Deserialize)]
        struct WorkerRequestTdt {
            path: PathBuf,
            sha256: String,
            source_text: String,
        }

        #[derive(Deserialize)]
        struct WorkerRequest {
            schema_version: u32,
            audio: WorkerRequestAudio,
            sources: Vec<WorkerRequestSource>,
            tdt: WorkerRequestTdt,
        }

        #[test]
        #[ignore = "requires SHUM_ATTRIBUTION_PILOT_DIR with actual standalone German worker artifacts"]
        fn actual_standalone_common_review_scope_association() -> Result<()> {
            standalone_common_review_scope_association(false)
        }

        #[test]
        #[ignore = "requires SHUM_ATTRIBUTION_PILOT_DIR with same-factory XLSR worker artifacts"]
        fn actual_xlsr_common_review_scope_association() -> Result<()> {
            standalone_common_review_scope_association(true)
        }

        fn standalone_common_review_scope_association(xlsr: bool) -> Result<()> {
            let directory = PathBuf::from(
                std::env::var("SHUM_ATTRIBUTION_PILOT_DIR")
                    .context("SHUM_ATTRIBUTION_PILOT_DIR is required; no skip fallback")?,
            )
            .canonicalize()?;
            let worker_directory = directory.join(if xlsr {
                "standalone-alignment/xlsr-worker"
            } else {
                "standalone-alignment"
            });
            let request_path = worker_directory.join("request.json");
            let result_path = worker_directory.join(if xlsr {
                "result.json"
            } else {
                "cli-result.json"
            });
            let request: WorkerRequest = serde_json::from_slice(&std::fs::read(&request_path)?)?;
            let output: WorkerAlignmentOutput =
                serde_json::from_slice(&std::fs::read(&result_path)?)?;
            ensure!(
                file_hash(&request.audio.path)? == request.audio.identity.sha256,
                "original audio SHA-256 changed"
            );
            let originals: InputCase =
                german_case(&directory.join("actual-hypothesis-inputs.json"))?;
            for original in &originals.sources {
                let submitted = request
                    .sources
                    .iter()
                    .find(|source| source.source_id == original.source_id)
                    .context("original alternative absent from request")?;
                ensure!(
                    submitted.text == original.text
                        && submitted.source_text_sha256 == original.source_content_sha256,
                    "canonical source identity changed"
                );
            }
            let hypotheses: Vec<_> = request
                .sources
                .iter()
                .map(|source| hypothesis(&source.text))
                .collect();
            let window = AcousticInterval {
                start: request.audio.identity.global_window[0],
                end: request.audio.identity.global_window[1],
            };
            let sources: Vec<_> = request
                .sources
                .iter()
                .zip(&hypotheses)
                .map(|(source, hypothesis)| AsrSource {
                    reference: SourceRef {
                        source_id: source.source_id.clone(),
                        chunk_index: 0,
                    },
                    hypothesis,
                    window,
                })
                .collect();
            let expected = WorkerExpectedIdentity {
                audio_sha256: request.audio.identity.sha256.clone(),
                tdt_source_text_sha256: text_sha256(&request.tdt.source_text),
                output_revision: format!(
                    "result:{}:request:{}",
                    file_hash(&result_path)?,
                    file_hash(&request_path)?
                ),
            };
            let mappings = convert_worker_alignment(&output, &sources, &expected)?;
            let native_path = directory.join("de/native.turns.json");
            let native: Diarization = serde_json::from_slice(&std::fs::read(&native_path)?)?;
            let native_revision = file_hash(&native_path)?;
            let mut streams = Vec::new();
            for mapping in &mappings {
                if !originals
                    .sources
                    .iter()
                    .any(|source| source.source_id == mapping.source.source_id)
                {
                    continue;
                }
                let source = sources
                    .iter()
                    .find(|source| source.reference == mapping.source)
                    .context("unknown source")?;
                streams.push(assemble(
                    std::slice::from_ref(source),
                    &mapping.units,
                    &native,
                    Provenance {
                        audio_id: expected.audio_sha256.clone(),
                        alignment_revision: expected.output_revision.clone(),
                        activity_revision: native_revision.clone(),
                    },
                    GroupingPolicy::default(),
                )?);
            }
            ensure!(
                streams.len() == originals.sources.len() && streams.len() == 2,
                "expected independent original alternatives only"
            );
            let scopes = assemble_review_scopes_with_activity(&streams, &native)?;
            if xlsr {
                ensure!(
                    scopes.integration_state == ReviewIntegrationState::Ready
                        && scopes.scopes.len() == 2
                        && scopes
                            .scopes
                            .iter()
                            .all(|scope| scope.status == ReviewScopeStatus::CommonSupported
                                && scope.alternatives.len() == 2),
                    "new saved worker output does not establish two common scopes"
                );
            }
            let resumed = assemble_review_scopes_with_activity(&streams, &native)?;
            let complete_actor2 = scopes.scopes.iter().any(|scope| {
                scope.status == ReviewScopeStatus::CommonSupported
                    && scope.alternatives.len() == 2
                    && scope
                        .activity_island
                        .as_ref()
                        .is_some_and(|island| island.speakers == ["speaker_2"])
            });
            ensure!(
                complete_actor2,
                "complete independently supported actor-2 cohort lacks a common island scope"
            );
            ensure!(
                scopes
                    .scopes
                    .iter()
                    .map(|scope| &scope.id)
                    .collect::<Vec<_>>()
                    == resumed
                        .scopes
                        .iter()
                        .map(|scope| &scope.id)
                        .collect::<Vec<_>>(),
                "unstable resumed scope IDs"
            );
            let mut source_reports = Vec::new();
            for source in sources.iter().filter(|source| {
                originals
                    .sources
                    .iter()
                    .any(|original| original.source_id == source.reference.source_id)
            }) {
                let mut text = String::new();
                let mut unit_ids = Vec::new();
                let mut lexical = 0;
                let mut unresolved = 0;
                let mut associated_lexical = 0;
                for scope in &scopes.scopes {
                    let projection = scope.protected_projection()?;
                    let value = serde_json::to_value(&projection)?;
                    ensure!(
                        value.as_object().context("projection not an object")?.len() == 2,
                        "unexpected protected scope fields"
                    );
                    for alternative in &projection.alternatives {
                        if alternative.source_ref == &source.reference {
                            text.push_str(alternative.text);
                        }
                    }
                    for alternative in &scope.alternatives {
                        if alternative.source.reference != source.reference {
                            continue;
                        }
                        for unit in &alternative.units {
                            unit_ids.push(&unit.id);
                            if unit.kind == TextUnitKind::Lexical {
                                lexical += 1;
                                if scope.status == ReviewScopeStatus::LocalUnresolved {
                                    unresolved += 1;
                                }
                                if scope.status == ReviewScopeStatus::CommonSupported {
                                    associated_lexical += 1;
                                }
                            }
                        }
                    }
                }
                let stream = streams
                    .iter()
                    .find(|stream| stream.sources[0].reference == source.reference)
                    .context("source stream missing")?;
                ensure!(
                    text == source.hypothesis.text
                        && unit_ids == stream.units.iter().map(|unit| &unit.id).collect::<Vec<_>>(),
                    "review scopes changed canonical text/formatting/source order"
                );
                ensure!(
                    lexical
                        == stream
                            .units
                            .iter()
                            .filter(|unit| unit.kind == TextUnitKind::Lexical)
                            .count(),
                    "review scope lexical conservation failed"
                );
                source_reports.push(serde_json::json!({
                    "source_ref": source.reference, "source_text_sha256": text_sha256(&source.hypothesis.text),
                    "lexical_retained": lexical, "all_units_retained": unit_ids.len(),
                    "local_unresolved_lexical": unresolved, "common_associated_lexical": associated_lexical,
                    "exact_text_and_formatting_reconstruction": true, "source_order_preserved": true,
                }));
            }
            let report_path = worker_directory.join("core-common-review-scopes-report.json");
            std::fs::write(
                &report_path,
                serde_json::to_vec_pretty(&serde_json::json!({
                    "schema_version": 1, "scope": "actual standalone worker alternatives; no injected controls concatenated",
                    "integration_state": scopes.integration_state,
                    "association_policy": "exact_regular_activity_island",
                    "complete_actor2_cohort_associated": complete_actor2,
                    "common_supported_scopes": scopes.scopes.iter().filter(|scope| scope.status == ReviewScopeStatus::CommonSupported).count(),
                    "source_only_supported_scopes": scopes.scopes.iter().filter(|scope| scope.status == ReviewScopeStatus::SourceSupported).count(),
                    "local_unresolved_scopes": scopes.scopes.iter().filter(|scope| scope.status == ReviewScopeStatus::LocalUnresolved).count(),
                    "excluded_units": scopes.exclusions.len(), "integration_limitations": scopes.limitations,
                    "sources": source_reports,
                    "scopes": scopes.scopes.iter().map(|scope| serde_json::json!({
                        "scope_id": scope.id, "status": scope.status,
                        "association_evidence": scope.association_evidence,
                        "activity_island": scope.activity_island,
                        "alternatives": scope.alternatives.iter().map(|alternative| serde_json::json!({
                            "source_ref": alternative.source.reference,
                            "unit_ids": alternative.units.iter().map(|unit| &unit.id).collect::<Vec<_>>(),
                            "unit_refs": alternative.units.iter().map(|unit| &unit.reference).collect::<Vec<_>>(),
                        })).collect::<Vec<_>>(),
                    })).collect::<Vec<_>>(),
                    "limitations": [
                        "Common acoustic support does not prove matching words or verified word presence.",
                        "Non-contiguous or incompletely associated source runs remain separate with explicit limitations.",
                        "Runs split at exact activity-island changes; unresolved source gaps are never crossed.",
                        "Shared activity-island membership does not assert cross-source word correspondence.",
                        "Unsupported words are never assigned an actor from another source or neighboring words.",
                        "Protected review projections and rewrite links contain no rewrite word timing."
                    ],
                }))?,
            )?;
            eprintln!(
                "private actual common-review report: {}",
                report_path.display()
            );
            Ok(())
        }

        #[test]
        #[ignore = "requires SHUM_ATTRIBUTION_PILOT_DIR with standalone schema-one CLI worker artifacts"]
        fn actual_standalone_worker_bridge_native_attribution() -> Result<()> {
            standalone_worker_bridge_native_attribution(false)
        }

        #[test]
        #[ignore = "requires SHUM_ATTRIBUTION_PILOT_DIR with same-factory XLSR worker artifacts"]
        fn actual_xlsr_worker_bridge_native_attribution() -> Result<()> {
            standalone_worker_bridge_native_attribution(true)
        }

        fn standalone_worker_bridge_native_attribution(xlsr: bool) -> Result<()> {
            let directory = PathBuf::from(
                std::env::var("SHUM_ATTRIBUTION_PILOT_DIR")
                    .context("SHUM_ATTRIBUTION_PILOT_DIR is required; no skip fallback")?,
            )
            .canonicalize()?;
            let worker_directory = directory.join(if xlsr {
                "standalone-alignment/xlsr-worker"
            } else {
                "standalone-alignment"
            });
            let request_path = worker_directory.join("request.json");
            let result_path = worker_directory.join(if xlsr {
                "result.json"
            } else {
                "cli-result.json"
            });
            let request: WorkerRequest = serde_json::from_slice(&std::fs::read(&request_path)?)?;
            let output: WorkerAlignmentOutput =
                serde_json::from_slice(&std::fs::read(&result_path)?)?;
            ensure!(
                request.schema_version == 1,
                "unsupported worker request schema"
            );
            ensure!(
                request.audio.path.canonicalize()?
                    == directory.join("de/sequential.wav").canonicalize()?,
                "unexpected worker audio"
            );
            ensure!(
                file_hash(&request.audio.path)? == request.audio.identity.sha256,
                "audio content changed"
            );
            ensure!(
                request.tdt.path.canonicalize()?
                    == directory
                        .join("standalone-alignment")
                        .join("saved-tdt.alignment.json")
                        .canonicalize()?
                    && file_hash(&request.tdt.path)? == request.tdt.sha256,
                "saved TDT provenance changed"
            );
            ensure!(
                output.audio.local_window == request.audio.identity.local_window
                    && output.audio.global_offset == request.audio.identity.global_offset
                    && output.audio.global_window == request.audio.identity.global_window,
                "worker changed requested window"
            );
            let actual_inputs: InputCase =
                german_case(&directory.join("actual-hypothesis-inputs.json"))?;
            for original in &actual_inputs.sources {
                let submitted = request
                    .sources
                    .iter()
                    .find(|source| source.source_id == original.source_id)
                    .context("original actual-ASR source absent")?;
                ensure!(
                    submitted.text == original.text
                        && submitted.source_text_sha256 == original.source_content_sha256,
                    "worker request changed original ASR hypothesis"
                );
            }
            let hypotheses: Vec<_> = request
                .sources
                .iter()
                .map(|source| hypothesis(&source.text))
                .collect();
            let window = AcousticInterval {
                start: request.audio.identity.global_window[0],
                end: request.audio.identity.global_window[1],
            };
            let sources: Vec<_> = request
                .sources
                .iter()
                .zip(&hypotheses)
                .map(|(source, hypothesis)| AsrSource {
                    reference: SourceRef {
                        source_id: source.source_id.clone(),
                        chunk_index: 0,
                    },
                    hypothesis,
                    window,
                })
                .collect();
            for source in &request.sources {
                ensure!(
                    text_sha256(&source.text) == source.source_text_sha256,
                    "request source hash changed"
                );
            }
            let expected = WorkerExpectedIdentity {
                audio_sha256: request.audio.identity.sha256.clone(),
                tdt_source_text_sha256: text_sha256(&request.tdt.source_text),
                output_revision: format!(
                    "result:{}:request:{}",
                    file_hash(&result_path)?,
                    file_hash(&request_path)?
                ),
            };
            let mapped = convert_worker_alignment(&output, &sources, &expected)?;
            let native_path = directory.join("de/native.turns.json");
            let native: Diarization = serde_json::from_slice(&std::fs::read(&native_path)?)?;
            ensure!(
                !native.turns.is_empty(),
                "actual regular Native turns required"
            );
            let native_revision = file_hash(&native_path)?;
            let mut reports = Vec::new();
            let mut caches = Vec::new();
            for mapping in &mapped {
                let source = sources
                    .iter()
                    .find(|source| source.reference == mapping.source)
                    .context("unknown converted source")?;
                let wire = output
                    .sources
                    .iter()
                    .find(|source| source.source_id == mapping.source.source_id)
                    .context("missing original worker source")?;
                // One source per assembly: alternatives and injected controls are never joined as speech.
                let scope = [AsrSource {
                    reference: source.reference.clone(),
                    hypothesis: source.hypothesis,
                    window: source.window,
                }];
                let assembled = assemble(
                    &scope,
                    &mapping.units,
                    &native,
                    Provenance {
                        audio_id: expected.audio_sha256.clone(),
                        alignment_revision: expected.output_revision.clone(),
                        activity_revision: native_revision.clone(),
                    },
                    GroupingPolicy::default(),
                )?;
                ensure!(
                    assembled.exclusions.is_empty()
                        && assembled.units.len() == wire.format_refs.len()
                        && assembled.actor_bracketing_policy.ordered_sources.is_empty(),
                    "lost units or enabled bracketing"
                );
                let reconstruction = assembled
                    .units
                    .iter()
                    .map(|unit| {
                        source
                            .hypothesis
                            .text
                            .get(unit.reference.token_byte_range.clone())
                    })
                    .collect::<Option<Vec<_>>>()
                    .context("invalid retained UTF-8")?
                    .concat();
                ensure!(
                    reconstruction == source.hypothesis.text,
                    "worker bridge changed original source text/formatting"
                );
                ensure!(
                    assembled
                        .units
                        .iter()
                        .all(|unit| unit.acoustic_interval.is_none()
                            && !matches!(
                                unit.presence_status,
                                PresenceStatus::VerifiedWord | PresenceStatus::LexicallySupported
                            )),
                    "worker bridge certified word timing/presence"
                );
                let lexical: Vec<_> = assembled
                    .units
                    .iter()
                    .filter(|unit| unit.kind == TextUnitKind::Lexical)
                    .collect();
                if xlsr
                    && actual_inputs
                        .sources
                        .iter()
                        .any(|original| original.source_id == mapping.source.source_id)
                {
                    ensure!(
                        assembled.utterances.len() == 2
                            && lexical
                                .iter()
                                .all(|unit| unit.actor_attribution.speaker().is_some()),
                        "new original alternative remains fragmented or unresolved"
                    );
                }
                ensure!(
                    lexical.len() == wire.units.len(),
                    "canonical lexical retention failed"
                );
                let mut actor_counts: BTreeMap<&str, usize> = BTreeMap::new();
                for unit in &lexical {
                    if let Some(actor) = unit.actor_attribution.speaker() {
                        *actor_counts.entry(actor).or_default() += 1;
                    }
                }
                let by_id: BTreeMap<_, _> = assembled
                    .units
                    .iter()
                    .map(|unit| (&unit.id, unit))
                    .collect();
                let utterance_order: Vec<_> = assembled
                    .utterances
                    .iter()
                    .flat_map(|utterance| &utterance.unit_ids)
                    .collect();
                ensure!(
                    utterance_order
                        == assembled
                            .units
                            .iter()
                            .map(|unit| &unit.id)
                            .collect::<Vec<_>>(),
                    "utterance source order changed"
                );
                let cache = assembled.persisted();
                cache.validate_sources(&scope)?;
                let changed = hypothesis(&format!("{}!", source.hypothesis.text));
                let mutated = [AsrSource {
                    reference: source.reference.clone(),
                    hypothesis: &changed,
                    window: source.window,
                }];
                ensure!(
                    cache.validate_sources(&mutated).is_err(),
                    "worker cache accepted mutated source"
                );
                let rejected: Vec<_> = lexical.iter().zip(&wire.units)
                    .filter(|(_, wire)| wire.timestamp_precision == "unresolved")
                    .map(|(unit, wire)| {
                        ensure!(unit.acoustic_support.is_none() && unit.actor_attribution.speaker().is_none(),
                            "unmatched lexical unit acquired support/actor");
                        Ok(serde_json::json!({ "reference": unit.reference, "reasons": wire.quality_rejections }))
                    }).collect::<Result<_>>()?;
                reports.push(serde_json::json!({
                    "source_id": mapping.source.source_id,
                    "is_original_alternative": actual_inputs.sources.iter().any(|source| source.source_id == mapping.source.source_id),
                    "lexical_input": wire.units.len(), "lexical_retained": lexical.len(),
                    "all_format_segments_retained": assembled.units.len(),
                    "worker_eligible": wire.units.iter().filter(|unit| unit.timestamp_precision == "speech_supported_unit").count(),
                    "native_actor_counts": actor_counts, "native_supported": actor_counts.values().sum::<usize>(),
                    "unresolved_lexical": lexical.iter().filter(|unit| unit.actor_attribution.speaker().is_none()).count(),
                    "utterance_count": assembled.utterances.len(),
                    "unresolved_utterance_count": assembled.utterances.iter().filter(|utterance| utterance.status != AttributionStatus::Single).count(),
                    "utterances": assembled.utterances,
                    "actor_assignments": lexical.iter().map(|unit| serde_json::json!({
                        "reference": unit.reference, "actor_attribution": unit.actor_attribution,
                        "presence_status": unit.presence_status, "word_start": null, "word_end": null,
                    })).collect::<Vec<_>>(),
                    "quality_rejections": rejected,
                    "utterance_source_ref_counts": assembled.utterances.iter().map(|utterance|
                        utterance.unit_ids.iter().filter(|id| by_id.contains_key(id)).count()).collect::<Vec<_>>(),
                }));
                caches.push(cache);
            }
            let cache_path = worker_directory.join("core-reference-cache.json");
            std::fs::write(&cache_path, serde_json::to_vec_pretty(&caches)?)?;
            let reloaded: Vec<PersistedAttribution> =
                serde_json::from_slice(&std::fs::read(&cache_path)?)?;
            ensure!(
                reloaded == caches,
                "worker reference cache round-trip changed"
            );
            for cache in &reloaded {
                let source_ref = cache.source_refs.first().context("cache lost source")?;
                let source = sources
                    .iter()
                    .find(|source| &source.reference == source_ref)
                    .context("cache source unknown")?;
                cache.validate_sources(&[AsrSource {
                    reference: source.reference.clone(),
                    hypothesis: source.hypothesis,
                    window: source.window,
                }])?;
            }
            let report_path = worker_directory.join("core-native-attribution-report.json");
            std::fs::write(
                &report_path,
                serde_json::to_vec_pretty(&serde_json::json!({
                    "schema_version": 1, "scope": "actual schema-one standalone worker artifacts, not old composite pilot",
                    "audio_sha256": expected.audio_sha256, "worker_output_revision": expected.output_revision,
                    "native_activity_sha256": native_revision, "cache_sha256": file_hash(&cache_path)?,
                    "actor_bracketing_enabled": false, "word_timing_certified": false,
                    "sources_assembled_independently": true, "sources": reports,
                    "limitations": ["Wire-contract validation is not acoustic or lexical accuracy certification.",
                        "XLSR intervals omit the greedy token stream and all-optimal LCS proof; the bridge cannot independently re-prove lexical identity.",
                        "Actors are recomputed from regular Native turns; no serialized Python actor or gold label is used.",
                        "Unmatched words remain local unresolved units with their original text references.",
                        "No ASR recognition, model load, Native call, or app activation occurs in this test."],
                }))?,
            )?;
            eprintln!(
                "private standalone worker core report: {}",
                report_path.display()
            );
            Ok(())
        }

        fn normalized_union(regions: &[AcousticInterval]) -> Result<Vec<AcousticInterval>> {
            Ok(union_support_regions(regions)?)
        }

        fn format_mapping(
            source: &SourceRef,
            index: usize,
            range: Range<usize>,
            text: &str,
        ) -> Result<AlignedTextUnit> {
            let formatting = text
                .get(range.clone())
                .context("invalid formatting UTF-8 span")?;
            ensure!(
                !formatting.is_empty() && !formatting.chars().any(char::is_alphanumeric),
                "lexical text was omitted as formatting"
            );
            Ok(AlignedTextUnit {
                reference: UnitRef {
                    source: source.clone(),
                    unit_index: index,
                    token_byte_range: range,
                },
                timing: None,
                acoustic_support: None,
                quality_rejections: Vec::new(),
                kind: TextUnitKind::Formatting,
            })
        }

        #[test]
        #[ignore = "requires SHUM_ATTRIBUTION_PILOT_DIR with external composite German proposals"]
        fn actual_composite_german_two_actor_demo() -> Result<()> {
            let directory = PathBuf::from(
                std::env::var("SHUM_ATTRIBUTION_PILOT_DIR")
                    .context("SHUM_ATTRIBUTION_PILOT_DIR is required; no skip fallback")?,
            )
            .canonicalize()?;
            let composite_path = directory.join("composite-de-units.json");
            let inputs_path = directory.join("actual-hypothesis-inputs.json");
            let native_path = directory.join("de/native.turns.json");
            let composite: CompositeCase =
                serde_json::from_slice(&std::fs::read(&composite_path)?)?;
            let input: InputCase = german_case(&inputs_path)?;
            ensure!(
                composite.schema_version == 1
                    && !composite.word_timing_certified
                    && !composite.policy.is_empty(),
                "unsupported/certified composite schema"
            );
            ensure!(
                composite.window == input.window
                    && input.window.local_start == 0.0
                    && input.window.global_offset == 0.0,
                "unsupported source coordinates"
            );
            ensure!(
                input.audio.canonicalize()?
                    == directory.join("de/sequential.wav").canonicalize()?,
                "unexpected audio identity"
            );
            ensure!(
                composite.audio_sha256 == input.audio_sha256
                    && file_hash(&input.audio)? == input.audio_sha256,
                "audio SHA-256 mismatch"
            );
            let input_ids: BTreeSet<_> = input
                .sources
                .iter()
                .map(|source| &source.source_id)
                .collect();
            let proposal_ids: BTreeSet<_> = composite
                .sources
                .iter()
                .map(|source| &source.source_id)
                .collect();
            ensure!(
                input_ids == proposal_ids
                    && input_ids.len() == input.sources.len()
                    && proposal_ids.len() == composite.sources.len()
                    && proposal_ids.len() == 2,
                "source alternatives must stay distinct and complete"
            );
            let native: Diarization = serde_json::from_slice(&std::fs::read(&native_path)?)?;
            ensure!(!native.turns.is_empty(), "regular Native turns missing");
            let native_revision = file_hash(&native_path)?;
            let alignment_revision = format!(
                "composite:{}:inputs:{}",
                file_hash(&composite_path)?,
                file_hash(&inputs_path)?
            );
            let mut reports = Vec::new();
            let mut caches = Vec::new();
            let mut expected_demonstration = true;
            for proposal in &composite.sources {
                let actual = input
                    .sources
                    .iter()
                    .find(|source| source.source_id == proposal.source_id)
                    .context("missing actual hypothesis")?;
                ensure!(
                    text_sha256(&actual.text) == actual.source_content_sha256
                        && actual.source_content_sha256 == proposal.source_content_sha256,
                    "canonical source hash mismatch"
                );
                let canonical = hypothesis(&actual.text);
                let source_ref = SourceRef {
                    source_id: proposal.source_id.clone(),
                    chunk_index: 0,
                };
                let sources = [AsrSource {
                    reference: source_ref.clone(),
                    hypothesis: &canonical,
                    window: AcousticInterval {
                        start: 0.0,
                        end: input.window.duration,
                    },
                }];
                let mut aligned = Vec::new();
                let mut cursor = 0;
                for (lexical_index, unit) in proposal.units.iter().enumerate() {
                    ensure!(
                        unit.index == lexical_index
                            && unit.byte_range[0] >= cursor
                            && unit.byte_range[0] < unit.byte_range[1],
                        "reordered/reversed lexical mapping"
                    );
                    let prefix = canonical
                        .text
                        .get(..unit.byte_range[0])
                        .context("invalid UTF-8 start")?;
                    let through_word = canonical
                        .text
                        .get(..unit.byte_range[1])
                        .context("invalid UTF-8 end")?;
                    let chars = [prefix.chars().count(), through_word.chars().count()];
                    checked_slice(&canonical.text, chars, unit.byte_range)?;
                    if cursor < unit.byte_range[0] {
                        aligned.push(format_mapping(
                            &source_ref,
                            aligned.len(),
                            cursor..unit.byte_range[0],
                            &canonical.text,
                        )?);
                    }
                    let reference = UnitRef {
                        source: source_ref.clone(),
                        unit_index: aligned.len(),
                        token_byte_range: unit.byte_range[0]..unit.byte_range[1],
                    };
                    ensure!(
                        unit.word_start.is_none()
                            && unit.word_end.is_none()
                            && unit.presence_status == "unverified_recognition",
                        "proposal claimed verified timing/presence"
                    );
                    let envelope = AcousticInterval {
                        start: unit.uncertainty_envelope[0],
                        end: unit.uncertainty_envelope[1],
                    };
                    global_interval(envelope, TimeSpace::Global, sources[0].window, &reference)?;
                    let mut all_regions = Vec::new();
                    let mut candidate_envelopes = Vec::new();
                    let mut backends = BTreeSet::new();
                    for candidate in &unit.evidence_candidates {
                        ensure!(
                            !candidate.backend.is_empty() && !candidate.support_regions.is_empty(),
                            "empty evidence candidate"
                        );
                        backends.insert(&candidate.backend);
                        let candidate_envelope = AcousticInterval {
                            start: candidate.uncertainty_envelope[0],
                            end: candidate.uncertainty_envelope[1],
                        };
                        global_interval(
                            candidate_envelope,
                            TimeSpace::Global,
                            sources[0].window,
                            &reference,
                        )?;
                        for region in &candidate.support_regions {
                            global_interval(
                                *region,
                                TimeSpace::Global,
                                sources[0].window,
                                &reference,
                            )?;
                            ensure!(
                                region.start >= candidate_envelope.start
                                    && region.end <= candidate_envelope.end,
                                "candidate support outside its uncertainty envelope"
                            );
                        }
                        all_regions.extend(&candidate.support_regions);
                        candidate_envelopes.push(candidate_envelope);
                    }
                    ensure!(
                        !candidate_envelopes.is_empty()
                            && backends == unit.evidence_sources.iter().collect(),
                        "candidate provenance mismatch"
                    );
                    let expected_envelope = AcousticInterval {
                        start: candidate_envelopes
                            .iter()
                            .map(|region| region.start)
                            .min_by(f64::total_cmp)
                            .context("no candidate envelope")?,
                        end: candidate_envelopes
                            .iter()
                            .map(|region| region.end)
                            .max_by(f64::total_cmp)
                            .context("no candidate envelope")?,
                    };
                    ensure!(
                        envelope == expected_envelope
                            && normalized_union(&all_regions)? == unit.support_regions,
                        "joint envelope/support union mismatch"
                    );
                    let eligibility = if unit.quality_rejections.is_empty() {
                        SupportEligibility::ActorOnlyCompositeProposal
                    } else {
                        SupportEligibility::Rejected {
                            reason: unit.quality_rejections.join("; "),
                        }
                    };
                    aligned.push(AlignedTextUnit {
                        reference,
                        timing: None,
                        kind: TextUnitKind::Lexical,
                        quality_rejections: unit.quality_rejections.clone(),
                        acoustic_support: Some(AcousticSupport {
                            uncertainty_envelope: envelope,
                            regions: unit.support_regions.clone(),
                            coordinate_space: TimeSpace::Global,
                            provenance: SupportProvenance {
                                vad_revision: file_hash(&inputs_path)?,
                                lexical_validation_revision: alignment_revision.clone(),
                                anchor_source_id: unit.evidence_sources.join("+"),
                            },
                            eligibility,
                        }),
                    });
                    cursor = unit.byte_range[1];
                }
                if cursor < canonical.text.len() {
                    aligned.push(format_mapping(
                        &source_ref,
                        aligned.len(),
                        cursor..canonical.text.len(),
                        &canonical.text,
                    )?);
                }
                ensure!(!proposal.units.is_empty(), "empty canonical lexical source");
                let assembled = assemble(
                    &sources,
                    &aligned,
                    &native,
                    Provenance {
                        audio_id: input.audio_sha256.clone(),
                        alignment_revision: alignment_revision.clone(),
                        activity_revision: native_revision.clone(),
                    },
                    GroupingPolicy::default(),
                )?;
                ensure!(
                    assembled.exclusions.is_empty()
                        && assembled.units.len() == aligned.len()
                        && assembled.actor_bracketing_policy.ordered_sources.is_empty(),
                    "source loss or enabled bracketing"
                );
                ensure!(
                    assembled
                        .units
                        .iter()
                        .all(|unit| unit.acoustic_interval.is_none()
                            && unit.presence_status == PresenceStatus::UnverifiedRecognition),
                    "actor-only proposal became verified word timing/presence"
                );
                let lexical_retained = assembled
                    .units
                    .iter()
                    .filter(|unit| unit.kind == TextUnitKind::Lexical)
                    .count();
                ensure!(
                    lexical_retained == proposal.units.len(),
                    "lexical conservation failed"
                );
                let output_text = assembled
                    .units
                    .iter()
                    .map(|unit| canonical.text.get(unit.reference.token_byte_range.clone()))
                    .collect::<Option<Vec<_>>>()
                    .context("invalid retained UTF-8 mapping")?
                    .concat();
                ensure!(
                    output_text == canonical.text,
                    "formatting/source text changed"
                );
                let cache = assembled.persisted();
                cache.validate_sources(&sources)?;
                let reloaded: PersistedAttribution =
                    serde_json::from_slice(&serde_json::to_vec(&cache)?)?;
                reloaded.validate_sources(&sources)?;
                let changed = hypothesis(&format!("{}!", canonical.text));
                let mutated = [AsrSource {
                    reference: source_ref.clone(),
                    hypothesis: &changed,
                    window: sources[0].window,
                }];
                ensure!(
                    matches!(
                        reloaded.validate_sources(&mutated),
                        Err(AttributionError::InvalidCacheSource(_))
                    ),
                    "mutated source cache accepted"
                );
                let wrong_identity = [AsrSource {
                    reference: SourceRef {
                        source_id: "unrelated-source".into(),
                        chunk_index: 0,
                    },
                    hypothesis: &canonical,
                    window: sources[0].window,
                }];
                ensure!(
                    reloaded.validate_sources(&wrong_identity).is_err(),
                    "wrong source identity accepted"
                );
                let by_id: BTreeMap<_, _> = assembled
                    .units
                    .iter()
                    .map(|unit| (&unit.id, unit))
                    .collect();
                let mut demo = format!(
                    "RESEARCH DEMO - alternative {}\nNot a combined transcript of both alternatives.\n\
                     Times mark the first observed speech-support region, not verified word onset.\n\
                     Word presence remains unverified; composite controls are not yet calibrated.\n\n",
                    proposal.source_id,
                );
                let mut group_reports = Vec::new();
                let mut utterance_text = String::new();
                let mut first_support_times = Vec::new();
                for utterance in &assembled.utterances {
                    let units: Vec<_> = utterance
                        .unit_ids
                        .iter()
                        .map(|id| {
                            by_id
                                .get(id)
                                .copied()
                                .context("unknown utterance source ref")
                        })
                        .collect::<Result<_>>()?;
                    let text = units
                        .iter()
                        .map(|unit| {
                            canonical
                                .text
                                .get(unit.reference.token_byte_range.clone())
                                .context("invalid export UTF-8")
                        })
                        .collect::<Result<Vec<_>>>()?
                        .concat();
                    utterance_text.push_str(&text);
                    let first_support = units
                        .iter()
                        .filter_map(|unit| unit.actor_supported_speech())
                        .flat_map(|speech| {
                            speech
                                .eligibility_support
                                .support
                                .regions
                                .iter()
                                .map(|region| region.start)
                        })
                        .min_by(f64::total_cmp);
                    let label = match (utterance.status, utterance.speakers.as_slice()) {
                        (AttributionStatus::Single, [speaker]) if speaker == "speaker_1" => {
                            "Speaker 1"
                        }
                        (AttributionStatus::Single, [speaker]) if speaker == "speaker_2" => {
                            "Speaker 2"
                        }
                        _ => "Unknown / uncertain actor",
                    };
                    let time = first_support.map_or_else(
                        || "time unknown".into(),
                        |start| format!("{start:.3}s approximate speech support"),
                    );
                    demo.push_str(&format!("[{time}] {label}: {text}\n\n"));
                    if let Some(time) = first_support {
                        first_support_times.push(time);
                    }
                    group_reports.push(serde_json::json!({
                        "utterance": utterance, "first_speech_support": first_support,
                        "timestamp_precision": "speech_supported_unit", "word_start": null, "word_end": null,
                    }));
                }
                ensure!(
                    utterance_text == canonical.text,
                    "utterance exports changed source text/punctuation"
                );
                let two_actors = assembled.utterances.len() == 2
                    && assembled.utterances[0].status == AttributionStatus::Single
                    && assembled.utterances[0].speakers == ["speaker_1"]
                    && assembled.utterances[1].status == AttributionStatus::Single
                    && assembled.utterances[1].speakers == ["speaker_2"]
                    && first_support_times.len() == 2
                    && first_support_times[0] < first_support_times[1];
                expected_demonstration &= two_actors;
                let suffix = match proposal.source_id.as_str() {
                    "de:sequential:turbo" => "turbo",
                    "de:sequential:primeline" => "primeline",
                    _ => anyhow::bail!("unsupported demo source identity"),
                };
                std::fs::write(
                    directory.join(format!("core-composite-de-{suffix}-demo.txt")),
                    demo,
                )?;
                reports.push(serde_json::json!({
                    "source_id": proposal.source_id, "source_content_sha256": proposal.source_content_sha256,
                    "lexical_input": proposal.units.len(), "lexical_retained": lexical_retained,
                    "all_source_segments_retained": assembled.units.len(),
                    "native_supported": assembled.units.iter().filter(|unit| unit.kind == TextUnitKind::Lexical
                        && unit.actor_supported_speech().is_some()).count(),
                    "unresolved_lexical": assembled.units.iter().filter(|unit| unit.kind == TextUnitKind::Lexical
                        && unit.actor_supported_speech().is_none()).count(),
                    "two_native_actor_utterances": two_actors, "utterances": group_reports,
                    "source_segment_refs": assembled.units.iter().map(|unit| &unit.reference).collect::<Vec<_>>(),
                    "presence_status": "unverified_recognition",
                }));
                caches.push(cache);
            }
            let cache_path = directory.join("core-composite-de-cache.json");
            std::fs::write(&cache_path, serde_json::to_vec_pretty(&caches)?)?;
            let disk_cache: Vec<PersistedAttribution> =
                serde_json::from_slice(&std::fs::read(&cache_path)?)?;
            ensure!(disk_cache == caches, "persistent reference cache changed");
            for cache in &disk_cache {
                let source_id = cache.source_refs.first().context("cache lost source")?;
                let actual = input
                    .sources
                    .iter()
                    .find(|source| source.source_id == source_id.source_id)
                    .context("cache refers to unknown alternative")?;
                let canonical = hypothesis(&actual.text);
                cache.validate_sources(&[AsrSource {
                    reference: source_id.clone(),
                    hypothesis: &canonical,
                    window: AcousticInterval {
                        start: 0.0,
                        end: input.window.duration,
                    },
                }])?;
            }
            let report_path = directory.join("core-composite-de-report.json");
            std::fs::write(
                &report_path,
                serde_json::to_vec_pretty(&serde_json::json!({
                    "schema_version": 1, "research_demo_only": true, "sources_assembled_independently": true,
                    "audio_sha256": input.audio_sha256, "native_activity_sha256": native_revision,
                    "alignment_revision": alignment_revision, "cache_sha256": file_hash(&cache_path)?,
                    "actor_bracketing_enabled": false, "exact_word_timing_count": 0,
                    "composite_control_gate_certified": false,
                    "timing_policy": "first observed speech-support region, not verified word onset",
                    "limitations": ["Composite controls have not been tested as a joint gate.",
                        "Constituent gate controls are different sets and do not certify this composite.",
                        "Every lexical unit remains unverified recognition, including gold-unmapped words.",
                        "No serialized actor or gold label is consumed; Native regular turns determine actor status."],
                    "sources": reports,
                }))?,
            )?;
            eprintln!("private composite report: {}", report_path.display());
            ensure!(
                expected_demonstration,
                "core did not produce two Native actor utterances per alternative; \
                uncertain local outputs were preserved without overrides"
            );
            Ok(())
        }

        fn file_hash(path: &Path) -> Result<String> {
            Ok(hex::encode(Sha256::digest(
                std::fs::read(path).with_context(|| format!("reading {}", path.display()))?,
            )))
        }

        fn german_case<T: DeserializeOwned>(path: &Path) -> Result<T> {
            let root: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
            let cases = root["cases"].as_array().context("missing cases array")?;
            let selected: Vec<_> = cases
                .iter()
                .filter(|case| case["language"] == "de" && case["name"] == "sequential")
                .collect();
            ensure!(
                selected.len() == 1,
                "expected exactly one German transition case"
            );
            Ok(serde_json::from_value(selected[0].clone())?)
        }

        fn checked_slice(text: &str, chars: [usize; 2], bytes: [usize; 2]) -> Result<&str> {
            ensure!(
                chars[0] < chars[1] && bytes[0] < bytes[1],
                "empty/reversed source span"
            );
            let mut offsets: Vec<_> = text.char_indices().map(|(offset, _)| offset).collect();
            offsets.push(text.len());
            ensure!(
                offsets.get(chars[0]) == Some(&bytes[0])
                    && offsets.get(chars[1]) == Some(&bytes[1]),
                "character/UTF-8 coordinates disagree"
            );
            text.get(bytes[0]..bytes[1])
                .context("invalid UTF-8 source range")
        }

        #[test]
        fn external_case_reader_rejects_missing_malformed_and_incomplete_inputs() -> Result<()> {
            let directory = tempfile::tempdir()?;
            let path = directory.path().join("metrics.json");
            ensure!(german_case::<MetricCase>(&path).is_err());
            std::fs::write(&path, b"{broken")?;
            ensure!(german_case::<MetricCase>(&path).is_err());
            std::fs::write(
                &path,
                br#"{"cases":[{"language":"de","name":"sequential"}]}"#,
            )?;
            ensure!(german_case::<MetricCase>(&path).is_err());
            std::fs::write(&path, br#"{"cases":[]}"#)?;
            ensure!(german_case::<MetricCase>(&path).is_err());
            Ok(())
        }

        /// External artifacts only; deliberately fails if explicitly run without its input.
        #[test]
        #[ignore = "requires SHUM_ATTRIBUTION_PILOT_DIR containing external actual-ASR artifacts"]
        fn actual_german_transition_reference_cache() -> Result<()> {
            let directory = PathBuf::from(
                std::env::var("SHUM_ATTRIBUTION_PILOT_DIR")
                    .context("SHUM_ATTRIBUTION_PILOT_DIR is required; no skip fallback")?,
            )
            .canonicalize()?;
            let metrics_path = directory.join("all-optimal-lcs-metrics.json");
            let inputs_path = directory.join("actual-hypothesis-inputs.json");
            let native_path = directory.join("de/native.turns.json");
            let metrics: MetricCase = german_case(&metrics_path)?;
            let input: InputCase = german_case(&inputs_path)?;
            ensure!(
                input.name == metrics.name && input.language == "de" && metrics.language == "de",
                "case identity mismatch"
            );
            ensure!(
                input.window == metrics.window
                    && input.window.local_start == 0.0
                    && input.window.global_offset == 0.0,
                "test covers only the zero-offset German transition"
            );
            ensure!(
                input.audio.canonicalize()?
                    == directory.join("de/sequential.wav").canonicalize()?,
                "unexpected audio source"
            );
            ensure!(
                file_hash(&input.audio)? == input.audio_sha256
                    && input.audio_sha256 == metrics.audio_sha256,
                "audio SHA-256 mismatch"
            );
            ensure!(
                metrics
                    .actor_region_provenance
                    .starts_with("actual native turns"),
                "fixture actor evidence is not native"
            );
            let native: Diarization = serde_json::from_slice(&std::fs::read(&native_path)?)?;
            ensure!(
                !native.turns.is_empty(),
                "native regular turns are required"
            );
            let alignment_revision = format!(
                "metrics:{}:inputs:{}",
                file_hash(&metrics_path)?,
                file_hash(&inputs_path)?
            );
            let native_revision = file_hash(&native_path)?;
            let input_ids: BTreeSet<_> = input
                .sources
                .iter()
                .map(|source| &source.source_id)
                .collect();
            let metric_ids: BTreeSet<_> = metrics
                .sources
                .iter()
                .map(|source| &source.source_id)
                .collect();
            ensure!(
                input_ids == metric_ids
                    && input_ids.len() == input.sources.len()
                    && metric_ids.len() == metrics.sources.len()
                    && input_ids.len() == 2,
                "alternatives must have distinct, matching source identities"
            );
            let mut caches = Vec::new();
            let mut reports = Vec::new();
            for source in &metrics.sources {
                let actual = input
                    .sources
                    .iter()
                    .find(|actual| actual.source_id == source.source_id)
                    .context("missing actual hypothesis")?;
                ensure!(
                    actual.text == source.original_utf8_text
                        && text_sha256(&actual.text) == actual.source_content_sha256
                        && actual.source_content_sha256 == source.source_content_sha256,
                    "original hypothesis SHA-256/content mismatch"
                );
                let selected: Vec<_> = source
                    .evaluations
                    .iter()
                    .filter(|evaluation| evaluation.variant == "all_optimal_lcs")
                    .collect();
                ensure!(
                    selected.len() == 1,
                    "missing/duplicate all-optimal-LCS variant"
                );
                let evaluation = selected[0];
                let canonical = hypothesis(&actual.text);
                let source_ref = SourceRef {
                    source_id: source.source_id.clone(),
                    chunk_index: 0,
                };
                let sources = [AsrSource {
                    reference: source_ref.clone(),
                    hypothesis: &canonical,
                    window: AcousticInterval {
                        start: 0.0,
                        end: input.window.duration,
                    },
                }];
                let mut aligned = Vec::new();
                let mut lexical_indices = Vec::new();
                let mut lexical_cursor = 0;
                let mut byte_cursor = 0;
                let mut reconstructed = String::new();
                for (segment_index, segment) in source.original_segments.iter().enumerate() {
                    ensure!(
                        segment.byte_range[0] == byte_cursor,
                        "source segments must partition text"
                    );
                    let slice =
                        checked_slice(&canonical.text, segment.char_range, segment.byte_range)?;
                    ensure!(slice == segment.text, "source segment text mismatch");
                    reconstructed.push_str(slice);
                    byte_cursor = segment.byte_range[1];
                    let reference = UnitRef {
                        source: source_ref.clone(),
                        unit_index: segment_index,
                        token_byte_range: segment.byte_range[0]..segment.byte_range[1],
                    };
                    let mut mapped = AlignedTextUnit {
                        reference,
                        timing: None,
                        acoustic_support: None,
                        quality_rejections: Vec::new(),
                        kind: if segment.kind == "punctuation_or_spacing" {
                            TextUnitKind::Formatting
                        } else {
                            TextUnitKind::Lexical
                        },
                    };
                    match segment.kind.as_str() {
                        "lexical" => {
                            let unit = evaluation
                                .units
                                .get(lexical_cursor)
                                .context("missing canonical lexical unit")?;
                            lexical_indices.push(segment_index);
                            lexical_cursor += 1;
                            ensure!(
                                unit.source_id == source.source_id
                                    && unit.source_content_sha256 == source.source_content_sha256
                                    && unit.byte_range == segment.byte_range
                                    && unit.char_range == segment.char_range
                                    && unit.text == slice,
                                "lexical mapping changed source identity or text"
                            );
                            ensure!(
                                unit.word_start.is_none() && unit.word_end.is_none(),
                                "estimated support must not carry exact word times"
                            );
                            let accepted = unit.timestamp_precision.as_deref()
                                == Some("speech_supported_unit");
                            ensure!(
                                accepted || unit.timestamp_precision.is_none(),
                                "unknown precision"
                            );
                            if accepted {
                                let anchors = unit
                                    .tdt_emission_anchors
                                    .as_deref()
                                    .context("eligible unit lacks emission anchors")?;
                                ensure!(
                                    unit.reasons.is_empty()
                                        && !unit.support_regions.is_empty()
                                        && !anchors.is_empty(),
                                    "incomplete eligibility evidence"
                                );
                                let envelope = unit
                                    .raw_post_envelope
                                    .context("eligible unit lacks envelope")?;
                                let expected_regions: Vec<_> = input
                                    .speech_support
                                    .iter()
                                    .filter_map(|vad| {
                                        let region = AcousticInterval {
                                            start: vad.start.max(envelope.start),
                                            end: vad.end.min(envelope.end),
                                        };
                                        (region.start < region.end).then_some(region)
                                    })
                                    .collect();
                                ensure!(
                                    expected_regions == unit.support_regions,
                                    "support is not VAD intersection"
                                );
                                ensure!(
                                    anchors.iter().all(|anchor| anchor.is_finite()
                                        && unit
                                            .support_regions
                                            .iter()
                                            .any(|region| region.start < *anchor
                                                && *anchor < region.end)),
                                    "emission anchor is not strictly inside observed support"
                                );
                                mapped.acoustic_support = Some(AcousticSupport {
                                    uncertainty_envelope: envelope,
                                    regions: unit.support_regions.clone(),
                                    coordinate_space: TimeSpace::Global,
                                    provenance: SupportProvenance {
                                        vad_revision: file_hash(&inputs_path)?,
                                        lexical_validation_revision: alignment_revision.clone(),
                                        anchor_source_id: input.tdt_provenance.clone(),
                                    },
                                    eligibility:
                                        SupportEligibility::ValidatedAgainstMonotonicReference,
                                });
                            } else {
                                ensure!(
                                    !unit.reasons.is_empty()
                                        && unit.support_regions.is_empty()
                                        && unit.actor.is_none(),
                                    "unresolved unit must retain reasons and no asserted support"
                                );
                                mapped.quality_rejections = unit.reasons.clone();
                                if let Some(envelope) = unit.raw_post_envelope {
                                    mapped.acoustic_support = Some(AcousticSupport {
                                        uncertainty_envelope: envelope,
                                        regions: Vec::new(),
                                        coordinate_space: TimeSpace::Global,
                                        provenance: SupportProvenance {
                                            vad_revision: file_hash(&inputs_path)?,
                                            lexical_validation_revision: alignment_revision.clone(),
                                            anchor_source_id: input.tdt_provenance.clone(),
                                        },
                                        eligibility: SupportEligibility::Rejected {
                                            reason: unit.reasons.join("; "),
                                        },
                                    });
                                }
                            }
                        }
                        "punctuation_or_spacing" => {}
                        _ => anyhow::bail!("unknown source segment kind"),
                    }
                    aligned.push(mapped);
                }
                ensure!(
                    byte_cursor == canonical.text.len()
                        && reconstructed == canonical.text
                        && lexical_cursor == evaluation.units.len(),
                    "source reconstruction/lexical conservation failed"
                );
                // Assemble each alternative independently; never concatenate their words.
                let assembled = assemble(
                    &sources,
                    &aligned,
                    &native,
                    Provenance {
                        audio_id: input.audio_sha256.clone(),
                        alignment_revision: alignment_revision.clone(),
                        activity_revision: native_revision.clone(),
                    },
                    GroupingPolicy::default(),
                )?;
                ensure!(
                    assembled.exclusions.is_empty() && assembled.units.len() == aligned.len(),
                    "actual source units were lost"
                );
                ensure!(
                    assembled
                        .units
                        .iter()
                        .zip(&aligned)
                        .all(|(output, input)| output.reference == input.reference),
                    "retained source mapping/order changed"
                );
                let retained_text = assembled
                    .units
                    .iter()
                    .map(|unit| canonical.text.get(unit.reference.token_byte_range.clone()))
                    .collect::<Option<Vec<_>>>()
                    .context("retained reference is not UTF-8")?
                    .concat();
                ensure!(
                    retained_text == canonical.text,
                    "retained output references do not reconstruct original punctuation/text"
                );
                let utterance_order: Vec<_> = assembled
                    .utterances
                    .iter()
                    .flat_map(|utterance| &utterance.unit_ids)
                    .collect();
                ensure!(
                    utterance_order
                        == assembled
                            .units
                            .iter()
                            .map(|unit| &unit.id)
                            .collect::<Vec<_>>(),
                    "utterance references changed canonical ordering"
                );
                ensure!(
                    assembled.actor_bracketing_policy.ordered_sources.is_empty(),
                    "uncalibrated bracketing must stay disabled"
                );
                ensure!(
                    assembled
                        .units
                        .iter()
                        .all(|unit| unit.acoustic_interval.is_none()),
                    "support leaked into exact word timing"
                );
                let cache = assembled.persisted();
                cache.validate_sources(&sources)?;
                let reloaded: PersistedAttribution =
                    serde_json::from_slice(&serde_json::to_vec(&cache)?)?;
                reloaded.validate_sources(&sources)?;
                let changed = hypothesis(&format!("{}!", canonical.text));
                let mutated = [AsrSource {
                    reference: source_ref,
                    hypothesis: &changed,
                    window: sources[0].window,
                }];
                ensure!(
                    matches!(
                        reloaded.validate_sources(&mutated),
                        Err(AttributionError::InvalidCacheSource(_))
                    ),
                    "mutated source accepted by cache"
                );
                let mut actor_counts: BTreeMap<String, usize> = BTreeMap::new();
                let mut unsupported = 0;
                let mut groups: Vec<(Option<String>, Vec<String>)> = Vec::new();
                for (lexical_index, segment_index) in lexical_indices.iter().enumerate() {
                    let unit = &assembled.units[*segment_index];
                    let actor = unit.actor_attribution.speaker();
                    ensure!(
                        actor == evaluation.units[lexical_index].actor.as_deref(),
                        "independently calculated Native actor disagrees with pilot artifact"
                    );
                    if let Some(actor) = actor {
                        *actor_counts.entry(actor.to_owned()).or_default() += 1;
                    } else {
                        unsupported += 1;
                    }
                    let actor = actor.map(str::to_owned);
                    if let Some(group) = groups.last_mut().filter(|group| group.0 == actor) {
                        group.1.push(unit.id.clone());
                    } else {
                        groups.push((actor, vec![unit.id.clone()]));
                    }
                }
                let retained = groups.iter().map(|group| group.1.len()).sum::<usize>();
                ensure!(
                    retained == evaluation.units.len()
                        && actor_counts.values().sum::<usize>() + unsupported == retained,
                    "independent stage word-retention count failed"
                );
                reports.push(serde_json::json!({
                    "source_id": source.source_id, "source_content_sha256": source.source_content_sha256,
                    "lexical_input": evaluation.units.len(), "lexical_retained": retained,
                    "all_source_segments_retained": assembled.units.len(),
                    "output_text_and_punctuation_reconstruction_verified": true,
                    "utterance_reference_order_verified": true,
                    "native_supported": actor_counts.values().sum::<usize>(), "native_actor_counts": actor_counts,
                    "unresolved_lexical": unsupported, "word_start": null, "word_end": null,
                    "native_actor_group_count": groups.iter().filter(|group| group.0.is_some()).count(),
                    "unresolved_group_count": groups.iter().filter(|group| group.0.is_none()).count(),
                    "ordered_lexical_groups": groups.iter().map(|(actor, ids)| serde_json::json!({
                        "actor": actor, "unit_ids": ids,
                    })).collect::<Vec<_>>(),
                    "utterances": assembled.utterances,
                    "source_segment_refs": assembled.units.iter().map(|unit| &unit.reference).collect::<Vec<_>>(),
                }));
                caches.push(cache);
            }
            let cache_path = directory.join("core-attribution-de-cache.json");
            std::fs::write(&cache_path, serde_json::to_vec_pretty(&caches)?)?;
            let disk_cache: Vec<PersistedAttribution> =
                serde_json::from_slice(&std::fs::read(&cache_path)?)?;
            ensure!(
                disk_cache == caches,
                "disk cache round-trip changed references"
            );
            for (cache, original) in disk_cache.iter().zip(&metrics.sources) {
                let canonical = hypothesis(&original.original_utf8_text);
                let sources = [AsrSource {
                    reference: SourceRef {
                        source_id: original.source_id.clone(),
                        chunk_index: 0,
                    },
                    hypothesis: &canonical,
                    window: AcousticInterval {
                        start: 0.0,
                        end: input.window.duration,
                    },
                }];
                cache.validate_sources(&sources)?;
            }
            let report_path = directory.join("core-attribution-de-report.json");
            std::fs::write(
                &report_path,
                serde_json::to_vec_pretty(&serde_json::json!({
                    "case": "de:sequential", "sources_assembled_independently": true,
                    "actor_bracketing_enabled": false, "exact_word_timing_count": 0,
                    "audio_sha256": input.audio_sha256, "native_activity_sha256": native_revision,
                    "alignment_revision": alignment_revision, "cache_sha256": file_hash(&cache_path)?,
                    "limitations": [
                        "Eligibility is supplied by the pilot; this test does not recompute all optimal LCS paths.",
                        "TDT emission anchors are not word onsets or ends.",
                        "Actor attribution uses regular Native turns; no gold-speaker bijection is consumed.",
                        "This is external-artifact core integration, not production backend certification."
                    ],
                    "sources": reports,
                }))?,
            )?;
            eprintln!("private attribution report: {}", report_path.display());
            Ok(())
        }
    }

    fn hypothesis(text: &str) -> Hypothesis {
        Hypothesis {
            text: text.into(),
            language: None,
            segments: Vec::new(),
            raw_text: None,
            out_of_bounds_segments: Vec::new(),
            processing_mode: None,
            model_revision: None,
        }
    }

    fn source<'a>(hypothesis: &'a Hypothesis, chunk: usize) -> AsrSource<'a> {
        AsrSource {
            reference: SourceRef {
                source_id: "asr".into(),
                chunk_index: chunk,
            },
            hypothesis,
            window: AcousticInterval {
                start: 0.0,
                end: 28.0,
            },
        }
    }

    fn unit(
        chunk: usize,
        index: usize,
        range: Range<usize>,
        start: f64,
        end: f64,
    ) -> AlignedTextUnit {
        AlignedTextUnit {
            reference: UnitRef {
                source: SourceRef {
                    source_id: "asr".into(),
                    chunk_index: chunk,
                },
                unit_index: index,
                token_byte_range: range,
            },
            timing: Some(UnitTiming {
                interval: AcousticInterval { start, end },
                space: TimeSpace::Global,
                granularity: TimingGranularity::VerifiedWord,
            }),
            acoustic_support: None,
            quality_rejections: Vec::new(),
            kind: TextUnitKind::Lexical,
        }
    }

    fn turns(spans: &[(f64, f64, &str)]) -> Diarization {
        Diarization {
            turns: spans
                .iter()
                .map(|(start, end, speaker)| Turn {
                    start: *start,
                    end: *end,
                    speaker: (*speaker).into(),
                })
                .collect(),
            exclusive_turns: vec![Turn {
                start: 0.0,
                end: 28.0,
                speaker: "fake".into(),
            }],
        }
    }

    fn supported(regions: &[(f64, f64)]) -> AlignedTextUnit {
        let mut input = unit(0, 0, 0..3, 0.0, 4.0);
        input.timing = None;
        input.acoustic_support = Some(AcousticSupport {
            uncertainty_envelope: AcousticInterval {
                start: 0.0,
                end: 4.0,
            },
            regions: regions
                .iter()
                .map(|(start, end)| AcousticInterval {
                    start: *start,
                    end: *end,
                })
                .collect(),
            coordinate_space: TimeSpace::Global,
            provenance: SupportProvenance {
                vad_revision: "vad-v1".into(),
                lexical_validation_revision: "controls-v1".into(),
                anchor_source_id: "tdt-reference".into(),
            },
            eligibility: SupportEligibility::ValidatedAgainstMonotonicReference,
        });
        input
    }

    #[test]
    fn presentation_time_unions_exact_sources_and_preserves_word_invariants() {
        let text = hypothesis("yes");
        let sources = [source(&text, 0), source(&text, 1)];
        let inputs = [
            supported(&[(0.5, 1.0), (3.0, 3.5)]),
            unit(1, 0, 0..3, 8.0, 9.0),
        ];
        let result = run(&sources, &inputs, &turns(&[])).unwrap();
        let before = result.units.clone();
        let refs: Vec<_> = result
            .units
            .iter()
            .rev()
            .map(|unit| unit.reference.clone())
            .collect();
        let index = PresentationTimeIndex::new(&result.units);
        let time = presentation_scope_time(&refs, &index).unwrap();
        assert_eq!((time.start, time.end), (0.0, 9.0));
        assert_eq!(
            time.provenance,
            "mixed_verified_word_and_speech_support_envelope"
        );
        let supported_time = presentation_scope_time(&refs[1..], &index).unwrap();
        assert_eq!((supported_time.start, supported_time.end), (0.0, 4.0));
        assert_eq!(supported_time.provenance, "speech_support_envelope");
        assert!(!supported_time.start_is_scope_boundary && !supported_time.end_is_scope_boundary);
        let verified_time = presentation_scope_time(&refs[..1], &index).unwrap();
        assert_eq!((verified_time.start, verified_time.end), (8.0, 9.0));
        assert_eq!(verified_time.provenance, "verified_word_bounds");
        assert!(verified_time.start_is_scope_boundary && verified_time.end_is_scope_boundary);
        assert_eq!(result.units, before);
        assert!(result.units[0].acoustic_interval.is_none());
        assert_eq!(
            result.units[0].timing_granularity,
            Some(TimingGranularity::SpeechSupportedUnit)
        );
    }

    #[test]
    fn presentation_time_marks_missing_lexical_edges_and_ignores_formatting() {
        let text = hypothesis("yes");
        let sources = [source(&text, 0)];
        let result = run(&sources, &[unit(0, 0, 0..3, 1.0, 2.0)], &turns(&[])).unwrap();
        let reference = result.units[0].reference.clone();
        let mut missing = reference.clone();
        missing.unit_index = 1;
        let index = PresentationTimeIndex::new(&result.units);
        let leading =
            presentation_scope_time(&[missing.clone(), reference.clone()], &index).unwrap();
        assert!(!leading.start_is_scope_boundary && leading.end_is_scope_boundary);
        let trailing =
            presentation_scope_time(&[reference.clone(), missing.clone()], &index).unwrap();
        assert!(trailing.start_is_scope_boundary && !trailing.end_is_scope_boundary);
        let mut untimed = result.units[0].clone();
        untimed.reference = missing.clone();
        untimed.acoustic_interval = None;
        untimed.timing_granularity = None;
        let units = [result.units[0].clone(), untimed.clone()];
        let time = presentation_scope_time(
            &[missing.clone(), reference.clone(), missing.clone()],
            &PresentationTimeIndex::new(&units),
        )
        .unwrap();
        assert!(!time.start_is_scope_boundary && !time.end_is_scope_boundary);
        untimed.kind = TextUnitKind::Formatting;
        let units = [result.units[0].clone(), untimed];
        let time = presentation_scope_time(
            &[missing.clone(), reference, missing],
            &PresentationTimeIndex::new(&units),
        )
        .unwrap();
        assert!(time.start_is_scope_boundary && time.end_is_scope_boundary);
    }

    #[test]
    fn presentation_time_requires_exact_refs_and_real_evidence() {
        let text = hypothesis("yes");
        let sources = [source(&text, 0)];
        let result = run(
            &sources,
            &[supported(&[(0.5, 1.0)])],
            &turns(&[(0.0, 4.0, "A")]),
        )
        .unwrap();
        let reference = result.units[0].reference.clone();
        let index = PresentationTimeIndex::new(&result.units);
        assert!(presentation_scope_time(&[], &index).is_none());
        for changed in 0..4 {
            let mut mismatch = reference.clone();
            match changed {
                0 => mismatch.source.source_id = "other".into(),
                1 => mismatch.source.chunk_index += 1,
                2 => mismatch.unit_index += 1,
                _ => mismatch.token_byte_range = 0..2,
            }
            assert!(presentation_scope_time(&[mismatch], &index).is_none());
        }
        let mut unsupported = result.units.clone();
        unsupported[0].acoustic_support = None;
        assert!(!unsupported[0].activity.is_empty());
        assert!(
            presentation_scope_time(
                std::slice::from_ref(&reference),
                &PresentationTimeIndex::new(&unsupported)
            )
            .is_none()
        );
        let duplicated = [result.units[0].clone(), result.units[0].clone()];
        assert!(
            presentation_scope_time(&[reference], &PresentationTimeIndex::new(&duplicated))
                .is_none()
        );
    }

    #[test]
    fn presentation_time_skips_invalid_or_ineligible_bounds_without_hiding_valid_sources() {
        let text = hypothesis("yes");
        let sources = [source(&text, 0), source(&text, 1)];
        let result = run(
            &sources,
            &[supported(&[(0.5, 1.0)]), unit(1, 0, 0..3, 8.0, 9.0)],
            &turns(&[]),
        )
        .unwrap();
        let refs: Vec<_> = result
            .units
            .iter()
            .map(|unit| unit.reference.clone())
            .collect();
        for invalid in 0..7 {
            let mut units = result.units.clone();
            let support = units[0].acoustic_support.as_mut().unwrap();
            match invalid {
                0 => support.uncertainty_envelope.start = f64::NAN,
                1 => support.uncertainty_envelope.end = f64::INFINITY,
                2 => support.uncertainty_envelope.start = -1.0,
                3 => support.regions[0].end = 5.0,
                4 => support.regions.clear(),
                5 => support.eligibility = SupportEligibility::Unvalidated,
                _ => support.coordinate_space = TimeSpace::Local { offset: 0.0 },
            }
            let index = PresentationTimeIndex::new(&units);
            assert!(presentation_scope_time(&refs[..1], &index).is_none());
            let time = presentation_scope_time(&refs, &index).unwrap();
            assert_eq!((time.start, time.end), (8.0, 9.0));
            assert_eq!(time.provenance, "verified_word_bounds");
        }
        for interval in [
            AcousticInterval {
                start: f64::NAN,
                end: 9.0,
            },
            AcousticInterval {
                start: 8.0,
                end: f64::INFINITY,
            },
            AcousticInterval {
                start: 9.0,
                end: 8.0,
            },
            AcousticInterval {
                start: 8.0,
                end: 8.0,
            },
        ] {
            let mut units = result.units.clone();
            units[1].acoustic_interval = Some(interval);
            assert!(
                presentation_scope_time(&refs[1..], &PresentationTimeIndex::new(&units)).is_none()
            );
        }
    }

    #[test]
    fn supported_regions_require_one_identity_not_majority_or_envelope_dominance() {
        let text = hypothesis("yes");
        let sources = [source(&text, 0)];
        let input = supported(&[(0.0, 1.5), (3.0, 3.5)]);
        let result = run(
            &sources,
            &[input],
            &turns(&[(0.0, 3.0, "A"), (3.0, 4.0, "B")]),
        )
        .unwrap();
        assert_eq!(
            result.units[0].status,
            AttributionStatus::SequentialBoundary
        );
        assert_eq!(result.units[0].speakers, ["A", "B"]);
        assert_eq!(result.units[0].acoustic_interval, None);
        assert_eq!(
            result.units[0].timing_granularity,
            Some(TimingGranularity::SpeechSupportedUnit)
        );
    }

    #[test]
    fn support_ignores_internal_silence_without_inventing_word_bounds() {
        let text = hypothesis("yes");
        let sources = [source(&text, 0)];
        let input = supported(&[(0.5, 1.0), (3.0, 3.5)]);
        let result = run(
            &sources,
            &[input],
            &turns(&[(0.5, 1.0, "A"), (1.0, 3.0, "B"), (3.0, 3.5, "A")]),
        )
        .unwrap();
        let attributed = &result.units[0];
        assert_eq!(attributed.status, AttributionStatus::Single);
        assert_eq!(attributed.speakers, ["A"]);
        assert!(attributed.coverage_gaps.is_empty());
        assert_eq!(attributed.acoustic_interval, None);
        assert_eq!(
            result.utterances[0].timing_granularity,
            Some(TimingGranularity::SpeechSupportedUnit)
        );
        assert_eq!(
            attributed.acoustic_support.as_ref().unwrap().regions.len(),
            2
        );
    }

    #[test]
    fn support_overlap_missing_and_absent_speech_remain_local() {
        let text = hypothesis("yes");
        let sources = [source(&text, 0)];
        let input = supported(&[(0.0, 1.0), (3.0, 4.0)]);
        let overlap = run(
            &sources,
            std::slice::from_ref(&input),
            &turns(&[(0.0, 4.0, "A"), (3.1, 3.2, "B")]),
        )
        .unwrap();
        assert_eq!(overlap.units[0].status, AttributionStatus::Simultaneous);
        let missing = run(
            &sources,
            &[input],
            &turns(&[(0.0, 1.0, "A"), (3.0, 3.5, "A")]),
        )
        .unwrap();
        assert_eq!(missing.units[0].status, AttributionStatus::Missing);
        assert_eq!(
            missing.units[0].coverage_gaps,
            [AcousticInterval {
                start: 3.5,
                end: 4.0
            }]
        );
        let empty = run(&sources, &[supported(&[])], &turns(&[(0.0, 4.0, "A")])).unwrap();
        assert_eq!(empty.units[0].status, AttributionStatus::Unaligned);
        assert_eq!(empty.units[0].timing_granularity, None);
        assert!(matches!(empty.warnings[0], Warning::NoSpeechSupport(_)));
    }

    #[test]
    fn support_requires_lexical_eligibility_and_strict_region_geometry() {
        let text = hypothesis("yes");
        let sources = [source(&text, 0)];
        for eligibility in [
            SupportEligibility::Unvalidated,
            SupportEligibility::Rejected {
                reason: "wrong-word control failed".into(),
            },
        ] {
            let mut input = supported(&[(0.0, 1.0)]);
            input.acoustic_support.as_mut().unwrap().eligibility = eligibility;
            let result = run(&sources, &[input], &turns(&[(0.0, 4.0, "A")])).unwrap();
            assert_eq!(result.units[0].status, AttributionStatus::Unaligned);
            assert!(result.units[0].speakers.is_empty());
            assert!(matches!(
                result.warnings[0],
                Warning::IneligibleSpeechSupport { .. }
            ));
        }
        for regions in [
            vec![(0.0, 2.0), (1.0, 3.0)],
            vec![(3.0, 4.0), (0.0, 1.0)],
            vec![(0.0, 4.1)],
            vec![(f64::NAN, 1.0)],
        ] {
            assert!(run(&sources, &[supported(&regions)], &turns(&[])).is_err());
        }
        let mut input = supported(&[(0.0, 1.0)]);
        input
            .acoustic_support
            .as_mut()
            .unwrap()
            .provenance
            .anchor_source_id
            .clear();
        assert!(matches!(
            run(&sources, &[input], &turns(&[])),
            Err(AttributionError::InvalidSupportProvenance(_))
        ));
        let mut input = unit(0, 0, 0..3, 0.0, 1.0);
        input.timing.as_mut().unwrap().granularity = TimingGranularity::SpeechSupportedUnit;
        assert!(matches!(
            run(&sources, &[input], &turns(&[])),
            Err(AttributionError::SupportRequiresRegions(_))
        ));
    }

    #[test]
    fn support_local_offsets_cache_roundtrip_and_legacy_input_default() {
        let text = hypothesis("yes");
        let mut sources = [source(&text, 0)];
        sources[0].window.start = 10.0;
        let mut input = supported(&[(0.5, 1.0), (3.0, 3.5)]);
        input.acoustic_support.as_mut().unwrap().coordinate_space =
            TimeSpace::Local { offset: 10.0 };
        let result = run(&sources, &[input], &turns(&[(10.0, 14.0, "A")])).unwrap();
        assert_eq!(
            result.units[0].acoustic_support.as_ref().unwrap().regions[0],
            AcousticInterval {
                start: 10.5,
                end: 11.0
            }
        );
        let persisted = result.persisted();
        let value = serde_json::to_value(&persisted).unwrap();
        assert!(value.get("sources").is_none());
        assert!(value.get("hypothesis").is_none());
        assert!(value["units"][0]["acoustic_interval"].is_null());
        assert_eq!(
            value["units"][0]["timing_granularity"],
            "speech_supported_unit"
        );
        assert_eq!(
            serde_json::from_value::<PersistedAttribution>(value).unwrap(),
            persisted
        );
        let mut old_input = serde_json::to_value(unit(0, 0, 0..3, 0.0, 1.0)).unwrap();
        old_input
            .as_object_mut()
            .unwrap()
            .remove("acoustic_support");
        assert_eq!(
            serde_json::from_value::<AlignedTextUnit>(old_input)
                .unwrap()
                .acoustic_support,
            None
        );
    }

    #[test]
    fn equal_support_regions_do_not_prove_duplicate_word_identity() {
        let text = hypothesis("yes");
        let sources = [source(&text, 0), source(&text, 1)];
        let first = supported(&[(0.5, 1.0)]);
        let mut second = first.clone();
        second.reference.source.chunk_index = 1;
        let result = run(&sources, &[first, second], &turns(&[(0.0, 4.0, "A")])).unwrap();
        assert_eq!(result.units.len(), 2);
        assert!(result.exclusions.is_empty());
        assert!(
            result
                .warnings
                .iter()
                .any(|warning| matches!(warning, Warning::DuplicationCandidate { .. }))
        );
        assert!(
            result
                .units
                .iter()
                .all(|unit| unit.acoustic_interval.is_none())
        );
    }

    #[test]
    fn provisional_eligibility_and_actor_acceptance_are_separate_borrowed_views() {
        let text = hypothesis("yes");
        let sources = [source(&text, 0)];
        let input = supported(&[(0.5, 1.0), (3.0, 3.5)]);
        for activity in [
            turns(&[(0.0, 2.0, "A"), (2.0, 4.0, "B")]),
            turns(&[(0.0, 4.0, "A"), (3.1, 3.2, "B")]),
            turns(&[(0.0, 1.0, "A")]),
        ] {
            let result = run(&sources, std::slice::from_ref(&input), &activity).unwrap();
            assert!(result.units[0].eligibility_support().is_some());
            assert!(result.units[0].actor_supported_speech().is_none());
            assert_eq!(result.units[0].acoustic_interval, None);
        }
        let accepted = run(&sources, &[input], &turns(&[(0.0, 4.0, "A")])).unwrap();
        let view = accepted.units[0].actor_supported_speech().unwrap();
        assert_eq!(view.speaker, "A");
        assert!(std::ptr::eq(
            view.eligibility_support.reference,
            &accepted.units[0].reference
        ));
        assert!(std::ptr::eq(
            view.eligibility_support.support,
            accepted.units[0].acoustic_support.as_ref().unwrap()
        ));
        assert_eq!(
            view.eligibility_support.support.uncertainty_envelope,
            AcousticInterval {
                start: 0.0,
                end: 4.0
            }
        );
        assert_eq!(view.activity, accepted.units[0].activity);
        let mut rejected = supported(&[(0.5, 1.0)]);
        rejected.acoustic_support.as_mut().unwrap().eligibility = SupportEligibility::Rejected {
            reason: "literal match failed".into(),
        };
        let result = run(&sources, &[rejected], &turns(&[(0.0, 4.0, "A")])).unwrap();
        assert!(result.units[0].eligibility_support().is_none());
        assert!(result.units[0].actor_supported_speech().is_none());
    }
    fn run<'a>(
        sources: &'a [AsrSource<'a>],
        units: &[AlignedTextUnit],
        turns: &Diarization,
    ) -> Result<AttributionAssembly<'a>, AttributionError> {
        assemble(
            sources,
            units,
            turns,
            Provenance {
                audio_id: "audio".into(),
                alignment_revision: "align-v1".into(),
                activity_revision: "native-v1".into(),
            },
            GroupingPolicy::default(),
        )
    }

    fn run_bracketed<'a>(
        sources: &'a [AsrSource<'a>],
        units: &[AlignedTextUnit],
        activity: &Diarization,
    ) -> Result<AttributionAssembly<'a>, AttributionError> {
        assemble_with_actor_constraints(
            sources,
            units,
            activity,
            Provenance {
                audio_id: "audio".into(),
                alignment_revision: "align-v1".into(),
                activity_revision: "native-v1".into(),
            },
            GroupingPolicy::default(),
            ActorBracketingPolicy {
                calibration_revision: "pilot-v1".into(),
                ordered_sources: vec![OrderedSource {
                    reference: sources[0].reference.clone(),
                    text_order: SourceTextOrder::LiteralMonotonicRecognizedText,
                }],
            },
        )
    }

    fn bracket_units() -> Vec<AlignedTextUnit> {
        let mut units = vec![
            unit(0, 0, 0..3, 0.0, 1.0),
            unit(0, 1, 4..5, 1.0, 3.0),
            unit(0, 2, 6..9, 3.0, 4.0),
        ];
        units[1].timing = None;
        units
    }

    type ScopeTestWord = (Range<usize>, Option<(f64, f64)>);

    fn scope_units(id: &str, text: &str, words: &[ScopeTestWord]) -> Vec<AlignedTextUnit> {
        let mut mapped = Vec::new();
        let mut cursor = 0;
        for (range, timing) in words {
            if cursor < range.start {
                let mut format = unit(0, mapped.len(), cursor..range.start, 0.0, 1.0);
                format.reference.source.source_id = id.into();
                format.timing = None;
                format.kind = TextUnitKind::Formatting;
                mapped.push(format);
            }
            let mut lexical = unit(0, mapped.len(), range.clone(), 0.0, 1.0);
            lexical.reference.source.source_id = id.into();
            lexical.timing = timing.map(|(start, end)| UnitTiming {
                interval: AcousticInterval { start, end },
                space: TimeSpace::Global,
                granularity: TimingGranularity::VerifiedWord,
            });
            mapped.push(lexical);
            cursor = range.end;
        }
        if cursor < text.len() {
            let mut format = unit(0, mapped.len(), cursor..text.len(), 0.0, 1.0);
            format.reference.source.source_id = id.into();
            format.timing = None;
            format.kind = TextUnitKind::Formatting;
            mapped.push(format);
        }
        mapped
    }

    #[test]
    fn protected_review_scopes_support_one_two_and_five_alternatives_without_concatenation() {
        let canonical = hypothesis("yes!");
        for count in [1, 2, 5] {
            let sources: Vec<_> = (0..count)
                .map(|index| AsrSource {
                    reference: SourceRef {
                        source_id: format!("source-{index}"),
                        chunk_index: 0,
                    },
                    hypothesis: &canonical,
                    window: AcousticInterval {
                        start: 0.0,
                        end: 28.0,
                    },
                })
                .collect();
            let activity = turns(&[(0.0, 28.0, "A")]);
            let streams: Vec<_> = sources
                .iter()
                .map(|source| {
                    run(
                        std::slice::from_ref(source),
                        &scope_units(
                            &source.reference.source_id,
                            &canonical.text,
                            &[(0..3, Some((0.0, 1.0)))],
                        ),
                        &activity,
                    )
                    .unwrap()
                })
                .collect();
            let scopes = assemble_review_scopes(&streams).unwrap();
            assert_eq!(scopes.integration_state, ReviewIntegrationState::Ready);
            assert_eq!(scopes.scopes.len(), 1);
            let scope = &scopes.scopes[0];
            assert_eq!(scope.alternatives.len(), count);
            let projection = scope.protected_projection().unwrap();
            assert!(
                projection
                    .alternatives
                    .iter()
                    .all(|alternative| alternative.text == "yes!")
            );
            let serialized = serde_json::to_value(&projection).unwrap();
            assert_eq!(
                serialized
                    .as_object()
                    .unwrap()
                    .keys()
                    .cloned()
                    .collect::<Vec<_>>(),
                ["alternatives", "scope_id"]
            );
            for alternative in serialized["alternatives"].as_array().unwrap() {
                assert_eq!(
                    alternative
                        .as_object()
                        .unwrap()
                        .keys()
                        .cloned()
                        .collect::<Vec<_>>(),
                    ["source_ref", "text", "unit_ids"]
                );
            }
            let link = scope.reviewed_text_link("Yes.");
            assert_eq!(link.source_units.len(), count * 2);
            assert_eq!(link.edited_text, "Yes.");
            assert_eq!(link.scope_id, scope.id);
        }
    }

    #[test]
    fn common_review_handles_unequal_segmentation_and_preserves_source_projections() {
        let first = hypothesis("hello world");
        let second = hypothesis("helloworld");
        let sources = [
            AsrSource {
                reference: SourceRef {
                    source_id: "first".into(),
                    chunk_index: 0,
                },
                hypothesis: &first,
                window: AcousticInterval {
                    start: 0.0,
                    end: 28.0,
                },
            },
            AsrSource {
                reference: SourceRef {
                    source_id: "second".into(),
                    chunk_index: 0,
                },
                hypothesis: &second,
                window: AcousticInterval {
                    start: 0.0,
                    end: 28.0,
                },
            },
        ];
        let activity = turns(&[(0.0, 28.0, "A")]);
        let streams = [
            run(
                &sources[..1],
                &scope_units(
                    "first",
                    &first.text,
                    &[(0..5, Some((0.0, 1.0))), (6..11, Some((1.0, 2.0)))],
                ),
                &activity,
            )
            .unwrap(),
            run(
                &sources[1..],
                &scope_units("second", &second.text, &[(0..10, Some((0.0, 2.0)))]),
                &activity,
            )
            .unwrap(),
        ];
        let scopes = assemble_review_scopes(&streams).unwrap();
        assert_eq!(scopes.scopes.len(), 1);
        assert_eq!(scopes.scopes[0].status, ReviewScopeStatus::CommonSupported);
        assert_eq!(scopes.scopes[0].association_evidence.len(), 2);
        let projection = scopes.scopes[0].protected_projection().unwrap();
        assert_eq!(projection.alternatives[0].text, first.text);
        assert_eq!(projection.alternatives[1].text, second.text);
        let resumed = assemble_review_scopes(&streams).unwrap();
        assert_eq!(scopes.scopes[0].id, resumed.scopes[0].id);
    }

    #[test]
    fn review_scopes_never_use_text_agreement_or_other_source_actor_popularity() {
        let canonical = hypothesis("yes");
        let sources: Vec<_> = (0..5)
            .map(|index| AsrSource {
                reference: SourceRef {
                    source_id: format!("source-{index}"),
                    chunk_index: 0,
                },
                hypothesis: &canonical,
                window: AcousticInterval {
                    start: 0.0,
                    end: 28.0,
                },
            })
            .collect();
        let activity = turns(&[(0.0, 28.0, "A")]);
        let streams: Vec<_> = sources
            .iter()
            .enumerate()
            .map(|(index, source)| {
                run(
                    std::slice::from_ref(source),
                    &scope_units(
                        &source.reference.source_id,
                        &canonical.text,
                        &[(0..3, if index == 4 { None } else { Some((0.0, 1.0)) })],
                    ),
                    &activity,
                )
                .unwrap()
            })
            .collect();
        let scopes = assemble_review_scopes(&streams).unwrap();
        assert_eq!(scopes.scopes.len(), 2);
        let unknown = scopes
            .scopes
            .iter()
            .find(|scope| scope.status == ReviewScopeStatus::LocalUnresolved)
            .unwrap();
        assert_eq!(unknown.alternatives.len(), 1);
        assert!(
            unknown.alternatives[0].units[0]
                .actor_attribution
                .speaker()
                .is_none()
        );
        let all_unknown: Vec<_> = sources
            .iter()
            .map(|source| {
                run(
                    std::slice::from_ref(source),
                    &scope_units(
                        &source.reference.source_id,
                        &canonical.text,
                        &[(0..3, None)],
                    ),
                    &activity,
                )
                .unwrap()
            })
            .collect();
        let scopes = assemble_review_scopes(&all_unknown).unwrap();
        assert_eq!(scopes.integration_state, ReviewIntegrationState::Limited);
        assert_eq!(scopes.scopes.len(), 5);
        assert!(
            scopes
                .scopes
                .iter()
                .all(|scope| scope.status == ReviewScopeStatus::LocalUnresolved)
        );
        let before = assemble_review_scopes(&streams).unwrap();
        let before_ids: Vec<_> = before.scopes.iter().map(|scope| scope.id.clone()).collect();
        let mut reordered = streams;
        reordered.reverse();
        let after = assemble_review_scopes(&reordered).unwrap();
        assert_eq!(
            before_ids,
            after
                .scopes
                .iter()
                .map(|scope| scope.id.clone())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn activity_island_review_associates_disjoint_estimates_without_word_correspondence() {
        let first = hypothesis("a b");
        let second = hypothesis("c");
        let sources = [
            AsrSource {
                reference: SourceRef {
                    source_id: "first".into(),
                    chunk_index: 0,
                },
                hypothesis: &first,
                window: AcousticInterval {
                    start: 0.0,
                    end: 28.0,
                },
            },
            AsrSource {
                reference: SourceRef {
                    source_id: "second".into(),
                    chunk_index: 0,
                },
                hypothesis: &second,
                window: AcousticInterval {
                    start: 0.0,
                    end: 28.0,
                },
            },
        ];
        let native = turns(&[(0.0, 28.0, "A")]);
        let streams = [
            run(
                &sources[..1],
                &scope_units(
                    "first",
                    &first.text,
                    &[(0..1, Some((0.0, 1.0))), (2..3, Some((2.0, 3.0)))],
                ),
                &native,
            )
            .unwrap(),
            run(
                &sources[1..],
                &scope_units("second", &second.text, &[(0..1, Some((5.0, 6.0)))]),
                &native,
            )
            .unwrap(),
        ];
        let strict = assemble_review_scopes(&streams).unwrap();
        assert_eq!(strict.scopes.len(), 2);
        let island = assemble_review_scopes_with_activity(&streams, &native).unwrap();
        assert_eq!(island.integration_state, ReviewIntegrationState::Ready);
        assert_eq!(island.scopes.len(), 1);
        assert_eq!(island.scopes[0].status, ReviewScopeStatus::CommonSupported);
        assert!(island.scopes[0].association_evidence.is_empty());
        assert_eq!(
            island.scopes[0]
                .activity_island
                .as_ref()
                .unwrap()
                .native_turn_indices,
            [0]
        );
        let projection = island.scopes[0].protected_projection().unwrap();
        assert_eq!(projection.alternatives[0].text, "a b");
        assert_eq!(projection.alternatives[1].text, "c");
        assert_eq!(
            serde_json::to_value(projection)
                .unwrap()
                .as_object()
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn activity_island_review_preserves_native_pauses_short_interruptions_and_overlap() {
        let canonical = hypothesis("a b a");
        let sources: Vec<_> = ["first", "second"]
            .iter()
            .map(|id| AsrSource {
                reference: SourceRef {
                    source_id: (*id).into(),
                    chunk_index: 0,
                },
                hypothesis: &canonical,
                window: AcousticInterval {
                    start: 0.0,
                    end: 28.0,
                },
            })
            .collect();
        let words = [
            (0..1, Some((0.0, 0.5))),
            (2..3, Some((1.0, 1.1))),
            (4..5, Some((2.0, 2.5))),
        ];
        for native in [
            turns(&[(0.0, 0.9, "A"), (1.0, 1.1, "A"), (2.0, 3.0, "A")]),
            turns(&[(0.0, 1.0, "A"), (1.0, 1.1, "B"), (1.1, 3.0, "A")]),
            turns(&[(0.0, 3.0, "A"), (1.0, 1.1, "B")]),
        ] {
            let streams: Vec<_> = sources
                .iter()
                .map(|source| {
                    run(
                        std::slice::from_ref(source),
                        &scope_units(&source.reference.source_id, &canonical.text, &words),
                        &native,
                    )
                    .unwrap()
                })
                .collect();
            let scopes = assemble_review_scopes_with_activity(&streams, &native).unwrap();
            assert_eq!(scopes.scopes.len(), 3);
            assert!(
                scopes
                    .scopes
                    .iter()
                    .all(|scope| scope.status == ReviewScopeStatus::CommonSupported)
            );
            let islands: Vec<_> = scopes
                .scopes
                .iter()
                .map(|scope| &scope.activity_island.as_ref().unwrap().id)
                .collect();
            assert_eq!(islands.into_iter().collect::<BTreeSet<_>>().len(), 3);
            if native.turns[1].speaker == "B" && native.turns[0].end == 3.0 {
                assert_eq!(
                    scopes.scopes[1].activity_island.as_ref().unwrap().speakers,
                    ["A", "B"]
                );
                assert!(
                    scopes.scopes[1].alternatives[0].units[0]
                        .actor_attribution
                        .speaker()
                        .is_none()
                );
            }
        }
    }

    #[test]
    fn activity_island_proof_requires_whole_envelope_and_actual_support_not_neighboring_words() {
        let canonical = hypothesis("yes");
        let sources: Vec<_> = ["first", "second"]
            .iter()
            .map(|id| AsrSource {
                reference: SourceRef {
                    source_id: (*id).into(),
                    chunk_index: 0,
                },
                hypothesis: &canonical,
                window: AcousticInterval {
                    start: 0.0,
                    end: 28.0,
                },
            })
            .collect();
        let native = turns(&[(0.0, 1.0, "A"), (1.0, 1.1, "B"), (1.1, 4.0, "A")]);
        let streams: Vec<_> = sources
            .iter()
            .map(|source| {
                let mut input = supported(&[(0.5, 0.7)]);
                input.reference.source = source.reference.clone();
                // The prior support policy checks observed regions, not whole-envelope ownership.
                run(std::slice::from_ref(source), &[input], &native).unwrap()
            })
            .collect();
        let scopes = assemble_review_scopes_with_activity(&streams, &native).unwrap();
        assert_eq!(scopes.integration_state, ReviewIntegrationState::Limited);
        assert!(
            scopes
                .scopes
                .iter()
                .all(|scope| scope.status != ReviewScopeStatus::CommonSupported)
        );
        assert!(
            scopes
                .limitations
                .iter()
                .any(|limit| limit.issue == ReviewIntegrationIssue::NoUniqueActivityIsland)
        );
        let streams: Vec<_> = sources
            .iter()
            .map(|source| {
                run(
                    std::slice::from_ref(source),
                    &scope_units(
                        &source.reference.source_id,
                        &canonical.text,
                        &[(0..3, None)],
                    ),
                    &native,
                )
                .unwrap()
            })
            .collect();
        let scopes = assemble_review_scopes_with_activity(&streams, &native).unwrap();
        assert!(
            scopes
                .scopes
                .iter()
                .all(|scope| scope.status == ReviewScopeStatus::LocalUnresolved
                    && scope.activity_island.is_none())
        );
    }

    #[test]
    fn continuous_island_cannot_join_text_across_an_unsupported_source_gap() {
        let canonical = hypothesis("a x b");
        let sources: Vec<_> = ["first", "second"]
            .iter()
            .map(|id| AsrSource {
                reference: SourceRef {
                    source_id: (*id).into(),
                    chunk_index: 0,
                },
                hypothesis: &canonical,
                window: AcousticInterval {
                    start: 0.0,
                    end: 28.0,
                },
            })
            .collect();
        let native = turns(&[(0.0, 28.0, "A")]);
        let streams = [
            run(
                &sources[..1],
                &scope_units(
                    "first",
                    &canonical.text,
                    &[
                        (0..1, Some((0.0, 1.0))),
                        (2..3, None),
                        (4..5, Some((2.0, 3.0))),
                    ],
                ),
                &native,
            )
            .unwrap(),
            run(
                &sources[1..],
                &scope_units(
                    "second",
                    &canonical.text,
                    &[
                        (0..1, Some((0.0, 1.0))),
                        (2..3, Some((1.0, 2.0))),
                        (4..5, Some((2.0, 3.0))),
                    ],
                ),
                &native,
            )
            .unwrap(),
        ];
        let scopes = assemble_review_scopes_with_activity(&streams, &native).unwrap();
        assert_eq!(scopes.integration_state, ReviewIntegrationState::Limited);
        assert!(
            scopes
                .limitations
                .iter()
                .any(|limit| limit.issue == ReviewIntegrationIssue::NonContiguousAlternative)
        );
        let unknown = scopes
            .scopes
            .iter()
            .find(|scope| scope.status == ReviewScopeStatus::LocalUnresolved)
            .unwrap();
        assert_eq!(
            unknown.protected_projection().unwrap().alternatives[0].text,
            "x "
        );
        assert!(unknown.activity_island.is_none());
        assert!(
            unknown.alternatives[0].units[0]
                .actor_attribution
                .speaker()
                .is_none()
        );
        let reconstructed = scopes
            .scopes
            .iter()
            .flat_map(|scope| scope.protected_projection().unwrap().alternatives)
            .filter(|alternative| alternative.source_ref == &sources[0].reference)
            .map(|alternative| alternative.text)
            .collect::<Vec<_>>()
            .concat();
        assert_eq!(reconstructed, canonical.text);
    }

    #[test]
    fn common_review_localizes_short_reply_overlap_and_unsupported_words() {
        let canonical = hypothesis("a b a");
        let sources: Vec<_> = ["first", "second"]
            .iter()
            .map(|id| AsrSource {
                reference: SourceRef {
                    source_id: (*id).into(),
                    chunk_index: 0,
                },
                hypothesis: &canonical,
                window: AcousticInterval {
                    start: 0.0,
                    end: 28.0,
                },
            })
            .collect();
        let spans = [
            (0..1, Some((0.0, 1.0))),
            (2..3, Some((1.0, 1.1))),
            (4..5, Some((1.1, 2.0))),
        ];
        let activity = turns(&[(0.0, 1.0, "A"), (1.0, 1.1, "B"), (1.1, 28.0, "A")]);
        let streams: Vec<_> = sources
            .iter()
            .map(|source| {
                run(
                    std::slice::from_ref(source),
                    &scope_units(&source.reference.source_id, &canonical.text, &spans),
                    &activity,
                )
                .unwrap()
            })
            .collect();
        let scopes = assemble_review_scopes(&streams).unwrap();
        assert_eq!(scopes.scopes.len(), 3);
        assert!(
            scopes
                .scopes
                .iter()
                .all(|scope| scope.status == ReviewScopeStatus::CommonSupported)
        );
        let mut missing = spans.clone();
        missing[1].1 = None;
        let streams = [
            run(
                &sources[..1],
                &scope_units("first", &canonical.text, &spans),
                &activity,
            )
            .unwrap(),
            run(
                &sources[1..],
                &scope_units("second", &canonical.text, &missing),
                &activity,
            )
            .unwrap(),
        ];
        let scopes = assemble_review_scopes(&streams).unwrap();
        let unknown = scopes
            .scopes
            .iter()
            .find(|scope| scope.status == ReviewScopeStatus::LocalUnresolved)
            .unwrap();
        assert_eq!(unknown.alternatives.len(), 1);
        assert_eq!(
            unknown.protected_projection().unwrap().alternatives[0].text,
            "b "
        );
        assert!(
            unknown.alternatives[0].units[0]
                .actor_attribution
                .speaker()
                .is_none()
        );
        let overlap = turns(&[(0.0, 28.0, "A"), (1.0, 1.1, "B")]);
        let streams: Vec<_> = sources
            .iter()
            .map(|source| {
                run(
                    std::slice::from_ref(source),
                    &scope_units(&source.reference.source_id, &canonical.text, &spans),
                    &overlap,
                )
                .unwrap()
            })
            .collect();
        let scopes = assemble_review_scopes(&streams).unwrap();
        let simultaneous = &scopes.scopes[1];
        assert_eq!(simultaneous.status, ReviewScopeStatus::CommonSupported);
        assert_eq!(
            simultaneous.alternatives[0].units[0].status,
            AttributionStatus::Simultaneous
        );
        assert!(
            simultaneous.alternatives[0].units[0]
                .actor_attribution
                .speaker()
                .is_none()
        );
    }

    #[test]
    fn common_review_refuses_partial_conflicting_or_reordered_association() {
        let first = hypothesis("a b");
        let second = hypothesis("a");
        let sources = [
            AsrSource {
                reference: SourceRef {
                    source_id: "first".into(),
                    chunk_index: 0,
                },
                hypothesis: &first,
                window: AcousticInterval {
                    start: 0.0,
                    end: 28.0,
                },
            },
            AsrSource {
                reference: SourceRef {
                    source_id: "second".into(),
                    chunk_index: 0,
                },
                hypothesis: &second,
                window: AcousticInterval {
                    start: 0.0,
                    end: 28.0,
                },
            },
        ];
        let activity = turns(&[(0.0, 28.0, "A")]);
        let streams = [
            run(
                &sources[..1],
                &scope_units(
                    "first",
                    &first.text,
                    &[(0..1, Some((0.0, 1.0))), (2..3, Some((2.0, 3.0)))],
                ),
                &activity,
            )
            .unwrap(),
            run(
                &sources[1..],
                &scope_units("second", &second.text, &[(0..1, Some((0.0, 1.0)))]),
                &activity,
            )
            .unwrap(),
        ];
        let scopes = assemble_review_scopes(&streams).unwrap();
        assert!(
            scopes
                .scopes
                .iter()
                .all(|scope| scope.status == ReviewScopeStatus::SourceSupported)
        );
        assert!(scopes.limitations.iter().any(
            |limitation| limitation.issue == ReviewIntegrationIssue::InsufficientSharedSupport
        ));
        let streams = [
            run(
                &sources[..1],
                &scope_units(
                    "first",
                    &first.text,
                    &[(0..1, Some((0.0, 1.0))), (2..3, Some((1.0, 2.0)))],
                ),
                &activity,
            )
            .unwrap(),
            run(
                &sources[1..],
                &scope_units("second", &second.text, &[(0..1, Some((0.0, 2.0)))]),
                &turns(&[(0.0, 28.0, "B")]),
            )
            .unwrap(),
        ];
        let scopes = assemble_review_scopes(&streams).unwrap();
        assert!(
            scopes.limitations.iter().any(|limitation| limitation.issue
                == ReviewIntegrationIssue::ConflictingActivityEvidence)
        );
        let second = hypothesis("b a");
        let reversed_sources = [AsrSource {
            reference: sources[1].reference.clone(),
            hypothesis: &second,
            window: sources[1].window,
        }];
        let activity = turns(&[(0.0, 1.0, "A"), (1.0, 28.0, "B")]);
        let streams = [
            run(
                &sources[..1],
                &scope_units(
                    "first",
                    &first.text,
                    &[(0..1, Some((0.0, 1.0))), (2..3, Some((1.0, 2.0)))],
                ),
                &activity,
            )
            .unwrap(),
            run(
                &reversed_sources,
                &scope_units(
                    "second",
                    &second.text,
                    &[(0..1, Some((1.0, 2.0))), (2..3, Some((0.0, 1.0)))],
                ),
                &activity,
            )
            .unwrap(),
        ];
        assert!(matches!(
            assemble_review_scopes(&streams),
            Err(AttributionError::ReviewScopeContract(
                ReviewIntegrationIssue::CrossSourceOrderConflict
            ))
        ));
    }

    #[test]
    fn review_scope_conservation_keeps_uncertain_repetition_and_explicit_duplicate_exclusions() {
        let canonical = hypothesis("yes");
        let sources = [source(&canonical, 0), source(&canonical, 1)];
        let activity = turns(&[(0.0, 28.0, "A")]);
        let stream = run(
            &sources,
            &[unit(0, 0, 0..3, 0.0, 1.0), unit(1, 0, 0..3, 0.0, 1.0)],
            &activity,
        )
        .unwrap();
        let scopes = assemble_review_scopes(std::slice::from_ref(&stream)).unwrap();
        assert_eq!(scopes.exclusions.len(), 1);
        assert_eq!(scopes.scopes.len(), 1);
        let stream = run(
            &sources,
            &[unit(0, 0, 0..3, 0.0, 1.0), unit(1, 0, 0..3, 0.1, 1.0)],
            &activity,
        )
        .unwrap();
        let scopes = assemble_review_scopes(std::slice::from_ref(&stream)).unwrap();
        assert!(scopes.exclusions.is_empty());
        assert_eq!(scopes.scopes.len(), 2);
        assert!(scopes.limitations.iter().any(|limitation| limitation.issue
            == ReviewIntegrationIssue::UncertainCrossWindowDuplication));
        let stream = run(
            &sources,
            &[unit(0, 0, 0..3, 0.0, 1.0), unit(1, 0, 0..3, 2.0, 3.0)],
            &activity,
        )
        .unwrap();
        let scopes = assemble_review_scopes(std::slice::from_ref(&stream)).unwrap();
        assert!(scopes.exclusions.is_empty());
        assert_eq!(scopes.scopes.len(), 2);
        let incomplete = hypothesis("yes!");
        let sources = [source(&incomplete, 0)];
        let stream = run(&sources, &[unit(0, 0, 0..3, 0.0, 1.0)], &activity).unwrap();
        assert!(matches!(
            assemble_review_scopes(std::slice::from_ref(&stream)),
            Err(AttributionError::ReviewScopeContract(
                ReviewIntegrationIssue::IncompleteSourceCoverage
            ))
        ));
    }

    fn worker_fixture() -> (Hypothesis, WorkerAlignmentOutput, WorkerExpectedIdentity) {
        let canonical = hypothesis("да x!");
        let source_sha = text_sha256(&canonical.text);
        let expected = WorkerExpectedIdentity {
            audio_sha256: text_sha256("audio"),
            tdt_source_text_sha256: text_sha256("tdt"),
            output_revision: "worker-test-v1".into(),
        };
        let evidence = serde_json::json!({
            "source_id": "worker-source", "source_text_sha256": source_sha,
            "text_byte_range": [0,4], "audio_sha256": expected.audio_sha256,
            "tdt_source_text_sha256": expected.tdt_source_text_sha256,
        });
        let output = serde_json::from_value(serde_json::json!({
            "schema_version":1, "kind":"canonical_acoustic_support",
            "audio":{"sha256":expected.audio_sha256,"local_window":[0.0,4.0],
                "global_offset":10.0,"global_window":[10.0,14.0]},
            "coordinates":{"unit":"seconds","origin":"input_wav_start","global_offset":10.0},
            "presenceUnverified":true,"certified_word_timing_count":0,
            "model_provenance":{"vad":{"sha256":text_sha256("vad")}},
            "sources":[{
                "source_id":"worker-source","source_text_sha256":source_sha,"text":canonical.text,
                "format_refs":[
                    {"kind":"lexical","text":"да","char_range":[0,2],"byte_range":[0,4]},
                    {"kind":"format","text":" ","char_range":[2,3],"byte_range":[4,5]},
                    {"kind":"lexical","text":"x","char_range":[3,4],"byte_range":[5,6]},
                    {"kind":"format","text":"!","char_range":[4,5],"byte_range":[6,7]}
                ],
                "units":[
                    {"kind":"lexical","text":"да","char_range":[0,2],"byte_range":[0,4],"index":0,
                        "word_start":null,"word_end":null,"candidate_proposals":[
                            {"algorithm":"candidate-one","speech_support_regions":[{"start":0.5,"end":1.0}],
                                "uncertainty_envelope":[0.0,2.0],"quality":{"presenceUnverified":true,
                                    "fullWordPresence":false,"tdt_forced_anchors":[0.0,0.5]},"evidence":evidence},
                            {"algorithm":"candidate-two","speech_support_regions":[{"start":0.8,"end":1.5}],
                                "uncertainty_envelope":[0.2,2.5],"quality":{"presenceUnverified":true,
                                    "fullWordPresence":false,"tdt_forced_anchors":[0.5]},"evidence":evidence}
                        ],"speech_support_regions":[{"start":0.5,"end":1.5}],
                        "global_speech_support_regions":[{"start":10.5,"end":11.5}],
                        "uncertainty_envelope":[0.0,2.5],"global_uncertainty_envelope":[10.0,12.5],
                        "quality_rejections":[],"presenceUnverified":true,"timestamp_precision":"speech_supported_unit"},
                    {"kind":"lexical","text":"x","char_range":[3,4],"byte_range":[5,6],"index":1,
                        "word_start":null,"word_end":null,"candidate_proposals":[],"speech_support_regions":[],
                        "global_speech_support_regions":[],"uncertainty_envelope":null,
                        "global_uncertainty_envelope":null,"quality_rejections":["no_forced_literal_match"],
                        "presenceUnverified":true,"timestamp_precision":"unresolved"}
                ]
            }]
        })).unwrap();
        (canonical, output, expected)
    }

    #[test]
    fn xlsr_bridge_checks_identity_frames_provenance_and_unverified_claims() {
        let (canonical, mut output, expected) = worker_fixture();
        output.model_provenance["xlsr"] = serde_json::json!({
            "directory":"/pinned/xlsr",
            "model_id":"jonatasgrosman/wav2vec2-large-xlsr-53-german",
            "revision":"4b8a02957378d0f2da2ef74091156b032c485a89",
            "license":"Apache-2.0", "languages":["de"], "score_boundary":-8.30246553365141,
            "manifest":{"path":"/pinned/manifest.json","sha256":text_sha256("manifest")},
            "files":{"pytorch_model.bin":"bff6d75ab89d8ca9cd103df9beb9c10f547501cf5a34aeabea1c8d736c1b81cb"},
            "calibration":{"provenance":"synthetic frozen boundary"}
        });
        let lexical = &mut output.sources[0].units[0];
        let evidence = lexical.candidate_proposals[0].evidence.clone();
        let proposal: WorkerProposal = serde_json::from_value(serde_json::json!({
            "algorithm":"xlsr_delimited_greedy_ctc_vad",
            "speech_support_regions":[{"start":0.16,"end":0.305}],
            "uncertainty_envelope":[0.16,0.305],
            "quality":{"presenceUnverified":true,"fullWordPresence":false,
                "phonetic_identity":"delimiter_supported_presence_unverified",
                "mean_log_character_score":-0.1,"tdt_self_consistency":null,
                "forced_character_support":[[0.2,0.225],[0.24,0.265]],
                "greedy_character_support":[[0.2,0.225],[0.24,0.265]],
                "left_delimiter":[0.16,0.185],"right_delimiter":[0.28,0.305]},
            "evidence":{"source_id":evidence.source_id,"source_text_sha256":evidence.source_text_sha256,
                "text_byte_range":evidence.text_byte_range,"audio_sha256":evidence.audio_sha256,
                "tdt_source_text_sha256":null}
        })).unwrap();
        lexical.speech_support_regions = proposal.speech_support_regions.clone();
        lexical.global_speech_support_regions = vec![AcousticInterval {
            start: 10.16,
            end: 10.305,
        }];
        lexical.uncertainty_envelope = Some(proposal.uncertainty_envelope);
        lexical.global_uncertainty_envelope = Some([10.16, 10.305]);
        lexical.candidate_proposals = vec![proposal];
        let sources = [AsrSource {
            reference: SourceRef {
                source_id: "worker-source".into(),
                chunk_index: 7,
            },
            hypothesis: &canonical,
            window: AcousticInterval {
                start: 10.0,
                end: 14.0,
            },
        }];
        assert!(convert_worker_alignment(&output, &sources, &expected).is_ok());
        // Adjacent frames share 5 ms of receptive-field support, not a CTC frame.
        let mut adjacent = output.clone();
        adjacent.sources[0].units[0].candidate_proposals[0]
            .quality
            .forced_character_support
            .as_mut()
            .unwrap()[1] = [0.24, 0.285];
        assert!(convert_worker_alignment(&adjacent, &sources, &expected).is_ok());
        for support_kind in ["forced", "greedy"] {
            let mut overlapping = adjacent.clone();
            let quality = &mut overlapping.sources[0].units[0].candidate_proposals[0].quality;
            let supports = match support_kind {
                "forced" => quality.forced_character_support.as_mut().unwrap(),
                "greedy" => quality.greedy_character_support.as_mut().unwrap(),
                _ => unreachable!(),
            };
            supports[1] = [0.24, 0.305];
            assert!(
                matches!(
                    convert_worker_alignment(&overlapping, &sources, &expected),
                    Err(AttributionError::WorkerContract(
                        WorkerContractViolation::ProposalConsistency
                    ))
                ),
                "{support_kind} character must not occupy the right delimiter's frame"
            );
        }
        for mutation in 0..18 {
            let mut broken = output.clone();
            let proposal = &mut broken.sources[0].units[0].candidate_proposals[0];
            match mutation {
                0 => proposal.evidence.source_id = "other".into(),
                1 => proposal.evidence.source_text_sha256 = text_sha256("other"),
                2 => proposal.evidence.text_byte_range = [0, 2],
                3 => proposal.evidence.audio_sha256 = text_sha256("other"),
                4 => proposal.quality.full_word_presence = true,
                5 => proposal.quality.mean_log_character_score = Some(-8.30246553365141),
                6 => proposal.quality.left_delimiter = None,
                7 => {
                    proposal.quality.forced_character_support.as_mut().unwrap()[0] = [0.201, 0.225]
                }
                8 => proposal.quality.greedy_character_support.as_mut().unwrap()[0] = [0.22, 0.245],
                9 => proposal.uncertainty_envelope = [0.2, 0.305],
                10 => broken.model_provenance["xlsr"]["license"] = serde_json::json!("other"),
                11 => {
                    broken.model_provenance["xlsr"]["files"]["pytorch_model.bin"] =
                        serde_json::json!(text_sha256("other"))
                }
                12 => proposal.quality.additional_evidence.clear(),
                13 => {
                    proposal
                        .quality
                        .forced_character_support
                        .as_mut()
                        .unwrap()
                        .pop();
                }
                14 => proposal.quality.right_delimiter = Some([0.22, 0.245]),
                15 => proposal.quality.mean_log_character_score = Some(f64::NAN),
                16 => proposal.quality.presence_unverified = false,
                17 => {
                    broken.model_provenance["xlsr"]["manifest"]["sha256"] =
                        serde_json::json!("invalid")
                }
                _ => unreachable!(),
            }
            assert!(
                convert_worker_alignment(&broken, &sources, &expected).is_err(),
                "mutation {mutation}"
            );
        }
    }

    #[test]
    fn worker_bridge_accepts_empty_unknown_language_without_loosening_partition() {
        let (_, mut output, expected) = worker_fixture();
        let canonical = hypothesis("");
        let wire = &mut output.sources[0];
        wire.text.clear();
        wire.source_text_sha256 = text_sha256("");
        wire.language = Some("unknown".into());
        wire.format_refs.clear();
        wire.units.clear();
        let sources = [AsrSource {
            reference: SourceRef {
                source_id: "worker-source".into(),
                chunk_index: 0,
            },
            hypothesis: &canonical,
            window: AcousticInterval {
                start: 10.0,
                end: 14.0,
            },
        }];
        let mapped = convert_worker_alignment(&output, &sources, &expected).unwrap();
        assert!(mapped[0].units.is_empty());
        assert!(canonical.language.is_none());
        let mut known = hypothesis("");
        known.language = Some("de".into());
        let known_sources = [AsrSource {
            reference: sources[0].reference.clone(),
            hypothesis: &known,
            window: sources[0].window,
        }];
        assert!(convert_worker_alignment(&output, &known_sources, &expected).is_err());
        output.sources[0].language = Some("de".into());
        assert!(convert_worker_alignment(&output, &known_sources, &expected).is_ok());
        output.sources[0].language = Some("en".into());
        assert!(convert_worker_alignment(&output, &known_sources, &expected).is_err());
        let nonempty = hypothesis("x");
        output.sources[0].text = "x".into();
        output.sources[0].source_text_sha256 = text_sha256("x");
        let nonempty_sources = [AsrSource {
            reference: sources[0].reference.clone(),
            hypothesis: &nonempty,
            window: sources[0].window,
        }];
        assert!(matches!(
            convert_worker_alignment(&output, &nonempty_sources, &expected),
            Err(AttributionError::WorkerContract(
                WorkerContractViolation::SourcePartition
            ))
        ));
        assert!(matches!(
            convert_worker_alignment(&output, &[], &expected),
            Err(AttributionError::WorkerContract(
                WorkerContractViolation::SourceIdentity
            ))
        ));
    }

    #[test]
    fn worker_bridge_preserves_utf8_formatting_unmatched_words_and_whole_envelope() {
        let (canonical, output, expected) = worker_fixture();
        let sources = [AsrSource {
            reference: SourceRef {
                source_id: "worker-source".into(),
                chunk_index: 7,
            },
            hypothesis: &canonical,
            window: AcousticInterval {
                start: 10.0,
                end: 14.0,
            },
        }];
        let mapped = convert_worker_alignment(&output, &sources, &expected).unwrap();
        assert_eq!(mapped.len(), 1);
        assert_eq!(mapped[0].source.chunk_index, 7);
        assert_eq!(mapped[0].units.len(), 4);
        let support = mapped[0].units[0].acoustic_support.as_ref().unwrap();
        assert_eq!(
            support.regions,
            [AcousticInterval {
                start: 10.5,
                end: 11.5
            }]
        );
        assert_eq!(
            support.uncertainty_envelope,
            AcousticInterval {
                start: 10.0,
                end: 12.5
            }
        );
        assert!(mapped[0].units.iter().all(|unit| unit.timing.is_none()));
        assert_eq!(mapped[0].units[2].reference.token_byte_range, 5..6);
        assert_eq!(
            mapped[0].units[2].quality_rejections,
            ["no_forced_literal_match"]
        );
        assert!(mapped[0].units[2].acoustic_support.is_none());
        let assembled = run(
            &sources,
            &mapped[0].units,
            &turns(&[(10.0, 12.0, "A"), (12.0, 14.0, "B")]),
        )
        .unwrap();
        assert_eq!(
            assembled.units[0].status,
            AttributionStatus::SequentialBoundary
        );
        assert_eq!(assembled.units[2].status, AttributionStatus::Unaligned);
        assert!(assembled.units[2].actor_attribution.speaker().is_none());
        assert_eq!(
            assembled
                .units
                .iter()
                .map(|unit| &canonical.text[unit.reference.token_byte_range.clone()])
                .collect::<Vec<_>>()
                .concat(),
            canonical.text
        );
        assembled.persisted().validate_sources(&sources).unwrap();
    }

    #[test]
    fn worker_bridge_rejects_source_partition_coordinates_and_unmatched_contract_mutations() {
        let (canonical, output, expected) = worker_fixture();
        let sources = [AsrSource {
            reference: SourceRef {
                source_id: "worker-source".into(),
                chunk_index: 0,
            },
            hypothesis: &canonical,
            window: AcousticInterval {
                start: 10.0,
                end: 14.0,
            },
        }];
        let mut mutations = Vec::new();
        let mut broken = output.clone();
        broken.schema_version = 2;
        mutations.push(broken);
        let mut broken = output.clone();
        broken.audio.global_offset = f64::NAN;
        mutations.push(broken);
        let mut broken = output.clone();
        broken.audio.sha256 = text_sha256("wrong audio");
        mutations.push(broken);
        let mut broken = output.clone();
        broken.sources[0].source_text_sha256 = text_sha256("changed source");
        mutations.push(broken);
        let mut broken = output.clone();
        broken.sources[0].format_refs[0].byte_range[1] = 1;
        mutations.push(broken);
        let mut broken = output.clone();
        broken.sources[0].format_refs[1].char_range = [1, 3];
        mutations.push(broken);
        let mut broken = output.clone();
        broken.sources[0].format_refs.remove(1);
        mutations.push(broken);
        let mut broken = output.clone();
        broken.sources[0].units[1].index = 0;
        mutations.push(broken);
        let mut broken = output.clone();
        broken.sources[0].units[1].quality_rejections.clear();
        mutations.push(broken);
        let mut broken = output.clone();
        broken.sources[0].units[1].uncertainty_envelope = Some([0.0, 4.0]);
        mutations.push(broken);
        let mut broken = output.clone();
        broken.sources[0].units[0].word_start = Some(0.5);
        mutations.push(broken);
        let mut broken = output.clone();
        broken.sources[0].units[0].global_speech_support_regions[0].start = 10.4;
        mutations.push(broken);
        let mut broken = output.clone();
        broken.sources[0].units[0].candidate_proposals[0]
            .evidence
            .text_byte_range = [1, 4];
        mutations.push(broken);
        let mut broken = output.clone();
        broken.sources[0].units[0].candidate_proposals[0]
            .quality
            .mean_log_character_score = Some(f64::INFINITY);
        mutations.push(broken);
        let mut broken = output.clone();
        broken.sources[0].units[0].candidate_proposals[0]
            .quality
            .tdt_forced_anchors = Some(vec![1.0, 0.5]);
        mutations.push(broken);
        for bounds in [
            (f64::NAN, 1.0),
            (-1.0, 1.0),
            (2.0, 1.0),
            (0.0, f64::INFINITY),
        ] {
            let mut broken = output.clone();
            broken.sources[0].units[0].candidate_proposals[0].speech_support_regions[0] =
                AcousticInterval {
                    start: bounds.0,
                    end: bounds.1,
                };
            mutations.push(broken);
        }
        for broken in mutations {
            assert!(matches!(
                convert_worker_alignment(&broken, &sources, &expected),
                Err(AttributionError::WorkerContract(_))
            ));
        }
        let mut broken = output.clone();
        broken.sources.push(broken.sources[0].clone());
        assert!(convert_worker_alignment(&broken, &sources, &expected).is_err());
        let changed = hypothesis("да y!");
        let mutated_source = [AsrSource {
            reference: sources[0].reference.clone(),
            hypothesis: &changed,
            window: sources[0].window,
        }];
        assert!(convert_worker_alignment(&output, &mutated_source, &expected).is_err());
    }

    #[test]
    fn worker_bridge_keeps_identical_text_alternatives_independent() {
        let (canonical, mut output, expected) = worker_fixture();
        let mut alternative = output.sources[0].clone();
        alternative.source_id = "second-source".into();
        for unit in &mut alternative.units {
            for proposal in &mut unit.candidate_proposals {
                proposal.evidence.source_id = alternative.source_id.clone();
            }
        }
        output.sources.push(alternative);
        let sources: Vec<_> = ["worker-source", "second-source"]
            .iter()
            .map(|id| AsrSource {
                reference: SourceRef {
                    source_id: (*id).into(),
                    chunk_index: 0,
                },
                hypothesis: &canonical,
                window: AcousticInterval {
                    start: 10.0,
                    end: 14.0,
                },
            })
            .collect();
        let mapped = convert_worker_alignment(&output, &sources, &expected).unwrap();
        assert_eq!(mapped.len(), 2);
        assert!(mapped.iter().all(|mapping| mapping.units.len() == 4));
        assert_ne!(
            mapped[0].units[0].reference.source,
            mapped[1].units[0].reference.source
        );
    }

    #[test]
    fn actor_only_composite_rejects_other_actor_in_silent_envelope_and_uncovered_support() {
        let text = hypothesis("yes");
        let sources = [source(&text, 0)];
        let mut input = supported(&[(0.5, 1.0), (3.0, 3.5)]);
        input.acoustic_support.as_mut().unwrap().eligibility =
            SupportEligibility::ActorOnlyCompositeProposal;
        let result = run(
            &sources,
            std::slice::from_ref(&input),
            &turns(&[(0.0, 1.5, "A"), (1.5, 1.6, "B"), (1.6, 4.0, "A")]),
        )
        .unwrap();
        assert_eq!(
            result.units[0].status,
            AttributionStatus::SequentialBoundary
        );
        assert!(result.units[0].actor_supported_speech().is_none());
        assert_eq!(
            result.units[0].presence_status,
            PresenceStatus::UnverifiedRecognition
        );
        let overlap = run(
            &sources,
            std::slice::from_ref(&input),
            &turns(&[(0.0, 4.0, "A"), (1.5, 1.6, "B")]),
        )
        .unwrap();
        assert_eq!(overlap.units[0].status, AttributionStatus::Simultaneous);
        let missing = run(
            &sources,
            std::slice::from_ref(&input),
            &turns(&[(0.5, 0.9, "A"), (3.0, 3.5, "A")]),
        )
        .unwrap();
        assert_eq!(missing.units[0].status, AttributionStatus::Missing);
        let accepted = run(&sources, &[input], &turns(&[(0.0, 4.0, "A")])).unwrap();
        assert!(accepted.units[0].actor_supported_speech().is_some());
        assert_eq!(
            accepted.units[0].presence_status,
            PresenceStatus::UnverifiedRecognition
        );
        assert_eq!(accepted.units[0].acoustic_interval, None);
    }

    #[test]
    fn overlapping_support_and_formatting_group_without_inventing_word_timing() {
        let text = hypothesis("a, b!");
        let sources = [source(&text, 0)];
        let mut first = supported(&[(0.5, 2.0)]);
        first.reference.token_byte_range = 0..1;
        let mut second = supported(&[(1.5, 3.0)]);
        second.reference.unit_index = 2;
        second.reference.token_byte_range = 3..4;
        for unit in [&mut first, &mut second] {
            unit.acoustic_support.as_mut().unwrap().eligibility =
                SupportEligibility::ActorOnlyCompositeProposal;
        }
        let mut comma = unit(0, 1, 1..3, 0.0, 1.0);
        comma.timing = None;
        comma.kind = TextUnitKind::Formatting;
        let mut trailing = unit(0, 3, 4..5, 0.0, 1.0);
        trailing.timing = None;
        trailing.kind = TextUnitKind::Formatting;
        let inputs = [first, comma.clone(), second, trailing];
        let result = run(&sources, &inputs, &turns(&[(0.0, 4.0, "A")])).unwrap();
        assert_eq!(result.utterances.len(), 1);
        assert_eq!(result.utterances[0].unit_ids.len(), 4);
        assert!(
            result
                .units
                .iter()
                .all(|unit| unit.acoustic_interval.is_none())
        );
        assert_eq!(
            result.units[1].actor_attribution,
            ActorAttribution::Unresolved
        );
        let mut invalid = comma;
        invalid.reference.token_byte_range = 0..1;
        assert!(matches!(
            run(&sources, &[invalid], &turns(&[])),
            Err(AttributionError::InvalidFormattingUnit(_))
        ));
        let mut cache = result.persisted();
        cache.units[0].reference.token_byte_range = 0..99;
        assert!(matches!(
            cache.validate_sources(&sources),
            Err(AttributionError::InvalidTextRange(_))
        ));
    }

    #[test]
    fn quality_rejections_survive_without_an_envelope_and_cannot_assert_support() {
        let text = hypothesis("yes");
        let sources = [source(&text, 0)];
        let mut input = unit(0, 0, 0..3, 0.0, 1.0);
        input.timing = None;
        input.quality_rejections = vec!["no_forced_literal_match".into()];
        let result =
            run_bracketed(&sources, &[input.clone()], &turns(&[(0.0, 28.0, "A")])).unwrap();
        assert_eq!(
            result.units[0].presence_status,
            PresenceStatus::RejectedByAlignment
        );
        assert_eq!(
            result.units[0].actor_attribution,
            ActorAttribution::Unresolved
        );
        assert!(result.warnings.iter().any(|warning| matches!(warning,
            Warning::AlignmentRejected { reasons, .. } if reasons == &input.quality_rejections)));
        result.persisted().validate_sources(&sources).unwrap();
        input.acoustic_support = supported(&[(0.5, 1.0)]).acoustic_support;
        assert!(matches!(
            run(&sources, &[input], &turns(&[(0.0, 28.0, "A")])),
            Err(AttributionError::ConflictingQualityEvidence(_))
        ));
    }

    #[test]
    fn ordered_actor_inference_is_opt_in_and_never_changes_word_presence_or_timing() {
        let text = hypothesis("one x two");
        let sources = [source(&text, 0)];
        let units = bracket_units();
        let activity = turns(&[(0.0, 28.0, "A")]);
        let default = run(&sources, &units, &activity).unwrap();
        assert_eq!(
            default.units[1].actor_attribution,
            ActorAttribution::Unresolved
        );
        let inferred = run_bracketed(&sources, &units, &activity).unwrap();
        let unknown = &inferred.units[1];
        assert_eq!(unknown.status, AttributionStatus::Unaligned);
        assert_eq!(unknown.acoustic_interval, None);
        assert_eq!(unknown.timing_granularity, None);
        assert!(unknown.acoustic_support.is_none());
        assert!(unknown.speakers.is_empty());
        assert_eq!(
            unknown.presence_status,
            PresenceStatus::UnverifiedRecognition
        );
        let ActorAttribution::OrderedAnchorConstraint(constraint) = &unknown.actor_attribution
        else {
            panic!("expected ordered constraint")
        };
        assert_eq!(constraint.speaker, "A");
        assert_eq!(
            constraint.uncertainty_window,
            AcousticInterval {
                start: 1.0,
                end: 3.0
            }
        );
        assert_eq!(
            constraint.bracketing_unit_ids,
            [inferred.units[0].id.clone(), inferred.units[2].id.clone()]
        );
        assert_eq!(inferred.units.len(), units.len());
        let cache = inferred.persisted();
        assert_eq!(cache.schema_version, 4);
        assert_eq!(
            serde_json::from_str::<PersistedAttribution>(&serde_json::to_string(&cache).unwrap())
                .unwrap(),
            cache
        );
    }

    #[test]
    fn ordered_constraints_reject_short_interruptions_overlap_and_different_bounds() {
        let text = hypothesis("one x two");
        let sources = [source(&text, 0)];
        for activity in [
            turns(&[(0.0, 1.5, "A"), (1.5, 1.6, "B"), (1.6, 28.0, "A")]),
            turns(&[(0.0, 28.0, "A"), (1.5, 1.6, "B")]),
            turns(&[(0.0, 2.0, "A"), (2.0, 28.0, "B")]),
        ] {
            let result = run_bracketed(&sources, &bracket_units(), &activity).unwrap();
            assert_eq!(
                result.units[1].actor_attribution,
                ActorAttribution::Unresolved
            );
            assert_eq!(result.units[1].status, AttributionStatus::Unaligned);
        }
    }

    #[test]
    fn no_anchor_no_actor_and_other_source_order_never_brackets() {
        let text = hypothesis("one x two");
        let sources = [source(&text, 0), source(&text, 1)];
        let mut units = bracket_units();
        for unit in &mut units {
            unit.timing = None;
        }
        let unknown = run_bracketed(&sources, &units, &turns(&[(0.0, 28.0, "A")])).unwrap();
        assert!(
            unknown
                .units
                .iter()
                .all(|unit| unit.actor_attribution == ActorAttribution::Unresolved)
        );
        let mut units = bracket_units();
        units[0].reference.source.chunk_index = 1;
        units[2].reference.source.chunk_index = 1;
        let isolated = run_bracketed(&sources, &units, &turns(&[(0.0, 28.0, "A")])).unwrap();
        assert_eq!(
            isolated.units[1].actor_attribution,
            ActorAttribution::Unresolved
        );
    }

    #[test]
    fn source_edges_need_at_least_one_observed_anchor_and_complete_actor_exclusion() {
        let text = hypothesis("one x two");
        let sources = [source(&text, 0)];
        let mut units = bracket_units();
        units[0].timing = None;
        let result = run_bracketed(&sources, &units, &turns(&[(0.0, 28.0, "A")])).unwrap();
        assert_eq!(result.units[0].actor_attribution.speaker(), Some("A"));
        let interrupted = run_bracketed(
            &sources,
            &units,
            &turns(&[(0.0, 0.1, "B"), (0.1, 28.0, "A")]),
        )
        .unwrap();
        assert_eq!(
            interrupted.units[0].actor_attribution,
            ActorAttribution::Unresolved
        );
        units[0].timing = Some(UnitTiming {
            interval: AcousticInterval {
                start: 0.0,
                end: 1.0,
            },
            space: TimeSpace::Global,
            granularity: TimingGranularity::VerifiedWord,
        });
        units[2].timing = None;
        let suffix = run_bracketed(&sources, &units, &turns(&[(0.0, 28.0, "A")])).unwrap();
        assert_eq!(suffix.units[2].actor_attribution.speaker(), Some("A"));
    }

    #[test]
    fn supported_anchor_uses_uncertainty_envelope_not_vad_edges_as_word_ends() {
        let text = hypothesis("one x two");
        let sources = [source(&text, 0)];
        let mut units = bracket_units();
        for (index, regions) in [(0, vec![(0.5, 0.7)]), (2, vec![(3.5, 3.7)])] {
            units[index].timing = None;
            units[index].acoustic_support = supported(&regions).acoustic_support;
        }
        let result = run_bracketed(
            &sources,
            &units,
            &turns(&[(0.0, 1.5, "A"), (1.5, 1.6, "B"), (1.6, 28.0, "A")]),
        )
        .unwrap();
        assert_eq!(result.units[0].actor_attribution.speaker(), Some("A"));
        assert_eq!(result.units[2].actor_attribution.speaker(), Some("A"));
        assert_eq!(
            result.units[1].actor_attribution,
            ActorAttribution::Unresolved
        );
        let accepted = run_bracketed(&sources, &units, &turns(&[(0.0, 28.0, "A")])).unwrap();
        let ActorAttribution::OrderedAnchorConstraint(constraint) =
            &accepted.units[1].actor_attribution
        else {
            panic!("expected constraint")
        };
        assert_eq!(
            constraint.uncertainty_window,
            AcousticInterval {
                start: 0.0,
                end: 4.0
            }
        );
    }

    #[test]
    fn bracketing_policy_rejects_reordered_bytes_and_never_promotes_rejected_words() {
        let text = hypothesis("one x two");
        let sources = [source(&text, 0)];
        let mut units = bracket_units();
        units[1].acoustic_support = supported(&[(1.0, 2.0)]).acoustic_support;
        units[1].acoustic_support.as_mut().unwrap().eligibility = SupportEligibility::Rejected {
            reason: "wrong-word control".into(),
        };
        let rejected = run_bracketed(&sources, &units, &turns(&[(0.0, 28.0, "A")])).unwrap();
        assert_eq!(
            rejected.units[1].presence_status,
            PresenceStatus::RejectedByAlignment
        );
        assert_eq!(
            rejected.units[1].actor_attribution,
            ActorAttribution::Unresolved
        );
        units.swap(0, 2);
        assert!(matches!(
            run_bracketed(&sources, &units, &turns(&[(0.0, 28.0, "A")])),
            Err(AttributionError::InvalidOrderedSourceMapping(_))
        ));
    }

    #[test]
    fn local_boundary_short_reply_and_overlap_are_not_window_dominance() {
        let text = hypothesis("one two yes end");
        let sources = [source(&text, 0)];
        let units = [
            unit(0, 0, 0..3, 0.0, 1.0),
            unit(0, 1, 4..7, 1.0, 2.0),
            unit(0, 2, 8..11, 2.0, 2.1),
            unit(0, 3, 12..15, 2.1, 3.0),
        ];
        let result = run(
            &sources,
            &units,
            &turns(&[
                (0.0, 1.5, "A"),
                (1.5, 2.1, "B"),
                (2.1, 28.0, "A"),
                (2.5, 2.6, "B"),
            ]),
        )
        .unwrap();
        assert_eq!(
            result
                .units
                .iter()
                .map(|unit| unit.status)
                .collect::<Vec<_>>(),
            vec![
                AttributionStatus::Single,
                AttributionStatus::SequentialBoundary,
                AttributionStatus::Single,
                AttributionStatus::Simultaneous,
            ]
        );
        assert_eq!(result.units[2].speakers, ["B"]);
        assert_eq!(result.utterances.len(), 4);
    }

    #[test]
    fn gaps_same_identity_union_and_untimed_coarse_tokens() {
        let text = hypothesis("да yes !");
        let sources = [source(&text, 0)];
        let mut units = vec![
            unit(0, 0, 0..4, 0.0, 2.0),
            unit(0, 1, 5..8, 2.0, 3.0),
            unit(0, 2, 9..10, 3.0, 4.0),
        ];
        units[1].timing = None;
        units[2].timing.as_mut().unwrap().granularity = TimingGranularity::CoarsePhrase;
        let gap = run(
            &sources,
            &units,
            &turns(&[(0.0, 0.5, "A"), (1.0, 2.0, "A")]),
        )
        .unwrap();
        assert_eq!(gap.units[0].status, AttributionStatus::Missing);
        assert_eq!(
            gap.units[0].coverage_gaps,
            [AcousticInterval {
                start: 0.5,
                end: 1.0
            }]
        );
        assert_eq!(gap.units[1].status, AttributionStatus::Unaligned);
        assert_eq!(gap.units[2].acoustic_interval, None);
        assert_eq!(
            gap.utterances
                .iter()
                .map(|u| u.unit_ids.len())
                .sum::<usize>(),
            3
        );
        let covered = run(
            &sources,
            &units[..1],
            &turns(&[(0.0, 1.0, "A"), (1.0, 2.0, "A")]),
        )
        .unwrap();
        assert_eq!(covered.units[0].status, AttributionStatus::Single);
    }

    #[test]
    fn reject_invalid_coordinates_and_accept_explicit_local_offset() {
        let text = hypothesis("word");
        let mut sources = [source(&text, 0)];
        sources[0].window = AcousticInterval {
            start: 10.0,
            end: 28.0,
        };
        for (start, end) in [
            (f64::NAN, 1.0),
            (0.0, f64::INFINITY),
            (-1.0, 1.0),
            (2.0, 1.0),
            (1.0, 1.0),
        ] {
            assert!(run(&sources, &[unit(0, 0, 0..4, start, end)], &turns(&[])).is_err());
        }
        let mut input = unit(0, 0, 0..4, 0.0, 1.0);
        input.timing.as_mut().unwrap().space = TimeSpace::Local { offset: 10.0 };
        let result = run(&sources, &[input.clone()], &turns(&[(10.0, 11.0, "A")])).unwrap();
        assert_eq!(
            result.units[0].acoustic_interval,
            Some(AcousticInterval {
                start: 10.0,
                end: 11.0
            })
        );
        for offset in [f64::NAN, f64::INFINITY, -1.0, 9.0] {
            input.timing.as_mut().unwrap().space = TimeSpace::Local { offset };
            assert!(matches!(
                run(&sources, &[input.clone()], &turns(&[])),
                Err(AttributionError::InvalidLocalOffset(_))
            ));
        }
        assert!(matches!(
            run(&sources, &[unit(0, 0, 0..4, 9.9, 11.0)], &turns(&[])),
            Err(AttributionError::OutsideSourceWindow(_))
        ));
    }

    #[test]
    fn exact_cross_window_duplicates_only_and_stable_resume_ids() {
        let first = hypothesis("Yes yes");
        let second = hypothesis("YES yes yes");
        let sources = [source(&first, 0), source(&second, 1)];
        let units = [
            unit(0, 0, 0..3, 1.0, 2.0),
            unit(0, 1, 4..7, 3.0, 4.0),
            unit(1, 0, 0..3, 1.0, 2.0),
            unit(1, 1, 4..7, 3.1, 4.0),
            unit(1, 2, 8..11, 5.0, 6.0),
        ];
        let activity = turns(&[(0.0, 3.0, "A"), (3.0, 28.0, "B")]);
        let result = run(&sources, &units, &activity).unwrap();
        let resumed = run(&sources, &units, &activity).unwrap();
        assert_eq!(result.units, resumed.units);
        assert_eq!(result.utterances, resumed.utterances);
        assert_eq!(result.exclusions.len(), 1);
        assert_eq!(result.exclusions[0].retained, units[0].reference);
        assert_eq!(result.units.len() + result.exclusions.len(), units.len());
        assert!(
            result
                .warnings
                .iter()
                .any(|w| matches!(w, Warning::DuplicationCandidate { .. }))
        );
        assert_eq!(result.units[0].speakers, ["A"]);
        assert_eq!(result.units.last().unwrap().speakers, ["B"]);
    }

    #[test]
    fn duplicate_map_is_one_to_one_and_monotonic() {
        let text = hypothesis("yes yes");
        let sources = [source(&text, 0), source(&text, 1)];
        let units = [
            unit(0, 0, 0..3, 1.0, 2.0),
            unit(0, 1, 4..7, 3.0, 4.0),
            unit(1, 0, 0..3, 3.0, 4.0),
            unit(1, 1, 4..7, 1.0, 2.0),
        ];
        let result = run(&sources, &units, &turns(&[])).unwrap();
        assert_eq!(result.exclusions.len(), 1);
        assert_eq!(result.units.len(), 3);
        assert!(
            result
                .warnings
                .iter()
                .any(|w| matches!(w, Warning::DuplicationCandidate { .. }))
        );
    }

    #[test]
    fn unsupported_cross_window_repetition_is_not_a_candidate() {
        let text = hypothesis("yes");
        let sources = [source(&text, 0), source(&text, 1)];
        let mut units = [unit(0, 0, 0..3, 1.0, 2.0), unit(1, 0, 0..3, 1.0, 2.0)];
        units[1].timing = None;
        let result = run(&sources, &units, &turns(&[(0.0, 28.0, "A")])).unwrap();
        assert_eq!(result.units.len(), 2);
        assert!(result.exclusions.is_empty());
        assert!(
            !result
                .warnings
                .iter()
                .any(|warning| matches!(warning, Warning::DuplicationCandidate { .. }))
        );
        assert!(
            result
                .warnings
                .iter()
                .any(|warning| matches!(warning, Warning::Untimed(_)))
        );
    }

    #[test]
    fn repeated_words_require_shared_regions_not_shared_uncertainty_or_windows() {
        let text = hypothesis("yes");
        for count in [1, 2, 5] {
            let sources: Vec<_> = (0..count).map(|index| source(&text, index)).collect();
            let inputs: Vec<_> = (0..count)
                .map(|index| {
                    let mut input = supported(&[(0.5 + index as f64, 0.8 + index as f64)]);
                    input.reference.source.chunk_index = index;
                    input
                        .acoustic_support
                        .as_mut()
                        .unwrap()
                        .uncertainty_envelope = AcousticInterval {
                        start: 0.0,
                        end: 10.0,
                    };
                    input
                })
                .collect();
            let activity = turns(&[(0.0, 28.0, "A")]);
            let result = run(&sources, &inputs, &activity).unwrap();
            assert_eq!(result.units.len(), count);
            assert!(result.exclusions.is_empty());
            assert!(
                !result
                    .warnings
                    .iter()
                    .any(|warning| matches!(warning, Warning::DuplicationCandidate { .. }))
            );
            let cached: Vec<AlignedTextUnit> =
                serde_json::from_str(&serde_json::to_string(&inputs).unwrap()).unwrap();
            let resumed = run(&sources, &cached, &activity).unwrap();
            assert_eq!(result.units, resumed.units);
            assert_eq!(result.utterances, resumed.utterances);
        }
    }

    #[test]
    fn native_short_reply_and_overlap_block_grouping_through_full_uncertainty() {
        let text = hypothesis("a ! b");
        let sources = [source(&text, 0)];
        let mut first = supported(&[(0.2, 0.4)]);
        first.reference.token_byte_range = 0..1;
        first
            .acoustic_support
            .as_mut()
            .unwrap()
            .uncertainty_envelope = AcousticInterval {
            start: 0.0,
            end: 1.0,
        };
        let mut second = supported(&[(1.5, 1.7)]);
        second.reference.unit_index = 2;
        second.reference.token_byte_range = 4..5;
        second
            .acoustic_support
            .as_mut()
            .unwrap()
            .uncertainty_envelope = AcousticInterval {
            start: 1.3,
            end: 2.0,
        };
        let mut punctuation = unit(0, 1, 2..3, 0.0, 1.0);
        punctuation.timing = None;
        punctuation.kind = TextUnitKind::Formatting;
        let inputs = [first, punctuation, second];
        let baseline = run(&sources, &inputs, &turns(&[(0.0, 2.0, "A")])).unwrap();
        assert_eq!(baseline.utterances.len(), 1);
        for activity in [
            turns(&[(0.0, 1.0, "A"), (1.1, 1.2, "B"), (1.3, 2.0, "A")]),
            turns(&[(0.0, 2.0, "A"), (1.1, 1.2, "B")]),
            turns(&[(0.0, 2.0, "A"), (0.8, 0.9, "B")]),
            turns(&[(0.0, 2.0, "A"), (1.8, 1.9, "B")]),
        ] {
            let result = run(&sources, &inputs, &activity).unwrap();
            assert_eq!(result.utterances.len(), 2);
            assert_eq!(result.utterances[0].unit_ids.len(), 2);
            for (actual, original) in result.units.iter().zip(&baseline.units) {
                assert_eq!(actual.id, original.id);
                assert_eq!(actual.reference, original.reference);
                assert_eq!(actual.actor_attribution, original.actor_attribution);
                assert_eq!(actual.presence_status, original.presence_status);
            }
            assert!(
                result
                    .units
                    .iter()
                    .all(|unit| unit.acoustic_interval.is_none())
            );
        }
        let paused = turns(&[(0.0, 1.0, "A"), (1.3, 2.0, "A")]);
        assert_eq!(run(&sources, &inputs, &paused).unwrap().utterances.len(), 1);
        let bounded = assemble(
            &sources,
            &inputs,
            &paused,
            baseline.provenance.clone(),
            GroupingPolicy {
                calibrated_max_gap_seconds: Some(0.5),
            },
        )
        .unwrap();
        assert_eq!(bounded.utterances.len(), 2);
    }

    #[test]
    fn intersecting_support_is_only_a_warning_even_with_verified_other_copy() {
        let first_text = hypothesis("YES!");
        let second_text = hypothesis("yes");
        let sources = [source(&first_text, 0), source(&second_text, 1)];
        let first = unit(0, 0, 0..4, 0.5, 1.0);
        for (regions, expected) in [
            (vec![(0.8, 1.2)], true),
            (vec![(1.0, 1.2)], false),
            (vec![(0.1, 0.4), (1.1, 1.2)], false),
        ] {
            let mut second = supported(&regions);
            second.reference.source.chunk_index = 1;
            second
                .acoustic_support
                .as_mut()
                .unwrap()
                .uncertainty_envelope = AcousticInterval {
                start: 0.0,
                end: 2.0,
            };
            let result = run(
                &sources,
                &[first.clone(), second],
                &turns(&[(0.0, 28.0, "A")]),
            )
            .unwrap();
            assert_eq!(result.units.len(), 2);
            assert!(result.exclusions.is_empty());
            assert_eq!(
                result
                    .warnings
                    .iter()
                    .any(|warning| matches!(warning, Warning::DuplicationCandidate { .. })),
                expected
            );
            assert!(result.units[1].acoustic_interval.is_none());
        }
    }

    #[test]
    fn coarse_repetition_does_not_claim_shared_acoustic_support() {
        let text = hypothesis("yes");
        let sources = [source(&text, 0), source(&text, 1)];
        let mut inputs = [unit(0, 0, 0..3, 1.0, 2.0), unit(1, 0, 0..3, 1.0, 2.0)];
        for input in &mut inputs {
            input.timing.as_mut().unwrap().granularity = TimingGranularity::CoarsePhrase;
        }
        let result = run(&sources, &inputs, &turns(&[(0.0, 28.0, "A")])).unwrap();
        assert_eq!(result.units.len(), 2);
        assert!(result.exclusions.is_empty());
        assert!(
            !result
                .warnings
                .iter()
                .any(|warning| matches!(warning, Warning::DuplicationCandidate { .. }))
        );
        assert!(
            result
                .warnings
                .iter()
                .any(|warning| matches!(warning, Warning::CoarseTiming(_)))
        );
    }

    #[test]
    fn calibrated_pause_bound_and_unknowns_split_without_text_loss() {
        let text = hypothesis("a b");
        let sources = [source(&text, 0)];
        let units = [unit(0, 0, 0..1, 0.0, 1.0), unit(0, 1, 2..3, 4.0, 5.0)];
        let activity = turns(&[(0.0, 28.0, "A")]);
        assert_eq!(
            run(&sources, &units, &activity).unwrap().utterances.len(),
            1
        );
        let provenance = Provenance {
            audio_id: "a".into(),
            alignment_revision: "v".into(),
            activity_revision: "v".into(),
        };
        let result = assemble(
            &sources,
            &units,
            &activity,
            provenance.clone(),
            GroupingPolicy {
                calibrated_max_gap_seconds: Some(2.0),
            },
        )
        .unwrap();
        assert_eq!(result.utterances.len(), 2);
        assert!(matches!(
            assemble(
                &sources,
                &units,
                &activity,
                provenance,
                GroupingPolicy {
                    calibrated_max_gap_seconds: Some(f64::NAN)
                }
            ),
            Err(AttributionError::InvalidPauseBound)
        ));
    }

    #[test]
    fn borrowed_utf8_mapping_cross_chunk_grouping_and_speaker_independent_ids() {
        let text = hypothesis("да yes");
        let sources = [source(&text, 0), source(&text, 1)];
        let units = [unit(0, 0, 0..4, 0.0, 1.0), unit(1, 0, 5..8, 1.0, 2.0)];
        let first = run(&sources, &units, &turns(&[(0.0, 2.0, "A")])).unwrap();
        let changed = run(
            &sources,
            &units,
            &turns(&[(0.0, 1.0, "A"), (1.0, 2.0, "B")]),
        )
        .unwrap();
        assert_eq!(first.utterances.len(), 1);
        assert_eq!(changed.utterances.len(), 2);
        assert_eq!(first.units[1].id, changed.units[1].id);
        assert!(std::ptr::eq(first.sources[0].hypothesis, &text));
        assert!(matches!(
            run(&sources, &[unit(0, 0, 0..1, 0.0, 1.0)], &turns(&[])),
            Err(AttributionError::InvalidTextRange(_))
        ));
        assert!(matches!(
            run(&sources, &units, &turns(&[(0.0, f64::INFINITY, "A")])),
            Err(AttributionError::InvalidInterval { .. })
        ));
    }
}
