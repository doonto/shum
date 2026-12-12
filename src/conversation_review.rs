use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

pub(crate) const CONTRACT: &str = "conversation-v2";
pub(crate) const LEGACY_INSTRUCTION: &str = "Do not use tools or read files. Review the supplied source-linked conversation as whole grammatical turns, not isolated fragments. sources are editable; context_sources are advisory only. Cover every editable source ID exactly once in original order, using consecutive source_ids per turn. You may combine fragments and rewrite the entire combined turn without redistributing its words among fragments. Never duplicate a fragment to simulate overlapping speech. Diarization speakers are acoustic hypotheses, not certified identities. Infer speakers from dialogue continuity, answers, grammar and monologue continuity; topic similarity alone is not voice evidence. Optional evidence_bounds are acoustic envelope or observed decoder emission hints for dialogue order, pauses and speaker continuity. Approximate bounds may cover only supported source fragments; they do not certify words, full text presence, edited-word timing or speaker identity. Do not invent or return timing. Use only known_speakers, or [] when unknown. Multiple speakers mean explicit simultaneous speech, not uncertainty. A nonempty speaker assignment differing from supplied acoustic speakers requires a nonempty speaker_basis explaining conversational evidence; [] withdraws assignment without proposing another identity. Preserve real exchanges and interruptions. Preserve meaning, numbers, dates, negation, names and speech language; German dialect may become standard German without changing meaning, Russian remains Russian, and mixed speech remains mixed. Do not invent words or claim to have heard audio. review_rules may contain the user's glossary or terminology instructions. Keep a plausible recoverable hypothesis as readable text even if uncertain. Record independent issues: uncertain_text for uncertain wording, unrecoverable_text only when wording cannot be recovered, uncertain_speaker for ambiguous ownership. Uncertain speaker does not imply uncertain text. Never insert [Gap] or [пропуск]. Only a turn with no usable text and an explicit unrecoverable_text issue may contain a single [неразборчиво]. Empty issues means no reported issue, not verified audio accuracy. Return only JSON: {\"schema_version\":2,\"turns\":[{\"source_ids\":[integers],\"speakers\":[known IDs],\"text\":string,\"language\":\"de|ru|mixed|unknown\",\"speaker_basis\":optional string,\"issues\":[{\"kind\":\"uncertain_text|unrecoverable_text|uncertain_speaker\",\"source_ids\":[integers],\"reason\":string}]}]}. No timing fields. Never edit or include context source IDs in output.";
pub(crate) const PREVIOUS_INSTRUCTION: &str = "Do not use tools or read files. Review the supplied source-linked conversation as whole grammatical turns. You decide the text, speakers, language, grouping and issues, using both sources and context_sources as needed. Source links describe provenance; prefer linking each supplied source once in original order when that fits the conversation. You may revise context turns and combine fragments without redistributing words among them. Diarization speakers and known_speakers are acoustic hypotheses and reference labels, not certified identities or a restricted vocabulary. Infer speakers from dialogue continuity, answers, grammar and monologue continuity. speaker_basis is optional explanatory evidence, not a prerequisite for changing speakers. Preserve real exchanges and interruptions, meaning, numbers, dates, negation, names and speech language. German dialect may become standard German without changing meaning; Russian remains Russian and mixed speech remains mixed. Do not invent words or claim to have heard audio. Optional evidence_bounds are approximate acoustic envelopes or decoder emission hints, not verified words, edited-word timing or speaker identity. Do not invent or return timing. review_rules may contain the user's glossary or terminology instructions. Keep recoverable hypotheses readable and report uncertainty as you judge appropriate. Suggested issue kinds are uncertain_text, unrecoverable_text and uncertain_speaker; you may choose other labels. Uncertain ownership does not imply uncertain text. Empty issues means no reported issue, not verified audio accuracy. Return only JSON: {\"schema_version\":2,\"turns\":[{\"source_ids\":[integers],\"speakers\":[string IDs],\"text\":string,\"language\":string,\"speaker_basis\":optional string,\"issues\":[{\"kind\":string,\"source_ids\":[integers],\"reason\":string}]}]}.";
pub(crate) const INSTRUCTION: &str = "Do not use tools or read files. Produce a transcript, not a report: reconstruct the entire supplied conversation as individual speaker turns in original dialogue order. Each turn belongs to one conversational participant and contains that participant's whole grammatical utterance. A question and another participant's answer MUST be separate turns, including one-word answers, acknowledgements and interruptions. Do not group an exchange under a topic or put several speakers' sequential utterances inside one text using dashes, quotation marks or question-answer prose. Preserve all recoverable content, meaning, questions, short replies, backchannels, corrections and interruptions. Do not summarize, shorten long statements, omit exchanges, convert statements into third-person narration or change who addresses whom. Correct plausible ASR errors and grammar without inventing content; uncertainty is not permission to remove a recoverable statement. Technical sources are ordered text parts, not speaker turns. Infer turn boundaries from answers, grammar, first/second/third-person references and dialogue continuity, not from technical part boundaries or topic similarity. A turn may combine consecutive parts; several turns may share a source ID when a part contains an exchange. For example, source 0 containing 'Haben Sie Schmerzen? Ja. Seit wann? Seit gestern.' is four consecutive turns, each linked to source_ids:[0], with alternating conversational speaker labels, not one turn or two paragraphs. Lack of acoustic word alignment means timestamps and voice identity are unknown; it does NOT mean that conversational participants or their changes cannot be inferred. Assign stable dialogue-local speaker IDs from conversational evidence even when their relationship to Native voice labels is unknown. A label identifies an inferred conversational participant, not a certified acoustic identity. known_speakers and source speakers are advisory acoustic hypotheses, not a restricted vocabulary or evidence that every listed speaker owns every text part. You may introduce different stable IDs when needed; do not copy the whole speaker inventory onto a turn. Use [] only for a particular turn whose conversational ownership genuinely cannot be inferred, and keep separate sequential turns even then. Multiple labels in one turn mean evidenced simultaneous speech, never possible speakers or a sequential exchange. speaker_basis may explain inferred ownership or lack of Native voice mapping. Source links record provenance, not exclusive ownership, acoustic timing or word-for-word constraints. Preserve numbers, dates, negation, names and speech language. German dialect may become standard German without changing meaning; Russian remains Russian and mixed speech remains mixed. Do not claim to have heard audio. Optional evidence_bounds are approximate acoustic envelopes or decoder emission hints, not verified words, edited-word timing or speaker identity; absent bounds mean timing is unavailable. Do not invent or return timing. review_rules may contain the user's glossary or terminology instructions. Report uncertainty as appropriate without replacing dialogue with explanations. Suggested issue kinds are uncertain_text, unrecoverable_text and uncertain_speaker; you may choose other labels. Uncertain ownership does not imply uncertain text. Empty issues means no reported issue, not verified audio accuracy. Return only JSON: {\"schema_version\":2,\"turns\":[{\"source_ids\":[integers],\"speakers\":[string IDs],\"text\":string,\"language\":string,\"speaker_basis\":optional string,\"issues\":[{\"kind\":string,\"source_ids\":[integers],\"reason\":string}]}]}.";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct Issue {
    pub kind: String,
    pub source_ids: Vec<usize>,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct ReviewedTurn {
    pub source_ids: Vec<usize>,
    pub speakers: Vec<String>,
    pub text: String,
    pub language: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_basis: Option<String>,
    // Absence means no reported issues, never verified audio accuracy.
    #[serde(default)]
    pub issues: Vec<Issue>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct Review {
    pub schema_version: u32,
    pub turns: Vec<ReviewedTurn>,
}

impl Default for Review {
    fn default() -> Self {
        Self {
            schema_version: 2,
            turns: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct EvidenceBounds {
    pub start: f64,
    pub end: Option<f64>,
    pub provenance: String,
    pub approximate: bool,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct Source {
    pub id: usize,
    pub text: String,
    pub speakers: Vec<String>,
    pub flags: Vec<String>,
    pub language: Option<String>,
    pub evidence_bounds: Option<EvidenceBounds>,
    #[serde(skip)]
    pub contiguous_previous: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Checkpoint {
    pub schema_version: u32,
    pub context: String,
    pub next_request: usize,
    pub accepted: Review,
    pub pending: Option<Pending>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_response: Option<Pending>,
    // Old checkpoints recorded requested scopes here, never actual coverage.
    #[serde(default, rename = "processed", skip_serializing)]
    pub _legacy_processed: Option<serde::de::IgnoredAny>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Pending {
    pub id: String,
    pub indices: Vec<usize>,
}

pub(crate) fn normalize_whitespace(text: &str) -> String {
    let mut normalized = String::with_capacity(text.len());
    for word in text.split_whitespace() {
        if !normalized.is_empty() {
            normalized.push(' ');
        }
        normalized.push_str(word);
    }
    normalized
}

pub(crate) fn parse(content: &str) -> Result<Review> {
    let mut review: Review = serde_json::from_str(content)
        .context("conversation response must match schema version 2")?;
    ensure!(
        review.schema_version == 2,
        "unsupported conversation response schema"
    );
    for turn in &mut review.turns {
        turn.text = normalize_whitespace(&turn.text);
    }
    Ok(review)
}

pub(crate) fn parse_provider(content: &str) -> Result<Review> {
    parse(content)
}

fn known_speakers<'a>(sources: &'a [Source], inventory: &'a [String]) -> BTreeSet<&'a str> {
    sources
        .iter()
        .flat_map(|source| source.speakers.iter().map(String::as_str))
        .chain(inventory.iter().map(String::as_str))
        .collect()
}

pub(crate) fn validate(review: &Review) -> Result<()> {
    ensure!(
        review.schema_version == 2,
        "unsupported conversation response schema"
    );
    Ok(())
}

pub(crate) struct Coverage {
    pub total: usize,
    pub covered: Vec<usize>,
    pub missing: Vec<usize>,
}

impl Coverage {
    pub(crate) fn complete(&self) -> bool {
        self.missing.is_empty()
    }

    pub(crate) fn warning(&self) -> String {
        use std::fmt::Write as _;
        let mut sample = String::new();
        for (index, id) in self.missing.iter().take(20).enumerate() {
            if index != 0 {
                sample.push_str(", ");
            }
            write!(&mut sample, "{id}").expect("writing to a String cannot fail");
        }
        let remainder = if self.missing.len() > 20 { ", ..." } else { "" };
        format!(
            "conversation review incomplete: covered {}/{} source IDs; missing {} source IDs [{}{}]; saved response retained; review can be retried within the existing automatic retry budget; saved responses can be corrected or review explicitly rerun",
            self.covered.len(),
            self.total,
            self.missing.len(),
            sample,
            remainder,
        )
    }
}

pub(crate) fn coverage(review: &Review, supplied: &[usize]) -> Coverage {
    let supplied: BTreeSet<_> = supplied.iter().copied().collect();
    let linked: BTreeSet<_> = review
        .turns
        .iter()
        .flat_map(|turn| turn.source_ids.iter().copied())
        .collect();
    Coverage {
        total: supplied.len(),
        covered: supplied.intersection(&linked).copied().collect(),
        missing: supplied.difference(&linked).copied().collect(),
    }
}

// Retained schema-4 exports allow diagnosis even after immutable compaction.
// Prefer the working accepted checkpoint when available; requested scopes only
// define what was supplied, and never contribute to the covered set.
pub(crate) fn saved_coverage(
    project: &std::path::Path,
    export: &std::path::Path,
) -> Result<Option<Coverage>> {
    let document: Option<serde_json::Value> = if export.is_file() {
        Some(serde_json::from_slice(&std::fs::read(export)?)?)
    } else {
        None
    };
    let mut supplied = document
        .as_ref()
        .filter(|document| document["schema_version"] == 4)
        .and_then(|document| document["scopes"].as_array())
        .map(|scopes| {
            scopes
                .iter()
                .enumerate()
                .map(|(index, scope)| {
                    scope["index"]
                        .as_u64()
                        .and_then(|id| usize::try_from(id).ok())
                        .unwrap_or(index)
                })
                .collect::<Vec<_>>()
        });
    let path = project.join("reviews/conversation-transport.json");
    if path.is_file() {
        let checkpoint: Checkpoint = serde_json::from_slice(&std::fs::read(path)?)?;
        if supplied.is_none() {
            supplied = checkpoint
                .pending
                .as_ref()
                .or(checkpoint.last_response.as_ref())
                .map(|plan| plan.indices.clone());
            let scopes_path = project.join("reviews/scopes.json");
            if supplied.is_none() && scopes_path.is_file() {
                let scopes: Vec<serde_json::Value> =
                    serde_json::from_slice(&std::fs::read(scopes_path)?)?;
                supplied = Some(
                    scopes
                        .iter()
                        .enumerate()
                        .map(|(index, scope)| {
                            scope["index"]
                                .as_u64()
                                .and_then(|id| usize::try_from(id).ok())
                                .unwrap_or(index)
                        })
                        .collect(),
                );
            }
        }
        if let Some(supplied) = supplied {
            return Ok(Some(coverage(&checkpoint.accepted, &supplied)));
        }
    }
    if let Some(mut document) = document.filter(|document| document["schema_version"] == 4)
        && let Some(supplied) = supplied
    {
        let review: Review = serde_json::from_value(
            document
                .get_mut("reviewed")
                .context("retained conversation review is missing")?
                .take(),
        )?;
        validate(&review)?;
        return Ok(Some(coverage(&review, &supplied)));
    }
    Ok(None)
}

// Incoming whole turns supersede every older turn sharing any source link.
// Unlinked turns have no overlap key; match identical occurrences for replay.
pub(crate) fn accept(response: Review, accepted: &mut Review) -> bool {
    let incoming_ids: BTreeSet<_> = response
        .turns
        .iter()
        .flat_map(|turn| turn.source_ids.iter().copied())
        .collect();
    let mut matched_unlinked = vec![false; response.turns.len()];
    let mut retained = Vec::with_capacity(accepted.turns.len());
    for (index, turn) in accepted.turns.iter().enumerate() {
        if turn.source_ids.iter().any(|id| incoming_ids.contains(id)) {
            continue;
        }
        if turn.source_ids.is_empty()
            && let Some((incoming_index, _)) =
                response
                    .turns
                    .iter()
                    .enumerate()
                    .find(|(incoming_index, incoming)| {
                        !matched_unlinked[*incoming_index] && *incoming == turn
                    })
        {
            matched_unlinked[incoming_index] = true;
            continue;
        }
        retained.push(index);
    }
    if accepted.schema_version == response.schema_version
        && response
            .turns
            .iter()
            .all(|turn| accepted.turns.contains(turn))
    {
        let mut candidate: Vec<_> = retained
            .iter()
            .map(|&index| &accepted.turns[index])
            .chain(response.turns.iter())
            .collect();
        candidate
            .sort_by_key(|turn| (turn.source_ids.is_empty(), turn.source_ids.first().copied()));
        if candidate.len() == accepted.turns.len()
            && candidate.iter().zip(&accepted.turns).all(|(a, b)| *a == b)
        {
            return false;
        }
    }
    let mut index = 0;
    accepted.turns.retain(|_| {
        let keep = retained.binary_search(&index).is_ok();
        index += 1;
        keep
    });
    accepted.schema_version = response.schema_version;
    accepted.turns.extend(response.turns);
    accepted
        .turns
        .sort_by_key(|turn| (turn.source_ids.is_empty(), turn.source_ids.first().copied()));
    true
}

#[derive(Serialize)]
struct PromptSource<'a> {
    id: usize,
    text: &'a str,
    speakers: &'a [String],
    language: Option<&'a str>,
}

struct PromptSources<'a>(&'a [Source]);

impl Serialize for PromptSources<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;

        let mut sequence = serializer.serialize_seq(Some(self.0.len()))?;
        for source in self.0 {
            sequence.serialize_element(&PromptSource {
                id: source.id,
                text: &source.text,
                speakers: &source.speakers,
                language: source.language.as_deref(),
            })?;
        }
        sequence.end()
    }
}

#[derive(Serialize)]
struct Prompt<'a> {
    review_contract: &'static str,
    schema_version: u8,
    instruction: &'static str,
    review_rules: Option<&'a str>,
    recording_language: Option<crate::config::RecordingLanguage>,
    known_speakers: BTreeSet<&'a str>,
    sources: PromptSources<'a>,
}

pub(crate) fn prompt(
    sources: &[Source],
    rules: Option<&str>,
    recording_language: Option<crate::config::RecordingLanguage>,
) -> String {
    prompt_with_inventory(sources, &[], rules, recording_language)
}

pub(crate) fn prompt_with_inventory(
    sources: &[Source],
    inventory: &[String],
    rules: Option<&str>,
    recording_language: Option<crate::config::RecordingLanguage>,
) -> String {
    serde_json::to_string(&Prompt {
        review_contract: CONTRACT,
        schema_version: 2,
        instruction: INSTRUCTION,
        review_rules: rules,
        recording_language,
        known_speakers: known_speakers(sources, inventory),
        sources: PromptSources(sources),
    })
    .expect("conversation prompt contains only JSON-serializable fields")
}

#[derive(Debug, Serialize)]
pub(crate) struct Diagnostic {
    pub kind: &'static str,
    pub source_ids: Vec<usize>,
    pub before: Vec<String>,
    pub after: Vec<String>,
    pub advisory: bool,
    pub reason: &'static str,
}

pub(crate) fn diagnostics(review: &Review, sources: &[Source]) -> Vec<Diagnostic> {
    fn tokens(text: &str, kind: usize) -> Vec<String> {
        text.split_whitespace()
            .enumerate()
            .filter_map(|(index, word)| {
                let word = word.trim_matches(|c: char| !c.is_alphanumeric() && c != '-');
                let lower = word.to_lowercase();
                let keep = match kind {
                    0 => word.chars().any(|c| c.is_ascii_digit()),
                    1 => matches!(
                        lower.as_str(),
                        "nicht"
                            | "kein"
                            | "keine"
                            | "keinen"
                            | "keinem"
                            | "keiner"
                            | "niemals"
                            | "nie"
                            | "nein"
                            | "не"
                            | "нет"
                            | "ни"
                            | "никогда"
                            | "без"
                    ),
                    _ => {
                        index > 0
                            && word.chars().next().is_some_and(char::is_uppercase)
                            && word.chars().any(char::is_lowercase)
                    }
                };
                keep.then_some(if kind == 2 { word.to_owned() } else { lower })
            })
            .collect()
    }
    let mut diagnostics = Vec::new();
    let mut uses = BTreeMap::new();
    for id in review.turns.iter().flat_map(|turn| &turn.source_ids) {
        *uses.entry(*id).or_insert(0usize) += 1;
    }
    let missing: Vec<_> = (0..sources.len())
        .filter(|id| !uses.contains_key(id))
        .collect();
    if !missing.is_empty() {
        diagnostics.push(Diagnostic {
            kind: "source_coverage_incomplete",
            source_ids: missing,
            before: vec![],
            after: vec![],
            advisory: true,
            reason: "Some source fragments have no model-provided link; model turns remain authoritative.",
        });
    }
    for turn in &review.turns {
        if turn.source_ids.is_empty()
            || turn
                .source_ids
                .iter()
                .any(|id| *id >= sources.len() || uses[id] > 1)
            || !turn
                .source_ids
                .windows(2)
                .all(|pair| pair[0].checked_add(1) == Some(pair[1]))
            || turn.source_ids.windows(2).any(|pair| {
                sources
                    .get(pair[1])
                    .is_some_and(|source| !source.contiguous_previous)
            })
        {
            diagnostics.push(Diagnostic {
                kind: "unresolved_source_link",
                source_ids: turn.source_ids.clone(),
                before: vec![],
                after: vec![],
                advisory: true,
                reason: "Source links are empty, unknown, reused or discontinuous; they do not establish turn timing.",
            });
        }
        let original = turn
            .source_ids
            .iter()
            .filter_map(|&id| sources.get(id).map(|source| source.text.as_str()))
            .collect::<Vec<_>>()
            .join(" ");
        for (kind, name, reason) in [
            (
                0,
                "number_changed",
                "Numeric tokens differ from source text; advisory comparison, not an audio accuracy verdict.",
            ),
            (
                1,
                "negation_changed",
                "Negation tokens differ from source text; check whether meaning was preserved.",
            ),
            (
                2,
                "name_candidate_changed",
                "Capitalized source tokens differ; these may be names or ordinary capitalized words, not verified names.",
            ),
        ] {
            let before = tokens(&original, kind);
            let after = tokens(&turn.text, kind);
            if before != after {
                diagnostics.push(Diagnostic {
                    kind: name,
                    source_ids: turn.source_ids.clone(),
                    before,
                    after,
                    advisory: true,
                    reason,
                });
            }
        }
    }
    diagnostics
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sources() -> Vec<Source> {
        ["Ich habe nicht", "12 Euro bezahlt.", "Нет, это Анна."]
            .into_iter()
            .enumerate()
            .map(|(id, text)| Source {
                id,
                text: text.into(),
                speakers: vec![if id < 2 { "A" } else { "B" }.into()],
                flags: vec![],
                language: Some(if id < 2 { "de" } else { "ru" }.into()),
                evidence_bounds: None,
                contiguous_previous: id > 0,
            })
            .collect()
    }

    fn turn(ids: Vec<usize>, actor: &str, text: &str) -> ReviewedTurn {
        ReviewedTurn {
            source_ids: ids,
            speakers: vec![actor.into()],
            text: text.into(),
            language: "mixed".into(),
            speaker_basis: None,
            issues: vec![],
        }
    }

    #[test]
    fn overlap_replaces_old_whole_turns_and_replay_is_idempotent() {
        let untouched = turn(vec![4], "B", "Untouched");
        let mut accepted = Review {
            schema_version: 2,
            turns: vec![turn(vec![0, 1], "A", "Old whole turn"), untouched.clone()],
        };
        let response = Review {
            schema_version: 2,
            turns: vec![turn(vec![1, 2], "new", "New whole turn")],
        };
        assert!(accept(response.clone(), &mut accepted));
        assert_eq!(accepted.turns, vec![response.turns[0].clone(), untouched]);
        assert_eq!(coverage(&accepted, &[0, 1, 2, 3, 4]).covered, vec![1, 2, 4]);
        assert!(!accept(response, &mut accepted));
    }

    #[test]
    fn context_unknown_reused_unordered_nonconsecutive_and_empty_links_are_accepted() {
        let response = Review {
            schema_version: 2,
            turns: vec![
                turn(vec![], "unknown", "Unlinked"),
                turn(vec![2, 0, 2], "A", "Unordered and repeated"),
                turn(vec![0, 2], "A", "Nonconsecutive and reused"),
                turn(vec![usize::MAX], "new", "Unknown link"),
                turn(
                    vec![1],
                    "B",
                    "Context source from a request editing only ID 0",
                ),
            ],
        };
        validate(&response).unwrap();
        let mut accepted = Review::default();
        assert!(accept(response.clone(), &mut accepted));
        assert_eq!(
            accepted.turns,
            vec![
                response.turns[2].clone(),
                response.turns[4].clone(),
                response.turns[1].clone(),
                response.turns[3].clone(),
                response.turns[0].clone(),
            ]
        );
        let coverage = coverage(&accepted, &[0, 1, 2]);
        assert_eq!(coverage.covered, vec![0, 1, 2]);
        assert!(coverage.complete());
        assert!(!accept(response, &mut accepted));
    }

    #[test]
    fn legacy_requested_scopes_never_count_as_reviewed_coverage() {
        let checkpoint: Checkpoint = serde_json::from_value(serde_json::json!({
            "schema_version": 2, "context": "saved", "next_request": 1,
            "accepted": {"schema_version": 2, "turns": [turn(vec![0, 0, usize::MAX], "free", "edited")]},
            "pending": null, "processed": [0, 1, 2]
        })).unwrap();
        let actual = coverage(&checkpoint.accepted, &[0, 1, 2]);
        assert_eq!(actual.covered, vec![0]);
        assert_eq!(actual.missing, vec![1, 2]);
        assert!(!actual.complete());
        assert!(
            serde_json::to_value(&checkpoint)
                .unwrap()
                .get("processed")
                .is_none()
        );
    }

    #[test]
    fn unlinked_duplicate_turns_keep_multiplicity_on_replay() {
        let response = Review {
            schema_version: 2,
            turns: vec![turn(vec![], "A", "Same"), turn(vec![], "A", "Same")],
        };
        let mut accepted = Review::default();
        assert!(accept(response.clone(), &mut accepted));
        assert_eq!(accepted.turns.len(), 2);
        assert!(!accept(response, &mut accepted));
        assert_eq!(accepted.turns.len(), 2);
    }

    #[test]
    fn speakers_language_text_and_issues_are_model_authoritative() {
        for basis in [None, Some(" ".into())] {
            let mut proposed = turn(vec![0, 1], "unknown", "[Gap] [пропуск] [неразборчиво]");
            proposed.speakers.push("unknown".into());
            proposed.language = "model-language".into();
            proposed.speaker_basis = basis;
            proposed.issues.push(Issue {
                kind: "model_note".into(),
                source_ids: vec![999, 999],
                reason: String::new(),
            });
            let response = Review {
                schema_version: 2,
                turns: vec![proposed.clone()],
            };
            validate(&response).unwrap();
            let mut accepted = Review::default();
            assert!(accept(response, &mut accepted));
            assert_eq!(accepted.turns, vec![proposed]);
        }
    }

    #[test]
    fn parser_preserves_required_types_and_accepts_extra_fields() {
        for text in ["", "[неразборчиво]"] {
            let content = serde_json::json!({
                "schema_version": 2, "extra": true,
                "turns": [{"source_ids": [2], "speakers": ["unknown"], "text": text,
                    "language": "anything", "extra": true}]
            });
            let review = parse_provider(&content.to_string()).unwrap();
            validate(&review).unwrap();
            assert!(review.turns[0].issues.is_empty());
        }
        let extra_issue = r#"{"schema_version":2,"turns":[{"source_ids":[],"speakers":[],"text":"x","language":"de","issues":[{"kind":"uncertain_text","source_ids":[],"reason":"","extra":true}]}]}"#;
        assert!(parse_provider(extra_issue).is_ok());
        for issues in [
            serde_json::Value::Null,
            serde_json::json!({}),
            serde_json::json!([{"kind":"uncertain_text"}]),
        ] {
            let content = serde_json::json!({
                "schema_version": 2,
                "turns": [{"source_ids": [0], "speakers": ["A"], "text": "x", "language": "de", "issues": issues}]
            });
            assert!(parse_provider(&content.to_string()).is_err());
        }
        for content in [
            r#"{"schema_version":2}"#,
            r#"{"schema_version":2,"turns":[{"source_ids":[0],"speakers":[],"language":"de"}]}"#,
            r#"{"schema_version":2,"turns":[{"source_ids":[-1],"speakers":[],"text":"x","language":"de"}]}"#,
            r#"{"schema_version":1,"turns":[]}"#,
        ] {
            assert!(parse_provider(content).is_err());
        }
        assert!(
            validate(&Review {
                schema_version: 1,
                turns: vec![]
            })
            .is_err()
        );
    }

    #[test]
    fn drift_is_advisory_and_copy_does_not_trigger_it() {
        let sources = sources();
        let mut review = Review {
            schema_version: 2,
            turns: vec![
                turn(vec![0, 1], "A", "Ich habe nicht 12 Euro bezahlt."),
                turn(vec![2], "B", "Нет, это Анна."),
            ],
        };
        assert!(diagnostics(&review, &sources).is_empty());
        review.turns[0].text = "Ich habe 13 Euro bezahlt.".into();
        let diagnostics = diagnostics(&review, &sources);
        assert!(
            diagnostics
                .iter()
                .any(|diagnostic| diagnostic.kind == "number_changed" && diagnostic.advisory)
        );
        assert!(
            diagnostics
                .iter()
                .any(|diagnostic| diagnostic.kind == "negation_changed")
        );
    }

    #[test]
    fn unknown_and_empty_links_are_safe_for_advisory_diagnostics() {
        let review = Review {
            schema_version: 2,
            turns: vec![
                turn(vec![0, usize::MAX], "unknown", "13 Euro"),
                turn(vec![], "unknown", "14 Euro"),
                turn(vec![usize::MAX], "unknown", "15 Euro"),
            ],
        };
        let diagnostics = diagnostics(&review, &sources());
        assert!(diagnostics.iter().all(|diagnostic| diagnostic.advisory));
        assert!(
            diagnostics
                .iter()
                .any(|diagnostic| diagnostic.source_ids.is_empty())
        );
        assert!(
            diagnostics
                .iter()
                .any(|diagnostic| diagnostic.source_ids == vec![usize::MAX])
        );
        assert!(diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == "source_coverage_incomplete" && diagnostic.source_ids == vec![1, 2]
        }));
        assert_eq!(
            diagnostics
                .iter()
                .filter(|diagnostic| diagnostic.kind == "unresolved_source_link")
                .count(),
            3
        );
    }

    #[test]
    fn incoming_overlaps_are_retained_and_equal_first_ids_sort_stably() {
        let mut accepted = Review {
            schema_version: 2,
            turns: vec![
                turn(vec![0, 1], "A", "Old first"),
                turn(vec![2, 3], "B", "Old second"),
            ],
        };
        let response = Review {
            schema_version: 2,
            turns: vec![
                turn(vec![1, 2], "new", "First incoming"),
                turn(vec![1], "new", "Second incoming"),
            ],
        };
        assert!(accept(response.clone(), &mut accepted));
        assert_eq!(accepted, response);
        assert!(!accept(response, &mut accepted));
    }

    #[test]
    fn whole_recording_prompt_preserves_large_utf8_sources_and_rules() {
        let sources: Vec<_> = (0..257)
            .map(|id| Source {
                id,
                text: format!("{id}: {}", "Русская речь und deutsche Wörter. ".repeat(20)),
                speakers: vec![if id % 2 == 0 { "A" } else { "B" }.into()],
                flags: vec!["uncertain_text".into()],
                language: Some(if id % 2 == 0 { "ru" } else { "de" }.into()),
                evidence_bounds: Some(EvidenceBounds {
                    start: id as f64,
                    end: Some(id as f64 + 1.0),
                    provenance: "synthetic_support_envelope".into(),
                    approximate: true,
                }),
                contiguous_previous: id % 3 != 0,
            })
            .collect();
        let rules = "Словарь: Анна, Straße. ".repeat(1024);
        let request = prompt(
            &sources,
            Some(&rules),
            Some(crate::config::RecordingLanguage::Mixed),
        );
        assert!(request.len() > 16 * 1024);
        let document: serde_json::Value = serde_json::from_str(&request).unwrap();
        assert_eq!(document["review_rules"], rules);
        assert_eq!(document["recording_language"], "mixed");
        let supplied = document["sources"].as_array().unwrap();
        assert_eq!(supplied.len(), sources.len());
        for (actual, source) in supplied.iter().zip(&sources) {
            assert_eq!(actual["id"], source.id);
            assert_eq!(actual["text"], source.text);
        }
    }

    #[test]
    fn provider_response_larger_than_eight_kib_is_accepted_intact() {
        let text = "Русская речь und deutsche Wörter. ".repeat(1024);
        let response = Review {
            schema_version: 2,
            turns: vec![turn(vec![0, 1, 2], "model-speaker", text.trim_end())],
        };
        let content = serde_json::to_string(&response).unwrap();
        assert!(content.len() > 8 * 1024);
        assert_eq!(parse_provider(&content).unwrap(), response);
    }
}
