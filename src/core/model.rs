use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordSpan {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hypothesis {
    pub text: String,
    pub language: Option<String>,
    #[serde(default)]
    pub segments: Vec<WordSpan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_text: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub out_of_bounds_segments: Vec<WordSpan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub processing_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_revision: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Turn {
    pub start: f64,
    pub end: f64,
    pub speaker: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Diarization {
    pub turns: Vec<Turn>,
    #[serde(default)]
    pub exclusive_turns: Vec<Turn>,
}

pub(crate) fn validate_hypothesis(value: &Hypothesis, duration: f64) -> Result<()> {
    for segment in &value.segments {
        ensure!(
            segment.start.is_finite()
                && segment.end.is_finite()
                && segment.start >= 0.0
                && segment.end >= segment.start
                && segment.end <= duration + 0.5,
            "ASR returned invalid clip-relative timestamp"
        );
    }
    Ok(())
}

pub(crate) fn validate_diarization(value: &Diarization, duration: f64) -> Result<()> {
    ensure!(
        duration.is_finite() && duration >= 0.0,
        "invalid diarization audio duration"
    );
    for turn in value.turns.iter().chain(&value.exclusive_turns) {
        ensure!(
            turn.start.is_finite()
                && turn.end.is_finite()
                && turn.start >= 0.0
                && turn.end > turn.start
                && turn.end <= duration
                && !turn.speaker.trim().is_empty(),
            "diarization returned invalid speaker turn"
        );
    }
    let mut exclusive = value.exclusive_turns.iter().collect::<Vec<_>>();
    exclusive.sort_by(|a, b| a.start.total_cmp(&b.start));
    ensure!(
        exclusive
            .windows(2)
            .all(|pair| pair[0].end <= pair[1].start),
        "diarization exclusive turns overlap"
    );
    for turn in exclusive {
        let mut cursor = turn.start;
        let mut supporting = value
            .turns
            .iter()
            .filter(|actual| {
                actual.speaker == turn.speaker && actual.start < turn.end && actual.end > turn.start
            })
            .collect::<Vec<_>>();
        supporting.sort_by(|a, b| a.start.total_cmp(&b.start));
        for actual in supporting {
            if actual.start > cursor {
                break;
            }
            cursor = cursor.max(actual.end);
        }
        ensure!(
            cursor >= turn.end,
            "diarization exclusive label is unsupported by actual turns"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Diarization, Hypothesis, Turn, WordSpan};

    #[test]
    fn serialized_domain_documents_are_byte_stable() -> anyhow::Result<()> {
        let minimal = Hypothesis {
            text: "hi".into(),
            language: None,
            segments: Vec::new(),
            raw_text: None,
            out_of_bounds_segments: Vec::new(),
            processing_mode: None,
            model_revision: None,
        };
        assert_eq!(
            serde_json::to_string(&minimal)?,
            r#"{"text":"hi","language":null,"segments":[]}"#
        );

        let full = Hypothesis {
            text: "hi".into(),
            language: Some("de".into()),
            segments: vec![WordSpan {
                start: 0.0,
                end: 1.0,
                text: "hi".into(),
            }],
            raw_text: Some("raw".into()),
            out_of_bounds_segments: vec![WordSpan {
                start: 5.0,
                end: 6.0,
                text: "x".into(),
            }],
            processing_mode: Some("whole_file".into()),
            model_revision: Some("r1".into()),
        };
        assert_eq!(
            serde_json::to_string(&full)?,
            r#"{"text":"hi","language":"de","segments":[{"start":0.0,"end":1.0,"text":"hi"}],"raw_text":"raw","out_of_bounds_segments":[{"start":5.0,"end":6.0,"text":"x"}],"processing_mode":"whole_file","model_revision":"r1"}"#
        );

        let turn = Turn {
            start: 0.0,
            end: 1.5,
            speaker: "A".into(),
        };
        assert_eq!(
            serde_json::to_string(&turn)?,
            r#"{"start":0.0,"end":1.5,"speaker":"A"}"#
        );

        let diarization = Diarization {
            turns: vec![turn],
            exclusive_turns: Vec::new(),
        };
        assert_eq!(
            serde_json::to_string(&diarization)?,
            r#"{"turns":[{"start":0.0,"end":1.5,"speaker":"A"}],"exclusive_turns":[]}"#
        );

        let legacy: Diarization =
            serde_json::from_str(r#"{"turns":[{"start":0.0,"end":1.5,"speaker":"A"}]}"#)?;
        assert!(legacy.exclusive_turns.is_empty());
        assert_eq!(
            serde_json::to_string(&legacy)?,
            r#"{"turns":[{"start":0.0,"end":1.5,"speaker":"A"}],"exclusive_turns":[]}"#
        );

        assert_eq!(
            serde_json::to_string(&WordSpan {
                start: 1.25,
                end: 2.5,
                text: "a\"b".into(),
            })?,
            r#"{"start":1.25,"end":2.5,"text":"a\"b"}"#
        );
        Ok(())
    }
}
