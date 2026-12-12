use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use fs2::FileExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    config::Config,
    core, execution,
    pipeline::{self, JobManifest},
};

#[cfg(test)]
const STEPS: [&str; 9] = [
    "audio",
    "chunks",
    "asr:primeline",
    "asr:flix",
    "asr:qwen",
    "diarization",
    "review-flags",
    "review",
    "export",
];

#[derive(Debug, Clone, Eq, PartialEq)]
pub enum Step {
    Audio,
    Chunks,
    AsrPrimeline,
    AsrFlix,
    AsrQwen,
    Asr(String),
    Diarization,
    Alignment,
    Utterances,
    ReviewFlags,
    Review,
    Export,
}

impl Step {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Audio => "audio",
            Self::Chunks => "chunks",
            Self::AsrPrimeline => "asr:primeline",
            Self::AsrFlix => "asr:flix",
            Self::AsrQwen => "asr:qwen",
            Self::Asr(role) => role,
            Self::Diarization => "diarization",
            Self::Alignment => "alignment",
            Self::Utterances => "utterances",
            Self::ReviewFlags => "review-flags",
            Self::Review => "review",
            Self::Export => "export",
        }
    }
}

impl AsRef<str> for Step {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl std::str::FromStr for Step {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        Ok(match value {
            "audio" => Self::Audio,
            "chunks" => Self::Chunks,
            "asr:primeline" => Self::AsrPrimeline,
            "asr:flix" => Self::AsrFlix,
            "asr:qwen" => Self::AsrQwen,
            "diarization" => Self::Diarization,
            "alignment" => Self::Alignment,
            "utterances" => Self::Utterances,
            "review-flags" => Self::ReviewFlags,
            "review" => Self::Review,
            "export" => Self::Export,
            _ if value.starts_with("asr:") => {
                let role = value.strip_prefix("asr:").unwrap();
                crate::config::validate_asr_roles(&[role.to_owned()])?;
                Self::Asr(value.to_owned())
            }
            _ => bail!(
                "unknown project step {value:?}; expected audio, chunks, asr:<role>, diarization, alignment, utterances, review-flags, review or export"
            ),
        })
    }
}

pub fn steps_for_mode(roles: &[String], alignment: bool, whole_file: bool) -> Vec<String> {
    let mut steps = vec!["audio".into()];
    if !whole_file {
        steps.push("chunks".into());
    }
    steps.extend(roles.iter().map(|role| format!("asr:{role}")));
    steps.push("diarization".into());
    if alignment {
        steps.extend(["alignment", "utterances"].map(str::to_owned));
    }
    steps.extend(["review-flags", "review", "export"].map(str::to_owned));
    steps
}

pub fn parents_for_mode(
    step: &str,
    roles: &[String],
    alignment: bool,
    whole_file: bool,
) -> Vec<String> {
    let asr_input = if whole_file { "audio" } else { "chunks" };
    match step {
        "audio" => vec![],
        "chunks" | "diarization" => vec!["audio".into()],
        s if s.starts_with("asr:") => vec![asr_input.into()],
        "alignment" if alignment => roles
            .iter()
            .map(|role| format!("asr:{role}"))
            .chain(std::iter::once(asr_input.into()))
            .collect(),
        "utterances" if alignment => vec!["alignment".into(), "diarization".into()],
        "review-flags" if alignment => vec!["utterances".into()],
        "review-flags" => roles
            .iter()
            .map(|r| format!("asr:{r}"))
            .chain(std::iter::once("diarization".into()))
            .collect(),
        "review" => vec!["review-flags".into()],
        "export" if alignment => vec!["review".into(), "utterances".into()],
        "export" => vec!["review".into(), "diarization".into()],
        _ => vec![],
    }
}

pub(crate) fn ensure_supported_step(step: &str, whole_file: bool) -> Result<()> {
    ensure!(
        step != "chunks" || !whole_file,
        "chunks is unsupported for whole_file processing; audio prepares the whole-file ASR input"
    );
    Ok(())
}

pub fn descendants_for_mode(
    step: &str,
    roles: &[String],
    alignment: bool,
    whole_file: bool,
) -> Result<BTreeSet<String>> {
    ensure_supported_step(step, whole_file)?;
    let steps = steps_for_mode(roles, alignment, whole_file);
    ensure!(
        steps.iter().any(|s| s == step),
        "unknown or unselected project step {step:?}"
    );
    let mut selected = BTreeSet::from([step.to_owned()]);
    loop {
        let previous = selected.len();
        for next in &steps {
            if parents_for_mode(next, roles, alignment, whole_file)
                .iter()
                .any(|parent| selected.contains(parent))
            {
                selected.insert(next.clone());
            }
        }
        if selected.len() == previous {
            break;
        }
    }
    Ok(selected)
}

#[cfg(test)]
fn descendants(step: &str) -> Result<BTreeSet<String>> {
    descendants_for_mode(step, &crate::config::default_asr_roles(), false, false)
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    NotStarted,
    Running,
    Ready,
    Failed,
    PendingExternal,
    Stale,
    Skipped,
    Blocked,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stage {
    pub status: State,
    pub attempts: u64,
    pub fingerprint: String,
    pub output_sha256: Option<String>,
    pub warning: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignmentIdentity {
    pub package_sha256: String,
    pub resources: AlignmentResourcesIdentity,
    pub capture_tdt_roles: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignmentResourceIdentity {
    pub sha256: Option<String>,
    pub revision: Option<String>,
    pub model_id: Option<String>,
    pub license: Option<String>,
    pub compute_type: Option<String>,
    #[serde(default)]
    pub files: BTreeMap<String, String>,
    pub languages: Option<Vec<String>>,
    pub score_boundary: Option<f64>,
    pub calibration: Option<AlignmentCalibrationIdentity>,
    #[serde(default)]
    pub manifest: Option<AlignmentManifestIdentity>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignmentManifestIdentity {
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignmentCalibrationIdentity {
    pub provenance: String,
    pub report_sha256: Option<String>,
    pub held_out: Option<bool>,
    #[serde(default)]
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignmentResourcesIdentity {
    pub schema_version: u32,
    pub mms: AlignmentResourceIdentity,
    pub vad: AlignmentResourceIdentity,
    #[serde(default)]
    pub whisper: Option<AlignmentResourceIdentity>,
    #[serde(default)]
    pub xlsr: Option<AlignmentResourceIdentity>,
    pub score_boundary: f64,
    pub calibration: AlignmentCalibrationIdentity,
    pub language_codes: BTreeMap<String, String>,
    pub runtime_packages: BTreeMap<String, String>,
    #[serde(default)]
    pub vad_options: Option<serde_json::Value>,
}

impl AlignmentIdentity {
    /// Paths, operational limits and telemetry are not semantic resource identities.
    pub fn from_config(config: &crate::config::Alignment) -> Result<Self> {
        let resources: serde_json::Value = serde_json::from_slice(
            &fs::read(&config.resources).context("cannot read alignment resources")?,
        )
        .context("invalid schema-one alignment resources")?;
        Self::from_resources(config, &resources)
    }

    /// Build from the same captured declaration that is sent to the batch worker.
    pub(crate) fn from_resources(
        config: &crate::config::Alignment,
        declaration: &serde_json::Value,
    ) -> Result<Self> {
        let resources = AlignmentResourcesIdentity::deserialize(declaration)
            .context("invalid schema-one alignment resources")?;
        ensure!(
            resources.schema_version == 1,
            "unsupported alignment resources schema"
        );
        ensure!(
            resources.score_boundary.is_finite(),
            "nonfinite alignment score boundary"
        );
        let valid_hash =
            |hash: &str| hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit());
        for resource in [&resources.mms, &resources.vad]
            .into_iter()
            .chain(resources.whisper.as_ref())
            .chain(resources.xlsr.as_ref())
        {
            ensure!(
                resource.sha256.is_some() || !resource.files.is_empty(),
                "alignment resource requires content identity"
            );
            ensure!(
                resource.sha256.as_deref().is_none_or(valid_hash)
                    && resource.files.values().all(|hash| valid_hash(hash))
                    && resource
                        .manifest
                        .as_ref()
                        .is_none_or(|manifest| valid_hash(&manifest.sha256)),
                "invalid alignment resource SHA256"
            );
            ensure!(
                resource.score_boundary.is_none_or(f64::is_finite),
                "nonfinite resource score boundary"
            );
            if let Some(calibration) = &resource.calibration {
                ensure!(
                    !calibration.provenance.trim().is_empty()
                        && calibration.report_sha256.as_deref().is_none_or(valid_hash)
                        && calibration.sha256.as_deref().is_none_or(valid_hash),
                    "invalid resource calibration identity"
                );
            }
        }
        ensure!(
            !resources.calibration.provenance.trim().is_empty()
                && resources
                    .calibration
                    .report_sha256
                    .as_deref()
                    .is_none_or(valid_hash)
                && resources
                    .calibration
                    .sha256
                    .as_deref()
                    .is_none_or(valid_hash),
            "invalid alignment calibration identity"
        );
        let package = config.package_root.join("alignment");
        let mut code = BTreeMap::new();
        for name in crate::installation::ALIGNMENT_MODULES {
            let path = package.join(name);
            ensure!(path.is_file(), "alignment package lacks {name}");
            code.insert(name, crate::installation::artifact_sha256(&path)?);
        }
        Ok(Self {
            package_sha256: alignment_package_digest(&code)?,
            resources,
            capture_tdt_roles: config.capture_tdt_roles.clone(),
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectStatus {
    pub schema_version: u32,
    pub input: PathBuf,
    pub input_sha256: String,
    #[serde(default)]
    pub export_stem: Option<String>,
    pub stages: BTreeMap<String, Stage>,
    #[serde(default = "crate::config::default_asr_roles")]
    pub asr_roles: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alignment: Option<AlignmentIdentity>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recording_language: Option<crate::config::RecordingLanguage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub processing: Option<crate::audio::ProcessingPlan>,
}

#[derive(Serialize, Deserialize)]
struct ProcessingReviewGuard {
    schema_version: u32,
    input_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ExportPaths {
    pub txt: PathBuf,
    pub json: PathBuf,
}

impl ExportPaths {
    fn legacy(project: &Path) -> Self {
        Self {
            txt: project.join("transcript.txt"),
            json: project.join("transcript.json"),
        }
    }
}

fn source_stem(input: &Path) -> Result<String> {
    Ok(input
        .file_stem()
        .and_then(|s| s.to_str())
        .context("original audio filename must have a UTF-8 stem")?
        .to_owned())
}

impl ProjectStatus {
    pub fn whole_file(&self) -> bool {
        self.processing
            .as_ref()
            .is_some_and(crate::audio::ProcessingPlan::is_whole_file)
    }

    pub fn export_paths(&self, project: &Path) -> Result<ExportPaths> {
        let Some(stem) = &self.export_stem else {
            return Ok(ExportPaths::legacy(project));
        };
        let json = format!("{stem}.json");
        ensure!(
            !stem.is_empty()
                && !stem.contains('\0')
                && matches!(
                    Path::new(&json).components().collect::<Vec<_>>().as_slice(),
                    [std::path::Component::Normal(_)]
                ),
            "invalid original audio filename in workflow state"
        );
        let directory = if (self.alignment.is_some()
            && ["alignment.json", "utterances.json"]
                .iter()
                .any(|name| name.eq_ignore_ascii_case(&json)))
            || (self.processing.is_some() && json.eq_ignore_ascii_case("processing-layout.json"))
            || [
                "workflow.json",
                "manifest.json",
                "chunks.json",
                "diarization.json",
                "review-flags.json",
            ]
            .iter()
            .any(|name| name.eq_ignore_ascii_case(&json))
        {
            project.join("exports")
        } else {
            project.to_path_buf()
        };
        Ok(ExportPaths {
            txt: directory.join(format!("{stem}.txt")),
            json: directory.join(json),
        })
    }
}

pub fn export_paths(project: &Path) -> Result<ExportPaths> {
    status(project)?.export_paths(project)
}

pub fn diarization_export_paths(project: &Path) -> Result<ExportPaths> {
    let state = status(project)?;
    let exports = state.export_paths(project)?;
    let stem = exports
        .txt
        .file_stem()
        .context("export has no stem")?
        .to_string_lossy();
    let directory = project.join("exports");
    Ok(ExportPaths {
        txt: directory.join(format!("{stem}.diarization.txt")),
        json: directory.join(format!("{stem}.diarization.json")),
    })
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Outcome {
    Complete,
    PendingReview,
    StageComplete,
    Blocked,
    Interrupted,
}

pub fn prerequisite_steps_for_mode(
    target: Option<&Step>,
    roles: &[String],
    alignment: bool,
    whole_file: bool,
) -> Result<BTreeSet<String>> {
    let target = target.unwrap_or(&Step::Export).as_str();
    ensure_supported_step(target, whole_file)?;
    let mut selected = BTreeSet::from([target.to_owned()]);
    loop {
        let previous = selected.len();
        for stage in selected.clone() {
            selected.extend(parents_for_mode(&stage, roles, alignment, whole_file));
        }
        if selected.len() == previous {
            return Ok(selected);
        }
    }
}

pub(crate) fn state_path(project: &Path) -> PathBuf {
    project.join("workflow.json")
}

fn atomic_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let partial = path.with_extension("partial");
    let result = (|| {
        let mut file = File::create(&partial)?;
        serde_json::to_writer_pretty(&mut file, value)?;
        file.sync_all()?;
        fs::rename(&partial, path)?;
        File::open(path.parent().context("state has no parent")?)?.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&partial);
    }
    result
}

fn digest(value: &impl Serialize) -> Result<String> {
    Ok(hex::encode(Sha256::digest(serde_json::to_vec(value)?)))
}

/// Content digest of the alignment package module map. It names the modules and
/// their bytes only, so unrelated release files and artifact locations stay out.
pub(crate) fn alignment_package_digest(code: &BTreeMap<&str, String>) -> Result<String> {
    digest(code)
}

pub(crate) fn output_paths(project: &Path, step: &str, exports: &ExportPaths) -> Vec<PathBuf> {
    match step {
        "audio" => vec![project.join("audio.wav")],
        "chunks" => {
            let mut paths = vec![project.join("chunks.json"), project.join("clips")];
            let layout = project.join("processing-layout.json");
            if layout.exists() {
                paths.push(layout);
            }
            paths
        }
        "diarization" => {
            let mut paths = vec![project.join("diarization.json")];
            for suffix in ["native", "normalization"] {
                let sidecar = project.join(format!("diarization.{suffix}.json"));
                if sidecar.exists() {
                    paths.push(sidecar);
                }
            }
            paths
        }
        s if s.starts_with("asr:") => vec![project.join(s.strip_prefix("asr:").unwrap())],
        "review-flags" => vec![project.join("review-flags.json")],
        "alignment" => vec![project.join("alignment.json")],
        "utterances" => vec![project.join("utterances.json")],
        "review" => vec![project.join("reviews")],
        "export" => vec![exports.json.clone(), exports.txt.clone()],
        _ => vec![],
    }
}

fn tree_hash(root: &Path, paths: &[PathBuf]) -> Result<Option<String>> {
    tree_hash_with_emissions(root, paths, false)
}

fn tree_hash_with_emissions(
    root: &Path,
    paths: &[PathBuf],
    exclude_emissions: bool,
) -> Result<Option<String>> {
    let mut hash = Sha256::new();
    let mut count = 0usize;
    let mut stack = paths.to_vec();
    while let Some(path) = stack.pop() {
        if !path.exists() {
            return Ok(None);
        }
        if path.is_dir() {
            let mut entries = fs::read_dir(&path)?
                .map(|entry| entry.map(|e| e.path()))
                .collect::<std::io::Result<Vec<_>>>()?;
            entries.sort();
            stack.extend(entries.into_iter().rev());
        } else {
            if exclude_emissions
                && path
                    .file_name()
                    .is_some_and(|name| name.to_string_lossy().ends_with(".json.alignment.json"))
            {
                continue;
            }
            hash.update(path.strip_prefix(root)?.to_string_lossy().as_bytes());
            hash.update(core::hash_file(&path)?.as_bytes());
            count += 1;
        }
    }
    if count == 0 {
        return Ok(None);
    }
    Ok(Some(hex::encode(hash.finalize())))
}

fn presentation_only_emissions(status: &ProjectStatus, step: &str) -> bool {
    step.starts_with("asr:")
        && status.alignment.is_none()
        && status.asr_roles.len() == 1
        && status.processing.as_ref().is_some_and(|plan| {
            matches!(
                plan.processing,
                crate::audio::ProcessingMode::WholeFile { .. }
            )
        })
}

fn model<'a>(manifest: &'a JobManifest, role: &str) -> Result<(&'a str, &'a str)> {
    let model = manifest
        .models
        .iter()
        .find(|m| m.role == role)
        .with_context(|| format!("missing model {role}"))?;
    Ok((&model.repo, &model.revision))
}

fn stage_fingerprint(manifest: &JobManifest, step: &str, deps: &[String]) -> Result<String> {
    stage_fingerprint_for_mode(manifest, step, deps, None)
}

fn stage_fingerprint_for_mode(
    manifest: &JobManifest,
    step: &str,
    deps: &[String],
    alignment: Option<&AlignmentIdentity>,
) -> Result<String> {
    let params = match step {
        "audio" => serde_json::json!(["audio-v1", manifest.input_sha256]),
        "chunks" => match &manifest.processing {
            Some(plan) => serde_json::json!(["processing-layout-v1", plan]),
            None => serde_json::json!(["chunks-v1", 28.0, 0.8]),
        },
        "diarization" => {
            let mut params = serde_json::json!([
                manifest.diarization.program,
                manifest.diarization.args,
                manifest.diarization.threads,
                manifest.diarization.max_in_flight,
                manifest.diarization_script_sha256,
                model(manifest, "diarization")?
            ]);
            if let Some(engine) = &manifest.diarization.engine
                && engine != "pyannote"
            {
                params
                    .as_array_mut()
                    .expect("fingerprint parameters are an array")
                    .push(serde_json::json!(engine));
            }
            params
        }
        s if s.starts_with("asr:") => {
            let role = step.strip_prefix("asr:").unwrap();
            let adapter = manifest
                .asr
                .get(role)
                .with_context(|| format!("missing adapter {role}"))?;
            let mut params = serde_json::json!([
                adapter.program,
                adapter.args,
                adapter.threads,
                adapter.max_in_flight,
                manifest.asr_script_sha256.get(role),
                model(manifest, role)?
            ]);
            if let Some(engine) = &adapter.engine
                && Some(engine.as_str()) != crate::config::legacy_asr_engine(role)
            {
                params
                    .as_array_mut()
                    .expect("fingerprint parameters are an array")
                    .push(serde_json::json!(engine));
            }
            params
        }
        "review-flags" if alignment.is_some() => {
            serde_json::json!(pipeline::TURN_REVIEW_CACHE_VERSION)
        }
        "review-flags" => serde_json::json!("review-flags-v1"),
        "alignment" => {
            let mut params = serde_json::json!([
                "alignment-reference-units-v1",
                alignment.context("alignment identity required")?,
            ]);
            if let Some(language) = manifest.recording_language {
                params
                    .as_array_mut()
                    .expect("alignment fingerprint is an array")
                    .push(serde_json::json!(["recording-language-v1", language]));
            }
            params
        }
        "utterances" => {
            serde_json::json!(crate::utterance_pipeline::CANONICAL_ASSEMBLY_CACHE_VERSION)
        }
        // Prompt compaction is transport-only: existing validated answers remain reusable.
        "review" => serde_json::json!([manifest.llm, manifest.review_rules_sha256, "review-v1"]),
        "export" if alignment.is_some() => {
            serde_json::json!("export-conversation-turns-clean-txt-v9")
        }
        "export" if manifest.asr_roles.len() == 1 && pipeline::whole_file_processing(manifest) => {
            serde_json::json!([
                "export-unaligned-decoder-native-envelopes-v2",
                crate::conversation_review::CONTRACT
            ])
        }
        "export" => serde_json::json!("export-speaker-intersections-clean-txt-v4"),
        _ => bail!("unknown project step {step}"),
    };
    digest(&(step, params, deps))
}

fn fingerprints(manifest: &JobManifest) -> Result<BTreeMap<String, String>> {
    fingerprints_for_mode(manifest, None)
}

pub(crate) fn fingerprints_for_mode(
    manifest: &JobManifest,
    alignment: Option<&AlignmentIdentity>,
) -> Result<BTreeMap<String, String>> {
    let whole_file = pipeline::whole_file_processing(manifest);
    let normalized_audio = stage_fingerprint(manifest, "audio", &[])?;
    let mut result: BTreeMap<String, String> = BTreeMap::new();
    for step in steps_for_mode(&manifest.asr_roles, alignment.is_some(), whole_file) {
        let dependencies = if step == "review" && alignment.is_none() {
            manifest
                .asr_roles
                .iter()
                .map(|role| format!("asr:{role}"))
                .collect()
        } else {
            parents_for_mode(&step, &manifest.asr_roles, alignment.is_some(), whole_file)
        };
        let deps = dependencies
            .iter()
            .map(|parent| {
                if whole_file && step == "diarization" && parent == "audio" {
                    normalized_audio.clone()
                } else {
                    result[parent].clone()
                }
            })
            .collect::<Vec<_>>();
        // Whole-file audio now owns input geometry. Keep the exact former chunks
        // identity so cached ASR, frozen versions, alignment and paid reviews survive.
        let fingerprint = if whole_file && step == "audio" {
            stage_fingerprint(manifest, "chunks", std::slice::from_ref(&normalized_audio))?
        } else {
            stage_fingerprint_for_mode(manifest, &step, &deps, alignment)?
        };
        result.insert(step.clone(), fingerprint);
    }
    Ok(result)
}

fn checkpoint_fingerprints(
    manifest: &JobManifest,
    alignment: Option<&AlignmentIdentity>,
    saved_alignment: Option<&str>,
) -> Result<BTreeMap<String, String>> {
    let live = fingerprints_for_mode(manifest, alignment)?;
    let (Some(identity), Some(saved)) = (alignment, saved_alignment) else {
        return Ok(live);
    };
    if live["alignment"] == saved {
        return Ok(live);
    }
    for predecessor in
        crate::utterance_pipeline::alignment_package_predecessors(&identity.package_sha256)
    {
        let mut candidate = identity.clone();
        candidate.package_sha256 = (*predecessor).into();
        let compatible = fingerprints_for_mode(manifest, Some(&candidate))?;
        if compatible["alignment"] == saved {
            return Ok(compatible);
        }
    }
    Ok(live)
}

fn archive(project: &Path, step: &str, attempt: u64, exports: &ExportPaths) -> Result<()> {
    let mut paths = output_paths(project, step, exports);
    if step == "diarization" && state_path(project).exists() {
        let report = diarization_export_paths(project)?;
        paths.extend([report.txt, report.json]);
    }
    let existing = paths
        .into_iter()
        .filter(|path| path.exists())
        .collect::<Vec<_>>();
    if existing.is_empty() {
        return Ok(());
    }
    let destination = project
        .join("attempts")
        .join(step.replace(':', "-"))
        .join(attempt.to_string());
    fs::create_dir_all(&destination)?;
    for path in existing {
        let target = if step == "diarization" && path.starts_with(project.join("exports")) {
            destination.join(path.strip_prefix(project)?)
        } else {
            destination.join(path.file_name().context("output has no name")?)
        };
        fs::create_dir_all(target.parent().context("archive output has no directory")?)?;
        ensure!(
            !target.exists(),
            "attempt archive already exists: {}",
            target.display()
        );
        fs::rename(path, target)?;
    }
    if state_path(project).exists() {
        let state: ProjectStatus = serde_json::from_slice(&fs::read(state_path(project))?)?;
        if let Some(stage) = state.stages.get(step) {
            atomic_json(&destination.join(".stage.json"), stage)?;
        }
    }
    Ok(())
}

fn validate_legacy(
    project: &Path,
    input: &Path,
    step: &str,
    manifest: &JobManifest,
) -> Result<bool> {
    let chunks = || -> Result<Vec<crate::audio::Interval>> {
        if pipeline::whole_file_processing(manifest) {
            pipeline::asr_intervals(
                manifest,
                crate::audio::normalized_wav_duration(&project.join("audio.wav"))?,
            )
        } else {
            Ok(serde_json::from_slice(&fs::read(
                project.join("chunks.json"),
            )?)?)
        }
    };
    let valid = match step {
        "audio" if pipeline::whole_file_processing(manifest) => {
            crate::audio::normalized_wav_duration(&project.join("audio.wav")).is_ok()
        }
        "audio" => File::open(project.join("audio.wav")).is_ok_and(|mut file| {
            let mut header = [0u8; 12];
            file.metadata().is_ok_and(|meta| meta.len() > 44)
                && file.read_exact(&mut header).is_ok()
                && header.starts_with(b"RIFF")
                && &header[8..12] == b"WAVE"
        }),
        "chunks" => chunks().is_ok_and(|items| {
            let expected = crate::audio::duration(input)
                .and_then(|duration| pipeline::asr_intervals(manifest, duration));
            expected.is_ok_and(|expected| {
                let identity_matches = manifest.processing.as_ref().is_none_or(|plan| {
                    let path = project.join("processing-layout.json");
                    if !path.exists() {
                        return true;
                    }
                    fs::read(path)
                        .ok()
                        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                        .is_some_and(|identity| {
                            identity["schema_version"] == 1
                                && identity["coordinate_origin"] == "normalized_audio_seconds"
                                && identity["input_sha256"] == manifest.input_sha256
                                && serde_json::to_value(plan)
                                    .is_ok_and(|value| identity["plan"] == value)
                                && crate::audio::duration(input)
                                    .and_then(|duration| plan.layout_geometry(duration))
                                    .and_then(|layout| Ok(serde_json::to_value(layout)?))
                                    .is_ok_and(|value| identity["layout"] == value)
                        })
                });
                identity_matches
                    && items.len() == expected.len()
                    && items.iter().enumerate().all(|(i, c)| {
                        (c.start - expected[i].start).abs() < 0.001
                            && (c.end - expected[i].end).abs() < 0.001
                            && project.join("clips").join(format!("{i:05}.wav")).exists()
                    })
            })
        }),
        "diarization" => serde_json::from_slice::<core::Diarization>(
            &fs::read(project.join("diarization.json")).unwrap_or_default(),
        )
        .is_ok_and(|dia| {
            crate::audio::duration(input)
                .is_ok_and(|duration| core::validate_diarization(&dia, duration).is_ok())
        }),
        s if s.starts_with("asr:") => chunks().is_ok_and(|items| {
            items.iter().enumerate().all(|(i, c)| {
                let path = project
                    .join(step.strip_prefix("asr:").unwrap())
                    .join(format!("{i:05}.json"));
                serde_json::from_slice::<core::Hypothesis>(&fs::read(path).unwrap_or_default())
                    .is_ok_and(|hyp| core::validate_hypothesis(&hyp, c.end - c.start).is_ok())
            })
        }),
        "review-flags" => serde_json::from_slice::<Vec<serde_json::Value>>(
            &fs::read(project.join("review-flags.json")).unwrap_or_default(),
        )
        .is_ok(),
        "review" => chunks().is_ok_and(|items| {
            (0..items.len()).step_by(8).all(|start| {
                let path = project.join("reviews").join(format!("{start:05}.json"));
                serde_json::from_slice::<serde_json::Value>(&fs::read(path).unwrap_or_default())
                    .ok()
                    .and_then(|data| data["segments"].as_array().cloned())
                    .is_some_and(|segments| {
                        segments.len() == (items.len() - start).min(8)
                            && segments.iter().enumerate().all(|(j, entry)| {
                                entry["index"].as_u64() == Some((start + j) as u64)
                                    && entry["text"]
                                        .as_str()
                                        .is_some_and(|text| !text.trim().is_empty())
                                    && entry["language"].as_str().is_some_and(|lang| {
                                        ["de", "ru", "mixed", "unknown"].contains(&lang)
                                    })
                                    && entry["gap"].is_boolean()
                            })
                    })
            })
        }),
        "export" => {
            serde_json::from_slice::<pipeline::Transcript>(
                &fs::read(project.join("transcript.json")).unwrap_or_default(),
            )
            .is_ok()
                && fs::metadata(project.join("transcript.txt")).is_ok()
        }
        _ => false,
    };
    Ok(valid
        && tree_hash(
            project,
            &output_paths(project, step, &ExportPaths::legacy(project)),
        )?
        .is_some())
}

struct ProjectLock(File);

impl Drop for ProjectLock {
    fn drop(&mut self) {
        // Closing alone leaves flock held while a forked child still has the descriptor.
        if let Err(error) = fs2::FileExt::unlock(&self.0) {
            eprintln!("could not release project lock: {error:#}");
        }
    }
}

pub struct Project {
    root: PathBuf,
    _lock: ProjectLock,
    pub status: ProjectStatus,
    execution: execution::Handle,
}

impl Project {
    pub(crate) fn open(
        root: &Path,
        input: &Path,
        manifest: &JobManifest,
        legacy: Option<&JobManifest>,
        rerun: Option<&str>,
    ) -> Result<Self> {
        Self::open_with_alignment(root, input, manifest, legacy, rerun, None)
    }

    pub(crate) fn open_with_alignment(
        root: &Path,
        input: &Path,
        manifest: &JobManifest,
        legacy: Option<&JobManifest>,
        rerun: Option<&str>,
        alignment: Option<AlignmentIdentity>,
    ) -> Result<Self> {
        fs::create_dir_all(root)?;
        let root = root.canonicalize()?;
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(root.join(".workflow.lock"))?;
        lock.try_lock_exclusive()
            .context("project is already in use")?;
        let lock = ProjectLock(lock);
        ensure!(
            !crate::project_storage::is_compacted(&root)?,
            "project working data was compacted; transcribe the retained audio into a new project to reprocess"
        );
        let hash = &manifest.input_sha256;
        let initial_stem = source_stem(input)?;
        let input = input
            .canonicalize()
            .context("project input is unavailable")?;
        ensure!(
            core::hash_file(&input)? == *hash,
            "project input content changed"
        );
        let path = state_path(&root);
        let new_state = !path.exists();
        let mut status: ProjectStatus = if !new_state {
            serde_json::from_slice(&fs::read(&path)?).context("invalid workflow state")?
        } else {
            ProjectStatus {
                schema_version: 2,
                input: input.clone(),
                input_sha256: hash.clone(),
                export_stem: None,
                stages: BTreeMap::new(),
                asr_roles: manifest.asr_roles.clone(),
                alignment: None,
                recording_language: manifest.recording_language,
                processing: manifest.processing.clone(),
            }
        };
        ensure!(status.schema_version == 2, "unsupported workflow schema");
        for stage in status.stages.values_mut() {
            if stage.status == State::Running {
                stage.status = State::Failed;
                stage.warning = Some("stage failed or was interrupted; resume to retry".into());
                stage.detail = stage.warning.clone();
            }
        }
        crate::config::validate_asr_roles(&manifest.asr_roles)?;
        let previous_whole_file = status.whole_file();
        let whole_file = pipeline::whole_file_processing(manifest);
        if let Some(step) = rerun {
            ensure_supported_step(step, whole_file)?;
        }
        let layout_changed = if new_state {
            legacy.is_some_and(|old| old.processing != manifest.processing)
        } else {
            status.processing != manifest.processing
        };
        let layout_rerun = !new_state
            && manifest.processing.is_some()
            && matches!(rerun, Some("audio" | "chunks"));
        let roles_changed = !new_state && status.asr_roles != manifest.asr_roles;
        status.asr_roles = manifest.asr_roles.clone();
        status.recording_language = manifest.recording_language;
        ensure!(
            status.input_sha256 == *hash,
            "project input content changed"
        );
        let previous_exports = status.export_paths(&root)?;
        status.processing = manifest.processing.clone();
        let review_guard = root.join("runtime/processing-review-required.json");
        if layout_changed || layout_rerun {
            fs::create_dir_all(root.join("runtime"))?;
            atomic_json(
                &review_guard,
                &ProcessingReviewGuard {
                    schema_version: 1,
                    input_sha256: hash.clone(),
                },
            )?;
        }
        status.alignment = alignment.clone();
        if status.export_stem.is_none() {
            status.export_stem = Some(if new_state {
                initial_stem
            } else {
                source_stem(&status.input)?
            });
        }
        let exports = status.export_paths(&root)?;
        status.input = input.clone();
        let saved_alignment = status
            .stages
            .get("alignment")
            .filter(|_| rerun != Some("alignment"))
            .map(|stage| stage.fingerprint.as_str());
        let mut expected = checkpoint_fingerprints(manifest, alignment.as_ref(), saved_alignment)?;
        // Geometry belongs to preparation, not normalization. Same-content saved
        // PCM remains reusable across the old graph and explicit layout changes.
        if (whole_file || previous_whole_file)
            && let Some(stage) = status.stages.get_mut("audio")
            && stage.status == State::Ready
            && crate::audio::normalized_wav_duration(&root.join("audio.wav")).is_ok()
        {
            stage.fingerprint = expected["audio"].clone();
        }
        if whole_file {
            status.stages.remove("chunks");
        }
        if alignment.is_none()
            && manifest.asr_roles.len() == 1
            && pipeline::whole_file_processing(manifest)
        {
            expected.insert(
                "export".into(),
                digest(&(
                    &expected["export"],
                    pipeline::unaligned_timing_fingerprint(&root, manifest)?,
                ))?,
            );
            // Decoder companions are export-only inputs on this route. Migrate an unchanged
            // old combined artifact hash without changing its ASR/review fingerprints.
            let step = format!("asr:{}", manifest.asr_roles[0]);
            if let Some(stage) = status.stages.get_mut(&step) {
                let paths = output_paths(&root, &step, &previous_exports);
                if stage.output_sha256 == tree_hash(&root, &paths)? {
                    stage.output_sha256 = tree_hash_with_emissions(&root, &paths, true)?;
                }
            }
        }
        // Review flags include advisory diarization evidence, not text decisions.
        // Migrate validated older review checkpoints only when their text inputs
        // and review settings are unchanged.
        if alignment.is_none()
            && let Some(old) = legacy
        {
            let old_fingerprints = fingerprints(old)?;
            let asr_unchanged = old.asr_roles == manifest.asr_roles
                && manifest.asr_roles.iter().all(|role| {
                    let step = format!("asr:{role}");
                    old_fingerprints[&step] == expected[&step]
                });
            if asr_unchanged
                && old.llm == manifest.llm
                && old.review_rules_sha256 == manifest.review_rules_sha256
            {
                let flags_deps = parents_for_mode(
                    "review-flags",
                    &old.asr_roles,
                    false,
                    pipeline::whole_file_processing(old),
                )
                .iter()
                .map(|parent| old_fingerprints[parent].clone())
                .collect::<Vec<_>>();
                let old_flags = stage_fingerprint(old, "review-flags", &flags_deps)?;
                let old_review = stage_fingerprint(old, "review", &[old_flags])?;
                if let Some(stage) = status.stages.get_mut("review")
                    && stage.fingerprint == old_review
                {
                    stage.fingerprint = expected["review"].clone();
                }
            }
        }
        if new_state && let Some(old) = legacy {
            ensure!(
                old.schema_version == 1,
                "unsupported legacy manifest schema"
            );
            ensure!(
                old.input_sha256 == *hash,
                "legacy project input content changed"
            );
            let previous = fingerprints(old)?;
            for step in steps_for_mode(&manifest.asr_roles, alignment.is_some(), whole_file) {
                let dependencies = if step == "review" && alignment.is_none() {
                    manifest
                        .asr_roles
                        .iter()
                        .map(|role| format!("asr:{role}"))
                        .collect()
                } else {
                    parents_for_mode(&step, &manifest.asr_roles, alignment.is_some(), whole_file)
                };
                if step != "export"
                    && previous
                        .get(&step)
                        .is_some_and(|fingerprint| fingerprint == &expected[&step])
                    && dependencies.iter().all(|p| {
                        status
                            .stages
                            .get(p)
                            .is_some_and(|s| s.status == State::Ready)
                    })
                    && validate_legacy(&root, &input, &step, manifest)?
                {
                    let output_sha256 = tree_hash_with_emissions(
                        &root,
                        &output_paths(&root, &step, &exports),
                        presentation_only_emissions(&status, &step),
                    )?;
                    status.stages.insert(
                        step.clone(),
                        Stage {
                            status: State::Ready,
                            attempts: 1,
                            fingerprint: expected[&step].clone(),
                            output_sha256,
                            warning: None,
                            detail: None,
                        },
                    );
                }
            }
        }
        let forced = rerun
            .map(|step| {
                descendants_for_mode(step, &manifest.asr_roles, alignment.is_some(), whole_file)
            })
            .transpose()?
            .unwrap_or_default();
        let mut invalid = BTreeSet::new();
        let inactive = status
            .stages
            .keys()
            .filter_map(|step| step.strip_prefix("asr:"))
            .chain(manifest.asr.keys().map(String::as_str))
            .filter(|role| !manifest.asr_roles.iter().any(|active| active == role))
            .map(|role| format!("asr:{role}"))
            .collect::<BTreeSet<_>>();
        for step in inactive {
            let stage = status.stages.entry(step).or_insert(Stage {
                status: State::Skipped,
                attempts: 0,
                fingerprint: String::new(),
                output_sha256: None,
                warning: None,
                detail: None,
            });
            stage.status = State::Skipped;
            stage.warning = Some("ASR role is not selected for this project run".into());
            stage.detail = stage.warning.clone();
        }
        if alignment.is_none() {
            for step in ["alignment", "utterances"] {
                if let Some(stage) = status.stages.get_mut(step) {
                    stage.status = State::Skipped;
                    stage.warning = Some("alignment mode is disabled".into());
                    stage.detail = stage.warning.clone();
                }
            }
        }
        for step in steps_for_mode(&manifest.asr_roles, alignment.is_some(), whole_file) {
            let exclude_emissions = presentation_only_emissions(&status, &step);
            let previous = status.stages.get(&step).cloned();
            let changed_parent =
                parents_for_mode(&step, &manifest.asr_roles, alignment.is_some(), whole_file)
                    .into_iter()
                    .find(|parent| invalid.contains(parent))
                    .filter(|_| {
                        !(alignment.is_none()
                            && step == "review"
                            && invalid.contains("diarization")
                            && !manifest
                                .asr_roles
                                .iter()
                                .any(|role| invalid.contains(&format!("asr:{role}")))
                            && !forced.contains("review"))
                    });
            let stale = forced.contains(&step) || changed_parent.is_some();
            let fingerprint = &expected[&step];
            let changed = previous
                .as_ref()
                .is_some_and(|s| s.fingerprint != *fingerprint);
            let damaged = if let Some(s) = &previous {
                s.status == State::Ready
                    && tree_hash_with_emissions(
                        &root,
                        &output_paths(&root, &step, &previous_exports),
                        exclude_emissions,
                    )?
                    .as_ref()
                        != s.output_sha256.as_ref()
            } else {
                false
            };
            if stale || changed || damaged {
                invalid.insert(step.clone());
                if let Some(old) = &previous {
                    archive(&root, &step, old.attempts, &previous_exports)?;
                    if step == "export" && exports != previous_exports {
                        archive(&root, &step, old.attempts, &exports)?;
                    }
                }
            }
            let stage = status.stages.entry(step.clone()).or_insert(Stage {
                status: State::NotStarted,
                attempts: 0,
                fingerprint: fingerprint.clone(),
                output_sha256: None,
                warning: None,
                detail: None,
            });
            if stale || changed || damaged {
                stage.status = State::Stale;
                stage.output_sha256 = None;
                stage.warning = None;
                stage.detail = Some(if forced.contains(&step) {
                    if rerun == Some(step.as_str()) {
                        "explicit rerun requested".into()
                    } else {
                        format!("dependency {} explicitly rerun", rerun.unwrap())
                    }
                } else if damaged {
                    "stage output changed or is missing".into()
                } else if step == "review-flags" && roles_changed {
                    "enabled ASR models changed".into()
                } else if let Some(parent) = changed_parent {
                    format!("dependency {parent} changed")
                } else if step == "audio" {
                    "input settings changed".into()
                } else if step.starts_with("asr:") || step == "diarization" {
                    "model or adapter settings changed".into()
                } else if step == "review" {
                    "LLM or review settings changed".into()
                } else {
                    "stage settings changed".into()
                });
            } else if stage.status == State::Ready {
                stage.warning = None;
                stage.detail = None;
            } else if stage.status == State::Skipped {
                stage.status = if stage.output_sha256.is_some()
                    && tree_hash_with_emissions(
                        &root,
                        &output_paths(&root, &step, &exports),
                        exclude_emissions,
                    )?
                    .as_ref()
                        == stage.output_sha256.as_ref()
                {
                    State::Ready
                } else {
                    stage.output_sha256 = None;
                    State::NotStarted
                };
                stage.warning = None;
                stage.detail = None;
            } else if stage.warning.is_some() {
                stage.detail = stage.warning.clone();
            }
            stage.fingerprint = fingerprint.clone();
        }
        if new_state {
            for step in steps_for_mode(&manifest.asr_roles, alignment.is_some(), whole_file) {
                if status.stages[&step].status != State::Ready {
                    archive(&root, &step, 0, &previous_exports)?;
                    if step == "export" && exports != previous_exports {
                        archive(&root, &step, 0, &exports)?;
                    }
                }
            }
        }
        atomic_json(&path, &status)?;
        if rerun == Some("review") && review_guard.exists() {
            fs::remove_file(&review_guard)
                .context("cannot authorize manual review after processing layout change")?;
        }
        let execution = execution::Handle::open(&root, &status)?;
        execution.reconcile(&status)?;
        let mut project = Self {
            root,
            _lock: lock,
            status,
            execution,
        };
        project.apply_controls()?;
        Ok(project)
    }

    pub(crate) fn ready(&self, step: &str) -> bool {
        if self.is_skipped(step) || self.status.stages[step].status != State::Ready {
            return false;
        }
        match self.execution.snapshot() {
            Ok(snapshot) => snapshot
                .stages
                .get(step)
                .is_some_and(|view| view.status == State::Ready),
            Err(err) => {
                eprintln!("cannot read execution state for {step}: {err:#}");
                false
            }
        }
    }

    pub(crate) fn manual_review_required(&self) -> Result<bool> {
        let path = self.root.join("runtime/processing-review-required.json");
        if !path.exists() {
            return Ok(false);
        }
        let guard: ProcessingReviewGuard =
            serde_json::from_slice(&fs::read(path)?).context("invalid processing review guard")?;
        ensure!(
            guard.schema_version == 1 && guard.input_sha256 == self.status.input_sha256,
            "processing review guard does not match this project"
        );
        Ok(true)
    }

    pub(crate) fn begin(&mut self, step: &str) -> Result<()> {
        ensure!(
            !self.is_skipped(step),
            "step {step} was skipped; restore it before running"
        );
        self.execution.begin_stage(step)?;
        self.status = status(&self.root)?;
        Ok(())
    }

    pub(crate) fn finish(&mut self, step: &str) -> Result<()> {
        self.execution.finish_stage(step)?;
        self.status = status(&self.root)?;
        Ok(())
    }

    pub(crate) fn warning(&mut self, step: &str, pending: bool, message: &str) -> Result<()> {
        let state = if pending {
            State::PendingExternal
        } else {
            State::Failed
        };
        self.execution.fail_stage(step, state, message)?;
        self.status = status(&self.root)?;
        Ok(())
    }

    pub(crate) fn archive_incomplete_review_export(&self) -> Result<()> {
        let stage = self
            .status
            .stages
            .get("export")
            .context("missing export stage")?;
        if stage.output_sha256.is_some() {
            archive(
                &self.root,
                "export",
                stage.attempts,
                &self.status.export_paths(&self.root)?,
            )?;
        }
        Ok(())
    }

    pub(crate) fn cached_warning(&mut self, step: &str, message: &str) -> Result<()> {
        self.execution.cached_warning(step, message)?;
        self.status = status(&self.root)?;
        Ok(())
    }

    fn save(&self) -> Result<()> {
        atomic_json(&state_path(&self.root), &self.status)
    }

    pub fn execution(&self) -> execution::Handle {
        self.execution.clone()
    }

    pub fn is_skipped(&self, step: &str) -> bool {
        match self.execution.is_skipped(step) {
            Ok(skipped) => skipped,
            Err(err) => {
                eprintln!("cannot read execution skip state: {err:#}");
                true
            }
        }
    }

    pub fn select_retry(&mut self, attempt_id: &str) -> Result<()> {
        let snapshot = self.execution.snapshot()?;
        let attempt = snapshot
            .attempts
            .get(attempt_id)
            .context("unknown retry attempt")?;
        ensure!(attempt.status == State::Ready, "retry has not completed");
        self.execution.select_retry(attempt_id)?;
        self.status = status(&self.root)?;
        Ok(())
    }

    pub fn apply_controls(&mut self) -> Result<()> {
        self.execution.apply_controls()?;
        self.project_execution()
    }

    fn project_execution(&mut self) -> Result<()> {
        self.execution.project_legacy()?;
        self.status = status(&self.root)?;
        Ok(())
    }

    pub(crate) fn finish_execution(&mut self) {
        match self.execution.snapshot() {
            Ok(snapshot) => {
                for attempt in snapshot
                    .attempts
                    .values()
                    .filter(|attempt| attempt.status == State::Running)
                {
                    if let Err(error) = self.execution.fail_stage(
                        &attempt.step,
                        State::Failed,
                        "stage failed or was interrupted; resume to retry",
                    ) {
                        eprintln!("could not persist interrupted attempt: {error:#}");
                    }
                }
            }
            Err(error) => eprintln!("could not read execution state on shutdown: {error:#}"),
        }
        match status(&self.root) {
            Ok(status) => self.status = status,
            Err(error) => eprintln!("could not refresh completed stages on shutdown: {error:#}"),
        }
        let mut changed = false;
        for stage in self.status.stages.values_mut() {
            if stage.status == State::Running {
                stage.status = State::Failed;
                stage.warning = Some("stage failed or was interrupted; resume to retry".into());
                stage.detail = stage.warning.clone();
                changed = true;
            }
        }
        if changed && let Err(err) = self.save() {
            eprintln!("could not persist failed project stages: {err:#}");
        }
        if changed {
            for (step, stage) in &self.status.stages {
                if stage.status == State::Failed
                    && stage.warning.as_deref()
                        == Some("stage failed or was interrupted; resume to retry")
                    && let Err(err) = self.execution.fail_stage(
                        step,
                        State::Failed,
                        "stage failed or was interrupted; resume to retry",
                    )
                {
                    eprintln!("could not persist interrupted execution: {err:#}");
                }
            }
        }
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        self.finish_execution();
    }
}

pub fn status(project: &Path) -> Result<ProjectStatus> {
    let mut state: ProjectStatus = serde_json::from_slice(
        &fs::read(state_path(project)).context("project has no workflow state")?,
    )?;
    ensure!(state.schema_version == 2, "unsupported workflow schema");
    crate::config::validate_asr_roles(&state.asr_roles)?;
    state.export_paths(project)?;
    if project.join(".execution").join("state.json").exists() {
        let execution = execution::snapshot(project)?;
        for (step, view) in &execution.stages {
            if let Some(stage) = state.stages.get_mut(step) {
                stage.status = view.status;
                if view
                    .detail
                    .as_deref()
                    .is_some_and(|detail| detail.starts_with("conversation review incomplete:"))
                {
                    stage.warning = view.detail.clone();
                    stage.detail = view.detail.clone();
                }
                if execution.skipped.contains(step) {
                    stage.warning = Some("step was skipped by user".into());
                    stage.detail = stage.warning.clone();
                }
            }
        }
    }
    if !project.join(".execution/state.json").exists()
        && state
            .stages
            .get("review")
            .is_some_and(|stage| stage.status == State::Ready)
    {
        let exports = state.export_paths(project)?;
        if let Some(coverage) = crate::conversation_review::saved_coverage(project, &exports.json)?
            && !coverage.complete()
        {
            let message = coverage.warning();
            for step in descendants_for_mode(
                "review",
                &state.asr_roles,
                state.alignment.is_some(),
                state.whole_file(),
            )? {
                if let Some(stage) = state.stages.get_mut(&step)
                    && stage.status == State::Ready
                {
                    stage.status = if step == "review" {
                        State::PendingExternal
                    } else {
                        State::Blocked
                    };
                    stage.warning = Some(message.clone());
                    stage.detail = Some(message.clone());
                }
            }
        }
    }
    if state.whole_file() {
        state.stages.remove("chunks");
    }
    // A crash after archive cutover but before input rebinding is recoverable
    // from the retained original, without changing identity or rerunning ASR.
    if !state.input.is_file()
        && project.join(".storage-archive").is_dir()
        && !crate::project_storage::is_compacted(project)?
    {
        let stem = state
            .export_stem
            .as_deref()
            .or_else(|| state.input.file_stem().and_then(|stem| stem.to_str()));
        if let Some(stem) = stem {
            let extension = state
                .input
                .extension()
                .and_then(|extension| extension.to_str())
                .unwrap_or("mp3");
            let retained = project
                .join("retained-audio")
                .join(format!("{stem}.{extension}"));
            if retained.is_file() && core::hash_file(&retained)? == state.input_sha256 {
                state.input = retained;
            }
        }
    }
    Ok(state)
}

pub(crate) fn completed_stage_artifact(project: &Path, step: &str) -> Result<(String, String)> {
    let mut state: ProjectStatus = serde_json::from_slice(&fs::read(state_path(project))?)?;
    ensure!(state.schema_version == 2, "unsupported workflow schema");
    if step == "export" && presentation_only_emissions(&state, "asr:primeline") {
        let manifest: JobManifest =
            serde_json::from_slice(&fs::read(project.join("manifest.json"))?)?;
        let base = fingerprints(&manifest)?;
        let fingerprint = digest(&(
            &base["export"],
            pipeline::unaligned_timing_fingerprint(project, &manifest)?,
        ))?;
        state
            .stages
            .get_mut(step)
            .context("unknown step")?
            .fingerprint = fingerprint;
        atomic_json(&state_path(project), &state)?;
    }
    let fingerprint = state
        .stages
        .get(step)
        .context("unknown step")?
        .fingerprint
        .clone();
    let hash = stage_output_hash(project, &state, step)?;
    Ok((hash, fingerprint))
}

pub(crate) fn stage_output_hash(
    project: &Path,
    state: &ProjectStatus,
    step: &str,
) -> Result<String> {
    let exports = state.export_paths(project)?;
    tree_hash_with_emissions(
        project,
        &output_paths(project, step, &exports),
        presentation_only_emissions(state, step),
    )?
    .with_context(|| format!("missing outputs for {step}"))
}

pub(crate) fn project_completed_stage(project: &Path, step: &str, hash: String) -> Result<()> {
    let mut state: ProjectStatus = serde_json::from_slice(&fs::read(state_path(project))?)?;
    ensure!(state.schema_version == 2, "unsupported workflow schema");
    let stage = state.stages.get_mut(step).context("unknown step")?;
    if stage.status != State::Running {
        stage.attempts += 1;
    }
    stage.status = State::Ready;
    stage.output_sha256 = Some(hash);
    stage.warning = None;
    stage.detail = None;
    atomic_json(&state_path(project), &state)
}

pub(crate) fn project_started_stage(project: &Path, step: &str) -> Result<()> {
    let mut state: ProjectStatus = serde_json::from_slice(&fs::read(state_path(project))?)?;
    let stage = state.stages.get_mut(step).context("unknown step")?;
    if stage.status != State::Running {
        stage.attempts += 1;
    }
    stage.status = State::Running;
    stage.warning = None;
    stage.detail = None;
    atomic_json(&state_path(project), &state)
}

pub(crate) fn project_stage_warning(
    project: &Path,
    step: &str,
    status: State,
    message: &str,
) -> Result<()> {
    let mut state: ProjectStatus = serde_json::from_slice(&fs::read(state_path(project))?)?;
    if step.starts_with("check:") {
        return Ok(());
    }
    let stage = state.stages.get_mut(step).context("unknown step")?;
    stage.status = status;
    stage.warning = Some(message.into());
    stage.detail = stage.warning.clone();
    atomic_json(&state_path(project), &state)
}

pub(crate) fn project_selected_stage(project: &Path, step: &str) -> Result<()> {
    let mut state: ProjectStatus = serde_json::from_slice(&fs::read(state_path(project))?)?;
    ensure!(state.schema_version == 2, "unsupported workflow schema");
    let exports = state.export_paths(project)?;
    let hash = tree_hash_with_emissions(
        project,
        &output_paths(project, step, &exports),
        presentation_only_emissions(&state, step),
    )?
    .with_context(|| format!("selected outputs for {step} are missing"))?;
    let stage = state.stages.get_mut(step).context("unknown step")?;
    stage.status = State::Ready;
    stage.attempts += 1;
    stage.output_sha256 = Some(hash);
    stage.warning = None;
    stage.detail = None;
    atomic_json(&state_path(project), &state)
}

pub(crate) fn project_control_state(
    project: &Path,
    previous: &execution::Snapshot,
    execution: &mut execution::Snapshot,
) -> Result<()> {
    let mut state: ProjectStatus = serde_json::from_slice(&fs::read(state_path(project))?)?;
    ensure!(state.schema_version == 2, "unsupported workflow schema");
    let exports = state.export_paths(project)?;
    let mut changed = false;
    for (step, view) in &execution.stages {
        let Some(stage) = state.stages.get_mut(step) else {
            continue;
        };
        let invalidated = matches!(view.status, State::Stale | State::NotStarted)
            && matches!(stage.status, State::Ready | State::Skipped);
        let retain_partial_asr = step.starts_with("asr:")
            && stage.status == State::Skipped
            && stage.output_sha256.is_none()
            && view.status == State::NotStarted;
        if invalidated && !retain_partial_asr {
            archive(project, step, stage.attempts, &exports)?;
        }
        if let Some(id) = previous
            .stages
            .get(step)
            .and_then(|view| view.selected_attempt.as_ref())
            && execution.stages[step].selected_attempt.as_deref() != Some(id)
            && (invalidated || stage.status == State::Stale)
            && let Some(artifact) = execution
                .attempts
                .get_mut(id)
                .and_then(|attempt| attempt.artifact.as_mut())
        {
            let archived = project
                .join("attempts")
                .join(step.replace(':', "-"))
                .join(stage.attempts.to_string());
            if artifact.path == project && archived.exists() {
                artifact.path = archived;
            }
        }
        if stage.status == view.status {
            if stage.detail != view.detail {
                stage.detail = view.detail.clone();
                changed = true;
            }
            continue;
        }
        stage.status = view.status;
        stage.detail = view.detail.clone();
        if matches!(view.status, State::Stale | State::NotStarted) {
            stage.output_sha256 = None;
        }
        if view.status == State::Skipped {
            stage.warning = Some("step was skipped by user".into());
            stage.detail = stage.warning.clone();
        } else if stage.warning.as_deref() == Some("step was skipped by user") {
            stage.warning = None;
        }
        changed = true;
    }
    if changed {
        atomic_json(&state_path(project), &state)?;
    }
    Ok(())
}

pub(crate) fn compacted_outcome(
    config: &Config,
    project: &Path,
    input: Option<&Path>,
    language: Option<crate::config::RecordingLanguage>,
) -> Result<Option<Outcome>> {
    if !crate::project_storage::is_compacted(project)? {
        return Ok(None);
    }
    let state = status(project)?;
    if let Some(roles) = &config.asr_selection {
        ensure!(
            roles.len() == state.asr_roles.len()
                && roles.iter().all(|role| state.asr_roles.contains(role)),
            "compacted project ASR selection cannot change; transcribe into a new project"
        );
    }
    if let Some(input) = input {
        ensure!(
            core::hash_file(input)? == state.input_sha256,
            "replacement input differs from the project's original audio"
        );
    }
    ensure!(
        language.is_none() || language == state.recording_language,
        "compacted project language cannot change; transcribe into a new project"
    );
    let exports = state.export_paths(project)?;
    if let Some(coverage) = crate::conversation_review::saved_coverage(project, &exports.json)?
        && !coverage.complete()
    {
        eprintln!(
            "{}; restoring archived checkpoints to restart review without rerunning ASR",
            coverage.warning()
        );
        crate::project_storage::restore_for_review(project)?;
        return Ok(None);
    }
    crate::project_storage::compact(project)?;
    Ok(Some(Outcome::Complete))
}

pub fn resume(config: &Config, project: &Path, sequential_asr: bool) -> Result<Outcome> {
    if let Some(outcome) = compacted_outcome(config, project, None, None)? {
        return Ok(outcome);
    }
    let state = status(project)?;
    let input = state
        .input
        .canonicalize()
        .context("project input is unavailable")?;
    ensure!(
        core::hash_file(&input)? == state.input_sha256,
        "project input changed; restore original content before resuming"
    );
    pipeline::transcribe_outcome(config, &input, project, sequential_asr)
}

pub fn resume_with_input(
    config: &Config,
    project: &Path,
    new_input: &Path,
    sequential_asr: bool,
) -> Result<Outcome> {
    if let Some(outcome) = compacted_outcome(config, project, Some(new_input), None)? {
        return Ok(outcome);
    }
    let state = status(project)?;
    let input = new_input
        .canonicalize()
        .context("replacement input is unavailable")?;
    ensure!(
        core::hash_file(&input)? == state.input_sha256,
        "replacement input differs from the project's original audio"
    );
    pipeline::transcribe_outcome(config, &input, project, sequential_asr)
}

pub fn resume_with_language(
    config: &Config,
    project: &Path,
    input: Option<&Path>,
    sequential_asr: bool,
    language: crate::config::RecordingLanguage,
) -> Result<Outcome> {
    if let Some(outcome) = compacted_outcome(config, project, input, Some(language))? {
        return Ok(outcome);
    }
    let state = status(project)?;
    let input = input
        .unwrap_or(&state.input)
        .canonicalize()
        .context("project input is unavailable; supply --input with identical content")?;
    ensure!(
        core::hash_file(&input)? == state.input_sha256,
        "replacement input differs from the project's original audio"
    );
    pipeline::transcribe_selected_with_language(
        config,
        &input,
        project,
        sequential_asr,
        None,
        None,
        Some(language),
    )
}

pub fn rerun(
    config: &Config,
    project: &Path,
    step: impl AsRef<str>,
    sequential_asr: bool,
) -> Result<Outcome> {
    rerun_with_language(config, project, step, sequential_asr, None)
}

pub fn rerun_with_language(
    config: &Config,
    project: &Path,
    step: impl AsRef<str>,
    sequential_asr: bool,
    language: Option<crate::config::RecordingLanguage>,
) -> Result<Outcome> {
    let step: Step = step.as_ref().parse()?;
    if crate::project_storage::is_compacted(project)? {
        ensure!(
            matches!(step, Step::Review),
            "compacted projects can restore working checkpoints only for a review rerun"
        );
        crate::project_storage::restore_for_review(project)?;
    }
    let state = status(project)?;
    ensure_supported_step(step.as_str(), state.whole_file())?;
    ensure!(
        config.alignment.is_some() || !matches!(&step, Step::Alignment | Step::Utterances),
        "alignment and utterances require explicit alignment configuration"
    );
    if let Some(role) = step.as_str().strip_prefix("asr:") {
        ensure!(
            config.asr.contains_key(role),
            "ASR role {role:?} is not configured"
        );
    }
    let input = state
        .input
        .canonicalize()
        .context("project input is unavailable")?;
    ensure!(
        core::hash_file(&input)? == state.input_sha256,
        "project input changed; restore original content before rerunning"
    );
    if language.is_some() {
        pipeline::transcribe_selected_with_language(
            config,
            &input,
            project,
            sequential_asr,
            Some(step.as_str()),
            None,
            language,
        )
    } else {
        pipeline::transcribe_step(config, &input, project, sequential_asr, Some(step.as_str()))
    }
}

pub fn run_stage(
    config: &Config,
    project: &Path,
    step: Step,
    input: Option<&Path>,
    sequential_asr: bool,
) -> Result<Outcome> {
    run_stage_with_language(config, project, step, input, sequential_asr, None)
}

pub fn run_stage_with_language(
    config: &Config,
    project: &Path,
    step: Step,
    input: Option<&Path>,
    sequential_asr: bool,
    language: Option<crate::config::RecordingLanguage>,
) -> Result<Outcome> {
    let mut state = if state_path(project).exists() {
        Some(status(project)?)
    } else {
        None
    };
    ensure_supported_step(
        step.as_str(),
        state.as_ref().map_or_else(
            || {
                config
                    .processing
                    .as_ref()
                    .is_some_and(crate::audio::ProcessingPlan::is_whole_file)
            },
            ProjectStatus::whole_file,
        ),
    )?;
    if crate::project_storage::is_compacted(project)? {
        ensure!(
            matches!(step, Step::Export),
            "project working data was compacted; only the retained export is available; use a new project to run stages"
        );
        if let Some(outcome) = compacted_outcome(config, project, input, language)? {
            return Ok(outcome);
        }
        state = Some(status(project)?);
    }
    ensure!(
        config.alignment.is_some() || !matches!(&step, Step::Alignment | Step::Utterances),
        "alignment and utterances require explicit alignment configuration"
    );
    if let Some(role) = step.as_str().strip_prefix("asr:") {
        ensure!(
            config.asr.contains_key(role),
            "ASR role {role:?} is not configured"
        );
    }
    let input = if let Some(state) = state {
        let path = input
            .unwrap_or(&state.input)
            .canonicalize()
            .context("project input is unavailable; supply --input with identical content")?;
        ensure!(
            core::hash_file(&path)? == state.input_sha256,
            "replacement input differs from the project's original audio"
        );
        path
    } else {
        input.context("new project requires --input")?.to_path_buf()
    };
    if language.is_some() {
        pipeline::transcribe_selected_with_language(
            config,
            &input,
            project,
            sequential_asr,
            None,
            Some(step),
            language,
        )
    } else {
        pipeline::transcribe_selected(config, &input, project, sequential_asr, None, Some(step))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::{Adapter, Llm},
        models::ModelSpec,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    #[test]
    fn parses_public_step_names() {
        for name in STEPS {
            assert_eq!(name.parse::<Step>().unwrap().as_str(), name);
        }
        assert_eq!(
            "asr:custom_5".parse::<Step>().unwrap().as_str(),
            "asr:custom_5"
        );
        assert!("asr:../unsafe".parse::<Step>().is_err());
    }

    #[test]
    fn inactive_partial_asr_is_retained_and_can_be_reenabled() {
        let (path, input, mut manifest) = fixture();
        let mut project = Project::open(&path, &input, &manifest, None, None).unwrap();
        project.begin("asr:qwen").unwrap();
        fs::create_dir(path.join("qwen")).unwrap();
        fs::write(path.join("qwen/partial.json"), b"partial work").unwrap();
        drop(project);
        manifest.asr_roles = vec!["primeline".into(), "flix".into()];
        let project = Project::open(&path, &input, &manifest, None, None).unwrap();
        assert_eq!(project.status.stages["asr:qwen"].status, State::Skipped);
        assert_eq!(project.status.stages["asr:qwen"].attempts, 1);
        assert_eq!(
            fs::read(path.join("qwen/partial.json")).unwrap(),
            b"partial work"
        );
        drop(project);
        manifest.asr_roles = crate::config::default_asr_roles();
        let project = Project::open(&path, &input, &manifest, None, None).unwrap();
        assert_eq!(project.status.stages["asr:qwen"].status, State::NotStarted);
        assert!(project.status.stages["asr:qwen"].warning.is_none());
        assert!(path.join("qwen/partial.json").exists());
        drop(project);
        fs::remove_dir_all(path).unwrap();
    }

    fn fixture() -> (PathBuf, PathBuf, JobManifest) {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
            "target/workflow-test-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        let path = path.canonicalize().unwrap();
        let input = path.join("input.mp3");
        fs::write(&input, b"original source").unwrap();
        let adapter = Adapter {
            program: "python3".into(),
            script: "adapter.py".into(),
            engine: None,
            args: vec![],
            threads: 1,
            max_in_flight: 1,
        };
        let models = ["primeline", "flix", "qwen", "diarization"]
            .iter()
            .map(|role| ModelSpec {
                role: (*role).into(),
                repo: format!("repo/{role}"),
                revision: "rev1".into(),
                path: format!("/models/{role}").into(),
            })
            .collect();
        let manifest = JobManifest {
            schema_version: 1,
            input_sha256: core::hash_file(&input).unwrap(),
            models,
            asr: ["primeline", "flix", "qwen"]
                .iter()
                .map(|role| ((*role).into(), adapter.clone()))
                .collect(),
            asr_script_sha256: ["primeline", "flix", "qwen"]
                .iter()
                .map(|role| ((*role).into(), "script".into()))
                .collect(),
            diarization: adapter,
            diarization_script_sha256: "script".into(),
            llm: Llm::default(),
            review_rules: None,
            review_rules_sha256: None,
            asr_roles: crate::config::default_asr_roles(),
            recording_language: None,
            processing: None,
        };
        (path, input, manifest)
    }

    fn finished(path: &Path, input: &Path, manifest: &JobManifest) {
        let mut project = Project::open(path, input, manifest, None, None).unwrap();
        let exports = project.status.export_paths(path).unwrap();
        for step in steps_for_mode(&manifest.asr_roles, false, false) {
            for file in output_paths(path, &step, &exports) {
                if file.extension().is_none() {
                    fs::create_dir_all(&file).unwrap();
                    fs::write(file.join("00000.json"), "payload").unwrap();
                } else if file.file_name().is_some_and(|name| name == "chunks.json") {
                    fs::write(file, r#"[{"start":0.0,"end":1.0}]"#).unwrap();
                } else if file == exports.json {
                    fs::write(file, r#"{"schema_version":2,"segments":[]}"#).unwrap();
                } else {
                    fs::write(file, "payload").unwrap();
                }
            }
            project.begin(&step).unwrap();
            project.finish(&step).unwrap();
        }
    }

    #[test]
    fn model_specific_layout_fingerprints_leave_audio_and_diarization_unchanged() {
        let (directory, input, legacy) = fixture();
        let old = fingerprints(&legacy).unwrap();
        let mut configured = legacy.clone();
        configured.processing = Some(
            crate::audio::ProcessingPlan::new(
                "primeline",
                crate::audio::ProcessingMode::Bounded {
                    asr: crate::audio::BlockSettings::new(60.0, 0.8).unwrap(),
                    alignment: crate::audio::BlockSettings::new(60.0, 0.8).unwrap(),
                },
            )
            .unwrap(),
        );
        let new = fingerprints(&configured).unwrap();
        assert_eq!(old["audio"], new["audio"]);
        assert_eq!(old["diarization"], new["diarization"]);
        for step in ["chunks", "asr:primeline", "review", "export"] {
            assert_ne!(old[step], new[step], "{step}");
        }
        let roundtrip: JobManifest =
            serde_json::from_slice(&serde_json::to_vec(&configured).unwrap()).unwrap();
        assert_eq!(fingerprints(&roundtrip).unwrap(), new);
        let mut legacy_value = serde_json::to_value(&legacy).unwrap();
        legacy_value.as_object_mut().unwrap().remove("processing");
        let restored: JobManifest = serde_json::from_value(legacy_value).unwrap();
        assert_eq!(fingerprints(&restored).unwrap(), old);
        let project = Project::open(&directory, &input, &legacy, None, None).unwrap();
        let mut status = project.status.clone();
        status.export_stem = Some("processing-layout".into());
        assert_eq!(
            status.export_paths(&directory).unwrap().json,
            directory.join("processing-layout.json")
        );
        status.processing = configured.processing;
        assert_eq!(
            status.export_paths(&directory).unwrap().json,
            directory.join("exports/processing-layout.json")
        );
        drop(project);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn persisted_layout_resume_preserves_ready_review_and_explicit_rerun_invalidates_it() {
        let (directory, input, mut manifest) = fixture();
        manifest.asr_roles = vec!["primeline".into()];
        manifest.processing = Some(
            crate::audio::ProcessingPlan::new(
                "primeline",
                crate::audio::ProcessingMode::Bounded {
                    asr: crate::audio::BlockSettings::new(60.0, 0.8).unwrap(),
                    alignment: crate::audio::BlockSettings::new(60.0, 0.8).unwrap(),
                },
            )
            .unwrap(),
        );
        finished(&directory, &input, &manifest);
        let saved = status(&directory).unwrap();
        let review_hash = saved.stages["review"].output_sha256.clone();
        {
            let project =
                Project::open(&directory, &input, &manifest, Some(&manifest), None).unwrap();
            assert_eq!(project.status.processing, manifest.processing);
            assert_eq!(project.status.stages["review"].status, State::Ready);
            assert!(!project.manual_review_required().unwrap());
            assert_eq!(project.status.stages["review"].output_sha256, review_hash);
            assert_eq!(
                project.status.stages["asr:primeline"].fingerprint,
                saved.stages["asr:primeline"].fingerprint
            );
        }
        {
            let project = Project::open(
                &directory,
                &input,
                &manifest,
                Some(&manifest),
                Some("chunks"),
            )
            .unwrap();
            assert_eq!(project.status.stages["audio"].status, State::Ready);
            assert_eq!(project.status.stages["diarization"].status, State::Ready);
            assert_eq!(project.status.stages["review"].status, State::Stale);
            assert_eq!(project.status.stages["asr:primeline"].status, State::Stale);
            assert!(project.manual_review_required().unwrap());
        }
        {
            let project =
                Project::open(&directory, &input, &manifest, Some(&manifest), None).unwrap();
            assert!(project.manual_review_required().unwrap());
        }
        {
            let project = Project::open(
                &directory,
                &input,
                &manifest,
                Some(&manifest),
                Some("review"),
            )
            .unwrap();
            assert!(!project.manual_review_required().unwrap());
        }
        fs::remove_dir_all(directory).unwrap();
    }

    fn alignment_identity() -> AlignmentIdentity {
        let resource = serde_json::json!({
            "sha256":"a".repeat(64), "revision":"pinned", "files":{}
        });
        AlignmentIdentity {
            package_sha256: "b".repeat(64),
            resources: serde_json::from_value(serde_json::json!({
                "schema_version":1, "mms":resource, "vad":resource, "whisper":resource,
                "score_boundary":-4.0, "calibration":{"provenance":"frozen controls"},
                "language_codes":{"de":"deu"}, "runtime_packages":{"torch":"pinned"}
            }))
            .unwrap(),
            capture_tdt_roles: vec![],
        }
    }

    #[test]
    fn recording_language_invalidates_only_alignment_and_derived_stages() {
        let (path, _, mut manifest) = fixture();
        let identity = alignment_identity();
        let original = fingerprints_for_mode(&manifest, Some(&identity)).unwrap();
        manifest.recording_language = Some(crate::config::RecordingLanguage::De);
        let de = fingerprints_for_mode(&manifest, Some(&identity)).unwrap();
        manifest.recording_language = Some(crate::config::RecordingLanguage::Ru);
        let ru = fingerprints_for_mode(&manifest, Some(&identity)).unwrap();
        for step in [
            "audio",
            "chunks",
            "asr:primeline",
            "asr:flix",
            "asr:qwen",
            "diarization",
        ] {
            assert_eq!(original[step], de[step]);
            assert_eq!(de[step], ru[step]);
        }
        for step in [
            "alignment",
            "utterances",
            "review-flags",
            "review",
            "export",
        ] {
            assert_ne!(original[step], de[step]);
            assert_ne!(de[step], ru[step]);
        }
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn operational_alignment_upgrade_preserves_only_exact_compatible_checkpoints() {
        let (path, _, mut manifest) = fixture();
        let mut installed = alignment_identity();
        installed.package_sha256 = crate::utterance_pipeline::CONTRACT_FIXED_PACKAGE.into();
        let saved = fingerprints_for_mode(&manifest, Some(&installed)).unwrap();
        let mut current = installed.clone();
        current.package_sha256 = crate::utterance_pipeline::PROGRESS_PACKAGE.into();
        assert_eq!(
            checkpoint_fingerprints(&manifest, Some(&current), Some(&saved["alignment"])).unwrap(),
            saved
        );
        assert_eq!(
            checkpoint_fingerprints(&manifest, Some(&current), None).unwrap(),
            fingerprints_for_mode(&manifest, Some(&current)).unwrap()
        );
        let mut unknown = current.clone();
        unknown.package_sha256 = "f".repeat(64);
        assert_ne!(
            checkpoint_fingerprints(&manifest, Some(&unknown), Some(&saved["alignment"])).unwrap()
                ["alignment"],
            saved["alignment"]
        );
        let mut changed_resources = current.clone();
        changed_resources.resources.score_boundary = -3.0;
        assert_ne!(
            checkpoint_fingerprints(
                &manifest,
                Some(&changed_resources),
                Some(&saved["alignment"])
            )
            .unwrap()["alignment"],
            saved["alignment"]
        );
        let mut unsafe_predecessor = installed.clone();
        unsafe_predecessor.package_sha256 =
            "522ceba82f0792361797a880327b477cac5fa1083c467501c00bd22b30b93f26".into();
        let unsafe_saved = fingerprints_for_mode(&manifest, Some(&unsafe_predecessor)).unwrap();
        assert_ne!(
            checkpoint_fingerprints(&manifest, Some(&current), Some(&unsafe_saved["alignment"]))
                .unwrap()["alignment"],
            unsafe_saved["alignment"]
        );
        manifest.recording_language = Some(crate::config::RecordingLanguage::Ru);
        assert_ne!(
            checkpoint_fingerprints(&manifest, Some(&current), Some(&saved["alignment"])).unwrap()
                ["alignment"],
            saved["alignment"]
        );
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn alignment_graph_supports_arbitrary_selected_role_counts() {
        for count in [1, 2, 5] {
            let roles = (0..count)
                .map(|index| format!("role{index}"))
                .collect::<Vec<_>>();
            let steps = steps_for_mode(&roles, true, false);
            assert_eq!(steps.len(), count + 8);
            let alignment_parents = parents_for_mode("alignment", &roles, true, false);
            assert_eq!(alignment_parents.len(), count + 1);
            assert!(alignment_parents.contains(&"chunks".into()));
            for role in &roles {
                assert!(alignment_parents.contains(&format!("asr:{role}")));
            }
            assert_eq!(
                parents_for_mode("utterances", &roles, true, false),
                ["alignment", "diarization"]
            );
            assert_eq!(
                parents_for_mode("review-flags", &roles, true, false),
                ["utterances"]
            );
            assert_eq!(
                parents_for_mode("review", &roles, true, false),
                ["review-flags"]
            );
            assert_eq!(
                parents_for_mode("export", &roles, true, false),
                ["review", "utterances"]
            );
            assert_eq!(
                descendants_for_mode("alignment", &roles, true, false).unwrap(),
                [
                    "alignment",
                    "utterances",
                    "review-flags",
                    "review",
                    "export"
                ]
                .map(str::to_owned)
                .into()
            );
            assert!(!steps_for_mode(&roles, false, false).contains(&"alignment".into()));
            assert_eq!("alignment".parse::<Step>().unwrap(), Step::Alignment);
            assert_eq!("utterances".parse::<Step>().unwrap(), Step::Utterances);
            assert!(
                prerequisite_steps_for_mode(Some(&Step::Utterances), &roles, true, false)
                    .unwrap()
                    .contains("diarization")
            );
        }
    }

    #[test]
    fn alignment_changes_only_derived_fingerprints_and_preserves_legacy_cache() {
        let (path, input, manifest) = fixture();
        finished(&path, &input, &manifest);
        let legacy = fingerprints(&manifest).unwrap();
        assert_eq!(legacy, fingerprints_for_mode(&manifest, None).unwrap());
        let identity = alignment_identity();
        let enabled = fingerprints_for_mode(&manifest, Some(&identity)).unwrap();
        for step in [
            "audio",
            "chunks",
            "asr:primeline",
            "asr:flix",
            "asr:qwen",
            "diarization",
        ] {
            assert_eq!(legacy[step], enabled[step]);
        }
        for change in 0..3 {
            let mut changed = identity.clone();
            match change {
                0 => changed.capture_tdt_roles.push("primeline".into()),
                1 => changed.package_sha256 = "c".repeat(64),
                _ => changed.resources.score_boundary = -3.0,
            }
            let next = fingerprints_for_mode(&manifest, Some(&changed)).unwrap();
            assert_eq!(enabled["asr:primeline"], next["asr:primeline"]);
            assert_ne!(enabled["alignment"], next["alignment"]);
            assert_ne!(enabled["utterances"], next["utterances"]);
        }
        let mut changed = identity.clone();
        changed.package_sha256 = "c".repeat(64);
        assert_ne!(
            enabled["alignment"],
            fingerprints_for_mode(&manifest, Some(&changed)).unwrap()["alignment"]
        );
        changed = identity.clone();
        changed.resources.score_boundary = -3.0;
        assert_ne!(
            enabled["alignment"],
            fingerprints_for_mode(&manifest, Some(&changed)).unwrap()["alignment"]
        );
        let project =
            Project::open_with_alignment(&path, &input, &manifest, None, None, Some(identity))
                .unwrap();
        for step in [
            "audio",
            "chunks",
            "asr:primeline",
            "asr:flix",
            "asr:qwen",
            "diarization",
        ] {
            assert!(project.ready(step), "legacy checkpoint lost: {step}");
        }
        assert_eq!(project.status.stages["review"].status, State::Stale);
        assert_eq!(project.status.stages["alignment"].status, State::NotStarted);
        drop(project);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn bundled_alignment_worker_closure_is_valid_without_package_main() {
        let root = tempfile::tempdir().unwrap();
        let resources_path = root.path().join("resources.json");
        fs::write(
            &resources_path,
            serde_json::to_vec(&alignment_identity().resources).unwrap(),
        )
        .unwrap();
        let config = crate::config::Alignment {
            program: "python3".into(),
            package_root: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("adapters"),
            resources: resources_path,
            capture_tdt_roles: vec![],
        };
        let identity = AlignmentIdentity::from_config(&config).unwrap();
        let mut expected = BTreeMap::new();
        for name in crate::installation::ALIGNMENT_MODULES {
            expected.insert(
                name,
                core::hash_file(&config.package_root.join("alignment").join(name)).unwrap(),
            );
        }
        assert_eq!(identity.package_sha256, digest(&expected).unwrap());
    }

    fn alignment_resources(root: &Path) -> PathBuf {
        let path = root.join("resources.json");
        fs::write(
            &path,
            serde_json::to_vec(&alignment_identity().resources).unwrap(),
        )
        .unwrap();
        path
    }

    #[test]
    fn alignment_identity_comes_from_embedded_bytes() {
        let root = tempfile::tempdir().unwrap();
        let runtime = crate::installation::publish_runtime(root.path()).unwrap();
        let config = crate::config::Alignment {
            program: "python3".into(),
            package_root: runtime.join("adapters"),
            resources: alignment_resources(root.path()),
            capture_tdt_roles: vec![],
        };
        let identity = AlignmentIdentity::from_config(&config).unwrap();
        assert_eq!(
            identity.package_sha256,
            crate::installation::embedded_alignment_digest().unwrap()
        );
        fs::write(
            runtime.join("adapters/alignment/core.py"),
            b"# edited by an operator\n",
        )
        .unwrap();
        let error = AlignmentIdentity::from_config(&config).unwrap_err();
        assert!(
            format!("{error:#}").contains("repair_runtime"),
            "the edited bundle must name the repair instruction"
        );
    }

    #[test]
    fn alignment_identity_is_stable_across_unrelated_release_files() {
        let root = tempfile::tempdir().unwrap();
        let runtime = crate::installation::publish_runtime(root.path()).unwrap();
        let config = crate::config::Alignment {
            program: "python3".into(),
            package_root: runtime.join("adapters"),
            resources: alignment_resources(root.path()),
            capture_tdt_roles: vec![],
        };
        let original = AlignmentIdentity::from_config(&config).unwrap();
        fs::write(
            runtime.join("adapters/asr/main.py"),
            b"# unrelated release edit\n",
        )
        .unwrap();
        fs::write(runtime.join("README.md"), b"# unrelated release note\n").unwrap();
        assert_eq!(original, AlignmentIdentity::from_config(&config).unwrap());
    }

    #[test]
    fn alignment_resource_projection_ignores_locations_and_telemetry_not_semantics() {
        let root = tempfile::tempdir().unwrap();
        let package = root.path().join("alignment");
        fs::create_dir(&package).unwrap();
        for name in crate::installation::ALIGNMENT_MODULES {
            fs::write(package.join(name), b"pass").unwrap();
        }
        let resources_path = root.path().join("resources.json");
        let mut resource_json = serde_json::to_value(alignment_identity().resources).unwrap();
        resource_json["mms"]["path"] = serde_json::json!("/first/model");
        fs::write(&resources_path, serde_json::to_vec(&resource_json).unwrap()).unwrap();
        let config = crate::config::Alignment {
            program: "python3".into(),
            package_root: root.path().into(),
            resources: resources_path.clone(),
            capture_tdt_roles: vec![],
        };
        let original = AlignmentIdentity::from_config(&config).unwrap();
        fs::write(package.join("unrelated_test.py"), b"not runtime code").unwrap();
        assert_eq!(
            original.package_sha256,
            AlignmentIdentity::from_config(&config)
                .unwrap()
                .package_sha256
        );
        resource_json["mms"]["path"] = serde_json::json!("/moved/model");
        resource_json["limits"] = serde_json::json!({"threads":8});
        resource_json["telemetry"] = serde_json::json!({"seconds":123.0});
        fs::write(&resources_path, serde_json::to_vec(&resource_json).unwrap()).unwrap();
        assert_eq!(original, AlignmentIdentity::from_config(&config).unwrap());
        for (key, changed) in [
            (
                "mms",
                serde_json::json!({"sha256": "a".repeat(64),
                    "manifest": {"path": "/manifest", "sha256": "e".repeat(64)}}),
            ),
            (
                "calibration",
                serde_json::json!({"provenance": "test", "sha256": "f".repeat(64)}),
            ),
            (
                "vad_options",
                serde_json::json!({"threshold": 0.6, "speech_pad_ms": 0}),
            ),
        ] {
            let mut changed_resources = resource_json.clone();
            changed_resources[key] = changed;
            fs::write(
                &resources_path,
                serde_json::to_vec(&changed_resources).unwrap(),
            )
            .unwrap();
            assert_ne!(original, AlignmentIdentity::from_config(&config).unwrap());
        }
        resource_json["mms"]["sha256"] = serde_json::json!("d".repeat(64));
        fs::write(&resources_path, serde_json::to_vec(&resource_json).unwrap()).unwrap();
        assert_ne!(original, AlignmentIdentity::from_config(&config).unwrap());
        fs::write(package.join("worker.py"), b"print('changed')").unwrap();
        assert_ne!(
            original.package_sha256,
            AlignmentIdentity::from_config(&config)
                .unwrap()
                .package_sha256
        );
        fs::remove_file(package.join("backends.py")).unwrap();
        assert!(AlignmentIdentity::from_config(&config).is_err());
    }

    #[test]
    fn optional_alignment_backends_absent_and_null_have_same_identity() {
        let root = tempfile::tempdir().unwrap();
        fs::create_dir(root.path().join("alignment")).unwrap();
        for name in crate::installation::ALIGNMENT_MODULES {
            fs::write(root.path().join("alignment").join(name), b"pass").unwrap();
        }
        let resources_path = root.path().join("resources.json");
        let config = crate::config::Alignment {
            program: "python3".into(),
            package_root: root.path().into(),
            resources: resources_path.clone(),
            capture_tdt_roles: vec![],
        };
        let mut resources = serde_json::to_value(alignment_identity().resources).unwrap();
        resources.as_object_mut().unwrap().remove("whisper");
        resources.as_object_mut().unwrap().remove("xlsr");
        fs::write(&resources_path, serde_json::to_vec(&resources).unwrap()).unwrap();
        let absent = AlignmentIdentity::from_config(&config).unwrap();
        assert!(absent.resources.whisper.is_none());
        assert!(absent.resources.xlsr.is_none());
        resources["whisper"] = serde_json::Value::Null;
        resources["xlsr"] = serde_json::Value::Null;
        fs::write(&resources_path, serde_json::to_vec(&resources).unwrap()).unwrap();
        let explicit_null = AlignmentIdentity::from_config(&config).unwrap();
        assert_eq!(absent, explicit_null);
        assert_eq!(digest(&absent).unwrap(), digest(&explicit_null).unwrap());
        resources["whisper"] = serde_json::json!({"sha256": "invalid"});
        fs::write(&resources_path, serde_json::to_vec(&resources).unwrap()).unwrap();
        assert!(AlignmentIdentity::from_config(&config).is_err());
    }

    #[test]
    fn alignment_internal_filename_collision_migrates_without_changing_source_stem() {
        let (path, input, manifest) = fixture();
        let original = path.join("alignment.wav");
        fs::copy(&input, &original).unwrap();
        finished(&path, &original, &manifest);
        assert!(path.join("alignment.json").is_file());
        let project = Project::open_with_alignment(
            &path,
            &original,
            &manifest,
            None,
            None,
            Some(alignment_identity()),
        )
        .unwrap();
        let exports = project.status.export_paths(&path).unwrap();
        assert_eq!(project.status.export_stem.as_deref(), Some("alignment"));
        assert_eq!(exports.json, path.join("exports/alignment.json"));
        assert!(!path.join("alignment.json").exists());
        assert_eq!(
            output_paths(&path, "alignment", &exports),
            [path.join("alignment.json")]
        );
        drop(project);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn adding_and_removing_custom_roles_preserves_ready_checkpoints() {
        let (path, input, mut manifest) = fixture();
        let adapter = manifest.asr["flix"].clone();
        manifest.asr.clear();
        manifest.asr.insert("nova".into(), adapter.clone());
        manifest.asr_script_sha256.clear();
        manifest
            .asr_script_sha256
            .insert("nova".into(), "script".into());
        manifest.models.retain(|model| model.role == "diarization");
        manifest.models.push(ModelSpec {
            role: "nova".into(),
            repo: "repo/nova".into(),
            revision: "rev1".into(),
            path: "/models/nova".into(),
        });
        manifest.asr_roles = vec!["nova".into()];
        finished(&path, &input, &manifest);

        let mut expanded = manifest.clone();
        for role in ["a", "b", "c", "d"] {
            expanded.asr.insert(role.into(), adapter.clone());
            expanded
                .asr_script_sha256
                .insert(role.into(), "script".into());
            expanded.models.push(ModelSpec {
                role: role.into(),
                repo: format!("repo/{role}"),
                revision: "rev1".into(),
                path: format!("/models/{role}").into(),
            });
            expanded.asr_roles.push(role.into());
        }
        let project = Project::open(&path, &input, &expanded, None, None).unwrap();
        assert_eq!(project.status.stages["asr:nova"].status, State::Ready);
        for role in ["a", "b", "c", "d"] {
            assert_eq!(
                project.status.stages[&format!("asr:{role}")].status,
                State::NotStarted
            );
        }
        assert_eq!(project.status.stages["review-flags"].status, State::Stale);
        assert_eq!(
            project.status.stages["review-flags"].detail.as_deref(),
            Some("enabled ASR models changed")
        );
        assert_eq!(
            project.execution().snapshot().unwrap().stages["review"]
                .detail
                .as_deref(),
            Some("dependency review-flags changed")
        );
        assert!(project.status.stages["asr:nova"].detail.is_none());
        assert_eq!(project.status.stages["export"].status, State::Stale);
        drop(project);

        let project = Project::open(&path, &input, &manifest, None, None).unwrap();
        assert_eq!(project.status.stages["asr:nova"].status, State::Ready);
        assert_eq!(project.status.stages["asr:a"].status, State::Skipped);
        drop(project);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn explicit_legacy_engines_preserve_checkpoint_fingerprints() {
        let (path, _, manifest) = fixture();
        let previous = fingerprints(&manifest).unwrap();
        let mut explicit = manifest.clone();
        for (role, adapter) in &mut explicit.asr {
            adapter.engine = crate::config::legacy_asr_engine(role).map(str::to_owned);
        }
        assert_eq!(fingerprints(&explicit).unwrap(), previous);
        explicit.asr.get_mut("flix").unwrap().engine = Some("qwen".into());
        let changed = fingerprints(&explicit).unwrap();
        for step in [
            "audio",
            "chunks",
            "asr:primeline",
            "asr:qwen",
            "diarization",
        ] {
            assert_eq!(changed[step], previous[step]);
        }
        for step in ["asr:flix", "review-flags", "review", "export"] {
            assert_ne!(changed[step], previous[step]);
        }
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn speaker_delivery_backend_switch_reuses_asr_and_cached_review() {
        let (path, input, manifest) = fixture();
        finished(&path, &input, &manifest);
        fs::write(path.join("diarization.native.json"), "native").unwrap();
        let mut state = status(&path).unwrap();
        state.stages.get_mut("diarization").unwrap().output_sha256 =
            Some(completed_stage_artifact(&path, "diarization").unwrap().0);
        atomic_json(&state_path(&path), &state).unwrap();
        let report = diarization_export_paths(&path).unwrap();
        fs::create_dir_all(report.json.parent().unwrap()).unwrap();
        fs::write(&report.json, "old report").unwrap();
        fs::write(&report.txt, "old report").unwrap();
        let reviews = fs::read(path.join("reviews/00000.json")).unwrap();
        let mut next = manifest.clone();
        next.diarization.engine = Some("nemotron".into());
        next.diarization.args = vec!["--preset".into(), "v3-offline".into()];
        let project = Project::open(&path, &input, &next, Some(&manifest), None).unwrap();
        for role in &manifest.asr_roles {
            assert_eq!(
                project.status.stages[&format!("asr:{role}")].status,
                State::Ready
            );
        }

        assert_eq!(project.status.stages["review"].status, State::Ready);
        assert_eq!(project.status.stages["diarization"].status, State::Stale);
        assert_eq!(project.status.stages["review-flags"].status, State::Stale);
        assert_eq!(project.status.stages["export"].status, State::Stale);
        assert_eq!(fs::read(path.join("reviews/00000.json")).unwrap(), reviews);
        assert!(
            path.join("attempts/diarization/1/diarization.native.json")
                .exists()
        );
        assert!(
            path.join("attempts/diarization/1/exports/input.diarization.json")
                .exists()
        );
        assert!(!report.json.exists());
        drop(project);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn speaker_delivery_collision_exports_keep_flat_historical_archives() {
        for stem in [
            "workflow",
            "WORKFLOW",
            "manifest",
            "chunks",
            "diarization",
            "review-flags",
        ] {
            let (path, input, manifest) = fixture();
            let named_input = path.join(format!("{stem}.mp3"));
            fs::rename(input, &named_input).unwrap();
            fs::create_dir_all(path.join("exports")).unwrap();
            finished(&path, &named_input, &manifest);
            let project = Project::open(
                &path,
                &named_input,
                &manifest,
                Some(&manifest),
                Some("export"),
            )
            .unwrap();
            let archive = path.join("attempts/export/1");
            assert!(archive.join(format!("{stem}.txt")).is_file(), "{stem}");
            assert!(archive.join(format!("{stem}.json")).is_file(), "{stem}");
            assert!(!archive.join("exports").exists(), "{stem}");
            assert!(path.join("workflow.json").is_file());
            assert!(path.join("diarization.json").is_file());
            drop(project);
            fs::remove_dir_all(path).unwrap();
        }
    }

    #[test]
    fn speaker_delivery_migrates_legacy_review_fingerprint() {
        let (path, input, manifest) = fixture();
        finished(&path, &input, &manifest);
        let mut state = status(&path).unwrap();
        let fingerprints = fingerprints(&manifest).unwrap();
        let deps = parents_for_mode("review-flags", &manifest.asr_roles, false, false)
            .iter()
            .map(|parent| fingerprints[parent].clone())
            .collect::<Vec<_>>();
        let flags = stage_fingerprint(&manifest, "review-flags", &deps).unwrap();
        state.stages.get_mut("review").unwrap().fingerprint =
            stage_fingerprint(&manifest, "review", &[flags]).unwrap();
        atomic_json(&state_path(&path), &state).unwrap();
        let project = Project::open(&path, &input, &manifest, Some(&manifest), None).unwrap();
        assert_eq!(project.status.stages["review"].status, State::Ready);
        drop(project);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn dropping_project_releases_lock_even_with_an_inherited_descriptor() {
        let (path, input, manifest) = fixture();
        let project = Project::open(&path, &input, &manifest, None, None).unwrap();
        let inherited = project._lock.0.try_clone().unwrap();
        drop(project);
        let reopened = Project::open(&path, &input, &manifest, None, None).unwrap();
        drop(reopened);
        drop(inherited);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn finalizing_for_terminal_persists_failure_without_releasing_project_lock() {
        let (path, input, manifest) = fixture();
        let mut project = Project::open(&path, &input, &manifest, None, None).unwrap();
        project.begin("audio").unwrap();
        project.finish_execution();

        let state = status(&path).unwrap();
        assert_eq!(state.stages["audio"].status, State::Failed);
        assert_eq!(
            state.stages["audio"].detail.as_deref(),
            Some("stage failed or was interrupted; resume to retry")
        );
        let snapshot = project.execution().snapshot().unwrap();
        assert_eq!(snapshot.stages["audio"].status, State::Failed);
        assert_eq!(
            snapshot.stages["audio"].detail.as_deref(),
            Some("stage failed or was interrupted; resume to retry")
        );
        assert!(
            snapshot
                .attempts
                .values()
                .all(|attempt| attempt.status != State::Running)
        );
        assert!(Project::open(&path, &input, &manifest, None, None).is_err());

        drop(project);
        let reopened = Project::open(&path, &input, &manifest, None, None).unwrap();
        assert_eq!(reopened.status.stages["audio"].status, State::Failed);
        drop(reopened);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn source_named_exports_survive_rebinding_and_reject_traversal() {
        let (path, input, manifest) = fixture();
        let original = path.join("recording.part.MP3");
        fs::rename(input, &original).unwrap();
        let project = Project::open(&path, &original, &manifest, None, None).unwrap();
        assert_eq!(
            project.status.export_stem.as_deref(),
            Some("recording.part")
        );
        assert_eq!(
            project.status.export_paths(&path).unwrap().txt,
            path.join("recording.part.txt")
        );
        drop(project);
        let moved = path.join("another-name.mp3");
        fs::rename(original, &moved).unwrap();
        let project = Project::open(&path, &moved, &manifest, None, None).unwrap();
        assert_eq!(
            project.status.export_stem.as_deref(),
            Some("recording.part")
        );
        assert_eq!(
            project.status.export_paths(&path).unwrap().json,
            path.join("recording.part.json")
        );
        let mut state = project.status.clone();
        drop(project);
        state.export_stem = Some("../escape".into());
        atomic_json(&state_path(&path), &state).unwrap();
        assert!(status(&path).is_err());
        assert!(Project::open(&path, &moved, &manifest, None, None).is_err());
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn rerun_invalidates_only_transitive_dependents_and_preserves_attempts() {
        for step in STEPS {
            let (path, input, manifest) = fixture();
            finished(&path, &input, &manifest);
            let project = Project::open(&path, &input, &manifest, None, Some(step)).unwrap();
            let affected = descendants(step).unwrap();
            for name in STEPS {
                let state = &project.status.stages[name];
                assert_eq!(
                    state.status == State::Stale,
                    affected.contains(name),
                    "{step} -> {name}"
                );
                assert_eq!(state.attempts, 1);
                if name == step {
                    assert_eq!(state.detail.as_deref(), Some("explicit rerun requested"));
                } else if affected.contains(name) {
                    assert!(state.detail.as_deref().unwrap().starts_with("dependency "));
                } else {
                    assert!(state.detail.is_none());
                }
                assert_eq!(
                    output_paths(&path, name, &project.status.export_paths(&path).unwrap())[0]
                        .exists(),
                    !affected.contains(name)
                );
            }
            assert!(
                path.join("attempts")
                    .join(step.replace(':', "-"))
                    .join("1")
                    .exists()
            );
            drop(project);
            fs::remove_dir_all(path).unwrap();
        }
    }

    #[test]
    fn damaged_output_has_a_reason_and_successful_rerun_clears_it() {
        let (path, input, manifest) = fixture();
        finished(&path, &input, &manifest);
        fs::remove_file(path.join("flix/00000.json")).unwrap();
        let mut project = Project::open(&path, &input, &manifest, None, None).unwrap();
        assert_eq!(
            project.status.stages["asr:flix"].detail.as_deref(),
            Some("stage output changed or is missing")
        );
        assert_eq!(
            project.execution().snapshot().unwrap().stages["asr:flix"]
                .detail
                .as_deref(),
            Some("stage output changed or is missing")
        );
        assert!(project.status.stages["asr:primeline"].detail.is_none());
        project.begin("asr:flix").unwrap();
        assert!(
            project.execution().snapshot().unwrap().stages["asr:flix"]
                .detail
                .is_none()
        );
        fs::create_dir_all(path.join("flix")).unwrap();
        fs::write(path.join("flix/00000.json"), "replacement").unwrap();
        project.finish("asr:flix").unwrap();
        assert!(project.status.stages["asr:flix"].detail.is_none());
        assert!(
            project.execution().snapshot().unwrap().stages["asr:flix"]
                .detail
                .is_none()
        );
        drop(project);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn provider_or_one_asr_change_only_invalidates_its_descendants() {
        let (path, input, manifest) = fixture();
        finished(&path, &input, &manifest);
        let mut changed = manifest.clone();
        changed.llm.model = Some("new-model".into());
        let project = Project::open(&path, &input, &changed, None, None).unwrap();
        assert_eq!(project.status.stages["review"].status, State::Stale);
        assert_eq!(
            project.status.stages["review"].detail.as_deref(),
            Some("LLM or review settings changed")
        );
        assert_eq!(project.status.stages["export"].status, State::Stale);
        assert_eq!(
            project.status.stages["export"].detail.as_deref(),
            Some("dependency review changed")
        );
        assert_eq!(project.status.stages["asr:flix"].status, State::Ready);
        assert!(project.status.stages["asr:flix"].detail.is_none());
        drop(project);
        fs::remove_dir_all(path).unwrap();

        let (path, input, manifest) = fixture();
        finished(&path, &input, &manifest);
        let mut changed = manifest.clone();
        changed
            .asr_script_sha256
            .insert("flix".into(), "updated".into());
        let project = Project::open(&path, &input, &changed, None, None).unwrap();
        for name in [
            "audio",
            "chunks",
            "diarization",
            "asr:primeline",
            "asr:qwen",
        ] {
            assert_eq!(project.status.stages[name].status, State::Ready);
        }
        for name in ["asr:flix", "review-flags", "review", "export"] {
            assert_eq!(project.status.stages[name].status, State::Stale);
        }
        drop(project);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn project_lock_and_source_hash_are_enforced() {
        let (path, input, manifest) = fixture();
        let project = Project::open(&path, &input, &manifest, None, None).unwrap();
        assert!(Project::open(&path, &input, &manifest, None, None).is_err());
        drop(project);
        fs::write(&input, "changed").unwrap();
        let changed = manifest.clone();
        assert!(Project::open(&path, &input, &changed, None, None).is_err());
        fs::write(&input, "original source").unwrap();
        assert!(Project::open(&path, &input, &changed, None, None).is_ok());
        let mut wrong = changed;
        wrong.input_sha256 = "different".into();
        assert!(Project::open(&path, &input, &wrong, None, None).is_err());
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn unknown_legacy_files_never_become_ready_by_presence() {
        let (path, input, manifest) = fixture();
        fs::write(path.join("audio.wav"), b"RIFFlegacy").unwrap();
        let project = Project::open(&path, &input, &manifest, None, None).unwrap();
        assert_eq!(project.status.stages["audio"].status, State::NotStarted);
        assert!(!path.join("audio.wav").exists());
        assert!(path.join("attempts/audio/0/audio.wav").exists());
        drop(project);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn legacy_migration_verifies_artifacts_and_adapter_content_identity() {
        let (path, input, manifest) = fixture();
        let mut wav = b"RIFF".to_vec();
        wav.extend([0u8; 64]);
        wav[8..12].copy_from_slice(b"WAVE");
        fs::write(path.join("audio.wav"), wav).unwrap();
        fs::write(path.join("chunks.json"), b"not valid JSON").unwrap();
        let project = Project::open(&path, &input, &manifest, Some(&manifest), None).unwrap();
        assert_eq!(project.status.stages["audio"].status, State::Ready);
        assert_eq!(project.status.stages["chunks"].status, State::NotStarted);
        assert!(path.join("attempts/chunks/0/chunks.json").exists());
        drop(project);
        fs::remove_dir_all(path).unwrap();

        let (path, input, manifest) = fixture();
        finished(&path, &input, &manifest);
        let mut relocated = manifest.clone();
        relocated.asr.get_mut("flix").unwrap().script = "other/location/adapter.py".into();
        relocated
            .models
            .iter_mut()
            .find(|m| m.role == "flix")
            .unwrap()
            .path = "/elsewhere".into();
        let project = Project::open(&path, &input, &relocated, None, None).unwrap();
        assert!(
            project
                .status
                .stages
                .values()
                .all(|s| s.status == State::Ready)
        );
        drop(project);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn moved_source_with_identical_hash_remains_same_project() {
        let (path, input, manifest) = fixture();
        finished(&path, &input, &manifest);
        let moved = path.join("moved.mp3");
        fs::rename(&input, &moved).unwrap();
        let project = Project::open(&path, &moved, &manifest, None, None).unwrap();
        assert_eq!(project.status.input, moved);
        assert!(
            project
                .status
                .stages
                .values()
                .all(|s| s.status == State::Ready)
        );
        drop(project);
        fs::remove_dir_all(path).unwrap();
    }
}
