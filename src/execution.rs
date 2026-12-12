use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, ensure};
use fs2::FileExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::Digest;

use crate::workflow::{self, ProjectStatus, State};

const VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Initiator {
    User,
    Rule {
        rule: String,
    },
    Model {
        model: String,
        policy_version: String,
        /// An optional probability in [0, 1], not an authorization threshold.
        confidence: Option<f64>,
    },
}
impl Handle {
    pub fn plan_restart(
        &self,
        step: &str,
        fragments: &[usize],
        parameters: RetryParameters,
        reason: &str,
        evidence: Vec<Value>,
    ) -> Result<String> {
        self.transact(|s| {
            ensure!(
                (step.starts_with("asr:") || step == "review")
                    && s.snapshot.stages.contains_key(step),
                "unknown restart step"
            );
            ensure!(
                !s.snapshot.skipped.contains(step),
                "step is skipped; restore it explicitly"
            );
            ensure!(
                !reason.trim().is_empty() && !fragments.is_empty(),
                "restart requires reason and missing fragments"
            );
            ensure!(
                fragments.iter().collect::<BTreeSet<_>>().len() == fragments.len(),
                "duplicate restart fragments"
            );
            if step == "review" {
                let units = &s.snapshot.stages[step].units;
                ensure!(
                    fragments == units,
                    "review restart requires the full supplied conversation"
                );
            } else {
                let chunks = project_asr_intervals(&self.root, &s.snapshot)?;
                ensure!(
                    fragments.iter().all(|index| *index < chunks.len()),
                    "restart fragment out of bounds"
                );
            }
            ensure!(
                s.snapshot
                    .attempts
                    .values()
                    .filter(|attempt| attempt.auto_retry)
                    .count()
                    < s.snapshot.budget.max_auto_repeats as usize,
                "automatic retry budget exhausted"
            );
            ensure!(
                s.snapshot.auto_runtime_seconds < s.snapshot.budget.max_auto_runtime_seconds,
                "automatic retry runtime budget exhausted"
            );
            ensure!(
                !s.snapshot
                    .attempts
                    .values()
                    .any(|attempt| attempt.step == step
                        && attempt.kind == "restart"
                        && matches!(attempt.status, State::Running | State::NotStarted)),
                "restart already scheduled"
            );
            let failed = s
                .snapshot
                .attempts
                .values()
                .filter(|attempt| {
                    attempt.step == step
                        && (matches!(attempt.status, State::Failed | State::Cancelled)
                            || (step == "review" && attempt.status == State::PendingExternal))
                })
                .max_by_key(|attempt| {
                    attempt
                        .id
                        .strip_prefix('a')
                        .and_then(|id| id.parse::<u64>().ok())
                })
                .map(|attempt| attempt.id.clone())
                .context("restart requires a stopped prior attempt")?;
            let mut deps = dependencies(s, step)?;
            if s.snapshot.attempts[&failed].artifact.is_some() {
                deps.push(failed.clone());
            }
            let id = new_attempt(
                s,
                step,
                deps,
                fragments.to_vec(),
                parameters.clone(),
                State::NotStarted,
                true,
            );
            s.snapshot.attempts.get_mut(&id).unwrap().kind = "restart".into();
            let mut evidence = evidence;
            evidence.push(serde_json::json!({"failed_attempt":failed}));
            s.snapshot.decisions.push(Decision {
                request_id: if step == "review" {
                    format!("review-{id}")
                } else {
                    format!("resource-{id}")
                },
                initiator: Initiator::Rule {
                    rule: if step == "review" {
                        "review-completeness"
                    } else {
                        "resource-recovery"
                    }
                    .into(),
                },
                reason: reason.into(),
                evidence,
                action: ControlAction::Retry {
                    step: step.into(),
                    fragments: fragments.to_vec(),
                    parameters: parameters.clone(),
                },
                affected_steps: affected(s, step)?,
                fragments: fragments.to_vec(),
                parameters: Some(parameters),
            });
            emit(s, "retry_planned", Some(step), Some(&id), Some(reason));
            s.events.last_mut().unwrap().payload["decision"] =
                serde_json::to_value(s.snapshot.decisions.last())?;
            Ok(id)
        })
    }
    pub fn record_runtime(&self, id: &str, seconds: u64) -> Result<()> {
        self.transact(|s| {
            let previous = s.snapshot.auto_runtime_seconds;
            let previous_runtime = s
                .snapshot
                .attempts
                .get(id)
                .context("unknown attempt")?
                .runtime_seconds;
            charge_runtime(&mut s.snapshot, id, Some(seconds))?;
            if previous != s.snapshot.auto_runtime_seconds
                || previous_runtime != s.snapshot.attempts[id].runtime_seconds
            {
                emit(s, "runtime_observed", None, Some(id), None);
            }
            Ok(())
        })
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RetryParameters {
    pub threads: Option<usize>,
    pub max_in_flight: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum ControlAction {
    Retry {
        step: String,
        fragments: Vec<usize>,
        parameters: RetryParameters,
    },
    Skip {
        step: String,
    },
    CancelAttempt {
        attempt_id: String,
    },
    Restore {
        step: String,
    },
    AddCheck {
        step: String,
        dependencies: Vec<String>,
        fragments: Vec<usize>,
    },
    Select {
        attempt_id: String,
    },
    Invalidate {
        step: String,
    },
    Dependencies {
        attempt_id: String,
        dependencies: Vec<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ControlRequest {
    pub version: u32,
    pub request_id: String,
    pub expected_revision: Option<u64>,
    pub initiator: Initiator,
    pub reason: String,
    #[serde(default)]
    pub evidence: Vec<Value>,
    #[serde(default)]
    pub confirmed: bool,
    pub action: ControlAction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Event {
    #[serde(default = "event_version")]
    pub version: u32,
    pub sequence: u64,
    pub kind: String,
    pub step: Option<String>,
    pub attempt_id: Option<String>,
    pub message: Option<String>,
    #[serde(default)]
    pub payload: Value,
}

fn event_version() -> u32 {
    VERSION
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Artifact {
    pub path: PathBuf,
    pub sha256: String,
    pub fingerprint: String,
    pub base_attempt: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Attempt {
    pub id: String,
    pub step: String,
    #[serde(default = "stage_kind")]
    pub kind: String,
    pub dependencies: Vec<String>,
    pub fragments: Vec<usize>,
    pub parameters: RetryParameters,
    pub status: State,
    pub artifact: Option<Artifact>,
    pub done: BTreeSet<usize>,
    pub auto_retry: bool,
    pub started_at_seconds: Option<u64>,
    #[serde(default)]
    pub runtime_seconds: Option<u64>,
}

fn stage_kind() -> String {
    "stage".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageView {
    pub status: State,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    pub selected_attempt: Option<String>,
    pub active_attempt: Option<String>,
    pub units: Vec<usize>,
    pub done: BTreeSet<usize>,
    pub unit: String,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub cached_units: BTreeSet<usize>,
    pub numeric_done: u64,
    pub numeric_total: Option<u64>,
    pub operation: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub operations: BTreeMap<String, OperationMetrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review: Option<crate::llm::ReviewTelemetry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_timing: Option<ReviewTiming>,
}

impl StageView {
    fn new(status: State) -> Self {
        Self {
            status,
            detail: None,
            selected_attempt: None,
            active_attempt: None,
            units: Vec::new(),
            done: BTreeSet::new(),
            cached_units: BTreeSet::new(),
            unit: String::new(),
            numeric_done: 0,
            numeric_total: None,
            operation: None,
            operations: BTreeMap::new(),
            review: None,
            review_timing: None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OperationMetrics {
    pub calls: u64,
    pub failed_calls: u64,
    pub inclusive_wall_seconds: f64,
    pub exclusive_wall_seconds: f64,
    pub inclusive_cpu_seconds: f64,
    pub exclusive_cpu_seconds: f64,
    #[serde(default)]
    pub audio_seconds: f64,
}

impl OperationMetrics {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.failed_calls <= self.calls
                && [
                    self.inclusive_wall_seconds,
                    self.exclusive_wall_seconds,
                    self.inclusive_cpu_seconds,
                    self.exclusive_cpu_seconds,
                    self.audio_seconds
                ]
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0)
                && self.exclusive_wall_seconds <= self.inclusive_wall_seconds
                && self.exclusive_cpu_seconds <= self.inclusive_cpu_seconds,
            "invalid alignment operation accounting"
        );
        Ok(())
    }
}

static LIVE_OPERATIONS: Mutex<BTreeMap<PathBuf, BTreeMap<String, OperationMetrics>>> =
    Mutex::new(BTreeMap::new());
static LIVE_OPERATION: Mutex<BTreeMap<PathBuf, String>> = Mutex::new(BTreeMap::new());
#[derive(Clone, Default)]
struct LiveStageTelemetry {
    attempt: Option<String>,
    operation: Option<String>,
    operations: BTreeMap<String, OperationMetrics>,
}
static LIVE_STAGES: Mutex<BTreeMap<PathBuf, BTreeMap<String, LiveStageTelemetry>>> =
    Mutex::new(BTreeMap::new());

fn overlay_stage_telemetry(project: &Path, snapshot: &mut Snapshot) -> bool {
    let mut changed = false;
    if let Some(stages) = LIVE_STAGES
        .lock()
        .expect("operation mutex poisoned")
        .get_mut(project)
    {
        stages.retain(|step, telemetry| {
            snapshot
                .stages
                .get(step)
                .is_some_and(|stage| stage.active_attempt == telemetry.attempt)
        });
        for (step, telemetry) in stages {
            let active_running = snapshot.attempts.values().any(|attempt| {
                attempt.step == *step
                    && attempt.status == State::Running
                    && telemetry.attempt.as_deref() == Some(attempt.id.as_str())
            });
            if let Some(stage) = snapshot.stages.get_mut(step) {
                if stage.active_attempt != telemetry.attempt {
                    continue;
                }
                let operation = (stage.status == State::Running || active_running)
                    .then(|| telemetry.operation.clone())
                    .flatten();
                changed |= stage.operations != telemetry.operations || stage.operation != operation;
                stage.operations = telemetry.operations.clone();
                stage.operation = operation;
            }
        }
    }
    changed
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReviewRequestPlan {
    pub id: String,
    pub fragments: Vec<usize>,
    pub input_bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReviewRequestTiming {
    pub plan: ReviewRequestPlan,
    pub started_at_millis: Option<u64>,
    pub elapsed_seconds: Option<f64>,
    pub succeeded: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReviewTiming {
    pub attempt: String,
    pub context: String,
    pub requests: Vec<ReviewRequestTiming>,
}

impl ReviewTiming {
    pub fn typical_request(&self, plan: &ReviewRequestPlan) -> Option<f64> {
        let mut comparable: Vec<f64> = self
            .requests
            .iter()
            .filter(|sample| sample.succeeded == Some(true))
            .filter_map(|sample| {
                let fragment_ratio =
                    plan.fragments.len() as f64 / sample.plan.fragments.len().max(1) as f64;
                let byte_ratio = plan.input_bytes as f64 / sample.plan.input_bytes.max(1) as f64;
                ((0.5..=2.0).contains(&fragment_ratio) && (0.5..=2.0).contains(&byte_ratio))
                    .then_some(sample.elapsed_seconds?)
            })
            .collect();
        if comparable.len() < 3 {
            return None;
        }
        comparable.sort_by(f64::total_cmp);
        let median = comparable[comparable.len() / 2];
        let low = comparable[comparable.len() / 4];
        let high = comparable[comparable.len() * 3 / 4];
        (median > 0.0 && high / low.max(0.001) <= 2.0).then_some(median)
    }

    pub fn forecast(&self, active_elapsed: f64) -> Option<(f64, f64)> {
        let completed: Vec<_> = self
            .requests
            .iter()
            .filter(|r| r.succeeded == Some(true))
            .collect();
        if completed.len() < 3 || self.requests.iter().any(|r| r.succeeded == Some(false)) {
            return None;
        }
        let mut remaining = 0.0;
        let mut typical = 0.0;
        for request in self.requests.iter().filter(|r| r.succeeded.is_none()) {
            let median = self.typical_request(&request.plan)?;
            if request.started_at_millis.is_some() {
                if request.elapsed_seconds.is_some() {
                    typical = median;
                    continue;
                }
                if active_elapsed >= median {
                    return None;
                }
                typical = median;
                remaining += (median - active_elapsed).max(0.0);
            } else {
                remaining += median;
            }
        }
        (remaining > 0.0).then_some((remaining, typical))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Budget {
    pub max_auto_repeats: u32,
    pub max_auto_runtime_seconds: u64,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            max_auto_repeats: 3,
            max_auto_runtime_seconds: 600,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Decision {
    pub request_id: String,
    pub initiator: Initiator,
    pub reason: String,
    pub evidence: Vec<Value>,
    pub action: ControlAction,
    pub affected_steps: Vec<String>,
    pub fragments: Vec<usize>,
    pub parameters: Option<RetryParameters>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Receipt {
    pub request_id: String,
    pub revision: u64,
    pub state: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Preview {
    pub revision: u64,
    pub affected_steps: Vec<String>,
    pub fragments: Vec<usize>,
    pub parameters: Option<RetryParameters>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Snapshot {
    pub schema_version: u32,
    pub revision: u64,
    pub duration: Option<f64>,
    pub stages: BTreeMap<String, StageView>,
    pub attempts: BTreeMap<String, Attempt>,
    pub decisions: Vec<Decision>,
    pub skipped: BTreeSet<String>,
    pub mode_steps: BTreeSet<String>,
    pub budget: Budget,
    #[serde(default)]
    pub auto_runtime_seconds: u64,
    pub queued: Vec<Receipt>,
    #[serde(default)]
    pub interrupted: bool,
    #[serde(default)]
    pub metadata: Value,
    #[serde(default)]
    pub project_root: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub review_requests: BTreeMap<String, crate::llm::ReviewTelemetry>,
}

impl Snapshot {
    pub(crate) fn whole_file(&self) -> bool {
        !self.stages.contains_key("chunks")
    }

    fn remove_whole_file_chunks(&mut self) -> bool {
        if self.stages.remove("chunks").is_none() {
            return false;
        }
        self.mode_steps.remove("chunks");
        self.skipped.remove("chunks");
        let audio = self
            .stages
            .get("audio")
            .and_then(|stage| stage.selected_attempt.clone());
        let sources = self
            .attempts
            .iter()
            .filter(|(_, attempt)| attempt.step == "chunks")
            .map(|(id, attempt)| {
                (
                    id.clone(),
                    if attempt.dependencies.is_empty() {
                        audio.iter().cloned().collect()
                    } else {
                        attempt.dependencies.clone()
                    },
                )
            })
            .collect::<BTreeMap<_, Vec<String>>>();
        for attempt in self.attempts.values_mut() {
            if attempt.step == "chunks" {
                if matches!(
                    attempt.status,
                    State::Running | State::NotStarted | State::PendingExternal
                ) {
                    attempt.status = State::Cancelled;
                }
                continue;
            }
            if attempt
                .dependencies
                .iter()
                .any(|id| sources.contains_key(id))
            {
                let mut dependencies = Vec::new();
                for id in &attempt.dependencies {
                    for parent in sources
                        .get(id)
                        .map_or(std::slice::from_ref(id), Vec::as_slice)
                    {
                        if !dependencies.contains(parent) {
                            dependencies.push(parent.clone());
                        }
                    }
                }
                attempt.dependencies = dependencies;
            }
        }
        true
    }
}

fn project_asr_intervals(root: &Path, snapshot: &Snapshot) -> Result<Vec<crate::audio::Interval>> {
    if snapshot.whole_file() {
        Ok(vec![crate::audio::Interval {
            start: 0.0,
            end: crate::audio::normalized_wav_duration(&root.join("audio.wav"))?,
        }])
    } else {
        Ok(serde_json::from_slice(&fs::read(
            root.join("chunks.json"),
        )?)?)
    }
}

fn read_current_graph(root: &Path, snapshot: &mut Snapshot) -> Result<()> {
    if snapshot.stages.contains_key("chunks") && workflow::state_path(root).exists() {
        let status: ProjectStatus = serde_json::from_slice(&fs::read(workflow::state_path(root))?)?;
        if status.whole_file() {
            snapshot.remove_whole_file_chunks();
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Store {
    snapshot: Snapshot,
    /// Legacy inline journal. Read-only after migration; never written again.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    events: Vec<Event>,
    requests: BTreeMap<String, ControlRequest>,
    queue: Vec<String>,
    next_attempt: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    journal: Option<Journal>,
    #[serde(skip)]
    dirty: bool,
    #[serde(skip)]
    appended: usize,
}

/// Counters for the append-only `.execution/events.jsonl` projection.
/// `first_sequence == last_sequence + 1` means the project has no journal line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Journal {
    first_sequence: u64,
    last_sequence: u64,
    lines: u64,
    bytes: u64,
}

/// The serialised state document: the snapshot and its counters, never events.
#[derive(Serialize)]
struct StateFile<'a> {
    snapshot: &'a Snapshot,
    #[serde(skip_serializing_if = "Option::is_none")]
    journal: Option<&'a Journal>,
    requests: &'a BTreeMap<String, ControlRequest>,
    queue: &'a [String],
    next_attempt: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetryWork {
    pub attempt_id: String,
    pub step: String,
    pub fragments: Vec<usize>,
    pub parameters: RetryParameters,
}

#[derive(Debug, Clone)]
pub struct CheckWork {
    pub attempt_id: String,
    pub step: String,
    pub fragments: Vec<usize>,
    pub input_folders: BTreeMap<String, PathBuf>,
}

#[derive(Clone)]
pub struct Handle {
    root: PathBuf,
    guard: Arc<Mutex<Option<CachedStore>>>,
    review_clock: Arc<Mutex<BTreeMap<String, Instant>>>,
}

struct CachedStore {
    stamp: StoreStamp,
    store: Store,
}

#[derive(PartialEq, Eq)]
struct StoreStamp {
    device: u64,
    inode: u64,
    length: u64,
    modified: (i64, i64),
    changed: (i64, i64),
    journal: Option<(u64, u64, u64)>,
}

fn store_stamp(root: &Path) -> Result<StoreStamp> {
    ensure!(
        !fs::symlink_metadata(directory(root))?
            .file_type()
            .is_symlink(),
        "execution directory must not be a symlink"
    );
    let metadata = fs::symlink_metadata(path(root))?;
    ensure!(
        metadata.is_file() && !metadata.file_type().is_symlink(),
        "execution state must be a regular file"
    );
    let journal = fs::symlink_metadata(journal_path(root))
        .ok()
        .filter(|metadata| metadata.is_file() && !metadata.file_type().is_symlink())
        .map(|metadata| (metadata.dev(), metadata.ino(), metadata.len()));
    Ok(StoreStamp {
        device: metadata.dev(),
        inode: metadata.ino(),
        length: metadata.len(),
        modified: (metadata.mtime(), metadata.mtime_nsec()),
        changed: (metadata.ctime(), metadata.ctime_nsec()),
        journal,
    })
}

fn directory(root: &Path) -> PathBuf {
    root.join(".execution")
}
fn path(root: &Path) -> PathBuf {
    directory(root).join("state.json")
}
fn journal_path(root: &Path) -> PathBuf {
    directory(root).join("events.jsonl")
}

#[cfg(test)]
#[derive(Debug, Clone, Default)]
pub(crate) struct ExecutionIo {
    pub reads: u64,
    pub read_bytes: u64,
    pub writes: u64,
    pub write_bytes: u64,
    pub journal_reads: u64,
    pub journal_writes: u64,
    pub journal_write_bytes: u64,
}

#[cfg(test)]
static EXECUTION_IO: Mutex<BTreeMap<PathBuf, ExecutionIo>> = Mutex::new(BTreeMap::new());

#[cfg(test)]
pub(crate) fn measure_io<T>(root: &Path, operation: impl FnOnce() -> T) -> (T, ExecutionIo) {
    struct Registration(PathBuf);
    impl Drop for Registration {
        fn drop(&mut self) {
            EXECUTION_IO
                .lock()
                .expect("execution I/O mutex poisoned")
                .remove(&self.0);
        }
    }
    {
        let mut measurements = EXECUTION_IO.lock().expect("execution I/O mutex poisoned");
        assert!(
            !measurements.contains_key(root),
            "execution I/O measurement already active"
        );
        measurements.insert(root.to_path_buf(), ExecutionIo::default());
    }
    let registration = Registration(root.to_path_buf());
    let result = operation();
    let measurements = EXECUTION_IO.lock().expect("execution I/O mutex poisoned")[root].clone();
    drop(registration);
    (result, measurements)
}

#[cfg(test)]
fn record_io(root: &Path, read_bytes: Option<u64>, write_bytes: Option<u64>) {
    if let Some(measurement) = EXECUTION_IO
        .lock()
        .expect("execution I/O mutex poisoned")
        .get_mut(root)
    {
        if let Some(bytes) = read_bytes {
            measurement.reads += 1;
            measurement.read_bytes += bytes;
        }
        if let Some(bytes) = write_bytes {
            measurement.writes += 1;
            measurement.write_bytes += bytes;
        }
    }
}

/// Journal I/O is recorded apart from `state.json`, whose counters keep their
/// meaning.
#[cfg(test)]
fn record_journal_io(root: &Path, reads: u64, writes: u64, write_bytes: u64) {
    if let Some(measurement) = EXECUTION_IO
        .lock()
        .expect("execution I/O mutex poisoned")
        .get_mut(root)
    {
        measurement.journal_reads += reads;
        measurement.journal_writes += writes;
        measurement.journal_write_bytes += write_bytes;
    }
}

#[cfg(not(test))]
fn record_journal_io(_root: &Path, _reads: u64, _writes: u64, _write_bytes: u64) {}

fn private_directory(root: &Path) -> Result<PathBuf> {
    let dir = directory(root);
    if !dir.exists() {
        fs::DirBuilder::new().mode(0o700).create(&dir)?;
    }
    ensure!(
        !fs::symlink_metadata(&dir)?.file_type().is_symlink(),
        "execution directory must not be a symlink"
    );
    ensure!(dir.is_dir(), "execution state path must be a directory");
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))?;
    Ok(dir)
}

/// Load the authoritative state document. The journal is not read, so a
/// damaged projection cannot stop a project from loading its snapshot.
fn load_state(root: &Path) -> Result<Store> {
    ensure!(
        !fs::symlink_metadata(directory(root))?
            .file_type()
            .is_symlink(),
        "execution directory must not be a symlink"
    );
    ensure!(
        !fs::symlink_metadata(path(root))?.file_type().is_symlink(),
        "execution state must not be a symlink"
    );
    let bytes = fs::read(path(root))?;
    #[cfg(test)]
    record_io(root, Some(bytes.len() as u64), None);
    let store: Store = serde_json::from_slice(&bytes).context("invalid execution state")?;
    drop(bytes);
    ensure!(
        store.snapshot.schema_version == VERSION,
        "unsupported execution schema"
    );
    match &store.journal {
        Some(journal) => ensure!(
            journal.last_sequence == store.snapshot.revision,
            "execution journal sequence mismatch"
        ),
        None => {
            ensure!(
                store.snapshot.revision == store.events.last().map_or(0, |event| event.sequence),
                "execution journal sequence mismatch"
            );
            ensure!(
                store
                    .events
                    .iter()
                    .enumerate()
                    .all(|(index, event)| event.version == VERSION
                        && event.sequence == index as u64 + 1),
                "execution journal is not contiguous or has an unsupported version"
            );
        }
    }
    for (id, attempt) in &store.snapshot.attempts {
        let number = id
            .strip_prefix('a')
            .and_then(|digits| digits.parse::<u64>().ok())
            .context("invalid attempt ID in execution history")?;
        ensure!(
            number <= store.next_attempt && attempt.id == *id,
            "attempt history ID mismatch"
        );
        for dependency in &attempt.dependencies {
            let parent = dependency
                .strip_prefix('a')
                .and_then(|digits| digits.parse::<u64>().ok())
                .context("invalid dependency attempt ID")?;
            ensure!(
                parent < number && store.snapshot.attempts.contains_key(dependency),
                "execution attempt graph is cyclic or missing a dependency"
            );
        }
    }
    Ok(store)
}

/// Load the state document and merge the journal projection into `events`.
fn load(root: &Path) -> Result<Store> {
    let mut store = load_state(root)?;
    match store.journal.clone() {
        None => {
            for event in &mut store.events {
                store.dirty |= compact_event(event);
            }
        }
        Some(journal) => store.events = scan_journal(root, &journal)?.events,
    }
    Ok(store)
}

struct JournalScan {
    events: Vec<Event>,
    dropped_bytes: u64,
    dropped_events: u64,
    lost: Option<(u64, u64)>,
}

fn read_journal_file(root: &Path) -> Result<Option<Vec<u8>>> {
    match fs::symlink_metadata(journal_path(root)) {
        Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => {
            Ok(Some(fs::read(journal_path(root))?))
        }
        _ => Ok(None),
    }
}

/// Return the longest parseable prefix of the journal. Never errors on a
/// damaged projection and never invents an event.
fn scan_journal(root: &Path, journal: &Journal) -> Result<JournalScan> {
    let Some(bytes) = read_journal_file(root)? else {
        return Ok(JournalScan {
            events: Vec::new(),
            dropped_bytes: 0,
            dropped_events: journal.lines,
            lost: (journal.lines > 0).then_some((journal.first_sequence, journal.last_sequence)),
        });
    };
    record_journal_io(root, 1, 0, 0);
    let end = bytes
        .iter()
        .rposition(|byte| *byte == b'\n')
        .map_or(0, |index| index + 1);
    let dropped_bytes = (bytes.len() - end) as u64;
    let mut events: Vec<Event> = Vec::new();
    let mut dropped_events = 0;
    let mut failed = false;
    // `end` always follows a newline, so the last line has no trailing
    // separator of its own and must not be counted as an empty line.
    let body = &bytes[..end.saturating_sub(1)];
    let lines = (!body.is_empty()).then(|| body.split(|byte| *byte == b'\n'));
    for line in lines.into_iter().flatten() {
        if failed {
            dropped_events += 1;
            continue;
        }
        match serde_json::from_slice::<Event>(line) {
            Ok(event)
                if event.version == VERSION
                    && event.sequence <= journal.last_sequence
                    && events
                        .last()
                        .map_or(event.sequence == journal.first_sequence, |previous| {
                            event.sequence > previous.sequence
                        }) =>
            {
                events.push(event);
            }
            _ => {
                failed = true;
                dropped_events += 1;
            }
        }
    }
    let lost = match events.last().map(|event| event.sequence) {
        Some(sequence) if sequence >= journal.last_sequence => None,
        Some(sequence) => Some((sequence + 1, journal.last_sequence)),
        None if journal.first_sequence > journal.last_sequence => None,
        None => Some((journal.first_sequence, journal.last_sequence)),
    };
    Ok(JournalScan {
        events,
        dropped_bytes,
        dropped_events,
        lost,
    })
}

fn write_journal(root: &Path, bytes: &[u8]) -> Result<()> {
    let dir = private_directory(root)?;
    let partial = dir.join(format!(
        "events.{}.{}.partial",
        std::process::id(),
        now_nanos()
    ));
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&partial)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&partial, journal_path(root))?;
        record_journal_io(root, 0, 1, bytes.len() as u64);
        #[cfg(test)]
        checkpoint_crash(root, "after_journal_repair");
        File::open(dir)?.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&partial);
    }
    result
}

/// Rebuild `events.jsonl` from the legacy inline events. Rebuilding, never
/// appending, makes a crashed migration idempotent.
fn migrate_journal(root: &Path, store: &mut Store) -> Result<()> {
    ensure!(
        store.journal.is_none(),
        "execution journal is already migrated"
    );
    for event in &mut store.events {
        compact_event(event);
    }
    let mut bytes = Vec::new();
    for event in &store.events {
        serde_json::to_writer(&mut bytes, event)?;
        bytes.push(b'\n');
    }
    write_journal(root, &bytes)?;
    store.journal = Some(Journal {
        first_sequence: store
            .events
            .first()
            .map_or(store.snapshot.revision + 1, |event| event.sequence),
        last_sequence: store.snapshot.revision,
        lines: store.events.len() as u64,
        bytes: bytes.len() as u64,
    });
    store.appended = 0;
    // The state document must be rewritten without its inline events.
    store.dirty = true;
    Ok(())
}

fn journal_tail_ok(root: &Path, journal: &Journal) -> Result<bool> {
    let metadata = match fs::symlink_metadata(journal_path(root)) {
        Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => metadata,
        _ => return Ok(journal.bytes == 0 && journal.lines == 0),
    };
    if metadata.len() != journal.bytes {
        return Ok(false);
    }
    if metadata.len() == 0 {
        return Ok(journal.lines == 0);
    }
    let mut file = File::open(journal_path(root))?;
    file.seek(SeekFrom::End(-1))?;
    let mut last = [0u8; 1];
    file.read_exact(&mut last)?;
    Ok(last[0] == b'\n')
}

/// Rewrite only the surviving prefix. Returns a summary when bytes or events
/// were dropped or a sequence range was lost.
fn repair_journal(root: &Path, journal: &mut Journal) -> Result<Option<String>> {
    let scan = scan_journal(root, journal)?;
    let mut bytes = Vec::new();
    for event in &scan.events {
        serde_json::to_writer(&mut bytes, event)?;
        bytes.push(b'\n');
    }
    if read_journal_file(root)?.as_deref() != Some(bytes.as_slice()) {
        write_journal(root, &bytes)?;
    }
    let last_sequence = journal.last_sequence;
    *journal = Journal {
        first_sequence: scan
            .events
            .first()
            .map_or(last_sequence + 1, |event| event.sequence),
        last_sequence,
        lines: scan.events.len() as u64,
        bytes: bytes.len() as u64,
    };
    if scan.dropped_bytes == 0 && scan.dropped_events == 0 && scan.lost.is_none() {
        return Ok(None);
    }
    let mut summary = format!(
        "journal_recovered: dropped {} partial bytes, {} events",
        scan.dropped_bytes, scan.dropped_events
    );
    if let Some((first, last)) = scan.lost {
        summary.push_str(&format!("; missing sequences {first}..={last}"));
    }
    Ok(Some(summary))
}

/// Append the events emitted by this transaction, durably, before the state
/// commit. An event is acknowledged only once the state rename succeeds.
fn append_journal(root: &Path, store: &mut Store) -> Result<()> {
    if store.appended == 0 {
        return Ok(());
    }
    let appended = store.appended;
    let start = store.events.len() - appended;
    let mut file = OpenOptions::new()
        .append(true)
        .create(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(journal_path(root))?;
    let mut written = 0u64;
    for event in &mut store.events[start..] {
        compact_event(event);
        let mut line = serde_json::to_vec(event)?;
        line.push(b'\n');
        written += line.len() as u64;
        file.write_all(&line)?;
    }
    file.sync_data()?;
    record_journal_io(root, 0, 1, written);
    #[cfg(test)]
    checkpoint_crash(root, "after_journal_append");
    let journal = store
        .journal
        .as_mut()
        .context("execution journal is not migrated")?;
    journal.last_sequence = store.snapshot.revision;
    journal.lines += appended as u64;
    journal.bytes += written;
    store.appended = 0;
    Ok(())
}

fn write(root: &Path, store: &Store) -> Result<()> {
    let journal = store
        .journal
        .as_ref()
        .context("execution journal is not migrated")?;
    let dir = private_directory(root)?;
    let partial = dir.join(format!(
        "state.{}.{}.partial",
        std::process::id(),
        now_nanos()
    ));
    let result = (|| {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&partial)?;
        let mut writer = BufWriter::new(&file);
        serde_json::to_writer(
            &mut writer,
            &StateFile {
                snapshot: &store.snapshot,
                journal: Some(journal),
                requests: &store.requests,
                queue: &store.queue,
                next_attempt: store.next_attempt,
            },
        )?;
        writer.flush()?;
        file.sync_all()?;
        #[cfg(test)]
        checkpoint_crash(root, "before_rename");
        fs::rename(&partial, path(root))?;
        #[cfg(test)]
        checkpoint_crash(root, "after_rename");
        File::open(dir)?.sync_all()?;
        #[cfg(test)]
        record_io(root, None, Some(file.metadata()?.len()));
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&partial);
    }
    result
}

#[cfg(test)]
fn checkpoint_crash(root: &Path, point: &str) {
    if std::env::var_os("SHUM_TEST_CHECKPOINT_ROOT").as_deref() == Some(root.as_os_str())
        && std::env::var("SHUM_TEST_CHECKPOINT_CRASH").as_deref() == Ok(point)
    {
        std::process::exit(86);
    }
}

fn stage_summary(stage: &StageView) -> Value {
    serde_json::json!({
        "status": stage.status,
        "detail": stage.detail,
        "selected_attempt": stage.selected_attempt,
        "active_attempt": stage.active_attempt,
        "unit_count": stage.units.len(),
        "done_count": stage.done.len(),
        "cached_unit_count": stage.cached_units.len(),
        "unit": stage.unit,
        "numeric_done": stage.numeric_done,
        "numeric_total": stage.numeric_total,
        "operation": stage.operation,
    })
}

fn attempt_summary(attempt: &Attempt) -> Value {
    serde_json::json!({
        "id": attempt.id,
        "step": attempt.step,
        "kind": attempt.kind,
        "status": attempt.status,
        "dependency_count": attempt.dependencies.len(),
        "fragment_count": attempt.fragments.len(),
        "done_count": attempt.done.len(),
        "parameters": attempt.parameters,
        "artifact_sha256": attempt.artifact.as_ref().map(|artifact| &artifact.sha256),
        "base_attempt": attempt.artifact.as_ref().and_then(|artifact| artifact.base_attempt.as_ref()),
        "auto_retry": attempt.auto_retry,
        "started_at_seconds": attempt.started_at_seconds,
        "runtime_seconds": attempt.runtime_seconds,
    })
}

fn request_summary(request: &ReviewRequestTiming) -> Value {
    serde_json::json!({
        "id": request.plan.id,
        "fragment_count": request.plan.fragments.len(),
        "input_bytes": request.plan.input_bytes,
        "started_at_millis": request.started_at_millis,
        "elapsed_seconds": request.elapsed_seconds,
        "succeeded": request.succeeded,
    })
}

fn records_review_request(kind: &str) -> bool {
    matches!(
        kind,
        "review_request_started"
            | "review_request_finished"
            | "review_request_duration"
            | "review_request_invalidated"
    )
}

fn records_budget(kind: &str) -> bool {
    matches!(
        kind,
        "budget_updated" | "runtime_observed" | "retry_budget_exhausted"
    )
}

fn operation_totals<'a>(
    operations: impl Iterator<Item = &'a OperationMetrics>,
) -> OperationMetrics {
    let mut total = OperationMetrics::default();
    for metrics in operations {
        total.calls = total.calls.saturating_add(metrics.calls);
        total.failed_calls = total.failed_calls.saturating_add(metrics.failed_calls);
        total.inclusive_wall_seconds += metrics.inclusive_wall_seconds;
        total.exclusive_wall_seconds += metrics.exclusive_wall_seconds;
        total.inclusive_cpu_seconds += metrics.inclusive_cpu_seconds;
        total.exclusive_cpu_seconds += metrics.exclusive_cpu_seconds;
        total.audio_seconds += metrics.audio_seconds;
    }
    total
}

fn compact_array(object: &mut serde_json::Map<String, Value>, key: &str, count: &str) -> bool {
    let Some(value) = object.remove(key) else {
        return false;
    };
    if let Some(array) = value.as_array() {
        object.insert(count.into(), array.len().into());
    }
    true
}

// Normalize only duplicated state fields. Decisions, request IDs, metadata and
// unknown event-specific evidence remain intact; the snapshot is authoritative.
fn compact_event(event: &mut Event) -> bool {
    let Some(payload) = event.payload.as_object_mut() else {
        return false;
    };
    let mut changed = false;
    if let Some(stage) = payload.get_mut("stage").and_then(Value::as_object_mut) {
        changed |= compact_array(stage, "units", "unit_count");
        changed |= compact_array(stage, "done", "done_count");
        changed |= compact_array(stage, "cached_units", "cached_unit_count");
    }
    if let Some(attempt) = payload.get_mut("attempt").and_then(Value::as_object_mut) {
        changed |= compact_array(attempt, "dependencies", "dependency_count");
        changed |= compact_array(attempt, "fragments", "fragment_count");
        changed |= compact_array(attempt, "done", "done_count");
        if let Some(artifact) = attempt.remove("artifact") {
            if let Some(artifact) = artifact.as_object() {
                for (source, target) in [
                    ("sha256", "artifact_sha256"),
                    ("base_attempt", "base_attempt"),
                ] {
                    if let Some(value) = artifact.get(source) {
                        attempt.insert(target.into(), value.clone());
                    }
                }
            }
            changed = true;
        }
    }
    if let Some(stage) = payload.get_mut("stage").and_then(Value::as_object_mut) {
        let operations = stage.remove("operations");
        let review = stage.remove("review");
        let timing = stage.remove("review_timing");
        changed |= operations.is_some() || review.is_some() || timing.is_some();
        if event.kind == "alignment_telemetry"
            && let Some(operations) = operations.as_ref().and_then(Value::as_object)
        {
            let mut totals = serde_json::json!({
                "calls": 0, "failed_calls": 0,
                "inclusive_wall_seconds": 0.0, "exclusive_wall_seconds": 0.0,
                "inclusive_cpu_seconds": 0.0, "exclusive_cpu_seconds": 0.0,
                "audio_seconds": 0.0,
            });
            for metrics in operations.values() {
                for key in ["calls", "failed_calls"] {
                    totals[key] = totals[key]
                        .as_u64()
                        .unwrap_or(0)
                        .saturating_add(metrics[key].as_u64().unwrap_or(0))
                        .into();
                }
                for key in [
                    "inclusive_wall_seconds",
                    "exclusive_wall_seconds",
                    "inclusive_cpu_seconds",
                    "exclusive_cpu_seconds",
                    "audio_seconds",
                ] {
                    totals[key] = (totals[key].as_f64().unwrap_or(0.0)
                        + metrics[key].as_f64().unwrap_or(0.0))
                    .into();
                }
            }
            payload.insert("operation_metrics".into(), totals);
        }
        if event.kind == "llm_usage"
            && let Some(review) = review.filter(|value| !value.is_null())
        {
            payload.insert("review".into(), review);
        }
        if let Some(requests) = timing
            .as_ref()
            .and_then(|timing| timing["requests"].as_array())
        {
            if event.kind == "review_request_plan" {
                payload.insert("request_count".into(), requests.len().into());
            } else if records_review_request(&event.kind)
                && let Some(request) = requests
                    .iter()
                    .find(|request| request["plan"]["id"].as_str() == event.message.as_deref())
            {
                payload.insert("review_request".into(), serde_json::json!({
                    "id": request["plan"]["id"],
                    "fragment_count": request["plan"]["fragments"].as_array().map_or(0, Vec::len),
                    "input_bytes": request["plan"]["input_bytes"],
                    "started_at_millis": request["started_at_millis"],
                    "elapsed_seconds": request["elapsed_seconds"],
                    "succeeded": request["succeeded"],
                }));
            }
        }
    }
    for (key, count, retain) in [
        ("mode_steps", "mode_step_count", event.kind == "mode_steps"),
        (
            "skipped",
            "skipped_count",
            matches!(event.kind.as_str(), "step_skipped" | "step_restored"),
        ),
    ] {
        if retain {
            changed |= compact_array(payload, key, count);
        } else {
            changed |= payload.remove(key).is_some();
        }
    }
    for (key, retain) in [
        ("duration", event.kind == "duration"),
        ("budget", records_budget(&event.kind)),
        ("auto_runtime_seconds", records_budget(&event.kind)),
        (
            "interrupted",
            matches!(
                event.kind.as_str(),
                "execution_interrupted" | "execution_resumed"
            ),
        ),
    ] {
        if !retain {
            changed |= payload.remove(key).is_some();
        }
    }
    changed
}

fn emit(
    store: &mut Store,
    kind: &str,
    step: Option<&str>,
    attempt: Option<&str>,
    message: Option<&str>,
) {
    store.snapshot.revision += 1;
    let attempt_view = attempt.and_then(|id| store.snapshot.attempts.get(id));
    let stage_name = step.or_else(|| attempt_view.map(|attempt| attempt.step.as_str()));
    let stage_view = stage_name.and_then(|name| store.snapshot.stages.get(name));
    let mut payload = serde_json::json!({"stage": null, "attempt": null});
    payload["stage"] = stage_view.map_or(Value::Null, stage_summary);
    payload["attempt"] = attempt_view.map_or(Value::Null, attempt_summary);
    match kind {
        "duration" => payload["duration"] = serde_json::json!(store.snapshot.duration),
        "mode_steps" => payload["mode_step_count"] = store.snapshot.mode_steps.len().into(),
        "step_skipped" | "step_restored" => {
            payload["skipped_count"] = store.snapshot.skipped.len().into()
        }
        "execution_interrupted" | "execution_resumed" => {
            payload["interrupted"] = store.snapshot.interrupted.into()
        }
        "alignment_telemetry" => {
            if let Some(stage) = stage_view {
                payload["operation_metrics"] =
                    serde_json::json!(operation_totals(stage.operations.values()));
            }
        }
        "llm_usage" => {
            if let Some(review) = stage_view.and_then(|stage| stage.review.as_ref()) {
                payload["review"] = serde_json::json!(review);
            }
        }
        "review_request_plan" => {
            if let Some(timing) = stage_view.and_then(|stage| stage.review_timing.as_ref()) {
                payload["request_count"] = timing.requests.len().into();
            }
        }
        _ => {}
    }
    if records_budget(kind) {
        payload["budget"] = serde_json::json!(store.snapshot.budget);
        payload["auto_runtime_seconds"] = store.snapshot.auto_runtime_seconds.into();
    }
    if records_review_request(kind)
        && let Some(request) = stage_view
            .and_then(|stage| stage.review_timing.as_ref())
            .and_then(|timing| {
                timing
                    .requests
                    .iter()
                    .find(|request| Some(request.plan.id.as_str()) == message)
            })
    {
        payload["review_request"] = request_summary(request);
    }
    store.events.push(Event {
        version: VERSION,
        sequence: store.snapshot.revision,
        kind: kind.into(),
        step: step.map(str::to_owned),
        attempt_id: attempt.map(str::to_owned),
        message: message.map(str::to_owned),
        payload,
    });
    store.appended += 1;
}

impl Handle {
    pub fn open(root: &Path, status: &ProjectStatus) -> Result<Self> {
        let handle = Self {
            root: root.to_path_buf(),
            guard: Arc::new(Mutex::new(None)),
            review_clock: Arc::new(Mutex::new(BTreeMap::new())),
        };
        handle.transact_optional(|existing| {
            let mut store = match existing {
                Some(store) => store,
                None => {
                    let mut snapshot = Snapshot {
                        schema_version: VERSION,
                        revision: 0,
                        duration: None,
                        stages: BTreeMap::new(),
                        attempts: BTreeMap::new(),
                        decisions: Vec::new(),
                        skipped: BTreeSet::new(),
                        mode_steps: status.stages.keys().cloned().collect(),
                        budget: Budget::default(),
                        auto_runtime_seconds: 0,
                        queued: Vec::new(),
                        interrupted: false,
                        metadata: Value::Null,
                        project_root: Some(root.into()),
                        review_requests: BTreeMap::new(),
                    };
                    let mut next_attempt = 0;
                    for step in workflow::steps_for_mode(
                        &status.asr_roles,
                        status.alignment.is_some(),
                        status.whole_file(),
                    )
                    .into_iter()
                    .chain(
                        status
                            .stages
                            .keys()
                            .filter(|step| {
                                !workflow::steps_for_mode(
                                    &status.asr_roles,
                                    status.alignment.is_some(),
                                    status.whole_file(),
                                )
                                .contains(step)
                            })
                            .cloned(),
                    ) {
                        let stage = status
                            .stages
                            .get(&step)
                            .cloned()
                            .unwrap_or(workflow::Stage {
                                status: State::NotStarted,
                                attempts: 0,
                                fingerprint: String::new(),
                                output_sha256: None,
                                warning: None,
                                detail: None,
                            });
                        let mut view = StageView::new(stage.status);
                        view.detail = stage.detail.or(stage.warning.clone());
                        let archive_root = root.join("attempts").join(step.replace(':', "-"));
                        if archive_root.is_dir() {
                            let mut archived = fs::read_dir(&archive_root)?
                                .map(|entry| entry.map(|entry| entry.path()))
                                .collect::<std::io::Result<Vec<_>>>()?;
                            archived.sort_by_key(|path| {
                                path.file_name()
                                    .and_then(|name| name.to_str())
                                    .and_then(|name| name.parse::<u64>().ok())
                            });
                            for archive in archived {
                                ensure!(
                                    archive.is_dir()
                                        && archive
                                            .file_name()
                                            .and_then(|name| name.to_str())
                                            .is_some_and(|name| name.parse::<u64>().is_ok()),
                                    "invalid legacy attempt archive"
                                );
                                if let Some(hash) = hash_directory(&archive)? {
                                    next_attempt += 1;
                                    let id = format!("a{next_attempt}");
                                    let historical_fingerprint =
                                        if archive.join(".stage.json").exists() {
                                            let stage: workflow::Stage = serde_json::from_slice(
                                                &fs::read(archive.join(".stage.json"))?,
                                            )?;
                                            stage.fingerprint
                                        } else {
                                            String::new()
                                        };
                                    snapshot.attempts.insert(
                                        id.clone(),
                                        Attempt {
                                            id: id.clone(),
                                            step: step.clone(),
                                            kind: stage_kind(),
                                            dependencies: Vec::new(),
                                            fragments: Vec::new(),
                                            parameters: RetryParameters::default(),
                                            status: State::Ready,
                                            artifact: Some(Artifact {
                                                path: archive,
                                                sha256: hash,
                                                fingerprint: historical_fingerprint,
                                                base_attempt: None,
                                            }),
                                            done: BTreeSet::new(),
                                            auto_retry: false,
                                            started_at_seconds: None,
                                            runtime_seconds: None,
                                        },
                                    );
                                }
                            }
                        }
                        if stage.status == State::Ready {
                            next_attempt += 1;
                            let id = format!("a{next_attempt}");
                            let dependencies = workflow::parents_for_mode(
                                &step,
                                &status.asr_roles,
                                status.alignment.is_some(),
                                status.whole_file(),
                            )
                            .iter()
                            .filter_map(|parent| {
                                snapshot
                                    .stages
                                    .get(parent)
                                    .and_then(|view| view.selected_attempt.clone())
                            })
                            .collect();
                            view.selected_attempt = Some(id.clone());
                            let artifact = stage
                                .output_sha256
                                .as_ref()
                                .map(|hash| {
                                    freeze_asr(root, &step, &id, &stage.fingerprint, hash, None)
                                })
                                .transpose()?;
                            snapshot.attempts.insert(
                                id.clone(),
                                Attempt {
                                    id: id.clone(),
                                    step: step.clone(),
                                    kind: stage_kind(),
                                    dependencies: Vec::new(),
                                    fragments: Vec::new(),
                                    parameters: RetryParameters::default(),
                                    status: State::Ready,
                                    artifact,
                                    done: BTreeSet::new(),
                                    auto_retry: false,
                                    started_at_seconds: None,
                                    runtime_seconds: None,
                                },
                            );
                            snapshot
                                .attempts
                                .get_mut(view.selected_attempt.as_ref().unwrap())
                                .unwrap()
                                .dependencies = dependencies;
                        }
                        snapshot.stages.insert(step.clone(), view);
                    }
                    let mut store = Store {
                        snapshot,
                        events: Vec::new(),
                        requests: BTreeMap::new(),
                        queue: Vec::new(),
                        next_attempt,
                        journal: None,
                        dirty: false,
                        appended: 0,
                    };
                    emit(&mut store, "plan_created", None, None, None);
                    store
                }
            };
            if let Some(previous) = &store.snapshot.project_root
                && previous != root
            {
                for attempt in store.snapshot.attempts.values_mut() {
                    if let Some(artifact) = &mut attempt.artifact {
                        let relative = artifact
                            .path
                            .strip_prefix(previous)
                            .context("artifact is outside recorded project root")?;
                        artifact.path = root.join(relative);
                    }
                }
                store.snapshot.project_root = Some(root.into());
                emit(&mut store, "project_relocated", None, None, None);
            } else if store.snapshot.project_root.is_none() {
                store.snapshot.project_root = Some(root.into());
                emit(&mut store, "project_root_recorded", None, None, None);
            }
            let mut changed = false;
            for (step, legacy) in &status.stages {
                if !store.snapshot.stages.contains_key(step) {
                    let mut view = StageView::new(legacy.status);
                    view.detail = legacy.detail.clone().or_else(|| legacy.warning.clone());
                    store.snapshot.stages.insert(step.clone(), view);
                    changed = true;
                }
            }
            if status.whole_file() && store.snapshot.remove_whole_file_chunks() {
                changed = true;
            }
            if changed {
                emit(&mut store, "plan_updated", None, None, None);
            }
            let chunks_path = root.join("chunks.json");
            if status.whole_file()
                || (status
                    .stages
                    .get("chunks")
                    .is_some_and(|stage| stage.status == State::Ready)
                    && chunks_path.exists())
            {
                let units = if status.whole_file() {
                    vec![0]
                } else {
                    let chunks: Vec<crate::audio::Interval> =
                        serde_json::from_slice(&fs::read(chunks_path)?)?;
                    (0..chunks.len()).collect::<Vec<_>>()
                };
                let mut initialized = false;
                for (step, view) in &mut store.snapshot.stages {
                    if step.starts_with("asr:") && view.units.is_empty() {
                        view.units = units.clone();
                        view.unit = "windows".into();
                        if view.status == State::Ready {
                            view.done = units.iter().copied().collect();
                        }
                        initialized = true;
                    }
                }
                if initialized {
                    emit(&mut store, "units_initialized", None, None, None);
                }
            }
            let interrupted = store
                .snapshot
                .stages
                .iter()
                .filter_map(|(step, view)| {
                    view.active_attempt
                        .as_ref()
                        .filter(|id| {
                            store
                                .snapshot
                                .attempts
                                .get(*id)
                                .is_some_and(|attempt| attempt.status == State::Running)
                        })
                        .map(|id| (step.clone(), id.clone()))
                })
                .collect::<Vec<_>>();
            for (step, id) in interrupted {
                let legacy = status.stages.get(&step);
                let attempt = store.snapshot.attempts.get_mut(&id).unwrap();
                let view = store.snapshot.stages.get_mut(&step).unwrap();
                view.active_attempt = None;
                if matches!(attempt.kind.as_str(), "stage" | "restart")
                    && let Some(legacy) = legacy
                    && legacy.status == State::Ready
                    && let Some(hash) = &legacy.output_sha256
                {
                    attempt.status = State::Ready;
                    attempt.artifact = Some(freeze_asr(
                        root,
                        &step,
                        &id,
                        &legacy.fingerprint,
                        hash,
                        None,
                    )?);
                    view.selected_attempt = Some(id.clone());
                    view.status = State::Ready;
                    view.detail = None;
                    emit(
                        &mut store,
                        "attempt_recovered",
                        Some(&step),
                        Some(&id),
                        None,
                    );
                } else {
                    attempt.status = State::Failed;
                    view.status = if attempt.kind == "retry" && view.selected_attempt.is_some() {
                        State::Ready
                    } else {
                        State::Failed
                    };
                    view.detail = legacy
                        .and_then(|stage| stage.detail.clone().or(stage.warning.clone()))
                        .or_else(|| {
                            Some("stage failed or was interrupted; resume to retry".into())
                        });
                    emit(
                        &mut store,
                        "attempt_interrupted",
                        Some(&step),
                        Some(&id),
                        None,
                    );
                }
            }
            if store.snapshot.interrupted {
                store.snapshot.interrupted = false;
                emit(&mut store, "execution_resumed", None, None, None);
            }
            Ok((store, ()))
        })?;
        Ok(handle)
    }

    fn transact_optional<T>(
        &self,
        f: impl FnOnce(Option<Store>) -> Result<(Store, T)>,
    ) -> Result<T> {
        let mut cache = self.guard.lock().expect("execution mutex poisoned");
        private_directory(&self.root)?;
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .mode(0o600)
            .open(directory(&self.root).join("lock"))?;
        lock.lock_exclusive()?;
        let mut old = if path(&self.root).exists() {
            let stamp = store_stamp(&self.root)?;
            match cache.take() {
                Some(saved) if saved.stamp == stamp => Some(saved.store),
                _ => Some(load_state(&self.root)?),
            }
        } else {
            *cache = None;
            None
        };
        if let Some(store) = old.as_mut()
            && store.journal.is_none()
        {
            migrate_journal(&self.root, store)?;
        }
        let old_revision = old.as_ref().map(|s| s.snapshot.revision);
        if let Some(store) = old.as_mut() {
            let damaged = match store.journal.as_ref() {
                Some(journal) => !journal_tail_ok(&self.root, journal)?,
                None => false,
            };
            if damaged {
                let journal = store.journal.as_mut().expect("checked journal");
                if let Some(summary) = repair_journal(&self.root, journal)? {
                    emit(store, "journal_recovered", None, None, Some(&summary));
                }
            }
        }
        let (mut store, value) = f(old)?;
        if store.journal.is_none() {
            migrate_journal(&self.root, &mut store)?;
        }
        append_journal(&self.root, &mut store)?;
        if old_revision != Some(store.snapshot.revision) || store.dirty {
            write(&self.root, &store)?;
        }
        store.dirty = false;
        *cache = Some(CachedStore {
            stamp: store_stamp(&self.root)?,
            store,
        });
        Ok(value)
    }

    fn transact<T>(&self, f: impl FnOnce(&mut Store) -> Result<T>) -> Result<T> {
        self.transact_optional(|old| {
            let mut store = old.context("project has no execution state")?;
            if overlay_stage_telemetry(&self.root, &mut store.snapshot) {
                store.dirty = true;
            }
            if let Some(metrics) = LIVE_OPERATIONS
                .lock()
                .expect("operation mutex poisoned")
                .get(&self.root)
                && let Some(stage) = store.snapshot.stages.get_mut("alignment")
                && stage.operations != *metrics
            {
                stage.operations = metrics.clone();
                emit(
                    &mut store,
                    "alignment_telemetry",
                    Some("alignment"),
                    None,
                    None,
                );
            }
            if let Some(operation) = LIVE_OPERATION
                .lock()
                .expect("operation mutex poisoned")
                .get(&self.root)
                && let Some(stage) = store.snapshot.stages.get_mut("alignment")
            {
                stage.operation = (stage.status == State::Running).then(|| operation.clone());
            }
            let value = f(&mut store)?;
            Ok((store, value))
        })
    }

    pub fn snapshot(&self) -> Result<Snapshot> {
        let mut cache = self.guard.lock().expect("execution mutex poisoned");
        let stamp = store_stamp(&self.root)?;
        if cache.as_ref().is_none_or(|saved| saved.stamp != stamp) {
            *cache = Some(CachedStore {
                stamp,
                store: load_state(&self.root)?,
            });
        }
        let mut snapshot = cache
            .as_ref()
            .expect("loaded execution state")
            .store
            .snapshot
            .clone();
        drop(cache);
        overlay_stage_telemetry(&self.root, &mut snapshot);
        if let Some(metrics) = LIVE_OPERATIONS
            .lock()
            .expect("operation mutex poisoned")
            .get(&self.root)
            && let Some(stage) = snapshot.stages.get_mut("alignment")
        {
            stage.operations = metrics.clone();
        }
        if let Some(operation) = LIVE_OPERATION
            .lock()
            .expect("operation mutex poisoned")
            .get(&self.root)
            && let Some(stage) = snapshot.stages.get_mut("alignment")
            && stage.status == State::Running
        {
            stage.operation = Some(operation.clone());
        }
        Ok(snapshot)
    }
    pub fn project(&self) -> &Path {
        &self.root
    }
    pub fn interrupt(&self) -> Result<()> {
        self.transact(|s| {
            if !s.snapshot.interrupted {
                s.snapshot.interrupted = true;
                emit(s, "execution_interrupted", None, None, None);
            }
            Ok(())
        })
    }
    pub fn set_duration(&self, duration: f64) -> Result<()> {
        ensure!(duration.is_finite() && duration >= 0.0, "invalid duration");
        self.transact(|s| {
            if s.snapshot.duration != Some(duration) {
                s.snapshot.duration = Some(duration);
                emit(s, "duration", None, None, None);
            }
            Ok(())
        })
    }
    pub fn begin_run(&self) -> Result<()> {
        self.transact(|s| {
            let view = s
                .snapshot
                .stages
                .get_mut("review")
                .context("missing review stage")?;
            if view.review_timing.take().is_some() {
                emit(s, "review_run_reset", Some("review"), None, None);
            }
            Ok(())
        })?;
        self.review_clock
            .lock()
            .map_err(|_| anyhow::anyhow!("review clock poisoned"))?
            .clear();
        Ok(())
    }
    pub fn set_metadata(&self, config: &crate::config::Config, sequential_asr: bool) -> Result<()> {
        let state = workflow::status(&self.root)?;
        let mut models = BTreeMap::new();
        for role in &state.asr_roles {
            let adapter = config
                .asr
                .get(role)
                .context("missing configured ASR adapter")?;
            models.insert(
                role.clone(),
                serde_json::json!({
                    "engine": config.asr_engine(role)?,
                    "threads": adapter.threads,
                    "max_in_flight": adapter.max_in_flight,
                }),
            );
        }
        let mut metadata = serde_json::json!({
            "models": models,
            "asr_roles": state.asr_roles,
            "recording_language": state.recording_language,
            "sequential_asr": config.resources.sequential_asr_roles || sequential_asr,
            "max_parallel_asr_models": config.resources.max_parallel_asr_models,
            "max_asr_workers": config.resources.max_asr_workers,
            "external_review": if config.llm.enabled {
                Some(&config.llm.program)
            } else { None },
            "llm": {
                "provider": config.llm.provider,
                "model": config.llm.model,
                "reasoning_effort": config.llm.reasoning_effort,
            },
            "diarization": {
                "engine": config.diarization.engine.as_deref().unwrap_or("pyannote"),
                "threads": config.diarization.threads,
                "args": config.diarization.args,
                "model": config.models.iter().find(|model| model.role == "diarization"),
            },
        });
        if let Some(alignment) = &state.alignment {
            metadata["alignment"] = serde_json::to_value(alignment)?;
        }
        self.begin_run()?;
        self.transact(|s| {
            if s.snapshot.metadata != metadata {
                s.snapshot.metadata = metadata.clone();
                emit(s, "plan_metadata", None, None, None);
                s.events.last_mut().unwrap().payload["metadata"] = metadata;
            }
            Ok(())
        })
    }
    pub fn set_mode_steps(&self, steps: &BTreeSet<String>) -> Result<()> {
        self.transact(|s| {
            for step in steps {
                ensure!(s.snapshot.stages.contains_key(step), "unknown step {step}");
            }
            let mut steps = steps.clone();
            steps.extend(
                s.snapshot
                    .stages
                    .keys()
                    .filter(|step| step.starts_with("check:"))
                    .cloned(),
            );
            if s.snapshot.mode_steps != steps {
                s.snapshot.mode_steps = steps;
                emit(s, "mode_steps", None, None, None);
            }
            Ok(())
        })
    }
    pub fn set_units(&self, step: &str, units: &[usize], unit: &str) -> Result<()> {
        self.transact(|s| {
            let view = s.snapshot.stages.get_mut(step).context("unknown step")?;
            let unique = units.iter().copied().collect::<BTreeSet<_>>();
            ensure!(unique.len() == units.len(), "duplicate fragment IDs");
            if view.units != units || view.unit != unit {
                view.units = units.to_vec();
                view.unit = unit.to_owned();
                view.done.retain(|id| unique.contains(id));
                view.cached_units.retain(|id| unique.contains(id));
                view.numeric_total = Some(units.len() as u64);
                view.numeric_done = view.done.len() as u64;
                emit(s, "units", Some(step), None, None);
            }
            Ok(())
        })
    }
    pub(crate) fn reconcile_review_coverage(&self, indices: &[usize], cached: bool) -> Result<()> {
        self.transact(|s| {
            let view = s
                .snapshot
                .stages
                .get_mut("review")
                .context("unknown review step")?;
            let done: BTreeSet<_> = indices.iter().copied().collect();
            ensure!(
                done.iter().all(|id| view.units.contains(id)),
                "review coverage ID out of bounds"
            );
            if view.done != done {
                view.done = done;
                view.cached_units.retain(|id| view.done.contains(id));
                if cached {
                    view.cached_units.extend(indices.iter().copied());
                }
                view.numeric_done = view.done.len() as u64;
                if let Some(id) = &view.active_attempt {
                    s.snapshot
                        .attempts
                        .get_mut(id)
                        .context("missing active attempt")?
                        .done = view.done.clone();
                }
                emit(s, "review_coverage", Some("review"), None, None);
            }
            Ok(())
        })
    }
    pub fn unit_done(&self, step: &str, index: usize) -> Result<()> {
        self.units_done(step, &[index])
    }
    pub fn cached_unit_done(&self, step: &str, index: usize) -> Result<()> {
        self.cached_units_done(step, &[index])
    }
    pub fn unit_cached(&self, step: &str, index: usize) -> Result<()> {
        self.cached_unit_done(step, index)
    }
    /// Commit already-durable, validated artifact units together. The group is
    /// atomic; replay is idempotent and retains a compact per-unit journal event.
    pub fn units_done(&self, step: &str, indices: &[usize]) -> Result<()> {
        self.complete_units(step, indices, false)
    }
    /// As `units_done`, but records newly completed units as cache hits.
    pub fn cached_units_done(&self, step: &str, indices: &[usize]) -> Result<()> {
        self.complete_units(step, indices, true)
    }
    fn complete_units(&self, step: &str, indices: &[usize], cached: bool) -> Result<()> {
        self.transact(|s| {
            let view = s.snapshot.stages.get(step).context("unknown step")?;
            let assigned = view.units.iter().copied().collect::<BTreeSet<_>>();
            let mut unique = BTreeSet::new();
            for index in indices {
                ensure!(unique.insert(*index), "duplicate fragment ID {index}");
                ensure!(
                    assigned.contains(index),
                    "fragment {index} is not assigned to {step}"
                );
            }
            if let Some(id) = &view.active_attempt {
                ensure!(
                    s.snapshot.attempts.contains_key(id),
                    "missing active attempt"
                );
            }
            for &index in indices {
                let view = s.snapshot.stages.get_mut(step).unwrap();
                if !view.done.insert(index) {
                    continue;
                }
                if cached {
                    view.cached_units.insert(index);
                }
                view.numeric_done = view.done.len() as u64;
                if let Some(id) = &view.active_attempt {
                    s.snapshot.attempts.get_mut(id).unwrap().done.insert(index);
                }
                emit(
                    s,
                    if cached {
                        "cached_unit_done"
                    } else {
                        "unit_done"
                    },
                    Some(step),
                    None,
                    Some(&index.to_string()),
                );
            }
            Ok(())
        })
    }
    pub fn numeric_progress(
        &self,
        step: &str,
        done: u64,
        total: Option<u64>,
        unit: &str,
    ) -> Result<()> {
        ensure!(
            total.is_none_or(|total| done <= total),
            "progress exceeds total"
        );
        self.transact(|s| {
            let view = s.snapshot.stages.get_mut(step).context("unknown step")?;
            if (view.numeric_done, view.numeric_total, view.unit.as_str()) != (done, total, unit) {
                let old_done = view.numeric_done;
                let old_total = view.numeric_total;
                let old_unit = view.unit.clone();
                view.numeric_done = done;
                view.numeric_total = total;
                view.unit = unit.to_owned();
                let significant = old_total != total
                    || old_unit != unit
                    || match total {
                        Some(total) if total > 0 => {
                            done == total
                                || done.saturating_mul(20) / total
                                    != old_done.saturating_mul(20) / total
                        }
                        _ => done == 1 || done.is_power_of_two(),
                    };
                if significant {
                    emit(s, "progress", Some(step), None, None);
                } else {
                    s.dirty = true;
                }
            }
            Ok(())
        })
    }
    pub fn operation(&self, step: &str, message: &str) -> Result<()> {
        if step != "alignment" {
            let mut live = LIVE_STAGES.lock().expect("operation mutex poisoned");
            let stages = live.entry(self.root.clone()).or_default();
            if !stages.contains_key(step) {
                let saved = load(&self.root)?.snapshot;
                let stage = saved.stages.get(step).context("unknown step")?;
                let active_running = stage
                    .active_attempt
                    .as_ref()
                    .and_then(|id| saved.attempts.get(id))
                    .is_some_and(|attempt| {
                        attempt.step == step && attempt.status == State::Running
                    });
                ensure!(
                    stage.status == State::Running || active_running,
                    "stage is not running"
                );
                stages.insert(
                    step.to_owned(),
                    LiveStageTelemetry {
                        attempt: stage.active_attempt.clone(),
                        operation: stage.operation.clone(),
                        operations: stage.operations.clone(),
                    },
                );
            }
            let telemetry = stages.get_mut(step).expect("inserted stage telemetry");
            if let Some(payload) = message.strip_prefix("operation_metrics:") {
                let metrics: BTreeMap<String, OperationMetrics> =
                    serde_json::from_str(payload).context("invalid operation metrics")?;
                let mut accumulated = telemetry.operations.clone();
                for (name, delta) in metrics {
                    delta.validate()?;
                    let row = accumulated.entry(name).or_default();
                    row.calls = row
                        .calls
                        .checked_add(delta.calls)
                        .context("operation calls overflow")?;
                    row.failed_calls = row
                        .failed_calls
                        .checked_add(delta.failed_calls)
                        .context("operation failures overflow")?;
                    row.inclusive_wall_seconds += delta.inclusive_wall_seconds;
                    row.exclusive_wall_seconds += delta.exclusive_wall_seconds;
                    row.inclusive_cpu_seconds += delta.inclusive_cpu_seconds;
                    row.exclusive_cpu_seconds += delta.exclusive_cpu_seconds;
                    row.audio_seconds += delta.audio_seconds;
                    row.validate()?;
                }
                telemetry.operations = accumulated;
            } else {
                telemetry.operation = (!message.is_empty()).then(|| message.to_owned());
            }
            return Ok(());
        }
        if step == "alignment"
            && let Some(payload) = message
                .strip_prefix("alignment_metrics:")
                .or_else(|| message.strip_prefix("operation_metrics:"))
        {
            let metrics: BTreeMap<String, OperationMetrics> =
                serde_json::from_str(payload).context("invalid alignment operation metrics")?;
            for row in metrics.values() {
                row.validate()?;
            }
            let mut live = LIVE_OPERATIONS.lock().expect("operation mutex poisoned");
            if !live.contains_key(&self.root) {
                let saved = load(&self.root)?.snapshot;
                let stage = saved.stages.get(step).context("unknown step")?;
                ensure!(stage.status == State::Running, "alignment is not running");
                live.insert(self.root.clone(), stage.operations.clone());
            }
            let mut accumulated = live
                .get(&self.root)
                .expect("inserted operation metrics")
                .clone();
            for (name, delta) in metrics {
                let row = accumulated.entry(name).or_default();
                row.calls = row
                    .calls
                    .checked_add(delta.calls)
                    .context("operation calls overflow")?;
                row.failed_calls = row
                    .failed_calls
                    .checked_add(delta.failed_calls)
                    .context("operation failures overflow")?;
                row.inclusive_wall_seconds += delta.inclusive_wall_seconds;
                row.exclusive_wall_seconds += delta.exclusive_wall_seconds;
                row.inclusive_cpu_seconds += delta.inclusive_cpu_seconds;
                row.exclusive_cpu_seconds += delta.exclusive_cpu_seconds;
                row.audio_seconds += delta.audio_seconds;
                row.validate()?;
            }
            live.insert(self.root.clone(), accumulated);
            return Ok(());
        }
        if step == "alignment" {
            LIVE_OPERATION
                .lock()
                .expect("operation mutex poisoned")
                .insert(self.root.clone(), message.to_owned());
            return Ok(());
        }
        self.transact(|s| {
            let view = s.snapshot.stages.get_mut(step).context("unknown step")?;
            if view.operation.as_deref() != Some(message) {
                view.operation = Some(message.to_owned());
                emit(s, "operation", Some(step), None, Some(message));
            }
            Ok(())
        })
    }
    pub fn plan_review_requests(
        &self,
        requests: Vec<ReviewRequestPlan>,
        context: String,
    ) -> Result<()> {
        self.transact(|s| {
            let view = s
                .snapshot
                .stages
                .get_mut("review")
                .context("missing review stage")?;
            let attempt = view
                .active_attempt
                .clone()
                .context("no active review attempt")?;
            ensure!(view.status == State::Running, "review is not running");
            ensure!(!context.is_empty(), "missing review request context");
            ensure!(
                view.review_timing.as_ref().is_none_or(|timing| !timing
                    .requests
                    .iter()
                    .any(|r| r.started_at_millis.is_some() && r.succeeded.is_none())),
                "cannot replace an active review request plan"
            );
            ensure!(
                requests
                    .iter()
                    .map(|r| &r.id)
                    .collect::<BTreeSet<_>>()
                    .len()
                    == requests.len(),
                "duplicate request IDs"
            );
            ensure!(
                requests
                    .iter()
                    .all(|r| !r.id.is_empty() && !r.fragments.is_empty() && r.input_bytes > 0),
                "invalid request plan"
            );
            view.review_timing = Some(ReviewTiming {
                attempt,
                context,
                requests: requests
                    .into_iter()
                    .map(|plan| ReviewRequestTiming {
                        plan,
                        started_at_millis: None,
                        elapsed_seconds: None,
                        succeeded: None,
                    })
                    .collect(),
            });
            emit(s, "review_request_plan", Some("review"), None, None);
            Ok(())
        })
    }
    pub fn begin_review_request(&self, id: &str) -> Result<()> {
        let mut clocks = self
            .review_clock
            .lock()
            .map_err(|_| anyhow::anyhow!("review clock poisoned"))?;
        self.transact(|s| {
            let view = s
                .snapshot
                .stages
                .get_mut("review")
                .context("missing review stage")?;
            let timing = view
                .review_timing
                .as_mut()
                .context("missing review request plan")?;
            ensure!(
                view.active_attempt.as_ref() == Some(&timing.attempt),
                "stale review plan"
            );
            ensure!(
                !timing
                    .requests
                    .iter()
                    .any(|r| r.started_at_millis.is_some() && r.succeeded.is_none()),
                "review request already running"
            );
            let request = timing
                .requests
                .iter_mut()
                .find(|r| r.plan.id == id)
                .context("unknown review request")?;
            ensure!(
                request.started_at_millis.is_none(),
                "review request already started"
            );
            request.started_at_millis = Some(
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)?
                    .as_millis()
                    .min(u64::MAX as u128) as u64,
            );
            emit(s, "review_request_started", Some("review"), None, Some(id));
            Ok(())
        })?;
        clocks.insert(id.to_owned(), Instant::now());
        Ok(())
    }
    pub fn end_review_request(&self, id: &str, succeeded: bool) -> Result<()> {
        let mut clocks = self
            .review_clock
            .lock()
            .map_err(|_| anyhow::anyhow!("review clock poisoned"))?;
        let measured = clocks
            .get(id)
            .context("request has no current-run clock")?
            .elapsed()
            .as_secs_f64();
        self.transact(|s| {
            let view = s
                .snapshot
                .stages
                .get_mut("review")
                .context("missing review stage")?;
            let timing = view
                .review_timing
                .as_mut()
                .context("missing review request plan")?;
            ensure!(
                view.active_attempt.as_ref() == Some(&timing.attempt),
                "stale review plan"
            );
            let request = timing
                .requests
                .iter_mut()
                .find(|r| r.plan.id == id)
                .context("unknown review request")?;
            ensure!(request.succeeded.is_none(), "request already ended");
            request.elapsed_seconds = Some(request.elapsed_seconds.unwrap_or(measured));
            request.succeeded = Some(succeeded);
            emit(s, "review_request_finished", Some("review"), None, Some(id));
            Ok(())
        })?;
        clocks.remove(id);
        Ok(())
    }
    pub fn record_review_request_duration(&self, id: &str, seconds: f64) -> Result<()> {
        ensure!(
            seconds.is_finite() && seconds >= 0.0,
            "invalid provider request duration"
        );
        self.transact(|s| {
            let timing = s
                .snapshot
                .stages
                .get_mut("review")
                .context("missing review stage")?
                .review_timing
                .as_mut()
                .context("missing review request plan")?;
            let request = timing
                .requests
                .iter_mut()
                .find(|r| r.plan.id == id)
                .context("unknown review request")?;
            ensure!(
                request.started_at_millis.is_some() && request.succeeded.is_none(),
                "request is not active"
            );
            ensure!(
                request.elapsed_seconds.is_none(),
                "request duration already recorded"
            );
            request.elapsed_seconds = Some(seconds);
            emit(s, "review_request_duration", Some("review"), None, Some(id));
            Ok(())
        })
    }
    pub fn invalidate_review_request(&self, id: &str) -> Result<()> {
        self.transact(|s| {
            let timing = s
                .snapshot
                .stages
                .get_mut("review")
                .context("missing review stage")?
                .review_timing
                .as_mut()
                .context("missing review request plan")?;
            let request = timing
                .requests
                .iter_mut()
                .find(|r| r.plan.id == id)
                .context("unknown review request")?;
            ensure!(
                request.elapsed_seconds.is_some() && request.succeeded.is_some(),
                "review request has not ended"
            );
            request.succeeded = Some(false);
            emit(
                s,
                "review_request_invalidated",
                Some("review"),
                None,
                Some(id),
            );
            Ok(())
        })
    }
    pub fn record_review(
        &self,
        request_id: &str,
        telemetry: crate::llm::ReviewTelemetry,
    ) -> Result<()> {
        self.transact(|s| {
            if let Some(previous) = s.snapshot.review_requests.get(request_id) {
                ensure!(previous == &telemetry, "conflicting LLM request telemetry");
                return Ok(());
            }
            s.snapshot
                .stages
                .get_mut("review")
                .context("missing review stage")?
                .review = Some(telemetry.clone());
            s.snapshot
                .review_requests
                .insert(request_id.into(), telemetry);
            emit(s, "llm_usage", Some("review"), None, None);
            s.events.last_mut().unwrap().payload["request_id"] = request_id.into();
            Ok(())
        })
    }
    pub fn cancelled(&self, step: &str) -> Result<bool> {
        self.apply_controls()?;
        let snapshot = self.snapshot()?;
        let view = snapshot.stages.get(step).context("unknown step")?;
        if snapshot.interrupted {
            return Ok(true);
        }
        if let Some(attempt) = view
            .active_attempt
            .as_ref()
            .and_then(|id| snapshot.attempts.get(id))
            && attempt.auto_retry
            && attempt.started_at_seconds.is_some_and(|start| {
                snapshot
                    .auto_runtime_seconds
                    .saturating_add(if attempt.runtime_seconds.is_some() {
                        0
                    } else {
                        now_seconds().saturating_sub(start)
                    })
                    >= snapshot.budget.max_auto_runtime_seconds
            })
        {
            self.transact(|s| {
                let id = attempt.id.clone();
                let retry = s
                    .snapshot
                    .attempts
                    .get_mut(&id)
                    .context("unknown attempt")?;
                if retry.status == State::Running {
                    retry.status = State::Cancelled;
                    charge_runtime(&mut s.snapshot, &id, None)?;
                    emit(s, "retry_budget_exhausted", Some(step), Some(&id), None);
                }
                Ok(())
            })?;
            return Ok(true);
        }
        Ok(snapshot.skipped.contains(step)
            || view
                .active_attempt
                .as_ref()
                .and_then(|id| snapshot.attempts.get(id))
                .is_some_and(|attempt| attempt.status == State::Cancelled))
    }
    pub fn attempt_cancelled(&self, id: &str) -> Result<bool> {
        self.apply_controls()?;
        let snapshot = self.snapshot()?;
        let attempt = snapshot.attempts.get(id).context("unknown attempt")?;
        if snapshot.interrupted
            || snapshot.skipped.contains(&attempt.step)
            || attempt.status == State::Cancelled
        {
            return Ok(true);
        }
        self.cancelled(&attempt.step)
    }
    pub fn begin_stage(&self, step: &str) -> Result<String> {
        self.transact(|s| {
            ensure!(!s.snapshot.skipped.contains(step), "step is skipped");
            let view = s.snapshot.stages.get(step).context("unknown step")?;
            if let Some(id) = &view.active_attempt
                && s.snapshot.attempts[id].status == State::Running
            {
                return Ok(id.clone());
            }
            let pending_restart = s
                .snapshot
                .attempts
                .values()
                .find(|attempt| {
                    attempt.step == step
                        && attempt.kind == "restart"
                        && attempt.status == State::NotStarted
                })
                .map(|attempt| attempt.id.clone());
            let id = if let Some(id) = pending_restart {
                ensure!(
                    s.snapshot.auto_runtime_seconds < s.snapshot.budget.max_auto_runtime_seconds,
                    "automatic retry runtime budget exhausted"
                );
                let attempt = s.snapshot.attempts.get_mut(&id).unwrap();
                attempt.status = State::Running;
                attempt.started_at_seconds = Some(now_seconds());
                id
            } else {
                let dependencies = dependencies(s, step)?;
                let fragments = view.units.clone();
                new_attempt(
                    s,
                    step,
                    dependencies,
                    fragments,
                    RetryParameters::default(),
                    State::Running,
                    false,
                )
            };
            let view = s.snapshot.stages.get_mut(step).unwrap();
            view.units = s.snapshot.attempts[&id].fragments.clone();
            view.numeric_total = (!view.units.is_empty()).then_some(view.units.len() as u64);
            view.active_attempt = Some(id.clone());
            view.status = State::Running;
            view.detail = None;
            view.done.clear();
            view.cached_units.clear();
            view.numeric_done = 0;
            view.review = None;
            view.review_timing = None;
            workflow::project_started_stage(&self.root, step)?;
            emit(s, "attempt_started", Some(step), Some(&id), None);
            Ok(id)
        })
    }
    pub fn finish_stage(&self, step: &str) -> Result<()> {
        let (hash, fingerprint) = workflow::completed_stage_artifact(&self.root, step)?;
        self.transact(|s| {
            let id = s
                .snapshot
                .stages
                .get(step)
                .context("unknown step")?
                .active_attempt
                .clone()
                .context("no active attempt")?;
            let attempt = s.snapshot.attempts.get_mut(&id).unwrap();
            ensure!(attempt.status == State::Running, "attempt is not running");
            let artifact = freeze_asr(&self.root, step, &id, &fingerprint, &hash, None)?;
            attempt.status = State::Ready;
            attempt.artifact = Some(artifact);
            let view = s.snapshot.stages.get_mut(step).unwrap();
            view.active_attempt = None;
            view.selected_attempt = Some(id.clone());
            view.status = State::Ready;
            view.detail = None;
            charge_runtime(&mut s.snapshot, &id, None)?;
            emit(s, "attempt_completed", Some(step), Some(&id), None);
            workflow::project_completed_stage(&self.root, step, hash.clone())?;
            Ok(())
        })
    }
    pub fn fail_stage(&self, step: &str, status: State, message: &str) -> Result<()> {
        self.transact(|s| {
            let view = s.snapshot.stages.get_mut(step).context("unknown step")?;
            let status = if s.snapshot.skipped.contains(step) {
                State::Skipped
            } else if view
                .active_attempt
                .as_ref()
                .and_then(|id| s.snapshot.attempts.get(id))
                .is_some_and(|attempt| attempt.status == State::Cancelled)
            {
                State::Cancelled
            } else {
                status
            };
            view.status = if status == State::Cancelled && view.selected_attempt.is_some() {
                State::Ready
            } else {
                status
            };
            let projected_status = view.status;
            view.detail = Some(message.into());
            if let Some(timing) = &mut view.review_timing {
                for request in &mut timing.requests {
                    if request.started_at_millis.is_some() && request.succeeded.is_none() {
                        request.succeeded = Some(false);
                    }
                }
            }
            if let Some(id) = view.active_attempt.take() {
                s.snapshot.attempts.get_mut(&id).unwrap().status = status;
                capture_partial_asr(&self.root, &mut s.snapshot, &id)?;
                charge_runtime(&mut s.snapshot, &id, None)?;
                emit(s, "attempt_stopped", Some(step), Some(&id), Some(message));
            } else {
                emit(s, "stage_stopped", Some(step), None, Some(message));
            }
            workflow::project_stage_warning(&self.root, step, projected_status, message)
        })
    }
    pub fn cached_warning(&self, step: &str, message: &str) -> Result<()> {
        self.transact(|s| {
            let stage = s.snapshot.stages.get(step).context("unknown step")?;
            if stage.status == State::Ready {
                workflow::project_stage_warning(&self.root, step, State::Ready, message)?;
                s.snapshot.stages.get_mut(step).unwrap().detail = Some(message.into());
                emit(s, "stage_warning", Some(step), None, Some(message));
            }
            Ok(())
        })
    }
    pub fn project_legacy(&self) -> Result<()> {
        self.transact(|s| {
            let previous = s.snapshot.clone();
            workflow::project_control_state(&self.root, &previous, &mut s.snapshot)
        })
    }
    pub fn is_skipped(&self, step: &str) -> Result<bool> {
        let snapshot = self.snapshot()?;
        ensure!(snapshot.stages.contains_key(step), "unknown step {step}");
        Ok(snapshot.skipped.contains(step))
    }
    pub fn pending_retries(&self) -> Result<Vec<RetryWork>> {
        let s = self.snapshot()?;
        Ok(s.attempts
            .values()
            .filter(|attempt| {
                attempt.kind == "retry"
                    && attempt.status == State::NotStarted
                    && !s.skipped.contains(&attempt.step)
                    && s.stages[&attempt.step].active_attempt.is_none()
                    && s.stages[&attempt.step].active_attempt.is_none()
                    && attempt
                        .dependencies
                        .iter()
                        .all(|id| s.attempts[id].status == State::Ready)
            })
            .map(|attempt| RetryWork {
                attempt_id: attempt.id.clone(),
                step: attempt.step.clone(),
                fragments: attempt.fragments.clone(),
                parameters: attempt.parameters.clone(),
            })
            .collect())
    }
    pub fn begin_retry(&self, id: &str) -> Result<()> {
        self.transact(|s| {
            let attempt = s.snapshot.attempts.get(id).context("unknown attempt")?;
            ensure!(attempt.kind == "retry", "attempt is not a retry");
            ensure!(attempt.status == State::NotStarted, "retry is not pending");
            ensure!(
                !s.snapshot.skipped.contains(&attempt.step),
                "step is skipped"
            );
            ensure!(
                attempt
                    .dependencies
                    .iter()
                    .all(|parent| s.snapshot.attempts[parent].status == State::Ready),
                "retry dependencies are not ready"
            );
            let step = attempt.step.clone();
            let view = s.snapshot.stages.get_mut(&step).unwrap();
            ensure!(view.active_attempt.is_none(), "another attempt is running");
            view.cached_units.clear();
            view.active_attempt = Some(id.into());
            let attempt = s.snapshot.attempts.get_mut(id).unwrap();
            attempt.status = State::Running;
            attempt.started_at_seconds = Some(now_seconds());
            emit(s, "retry_started", Some(&step), Some(id), None);
            Ok(())
        })
    }
    pub fn retry_unit_done(&self, id: &str, index: usize) -> Result<()> {
        self.complete_retry_unit(id, index, false)
    }
    pub fn retry_unit_cached(&self, id: &str, index: usize) -> Result<()> {
        self.complete_retry_unit(id, index, true)
    }
    fn complete_retry_unit(&self, id: &str, index: usize, cached: bool) -> Result<()> {
        self.transact(|s| {
            let attempt = s.snapshot.attempts.get_mut(id).context("unknown attempt")?;
            ensure!(attempt.kind == "retry", "attempt is not a retry");
            ensure!(
                attempt.status == State::Running && attempt.fragments.contains(&index),
                "fragment is not assigned to running retry"
            );
            if attempt.done.insert(index) {
                if cached {
                    let step = attempt.step.clone();
                    s.snapshot
                        .stages
                        .get_mut(&step)
                        .context("missing retry stage")?
                        .cached_units
                        .insert(index);
                }
                emit(
                    s,
                    if cached {
                        "retry_unit_cached"
                    } else {
                        "retry_unit_done"
                    },
                    None,
                    Some(id),
                    Some(&index.to_string()),
                );
            }
            Ok(())
        })
    }
    pub fn finish_retry(&self, id: &str) -> Result<()> {
        self.transact(|s| {
            let attempt = s.snapshot.attempts.get_mut(id).context("unknown attempt")?;
            ensure!(attempt.kind == "retry", "attempt is not a retry");
            ensure!(attempt.status == State::Running, "retry is not running");
            ensure!(
                attempt
                    .fragments
                    .iter()
                    .all(|index| attempt.done.contains(index)),
                "retry has unfinished fragments"
            );
            let step = attempt.step.clone();
            let folder = retry_output_path(&self.root, id)?;
            ensure!(folder.is_dir(), "retry output directory is missing");
            let base_attempt = s.snapshot.stages[&step].selected_attempt.clone();
            ensure!(
                base_attempt
                    .as_ref()
                    .is_none_or(|base| attempt.dependencies.contains(base)),
                "selected base changed since retry was planned"
            );
            safe_asr_path(&self.root, &folder)?;
            let fingerprint = workflow::status(&self.root)?.stages[&step]
                .fingerprint
                .clone();
            let mut fragments = BTreeMap::new();
            for index in &attempt.fragments {
                let source = asr_fragment(&self.root, &folder, *index)?;
                validate_tdt_text(&source)?;
                fragments.insert(*index, source.binding);
            }
            let sha256 = save_asr_version(
                &folder,
                &AsrVersion {
                    schema_version: VERSION,
                    attempt_id: id.into(),
                    step: step.clone(),
                    fingerprint: fingerprint.clone(),
                    base_attempt: base_attempt.clone(),
                    fragments,
                },
            )?;
            attempt.artifact = Some(Artifact {
                path: folder,
                sha256,
                fingerprint,
                base_attempt,
            });
            attempt.status = State::Ready;
            charge_runtime(&mut s.snapshot, id, None)?;
            s.snapshot.stages.get_mut(&step).unwrap().active_attempt = None;
            emit(s, "retry_completed", Some(&step), Some(id), None);
            Ok(())
        })
    }
    pub fn select_retry(&self, id: &str) -> Result<()> {
        let snapshot = self.snapshot()?;
        let step = snapshot
            .attempts
            .get(id)
            .context("unknown attempt")?
            .step
            .clone();
        if snapshot.stages[&step].selected_attempt.as_deref() == Some(id) {
            return Ok(());
        }
        self.transact(|s| {
            let previous = s.snapshot.clone();
            select(s, id, &self.root)?;
            workflow::project_selected_stage(&self.root, &step)?;
            workflow::project_control_state(&self.root, &previous, &mut s.snapshot)
        })
    }
    pub fn retry_output(&self, id: &str) -> PathBuf {
        retry_output_path(&self.root, id).expect("attempt IDs must be generated by execution")
    }
    pub fn pending_checks(&self) -> Result<Vec<CheckWork>> {
        let s = self.snapshot()?;
        let mut work = Vec::new();
        for attempt in s.attempts.values().filter(|attempt| {
            attempt.kind == "check"
                && attempt.status == State::NotStarted
                && !s.skipped.contains(&attempt.step)
                && attempt
                    .dependencies
                    .iter()
                    .all(|parent| s.attempts[parent].status == State::Ready)
        }) {
            let input_folders = check_inputs(&self.root, &s, attempt)?;
            work.push(CheckWork {
                attempt_id: attempt.id.clone(),
                step: attempt.step.clone(),
                fragments: attempt.fragments.clone(),
                input_folders,
            });
        }
        Ok(work)
    }
    pub fn begin_check(&self, id: &str) -> Result<()> {
        self.transact(|s| {
            let attempt = s.snapshot.attempts.get(id).context("unknown check")?;
            ensure!(
                attempt.kind == "check" && attempt.status == State::NotStarted,
                "check is not pending"
            );
            ensure!(
                !s.snapshot.skipped.contains(&attempt.step),
                "check is skipped"
            );
            ensure!(
                attempt
                    .dependencies
                    .iter()
                    .all(|parent| s.snapshot.attempts[parent].status == State::Ready),
                "check dependencies are not ready"
            );
            let step = attempt.step.clone();
            let attempt = s.snapshot.attempts.get_mut(id).unwrap();
            attempt.status = State::Running;
            attempt.started_at_seconds = Some(now_seconds());
            let stage = s.snapshot.stages.get_mut(&step).unwrap();
            stage.active_attempt = Some(id.into());
            stage.status = State::Running;
            stage.units = s.snapshot.attempts[id].fragments.clone();
            stage.done.clear();
            stage.cached_units.clear();
            stage.numeric_done = 0;
            stage.numeric_total = Some(stage.units.len() as u64);
            emit(s, "check_started", Some(&step), Some(id), None);
            Ok(())
        })
    }
    pub fn check_unit_done(&self, id: &str, index: usize) -> Result<()> {
        let snapshot = self.snapshot()?;
        let attempt = snapshot.attempts.get(id).context("unknown check")?;
        ensure!(
            attempt.kind == "check" && attempt.status == State::Running,
            "check is not running"
        );
        self.unit_done(&attempt.step, index)
    }
    pub fn finish_check(&self, id: &str, report: &Path) -> Result<()> {
        let report = report.canonicalize()?;
        ensure!(
            report.starts_with(self.root.canonicalize()?.join(".execution")),
            "check report must be owned by execution"
        );
        let hash = crate::core::hash_file(&report)?;
        self.transact(|s| {
            let attempt = s.snapshot.attempts.get_mut(id).context("unknown check")?;
            ensure!(
                attempt.kind == "check" && attempt.status == State::Running,
                "check is not running"
            );
            ensure!(
                attempt
                    .fragments
                    .iter()
                    .all(|index| attempt.done.contains(index)),
                "check has unfinished fragments"
            );
            attempt.status = State::Ready;
            attempt.artifact = Some(Artifact {
                path: report,
                sha256: hash,
                fingerprint: String::new(),
                base_attempt: None,
            });
            let step = attempt.step.clone();
            charge_runtime(&mut s.snapshot, id, None)?;
            let stage = s.snapshot.stages.get_mut(&step).unwrap();
            stage.active_attempt = None;
            stage.selected_attempt = Some(id.into());
            stage.status = State::Ready;
            emit(s, "check_completed", Some(&step), Some(id), None);
            Ok(())
        })
    }
    pub fn apply_controls(&self) -> Result<()> {
        self.transact(|s| {
            let queued = std::mem::take(&mut s.queue);
            for id in queued {
                let request = s
                    .requests
                    .get(&id)
                    .context("missing queued request")?
                    .clone();
                let mut candidate = s.clone();
                let outcome = apply(&mut candidate, &request, &self.root);
                match outcome {
                    Ok(()) => {
                        let projected =
                            if let ControlAction::Select { attempt_id } = &request.action {
                                let step = &candidate.snapshot.attempts[attempt_id].step;
                                if s.snapshot.stages[step].selected_attempt.as_deref()
                                    == Some(attempt_id)
                                {
                                    Ok(())
                                } else {
                                    workflow::project_selected_stage(&self.root, step)
                                }
                            } else {
                                Ok(())
                            };
                        if let Err(err) = projected.and_then(|()| {
                            workflow::project_control_state(
                                &self.root,
                                &s.snapshot,
                                &mut candidate.snapshot,
                            )
                        }) {
                            let message = format!("{err:#}");
                            if let Some(receipt) =
                                s.snapshot.queued.iter_mut().find(|r| r.request_id == id)
                            {
                                receipt.state = "rejected".into();
                                receipt.error = Some(message.clone());
                            }
                            emit(s, "control_rejected", None, None, Some(&message));
                            continue;
                        }
                        *s = candidate;
                    }
                    Err(err) => {
                        let message = format!("{err:#}");
                        if let Some(receipt) =
                            s.snapshot.queued.iter_mut().find(|r| r.request_id == id)
                        {
                            receipt.state = "rejected".into();
                            receipt.error = Some(message.clone());
                        }
                        emit(s, "control_rejected", None, None, Some(&message));
                        continue;
                    }
                }
                if let Some(receipt) = s.snapshot.queued.iter_mut().find(|r| r.request_id == id) {
                    receipt.state = "applied".into();
                }
                emit(s, "control_applied", None, None, Some(&id));
            }
            Ok(())
        })
    }
    pub fn reconcile(&self, legacy: &ProjectStatus) -> Result<()> {
        self.transact(|s| {
            for (step, stage) in &legacy.stages {
                if matches!(stage.status, State::Stale | State::NotStarted)
                    && let Some(id) = s
                        .snapshot
                        .stages
                        .get(step)
                        .and_then(|view| view.selected_attempt.clone())
                    && let Some(artifact) = s
                        .snapshot
                        .attempts
                        .get_mut(&id)
                        .and_then(|attempt| attempt.artifact.as_mut())
                    && artifact.path == self.root
                {
                    let archived = self
                        .root
                        .join("attempts")
                        .join(step.replace(':', "-"))
                        .join(stage.attempts.to_string());
                    if archived.is_dir() {
                        artifact.path = archived;
                    }
                }
                if stage.status == State::Ready
                    && stage.output_sha256.is_some()
                    && let Some(id) = s
                        .snapshot
                        .stages
                        .get(step)
                        .and_then(|view| view.selected_attempt.clone())
                    && let Some(attempt) = s.snapshot.attempts.get_mut(&id)
                    && attempt.artifact.is_none()
                    && let Some(hash) = &stage.output_sha256
                {
                    attempt.artifact = Some(freeze_asr(
                        &self.root,
                        step,
                        &id,
                        &stage.fingerprint,
                        hash,
                        None,
                    )?);
                    emit(s, "artifact_recovered", Some(step), Some(&id), None);
                }
                if stage.status == State::Ready
                    && stage.output_sha256.is_some()
                    && s.snapshot.stages.get(step).is_some_and(|view| {
                        view.selected_attempt.is_none() && view.active_attempt.is_none()
                    })
                {
                    let deps = dependencies(s, step)?;
                    let id = new_attempt(
                        s,
                        step,
                        deps,
                        Vec::new(),
                        RetryParameters::default(),
                        State::Ready,
                        false,
                    );
                    s.snapshot.attempts.get_mut(&id).unwrap().artifact = Some(freeze_asr(
                        &self.root,
                        step,
                        &id,
                        &stage.fingerprint,
                        stage.output_sha256.as_deref().unwrap(),
                        None,
                    )?);
                    s.snapshot.stages.get_mut(step).unwrap().selected_attempt = Some(id.clone());
                    emit(s, "cached_attempt_imported", Some(step), Some(&id), None);
                }
                let (status_changed, detail_changed) = {
                    let Some(view) = s.snapshot.stages.get_mut(step) else {
                        continue;
                    };
                    if s.snapshot.skipped.contains(step) {
                        let detail = stage.detail.clone().or_else(|| stage.warning.clone());
                        if view.detail != detail {
                            view.detail = detail;
                            emit(s, "stage_detail_reconciled", Some(step), None, None);
                        }
                        continue;
                    }
                    let mut status_changed = false;
                    let mut detail_changed = false;
                    if view.status != stage.status && view.active_attempt.is_none() {
                        view.status = stage.status;
                        if matches!(stage.status, State::Stale | State::NotStarted) {
                            view.selected_attempt = None;
                        }
                        status_changed = true;
                    }
                    if view.active_attempt.is_none() {
                        let detail = stage.detail.clone().or_else(|| stage.warning.clone());
                        if view.detail != detail {
                            view.detail = detail;
                            detail_changed = true;
                        }
                    }
                    (status_changed, detail_changed)
                };
                if status_changed {
                    emit(s, "stage_reconciled", Some(step), None, None);
                }
                if detail_changed {
                    emit(s, "stage_detail_reconciled", Some(step), None, None);
                }
            }
            Ok(())
        })
    }
}

fn dependencies(s: &Store, step: &str) -> Result<Vec<String>> {
    let roles = s
        .snapshot
        .stages
        .keys()
        .filter(|name| s.snapshot.mode_steps.contains(*name) && !s.snapshot.skipped.contains(*name))
        .filter_map(|name| name.strip_prefix("asr:").map(str::to_owned))
        .collect::<Vec<_>>();
    let mut selected = Vec::new();
    let alignment =
        s.snapshot.stages.contains_key("alignment") && !s.snapshot.skipped.contains("alignment");
    for parent in workflow::parents_for_mode(step, &roles, alignment, s.snapshot.whole_file()) {
        if let Some(id) = &s
            .snapshot
            .stages
            .get(&parent)
            .context("missing dependency step")?
            .selected_attempt
        {
            selected.push(id.clone());
        }
    }
    Ok(selected)
}

fn new_attempt(
    s: &mut Store,
    step: &str,
    dependencies: Vec<String>,
    fragments: Vec<usize>,
    parameters: RetryParameters,
    status: State,
    auto_retry: bool,
) -> String {
    s.next_attempt += 1;
    let id = format!("a{}", s.next_attempt);
    s.snapshot.attempts.insert(
        id.clone(),
        Attempt {
            id: id.clone(),
            step: step.into(),
            kind: stage_kind(),
            dependencies,
            fragments,
            parameters,
            status,
            artifact: None,
            done: BTreeSet::new(),
            auto_retry,
            started_at_seconds: (status == State::Running).then(now_seconds),
            runtime_seconds: None,
        },
    );
    id
}

fn now_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before epoch")
        .as_secs()
}

fn charge_runtime(snapshot: &mut Snapshot, id: &str, measured: Option<u64>) -> Result<()> {
    let attempt = snapshot.attempts.get_mut(id).context("unknown attempt")?;
    let seconds = measured.or(attempt.runtime_seconds).unwrap_or_else(|| {
        attempt
            .started_at_seconds
            .map_or(0, |started| now_seconds().saturating_sub(started))
    });
    let prior = attempt.runtime_seconds.unwrap_or(0);
    if attempt.auto_retry {
        snapshot.auto_runtime_seconds = snapshot
            .auto_runtime_seconds
            .saturating_add(seconds.saturating_sub(prior));
    }
    attempt.runtime_seconds = Some(seconds.max(prior));
    Ok(())
}

fn now_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before epoch")
        .as_nanos()
}

fn hash_directory(directory: &Path) -> Result<Option<String>> {
    ensure!(
        !fs::symlink_metadata(directory)?.file_type().is_symlink(),
        "artifact directory must not be a symlink"
    );
    let mut files = Vec::new();
    let mut stack = vec![directory.to_path_buf()];
    while let Some(path) = stack.pop() {
        for entry in fs::read_dir(path)? {
            let path = entry?.path();
            let metadata = fs::symlink_metadata(&path)?;
            ensure!(
                !metadata.file_type().is_symlink(),
                "artifact must not contain symlinks"
            );
            if metadata.is_dir() {
                stack.push(path);
            } else {
                ensure!(metadata.is_file(), "artifact must be a regular file");
                files.push(path);
            }
        }
    }
    if files.is_empty() {
        return Ok(None);
    }
    files.sort();
    let mut hash = sha2::Sha256::new();
    for file in files {
        hash.update(file.strip_prefix(directory)?.to_string_lossy().as_bytes());
        hash.update(crate::core::hash_file(&file)?.as_bytes());
    }
    Ok(Some(hex::encode(hash.finalize())))
}

fn copy_asr_file(source: &Path, destination: &Path) -> Result<()> {
    let metadata = fs::symlink_metadata(source)?;
    ensure!(
        metadata.is_file() && !metadata.file_type().is_symlink(),
        "ASR artifact must be a regular file"
    );
    if let Ok(metadata) = fs::symlink_metadata(destination) {
        ensure!(
            metadata.is_file() && !metadata.file_type().is_symlink(),
            "unsafe ASR artifact destination"
        );
    }
    fs::copy(source, destination)?;
    fs::set_permissions(destination, fs::Permissions::from_mode(0o600))?;
    Ok(())
}

const ASR_VERSION_MANIFEST: &str = ".asr-version.json";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct AsrFragment {
    hypothesis_sha256: String,
    alignment_sha256: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AsrVersion {
    schema_version: u32,
    attempt_id: String,
    step: String,
    fingerprint: String,
    base_attempt: Option<String>,
    fragments: BTreeMap<usize, AsrFragment>,
}

#[derive(Debug, Clone)]
struct AsrSource {
    hypothesis: PathBuf,
    alignment: Option<PathBuf>,
    binding: AsrFragment,
}

fn safe_asr_path(root: &Path, path: &Path) -> Result<()> {
    let relative = path
        .strip_prefix(root)
        .context("ASR artifact is outside project")?;
    let mut current = root.to_path_buf();
    for component in relative.components() {
        ensure!(
            matches!(component, std::path::Component::Normal(_)),
            "invalid ASR artifact path"
        );
        current.push(component);
        ensure!(
            !fs::symlink_metadata(&current)?.file_type().is_symlink(),
            "ASR artifact must not contain symlinks"
        );
    }
    Ok(())
}

fn create_asr_directory(root: &Path, path: &Path) -> Result<()> {
    let relative = path
        .strip_prefix(root)
        .context("ASR directory is outside project")?;
    let mut current = root.to_path_buf();
    for component in relative.components() {
        ensure!(
            matches!(component, std::path::Component::Normal(_)),
            "invalid ASR directory path"
        );
        current.push(component);
        match fs::symlink_metadata(&current) {
            Ok(metadata) => ensure!(
                metadata.is_dir() && !metadata.file_type().is_symlink(),
                "ASR directory must not be a symlink"
            ),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                fs::DirBuilder::new().mode(0o700).create(&current)?
            }
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

fn asr_indices(folder: &Path) -> Result<Vec<usize>> {
    let mut indices = Vec::new();
    for entry in fs::read_dir(folder)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(stem) = name.strip_suffix(".json") else {
            continue;
        };
        if let Ok(index) = stem.parse::<usize>()
            && name == format!("{index:05}.json")
        {
            indices.push(index);
        }
    }
    indices.sort_unstable();
    Ok(indices)
}

fn asr_fragment(root: &Path, folder: &Path, index: usize) -> Result<AsrSource> {
    let hypothesis = folder.join(format!("{index:05}.json"));
    safe_asr_path(root, &hypothesis)?;
    ensure!(hypothesis.is_file(), "missing ASR fragment {index}");
    let companion = folder.join(format!("{index:05}.json.alignment.json"));
    let alignment = match fs::symlink_metadata(&companion) {
        Ok(_) => {
            safe_asr_path(root, &companion)?;
            ensure!(companion.is_file(), "ASR companion must be a regular file");
            Some(companion)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(error.into()),
    };
    let binding = AsrFragment {
        hypothesis_sha256: crate::core::hash_file(&hypothesis)?,
        alignment_sha256: alignment
            .as_deref()
            .map(crate::core::hash_file)
            .transpose()?,
    };
    Ok(AsrSource {
        hypothesis,
        alignment,
        binding,
    })
}

fn validate_tdt_text(source: &AsrSource) -> Result<()> {
    let Some(companion) = &source.alignment else {
        return Ok(());
    };
    #[derive(Deserialize)]
    struct HypothesisText {
        text: String,
    }
    #[derive(Deserialize)]
    struct TdtTextHash {
        source_text_sha256: String,
    }
    let hypothesis: HypothesisText =
        serde_json::from_reader(std::io::BufReader::new(File::open(&source.hypothesis)?))?;
    let metadata: TdtTextHash =
        serde_json::from_reader(std::io::BufReader::new(File::open(companion)?))
            .context("ASR companion has no valid declared text hash")?;
    ensure!(
        metadata.source_text_sha256
            == hex::encode(sha2::Sha256::digest(hypothesis.text.as_bytes())),
        "ASR companion belongs to different hypothesis text"
    );
    Ok(())
}

fn save_asr_version(folder: &Path, version: &AsrVersion) -> Result<String> {
    let manifest = folder.join(ASR_VERSION_MANIFEST);
    let bytes = serde_json::to_vec(version)?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&manifest)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    Ok(hex::encode(sha2::Sha256::digest(&bytes)))
}

fn freeze_asr(
    root: &Path,
    step: &str,
    id: &str,
    fingerprint: &str,
    fallback_hash: &str,
    scope: Option<&BTreeSet<usize>>,
) -> Result<Artifact> {
    let Some(role) = step.strip_prefix("asr:") else {
        return Ok(Artifact {
            path: root.into(),
            sha256: fallback_hash.into(),
            fingerprint: fingerprint.into(),
            base_attempt: None,
        });
    };
    crate::config::validate_asr_roles(&[role.into()])?;
    let source = root.join(role);
    if !source.exists() {
        // Legacy metadata without files remains readable, but cannot supply checked input.
        return Ok(Artifact {
            path: root.into(),
            sha256: fallback_hash.into(),
            fingerprint: fingerprint.into(),
            base_attempt: None,
        });
    }
    safe_asr_path(root, &source)?;
    let destination = directory(root).join("artifacts").join(id);
    let indices = scope.map_or_else(
        || asr_indices(&source),
        |scope| Ok(scope.iter().copied().collect()),
    )?;
    if destination.exists() {
        safe_asr_path(root, &destination)?;
        let manifest = destination.join(ASR_VERSION_MANIFEST);
        safe_asr_path(root, &manifest)?;
        let bytes = fs::read(&manifest)?;
        let version: AsrVersion = serde_json::from_slice(&bytes)?;
        ensure!(
            version.schema_version == VERSION
                && version.attempt_id == id
                && version.step == step
                && version.fingerprint == fingerprint
                && version.base_attempt.is_none()
                && version
                    .fragments
                    .keys()
                    .copied()
                    .eq(indices.iter().copied()),
            "saved ASR snapshot metadata does not match stage"
        );
        let mut sources = BTreeMap::new();
        for index in &indices {
            let input = asr_fragment(root, &source, *index)?;
            ensure!(
                version.fragments[index] == input.binding,
                "saved ASR snapshot differs from stage"
            );
            sources.insert(*index, input);
        }
        validate_asr_folder(root, &destination.join(role), &sources)?;
        return Ok(Artifact {
            path: destination,
            sha256: hex::encode(sha2::Sha256::digest(&bytes)),
            fingerprint: fingerprint.into(),
            base_attempt: None,
        });
    }
    let temporary = directory(root)
        .join("artifacts")
        .join(format!("{id}-{}", now_nanos()));
    create_asr_directory(root, &temporary.join(role))?;
    let result = (|| -> Result<Artifact> {
        let mut fragments = BTreeMap::new();
        for index in indices {
            let input = asr_fragment(root, &source, index)?;
            validate_tdt_text(&input)?;
            copy_asr_fragment(&input, &temporary.join(role), index)?;
            let frozen = asr_fragment(root, &temporary.join(role), index)?.binding;
            ensure!(
                frozen == input.binding,
                "ASR fragment changed while freezing"
            );
            fragments.insert(index, frozen);
        }
        ensure!(!fragments.is_empty(), "empty ASR version");
        let sha256 = save_asr_version(
            &temporary,
            &AsrVersion {
                schema_version: VERSION,
                attempt_id: id.into(),
                step: step.into(),
                fingerprint: fingerprint.into(),
                base_attempt: None,
                fragments,
            },
        )?;
        fs::rename(&temporary, &destination)?;
        Ok(Artifact {
            path: destination.clone(),
            sha256,
            fingerprint: fingerprint.into(),
            base_attempt: None,
        })
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&temporary);
    }
    result
}

fn capture_partial_asr(root: &Path, snapshot: &mut Snapshot, id: &str) -> Result<()> {
    let attempt = snapshot.attempts.get_mut(id).context("unknown attempt")?;
    if !attempt.step.starts_with("asr:")
        || !matches!(attempt.kind.as_str(), "stage" | "restart")
        || attempt.done.is_empty()
        || attempt.artifact.is_some()
    {
        return Ok(());
    }
    let legacy = workflow::status(root)?;
    let fingerprint = &legacy
        .stages
        .get(&attempt.step)
        .context("missing ASR stage")?
        .fingerprint;
    let artifact = freeze_asr(
        root,
        &attempt.step,
        id,
        fingerprint,
        "",
        Some(&attempt.done),
    )?;
    ensure!(
        artifact.path != root,
        "saved ASR units have no artifact directory"
    );
    attempt.artifact = Some(artifact);
    Ok(())
}

fn asr_version(root: &Path, attempt: &Attempt) -> Result<AsrVersion> {
    let artifact = attempt
        .artifact
        .as_ref()
        .context("input attempt has no artifact")?;
    let role = attempt
        .step
        .strip_prefix("asr:")
        .context("input is not ASR")?;
    crate::config::validate_asr_roles(&[role.into()])?;
    ensure!(
        artifact.path.starts_with(directory(root).join("artifacts"))
            || artifact.path.starts_with(directory(root).join("retries"))
            || artifact.path.starts_with(root.join("attempts")),
        "ASR input has no immutable project artifact"
    );
    safe_asr_path(root, &artifact.path)?;
    let manifest = artifact.path.join(ASR_VERSION_MANIFEST);
    if fs::symlink_metadata(&manifest).is_ok() {
        safe_asr_path(root, &manifest)?;
        ensure!(
            manifest.is_file(),
            "ASR version metadata must be a regular file"
        );
        let bytes = fs::read(&manifest)?;
        ensure!(
            hex::encode(sha2::Sha256::digest(&bytes)) == artifact.sha256,
            "ASR version metadata changed"
        );
        let version: AsrVersion = serde_json::from_slice(&bytes)?;
        ensure!(
            version.schema_version == VERSION
                && version.attempt_id == attempt.id
                && version.step == attempt.step
                && version.fingerprint == artifact.fingerprint
                && version.base_attempt == artifact.base_attempt,
            "ASR version metadata does not match attempt"
        );
        if attempt.kind == "retry" {
            ensure!(
                version.fragments.keys().copied().collect::<BTreeSet<_>>()
                    == attempt.fragments.iter().copied().collect(),
                "retry version has different fragments"
            );
        }
        return Ok(version);
    }
    let folder = if attempt.kind == "retry" {
        artifact.path.clone()
    } else {
        artifact.path.join(role)
    };
    safe_asr_path(root, &folder)?;
    let indices = if attempt.kind == "retry" {
        attempt.fragments.clone()
    } else {
        asr_indices(&folder)?
    };
    let mut fragments = BTreeMap::new();
    let mut retry_hash = sha2::Sha256::new();
    if attempt.kind != "retry" {
        ensure!(
            hash_directory(&artifact.path)?.as_deref() == Some(artifact.sha256.as_str()),
            "ASR artifact content changed"
        );
    }
    for index in indices {
        let mut fragment = asr_fragment(root, &folder, index)?.binding;
        if attempt.kind == "retry" {
            retry_hash.update(index.to_le_bytes());
            retry_hash.update(fragment.hypothesis_sha256.as_bytes());
            // Old retry digests never bound TDT bytes. They must not inherit or publish them.
            fragment.alignment_sha256 = None;
        }
        fragments.insert(index, fragment);
    }
    if attempt.kind == "retry" {
        ensure!(
            hex::encode(retry_hash.finalize()) == artifact.sha256,
            "retry artifact content changed"
        );
    }
    Ok(AsrVersion {
        schema_version: VERSION,
        attempt_id: attempt.id.clone(),
        step: attempt.step.clone(),
        fingerprint: artifact.fingerprint.clone(),
        base_attempt: artifact.base_attempt.clone(),
        fragments,
    })
}

fn resolve_asr(
    root: &Path,
    snapshot: &Snapshot,
    id: &str,
    fragments: &[usize],
    include_alignment: bool,
    visiting: &mut BTreeSet<String>,
) -> Result<BTreeMap<usize, AsrSource>> {
    ensure!(visiting.insert(id.into()), "cyclic ASR base versions");
    let attempt = snapshot.attempts.get(id).context("missing input attempt")?;
    let role = attempt
        .step
        .strip_prefix("asr:")
        .context("input is not ASR")?;
    let version = asr_version(root, attempt)?;
    let artifact = attempt.artifact.as_ref().unwrap();
    let folder = if attempt.kind == "retry" {
        artifact.path.clone()
    } else {
        artifact.path.join(role)
    };
    let mut sources = BTreeMap::new();
    let mut inherited = Vec::new();
    for index in fragments {
        if let Some(binding) = version.fragments.get(index) {
            let hypothesis = folder.join(format!("{index:05}.json"));
            safe_asr_path(root, &hypothesis)?;
            ensure!(hypothesis.is_file(), "ASR fragment must be a regular file");
            ensure!(
                crate::core::hash_file(&hypothesis)? == binding.hypothesis_sha256,
                "ASR fragment {index} content changed"
            );
            let mut binding = binding.clone();
            if !include_alignment {
                binding.alignment_sha256 = None;
            }
            let companion = folder.join(format!("{index:05}.json.alignment.json"));
            let alignment = if let Some(hash) = &binding.alignment_sha256 {
                safe_asr_path(root, &companion)?;
                ensure!(companion.is_file(), "ASR companion must be a regular file");
                ensure!(
                    crate::core::hash_file(&companion)? == *hash,
                    "ASR companion {index} content changed"
                );
                Some(companion)
            } else {
                if include_alignment && artifact.path.join(ASR_VERSION_MANIFEST).exists() {
                    match fs::symlink_metadata(&companion) {
                        Ok(_) => anyhow::bail!("ASR companion {index} presence changed"),
                        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                        Err(error) => return Err(error.into()),
                    }
                }
                None
            };
            let source = AsrSource {
                hypothesis,
                alignment,
                binding,
            };
            if include_alignment && !artifact.path.join(ASR_VERSION_MANIFEST).exists() {
                validate_tdt_text(&source)?;
            }
            sources.insert(*index, source);
        } else {
            ensure!(
                attempt.kind == "retry",
                "ASR version has no fragment {index}"
            );
            inherited.push(*index);
        }
    }
    if !inherited.is_empty() {
        let base = version
            .base_attempt
            .as_deref()
            .context("retry input has no full base artifact")?;
        ensure!(
            snapshot
                .attempts
                .get(base)
                .is_some_and(|base| base.step == attempt.step),
            "retry base belongs to another ASR role"
        );
        sources.extend(resolve_asr(
            root,
            snapshot,
            base,
            &inherited,
            include_alignment,
            visiting,
        )?);
    }
    visiting.remove(id);
    Ok(sources)
}

fn copy_asr_fragment(source: &AsrSource, target: &Path, index: usize) -> Result<()> {
    copy_asr_file(&source.hypothesis, &target.join(format!("{index:05}.json")))?;
    if let Some(companion) = &source.alignment {
        copy_asr_file(
            companion,
            &target.join(format!("{index:05}.json.alignment.json")),
        )?;
    }
    Ok(())
}

fn validate_asr_folder(
    root: &Path,
    target: &Path,
    sources: &BTreeMap<usize, AsrSource>,
) -> Result<()> {
    safe_asr_path(root, target)?;
    let expected = sources
        .iter()
        .flat_map(|(index, source)| {
            let mut names = vec![format!("{index:05}.json")];
            if source.alignment.is_some() {
                names.push(format!("{index:05}.json.alignment.json"));
            }
            names
        })
        .collect::<BTreeSet<_>>();
    let actual = fs::read_dir(target)?
        .map(|entry| Ok(entry?.file_name().to_string_lossy().into_owned()))
        .collect::<Result<BTreeSet<_>>>()?;
    ensure!(
        actual == expected,
        "ASR input contains undeclared or missing files"
    );
    for (index, source) in sources {
        ensure!(
            asr_fragment(root, target, *index)?.binding == source.binding,
            "ASR materialized fragment {index} content changed"
        );
    }
    Ok(())
}

fn materialize_asr(root: &Path, sources: &BTreeMap<usize, AsrSource>, target: &Path) -> Result<()> {
    create_asr_directory(root, target)?;
    for (index, source) in sources {
        copy_asr_fragment(source, target, *index)?;
    }
    validate_asr_folder(root, target, sources)
}

fn check_inputs(
    root: &Path,
    snapshot: &Snapshot,
    attempt: &Attempt,
) -> Result<BTreeMap<String, PathBuf>> {
    let mut versions = BTreeMap::new();
    let mut pending = attempt.dependencies.clone();
    let mut seen = BTreeSet::new();
    while let Some(id) = pending.pop() {
        if !seen.insert(id.clone()) {
            continue;
        }
        let input = snapshot
            .attempts
            .get(&id)
            .context("missing check dependency")?;
        if let Some(role) = input.step.strip_prefix("asr:") {
            ensure!(
                !versions.contains_key(role),
                "ambiguous ASR versions in check dependencies"
            );
            versions.insert(role.to_owned(), id);
        } else {
            pending.extend(input.dependencies.iter().cloned());
        }
    }
    ensure!(
        !versions.is_empty(),
        "check requires at least one concrete ASR artifact"
    );
    ensure!(
        !attempt.fragments.is_empty(),
        "check requires declared fragments"
    );
    let mut inputs = BTreeMap::new();
    let mut resolved = BTreeMap::new();
    for (role, id) in &versions {
        let sources = resolve_asr(
            root,
            snapshot,
            id,
            &attempt.fragments,
            false,
            &mut BTreeSet::new(),
        )?;
        let folder = sources
            .values()
            .next()
            .context("check has no resolved fragments")?
            .hypothesis
            .parent()
            .context("ASR fragment has no directory")?;
        // Quality only reads the declared scope. Reuse a single immutable source folder;
        // a JSON-only view is necessary only when a retry overlays multiple folders.
        if sources
            .values()
            .all(|source| source.hypothesis.parent() == Some(folder))
        {
            inputs.insert(role.clone(), folder.to_path_buf());
        } else {
            resolved.insert(role.clone(), sources);
        }
    }
    if resolved.is_empty() {
        return Ok(inputs);
    }
    let bindings = resolved
        .iter()
        .map(|(role, sources)| {
            (
                role,
                sources
                    .iter()
                    .map(|(index, source)| (*index, &source.binding))
                    .collect::<BTreeMap<_, _>>(),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let key = hex::encode(sha2::Sha256::digest(serde_json::to_vec(&(
        &versions,
        &attempt.fragments,
        bindings,
    ))?));
    let destination = directory(root)
        .join("check-inputs")
        .join(&attempt.id)
        .join(key);
    if destination.exists() {
        safe_asr_path(root, &destination)?;
        let roles = fs::read_dir(&destination)?
            .map(|entry| Ok(entry?.file_name().to_string_lossy().into_owned()))
            .collect::<Result<BTreeSet<_>>>()?;
        ensure!(
            roles == resolved.keys().cloned().collect(),
            "check input contains undeclared roles"
        );
        for (role, sources) in &resolved {
            validate_asr_folder(root, &destination.join(role), sources)?;
        }
    } else {
        let temporary = destination.with_extension(format!("{}-partial", now_nanos()));
        let result = (|| -> Result<()> {
            for (role, sources) in &resolved {
                materialize_asr(root, sources, &temporary.join(role))?;
            }
            fs::rename(&temporary, &destination)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_dir_all(&temporary);
        }
        result?;
    }
    for role in resolved.keys() {
        inputs.insert(role.clone(), destination.join(role));
    }
    Ok(inputs)
}

fn retry_output_path(root: &Path, id: &str) -> Result<PathBuf> {
    ensure!(
        !id.is_empty()
            && id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-'),
        "invalid attempt ID"
    );
    let base = directory(root).join("retries");
    match fs::symlink_metadata(&base) {
        Ok(metadata) => ensure!(
            !metadata.file_type().is_symlink(),
            "retry directory must not be a symlink"
        ),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(err.into()),
    }
    let output = base.join(id);
    match fs::symlink_metadata(&output) {
        Ok(metadata) => ensure!(
            !metadata.file_type().is_symlink(),
            "retry output must not be a symlink"
        ),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(err.into()),
    }
    Ok(output)
}

fn affected(s: &Store, step: &str) -> Result<Vec<String>> {
    let roles = s
        .snapshot
        .stages
        .keys()
        .filter_map(|name| name.strip_prefix("asr:").map(str::to_owned))
        .collect::<Vec<_>>();
    workflow::ensure_supported_step(step, s.snapshot.whole_file())?;
    ensure!(s.snapshot.stages.contains_key(step), "unknown step {step}");
    if step.starts_with("check:") {
        return Ok(vec![step.into()]);
    }
    let alignment =
        s.snapshot.stages.contains_key("alignment") && !s.snapshot.skipped.contains("alignment");
    Ok(
        workflow::descendants_for_mode(step, &roles, alignment, s.snapshot.whole_file())?
            .into_iter()
            .collect(),
    )
}

fn validate(s: &Store, request: &ControlRequest) -> Result<Preview> {
    ensure!(request.version == VERSION, "unsupported control version");
    let step = match &request.action {
        ControlAction::Retry { step, .. }
        | ControlAction::Skip { step }
        | ControlAction::Restore { step }
        | ControlAction::Invalidate { step }
        | ControlAction::AddCheck { step, .. } => Some(step.as_str()),
        ControlAction::CancelAttempt { attempt_id }
        | ControlAction::Select { attempt_id }
        | ControlAction::Dependencies { attempt_id, .. } => s
            .snapshot
            .attempts
            .get(attempt_id)
            .map(|attempt| attempt.step.as_str()),
    };
    if let Some(step) = step {
        workflow::ensure_supported_step(step, s.snapshot.whole_file())?;
    }
    ensure!(
        serde_json::to_vec(request)?.len() <= 65_536,
        "control request is too large"
    );
    ensure!(
        !request.request_id.is_empty()
            && request.request_id.len() <= 128
            && request
                .request_id
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_'),
        "invalid request ID"
    );
    ensure!(
        !request.reason.trim().is_empty(),
        "control reason is required"
    );
    ensure!(
        request
            .expected_revision
            .is_none_or(|rev| rev == s.snapshot.revision),
        "stale execution revision"
    );
    match &request.initiator {
        Initiator::Rule { rule } => ensure!(!rule.trim().is_empty(), "rule identity is required"),
        Initiator::Model {
            model,
            policy_version,
            confidence,
        } => {
            ensure!(
                !model.trim().is_empty() && !policy_version.trim().is_empty(),
                "model identity and policy version are required"
            );
            ensure!(
                confidence.is_none_or(|c| c.is_finite() && (0.0..=1.0).contains(&c)),
                "confidence is a probability from 0 to 1"
            );
        }
        Initiator::User => {}
    }
    if matches!(
        request.action,
        ControlAction::Skip { .. } | ControlAction::CancelAttempt { .. }
    ) {
        ensure!(
            request.confirmed && matches!(request.initiator, Initiator::User),
            "skip and cancellation require user confirmation"
        );
    }
    if matches!(request.action, ControlAction::Restore { .. }) {
        ensure!(
            matches!(request.initiator, Initiator::User),
            "only a user may restore a skipped step"
        );
    }
    let (steps, fragments, parameters) = match &request.action {
        ControlAction::Retry {
            step,
            fragments,
            parameters,
        } => {
            ensure!(
                step.starts_with("asr:"),
                "fragment retries are supported for ASR steps"
            );
            ensure!(
                !s.snapshot.skipped.contains(step),
                "step is skipped; restore it explicitly"
            );
            ensure!(
                parameters.threads.is_none_or(|n| n > 0)
                    && parameters
                        .max_in_flight
                        .is_none_or(|n| (1..=4).contains(&n)),
                "invalid retry parameters"
            );
            ensure!(!fragments.is_empty(), "retry requires assigned fragments");
            let unique = fragments.iter().copied().collect::<BTreeSet<_>>();
            ensure!(unique.len() == fragments.len(), "duplicate fragment IDs");
            let units = &s.snapshot.stages.get(step).context("unknown step")?.units;
            ensure!(
                fragments.iter().all(|index| units.contains(index)),
                "retry fragment outside assigned units"
            );
            let repeats = s
                .snapshot
                .attempts
                .values()
                .filter(|attempt| attempt.auto_retry)
                .count();
            if !matches!(request.initiator, Initiator::User) {
                ensure!(
                    repeats < s.snapshot.budget.max_auto_repeats as usize,
                    "automatic retry budget exhausted"
                );
                ensure!(
                    s.snapshot.auto_runtime_seconds < s.snapshot.budget.max_auto_runtime_seconds,
                    "automatic retry runtime budget exhausted"
                );
            }
            (
                affected(s, step)?,
                fragments.clone(),
                Some(parameters.clone()),
            )
        }
        ControlAction::Skip { step }
        | ControlAction::Restore { step }
        | ControlAction::Invalidate { step } => (affected(s, step)?, Vec::new(), None),
        ControlAction::CancelAttempt { attempt_id } | ControlAction::Select { attempt_id } => {
            let attempt = s
                .snapshot
                .attempts
                .get(attempt_id)
                .context("unknown attempt")?;
            if matches!(request.action, ControlAction::Select { .. }) {
                ensure!(
                    !s.snapshot.skipped.contains(&attempt.step),
                    "step is skipped; restore it explicitly"
                );
                ensure!(
                    attempt.status == State::Ready && attempt.artifact.is_some(),
                    "only a completed attempt with artifact can be selected"
                );
            } else {
                ensure!(
                    attempt.status == State::Running || attempt.status == State::NotStarted,
                    "attempt cannot be cancelled"
                );
            }
            (
                affected(s, &attempt.step)?,
                attempt.fragments.clone(),
                Some(attempt.parameters.clone()),
            )
        }
        ControlAction::AddCheck {
            step,
            dependencies,
            fragments,
        } => {
            ensure!(s.snapshot.stages.contains_key(step), "unknown step");
            ensure!(
                step.starts_with("asr:") || step == "review-flags",
                "checks must target ASR or review-flags"
            );
            ensure!(
                !s.snapshot
                    .skipped
                    .contains(&format!("check:{}", step.replace(':', "-"))),
                "quality check stage is skipped; restore it explicitly"
            );
            ensure!(
                !s.snapshot.skipped.contains(step),
                "step is skipped; restore it explicitly"
            );
            ensure!(
                dependencies
                    .iter()
                    .all(|id| s.snapshot.attempts.contains_key(id)),
                "unknown dependency attempt"
            );
            ensure!(
                dependencies.iter().collect::<BTreeSet<_>>().len() == dependencies.len(),
                "duplicate dependency attempt"
            );
            let units = &s.snapshot.stages[step].units;
            ensure!(
                fragments.iter().collect::<BTreeSet<_>>().len() == fragments.len(),
                "duplicate check fragment"
            );
            ensure!(
                fragments.iter().all(|index| units.contains(index)),
                "unknown check fragment"
            );
            ensure!(
                !dependencies.is_empty(),
                "check requires concrete input attempts"
            );
            if !matches!(request.initiator, Initiator::User) {
                ensure!(
                    s.snapshot
                        .attempts
                        .values()
                        .filter(|attempt| attempt.auto_retry)
                        .count()
                        < s.snapshot.budget.max_auto_repeats as usize,
                    "automatic retry budget exhausted"
                );
                ensure!(
                    s.snapshot.auto_runtime_seconds < s.snapshot.budget.max_auto_runtime_seconds,
                    "automatic retry runtime budget exhausted"
                );
            }
            (vec![step.clone()], fragments.clone(), None)
        }
        ControlAction::Dependencies {
            attempt_id,
            dependencies,
        } => {
            let attempt = s
                .snapshot
                .attempts
                .get(attempt_id)
                .context("unknown attempt")?;
            ensure!(
                attempt.status == State::NotStarted,
                "only a pending attempt's dependencies may change"
            );
            let number = attempt_id
                .strip_prefix('a')
                .context("invalid attempt ID")?
                .parse::<u64>()?;
            ensure!(
                dependencies.iter().collect::<BTreeSet<_>>().len() == dependencies.len(),
                "duplicate dependency attempt"
            );
            for parent in dependencies {
                ensure!(
                    s.snapshot.attempts.contains_key(parent),
                    "unknown dependency attempt"
                );
                workflow::ensure_supported_step(
                    &s.snapshot.attempts[parent].step,
                    s.snapshot.whole_file(),
                )?;
                let parent_number = parent
                    .strip_prefix('a')
                    .context("invalid dependency ID")?
                    .parse::<u64>()?;
                ensure!(
                    parent_number < number,
                    "dependency change would create a cycle"
                );
            }
            (vec![attempt.step.clone()], attempt.fragments.clone(), None)
        }
    };
    Ok(Preview {
        revision: s.snapshot.revision,
        affected_steps: steps,
        fragments,
        parameters,
    })
}

fn invalidate(s: &mut Store, step: &str, reason: &str, include_self: bool) -> Result<()> {
    for name in affected(s, step)? {
        if !include_self && name == step {
            continue;
        }
        let view = s.snapshot.stages.get_mut(&name).unwrap();
        if view.status == State::Ready || view.status == State::Running {
            view.status = State::Stale;
            view.detail = Some(if name == step {
                reason.into()
            } else {
                format!("dependency {step} changed: {reason}")
            });
            view.selected_attempt = None;
            if let Some(id) = &view.active_attempt {
                s.snapshot.attempts.get_mut(id).unwrap().status = State::Cancelled;
            }
            emit(s, "stage_invalidated", Some(&name), None, Some(reason));
        }
    }
    Ok(())
}

fn select(s: &mut Store, id: &str, root: &Path) -> Result<()> {
    let attempt = s.snapshot.attempts.get(id).context("unknown attempt")?;
    ensure!(
        attempt.status == State::Ready && attempt.artifact.is_some(),
        "attempt has no completed artifact"
    );
    ensure!(
        s.snapshot.stages[&attempt.step].active_attempt.is_none(),
        "cannot select while stage is running"
    );
    if s.snapshot.stages[&attempt.step].selected_attempt.as_deref() == Some(id) {
        return Ok(());
    }
    if attempt.step.starts_with("asr:") {
        let state: ProjectStatus = serde_json::from_slice(&fs::read(workflow::state_path(root))?)?;
        ensure!(
            attempt.artifact.as_ref().unwrap().fingerprint
                == state.stages[&attempt.step].fingerprint,
            "attempt belongs to different model weights or parameters"
        );
        publish_asr(root, &s.snapshot, id)?;
    }
    if !attempt.step.starts_with("asr:")
        && let Some(artifact) = &attempt.artifact
        && artifact.path != root
    {
        ensure!(
            artifact.path.starts_with(root.join("attempts"))
                || artifact.path.starts_with(directory(root).join("artifacts")),
            "historical artifact path is outside the project archive"
        );
        let archive_base = if artifact.path.starts_with(root.join("attempts")) {
            root.join("attempts")
        } else {
            directory(root).join("artifacts")
        };
        ensure!(
            !fs::symlink_metadata(archive_base)?.file_type().is_symlink(),
            "historical archive must not be a symlink"
        );
        ensure!(
            !fs::symlink_metadata(&artifact.path)?
                .file_type()
                .is_symlink(),
            "historical artifact must not be a symlink"
        );
        let mut files = vec![artifact.path.clone()];
        let mut checked = false;
        while let Some(path) = files.pop() {
            for entry in fs::read_dir(path)? {
                let path = entry?.path();
                if path.file_name().is_some_and(|name| name == ".stage.json") {
                    continue;
                }
                ensure!(
                    !fs::symlink_metadata(&path)?.file_type().is_symlink(),
                    "historical artifact must not contain symlinks"
                );
                if path.is_dir() {
                    files.push(path);
                } else {
                    let selected = root.join(path.strip_prefix(&artifact.path)?);
                    ensure!(
                        selected.is_file()
                            && crate::core::hash_file(&selected)? == crate::core::hash_file(&path)?,
                        "historical attempt must be republished before selection"
                    );
                    checked = true;
                }
            }
        }
        ensure!(checked, "historical artifact has no files");
    }
    let step = attempt.step.clone();
    let view = s.snapshot.stages.get_mut(&step).unwrap();
    ensure!(
        view.active_attempt.is_none(),
        "cannot select while stage is running"
    );
    if view.selected_attempt.as_deref() == Some(id) {
        return Ok(());
    }
    view.selected_attempt = Some(id.into());
    view.status = State::Ready;
    view.detail = None;
    emit(s, "attempt_selected", Some(&step), Some(id), None);
    invalidate(s, &step, "selected artifact changed", false)
}

fn publish_asr(root: &Path, snapshot: &Snapshot, id: &str) -> Result<()> {
    let attempt = &snapshot.attempts[id];
    let role = attempt.step.strip_prefix("asr:").context("not ASR")?;
    let chunks = project_asr_intervals(root, snapshot)?;
    let fragments = (0..chunks.len()).collect::<Vec<_>>();
    let sources = resolve_asr(root, snapshot, id, &fragments, true, &mut BTreeSet::new())?;
    for (index, chunk) in chunks.iter().enumerate() {
        let hypothesis: crate::core::Hypothesis =
            serde_json::from_slice(&fs::read(&sources[&index].hypothesis)?)?;
        crate::core::validate_hypothesis(&hypothesis, chunk.end - chunk.start)?;
    }
    let candidate = directory(root)
        .join("selected")
        .join(format!("{id}-{}", now_nanos()))
        .join(role);
    materialize_asr(root, &sources, &candidate)?;
    let selected = root.join(role);
    let displaced = directory(root)
        .join("displaced")
        .join(format!("{id}-{}", now_nanos()))
        .join(role);
    let had_previous = selected.exists();
    if had_previous {
        fs::create_dir_all(displaced.parent().context("missing displaced parent")?)?;
        fs::rename(&selected, &displaced)?;
    }
    if let Err(error) = fs::rename(&candidate, &selected) {
        if had_previous {
            fs::rename(&displaced, &selected)
                .context("could not restore previous ASR publication")?;
        }
        return Err(error).context("could not publish selected ASR artifact");
    }
    Ok(())
}

fn apply(s: &mut Store, request: &ControlRequest, root: &Path) -> Result<()> {
    let mut latest = request.clone();
    latest.expected_revision = None;
    let preview = validate(s, &latest)?;
    let mut params = preview.parameters.clone();
    match &request.action {
        ControlAction::Retry {
            step,
            fragments,
            parameters,
        } => {
            let mut deps = dependencies(s, step)?;
            if let Some(base) = s.snapshot.stages[step].selected_attempt.as_ref().or(s
                .snapshot
                .stages[step]
                .active_attempt
                .as_ref())
            {
                deps.push(base.clone());
            }
            let id = new_attempt(
                s,
                step,
                deps,
                fragments.clone(),
                parameters.clone(),
                State::NotStarted,
                !matches!(request.initiator, Initiator::User),
            );
            s.snapshot.attempts.get_mut(&id).unwrap().kind = "retry".into();
            emit(
                s,
                "retry_planned",
                Some(step),
                Some(&id),
                Some(&request.reason),
            );
        }
        ControlAction::Skip { step } => {
            s.snapshot.skipped.insert(step.clone());
            let view = s.snapshot.stages.get_mut(step).unwrap();
            view.status = State::Skipped;
            view.detail = Some(request.reason.clone());
            if let Some(id) = &view.active_attempt {
                s.snapshot.attempts.get_mut(id).unwrap().status = State::Cancelled;
            }
            for attempt in s
                .snapshot
                .attempts
                .values_mut()
                .filter(|attempt| attempt.step == *step)
            {
                if attempt.status == State::NotStarted {
                    attempt.status = State::Skipped;
                } else if attempt.status == State::Running {
                    attempt.status = State::Cancelled;
                }
            }
            emit(s, "step_skipped", Some(step), None, Some(&request.reason));
            invalidate(s, step, &request.reason, false)?;
        }
        ControlAction::Restore { step } => {
            ensure!(s.snapshot.skipped.remove(step), "step was not skipped");
            let legacy: ProjectStatus =
                serde_json::from_slice(&fs::read(workflow::state_path(root))?)?;
            let has_cached = legacy
                .stages
                .get(step)
                .is_some_and(|stage| stage.output_sha256.is_some());
            let view = s.snapshot.stages.get_mut(step).unwrap();
            view.status =
                if view.selected_attempt.is_some() && (has_cached || step.starts_with("check:")) {
                    State::Ready
                } else {
                    State::NotStarted
                };
            if step.starts_with("check:") && view.selected_attempt.is_none() {
                let previous = s
                    .snapshot
                    .attempts
                    .values()
                    .filter(|attempt| attempt.step == *step)
                    .max_by_key(|attempt| {
                        attempt
                            .id
                            .strip_prefix('a')
                            .and_then(|id| id.parse::<u64>().ok())
                    })
                    .cloned()
                    .context("check has no previous attempt")?;
                let id = new_attempt(
                    s,
                    step,
                    previous.dependencies,
                    previous.fragments,
                    previous.parameters,
                    State::NotStarted,
                    false,
                );
                s.snapshot.attempts.get_mut(&id).unwrap().kind = "check".into();
                emit(
                    s,
                    "check_planned",
                    Some(step),
                    Some(&id),
                    Some("user restored quality check"),
                );
            }
            emit(s, "step_restored", Some(step), None, Some(&request.reason));
            invalidate(s, step, &request.reason, false)?;
        }
        ControlAction::CancelAttempt { attempt_id } => {
            let attempt = s.snapshot.attempts.get_mut(attempt_id).unwrap();
            attempt.status = State::Cancelled;
            let step = attempt.step.clone();
            let view = s.snapshot.stages.get_mut(&step).unwrap();
            if view.active_attempt.as_deref() == Some(attempt_id) {
                view.status = if view.selected_attempt.is_some() {
                    State::Ready
                } else {
                    State::Cancelled
                };
            }
            emit(
                s,
                "attempt_cancelled",
                Some(&step),
                Some(attempt_id),
                Some(&request.reason),
            );
        }
        ControlAction::AddCheck {
            step,
            dependencies,
            fragments,
        } => {
            let fragments = if fragments.is_empty() {
                s.snapshot.stages[step].units.clone()
            } else {
                fragments.clone()
            };
            ensure!(!fragments.is_empty(), "check requires known fragment units");
            let id = new_attempt(
                s,
                step,
                dependencies.clone(),
                fragments.clone(),
                RetryParameters::default(),
                State::NotStarted,
                !matches!(request.initiator, Initiator::User),
            );
            let check_step = format!("check:{}", step.replace(':', "-"));
            let attempt = s.snapshot.attempts.get_mut(&id).unwrap();
            attempt.kind = "check".into();
            attempt.step = check_step.clone();
            let mut stage = StageView::new(State::NotStarted);
            stage.units = fragments;
            stage.unit = "windows".into();
            s.snapshot.stages.entry(check_step.clone()).or_insert(stage);
            s.snapshot.mode_steps.insert(check_step.clone());
            emit(
                s,
                "check_planned",
                Some(&check_step),
                Some(&id),
                Some(&request.reason),
            );
        }
        ControlAction::Select { attempt_id } => select(s, attempt_id, root)?,
        ControlAction::Invalidate { step } => invalidate(s, step, &request.reason, true)?,
        ControlAction::Dependencies {
            attempt_id,
            dependencies,
        } => {
            s.snapshot
                .attempts
                .get_mut(attempt_id)
                .unwrap()
                .dependencies = dependencies.clone();
            emit(
                s,
                "dependencies_changed",
                None,
                Some(attempt_id),
                Some(&request.reason),
            );
        }
    }
    s.snapshot.decisions.push(Decision {
        request_id: request.request_id.clone(),
        initiator: request.initiator.clone(),
        reason: request.reason.clone(),
        evidence: request.evidence.clone(),
        action: request.action.clone(),
        affected_steps: preview.affected_steps,
        fragments: preview.fragments,
        parameters: params.take(),
    });
    emit(s, "decision_recorded", None, None, Some(&request.reason));
    s.events.last_mut().unwrap().payload["decision"] =
        serde_json::to_value(s.snapshot.decisions.last())?;
    Ok(())
}

#[cfg(test)]
/// Persist legacy journal normalization without changing the snapshot or cursor.
/// The execution lock is acquired independently of the caller's workflow lock.
pub(crate) fn compact_history(project: &Path) -> Result<()> {
    if !path(project).exists() {
        return Ok(());
    }
    private_directory(project)?;
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .mode(0o600)
        .open(directory(project).join("lock"))?;
    lock.lock_exclusive()?;
    compact_history_locked(project)
}

/// The caller must hold `.execution/lock` until its archive marker is durable.
pub(crate) fn compact_history_locked(project: &Path) -> Result<()> {
    if path(project).exists() {
        let mut store = load(project)?;
        let mut migrated = false;
        if store.journal.is_none() {
            migrate_journal(project, &mut store)?;
            migrated = true;
        }
        if let Some(journal) = store.journal.as_mut() {
            let damaged = !journal_tail_ok(project, journal)?;
            if damaged && repair_journal(project, journal)?.is_some() {
                migrated = true;
            }
        }
        if store.dirty || migrated {
            write(project, &store)?;
        }
    }
    Ok(())
}

pub fn snapshot(project: &Path) -> Result<Snapshot> {
    let mut snapshot = load(project)?.snapshot;
    read_current_graph(project, &mut snapshot)?;
    overlay_stage_telemetry(project, &mut snapshot);
    if snapshot
        .stages
        .get("review")
        .is_some_and(|stage| stage.status == State::Ready)
    {
        let state: ProjectStatus =
            serde_json::from_slice(&fs::read(workflow::state_path(project))?)?;
        let exports = state.export_paths(project)?;
        if let Some(coverage) = crate::conversation_review::saved_coverage(project, &exports.json)?
            && !coverage.complete()
        {
            let message = coverage.warning();
            let review = snapshot.stages.get_mut("review").unwrap();
            review.status = State::PendingExternal;
            review.done = coverage.covered.into_iter().collect();
            review.cached_units.retain(|id| review.done.contains(id));
            review.numeric_done = review.done.len() as u64;
            review.numeric_total = Some(coverage.total as u64);
            review.detail = Some(message.clone());
            for step in workflow::descendants_for_mode(
                "review",
                &state.asr_roles,
                state.alignment.is_some(),
                state.whole_file(),
            )? {
                if step != "review"
                    && let Some(stage) = snapshot.stages.get_mut(&step)
                    && stage.status == State::Ready
                {
                    stage.status = State::Blocked;
                    stage.detail = Some(message.clone());
                }
            }
        }
    }
    if let Some(metrics) = LIVE_OPERATIONS
        .lock()
        .expect("operation mutex poisoned")
        .get(project)
        && let Some(stage) = snapshot.stages.get_mut("alignment")
    {
        stage.operations = metrics.clone();
    }
    if let Some(operation) = LIVE_OPERATION
        .lock()
        .expect("operation mutex poisoned")
        .get(project)
        && let Some(stage) = snapshot.stages.get_mut("alignment")
        && stage.status == State::Running
    {
        stage.operation = Some(operation.clone());
    }
    Ok(snapshot)
}
pub fn events(project: &Path, after: u64, limit: usize) -> Result<Vec<Event>> {
    ensure!(
        (1..=1000).contains(&limit),
        "event page limit must be 1..=1000"
    );
    Ok(load(project)?
        .events
        .into_iter()
        .filter(|event| event.sequence > after)
        .take(limit)
        .collect())
}
pub fn preview(project: &Path, request: &ControlRequest) -> Result<Preview> {
    ensure!(
        !crate::project_storage::is_compacted(project)?,
        "project is a compacted archive; create a new project from the original audio to change controls"
    );
    let mut store = load_state(project)?;
    read_current_graph(project, &mut store.snapshot)?;
    validate(&store, request)
}
pub fn enqueue(project: &Path, request: &ControlRequest) -> Result<Receipt> {
    let handle = Handle {
        root: project.to_path_buf(),
        guard: Arc::new(Mutex::new(None)),
        review_clock: Arc::new(Mutex::new(BTreeMap::new())),
    };
    handle.transact(|s| {
        ensure!(
            !crate::project_storage::is_compacted(project)?,
            "project is a compacted archive; create a new project from the original audio to change controls"
        );
        if let Some(existing) = s.requests.get(&request.request_id) {
            ensure!(
                existing == request,
                "duplicate request ID with different control"
            );
            return Ok(s
                .snapshot
                .queued
                .iter()
                .find(|r| r.request_id == request.request_id)
                .context("missing receipt")?
                .clone());
        }
        read_current_graph(project, &mut s.snapshot)?;
        validate(s, request)?;
        s.requests
            .insert(request.request_id.clone(), request.clone());
        s.queue.push(request.request_id.clone());
        emit(s, "control_queued", None, None, Some(&request.request_id));
        let receipt = Receipt {
            request_id: request.request_id.clone(),
            revision: s.snapshot.revision,
            state: "queued".into(),
            error: None,
        };
        s.snapshot.queued.push(receipt.clone());
        Ok(receipt)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workflow::Stage;

    #[test]
    fn legacy_stage_view_without_detail_deserializes() {
        let mut value = serde_json::to_value(StageView::new(State::Ready)).unwrap();
        value.as_object_mut().unwrap().remove("detail");
        let restored: StageView = serde_json::from_value(value).unwrap();
        assert!(restored.detail.is_none());
        assert!(
            serde_json::to_value(restored)
                .unwrap()
                .get("detail")
                .is_none()
        );
    }

    #[test]
    fn operation_metrics_validate_inclusive_exclusive_and_legacy_schema() -> Result<()> {
        let mut value = serde_json::to_value(StageView::new(State::Ready))?;
        value.as_object_mut().unwrap().remove("operations");
        let stage: StageView = serde_json::from_value(value)?;
        assert!(stage.operations.is_empty());
        assert!(serde_json::to_value(stage)?.get("operations").is_none());
        let mut row = OperationMetrics {
            calls: 2,
            failed_calls: 1,
            inclusive_wall_seconds: 3.0,
            exclusive_wall_seconds: 1.0,
            inclusive_cpu_seconds: 6.0,
            exclusive_cpu_seconds: 2.0,
            audio_seconds: 30.0,
        };
        row.validate()?;
        row.exclusive_wall_seconds = 4.0;
        assert!(row.validate().is_err());
        row.exclusive_wall_seconds = 1.0;
        row.failed_calls = 3;
        assert!(row.validate().is_err());
        row.failed_calls = 0;
        row.inclusive_cpu_seconds = f64::NAN;
        assert!(row.validate().is_err());
        Ok(())
    }

    fn setup() -> (tempfile::TempDir, Handle) {
        let root = tempfile::tempdir().unwrap();
        let stages = [
            "audio",
            "chunks",
            "asr:primeline",
            "review-flags",
            "review",
            "export",
        ]
        .into_iter()
        .map(|step| {
            (
                step.into(),
                Stage {
                    status: State::Ready,
                    attempts: 1,
                    fingerprint: step.into(),
                    output_sha256: Some(step.into()),
                    warning: None,
                    detail: None,
                },
            )
        })
        .collect();
        let mut status = ProjectStatus {
            schema_version: 2,
            input: root.path().join("source.mp3"),
            input_sha256: "input".into(),
            export_stem: Some("source".into()),
            stages,
            asr_roles: vec!["primeline".into()],
            alignment: None,
            recording_language: None,
            processing: None,
        };
        fs::create_dir(root.path().join("primeline")).unwrap();
        for index in 0..5 {
            fs::write(
                root.path()
                    .join("primeline")
                    .join(format!("{index:05}.json")),
                br#"{"text":"old","language":"de","segments":[]}"#,
            )
            .unwrap();
        }
        fs::write(
            workflow::state_path(root.path()),
            serde_json::to_vec(&status).unwrap(),
        )
        .unwrap();
        let (hash, _) = workflow::completed_stage_artifact(root.path(), "asr:primeline").unwrap();
        status
            .stages
            .get_mut("asr:primeline")
            .unwrap()
            .output_sha256 = Some(hash);
        fs::write(
            workflow::state_path(root.path()),
            serde_json::to_vec(&status).unwrap(),
        )
        .unwrap();
        let handle = Handle::open(root.path(), &status).unwrap();
        let chunks = (0..5)
            .map(|index| crate::audio::Interval {
                start: index as f64,
                end: index as f64 + 1.0,
            })
            .collect::<Vec<_>>();
        fs::write(
            root.path().join("chunks.json"),
            serde_json::to_vec(&chunks).unwrap(),
        )
        .unwrap();
        (root, handle)
    }

    #[test]
    fn review_coverage_replaces_requested_progress_and_uses_bounded_restart() -> Result<()> {
        let (_root, handle) = setup();
        handle.set_units("review", &[0, 1, 2], "reviewed source IDs")?;
        handle.begin_stage("review")?;
        handle.units_done("review", &[0, 1, 2])?;
        handle.reconcile_review_coverage(&[1], true)?;
        let coverage_snapshot = handle.snapshot()?;
        let stage = &coverage_snapshot.stages["review"];
        assert_eq!(stage.done, BTreeSet::from([1]));
        assert_eq!(stage.numeric_done, 1);
        assert_eq!(stage.numeric_total, Some(3));
        assert!(handle.reconcile_review_coverage(&[99], true).is_err());
        handle.fail_stage(
            "review",
            State::PendingExternal,
            "incomplete source coverage",
        )?;
        assert!(
            handle
                .plan_restart(
                    "review",
                    &[0],
                    RetryParameters::default(),
                    "incomplete",
                    vec![]
                )
                .is_err()
        );
        let retry = handle.plan_restart(
            "review",
            &[0, 1, 2],
            RetryParameters::default(),
            "incomplete",
            vec![],
        )?;
        let snapshot = handle.snapshot()?;
        assert!(snapshot.attempts[&retry].auto_retry);
        assert_eq!(snapshot.attempts[&retry].kind, "restart");
        assert!(
            matches!(&snapshot.decisions.last().unwrap().initiator, Initiator::Rule { rule } if rule == "review-completeness")
        );
        assert_eq!(handle.begin_stage("review")?, retry);
        handle.reconcile_review_coverage(&[1], true)?;
        handle.fail_stage("review", State::PendingExternal, "still incomplete")?;
        handle.transact(|store| {
            store.snapshot.budget.max_auto_repeats = 1;
            Ok(())
        })?;
        assert!(
            handle
                .plan_restart(
                    "review",
                    &[0, 1, 2],
                    RetryParameters::default(),
                    "incomplete",
                    vec![]
                )
                .is_err()
        );
        assert_eq!(
            handle.snapshot()?.stages["review"].done,
            BTreeSet::from([1])
        );
        Ok(())
    }

    #[test]
    fn grouped_completion_preserves_unit_events_and_replay() {
        let (root, handle) = setup();
        handle
            .set_units("review-flags", &[0, 1, 2, 3], "scopes")
            .unwrap();
        let attempt = handle.begin_stage("review-flags").unwrap();
        let before = load(root.path()).unwrap().snapshot.revision;
        handle.units_done("review-flags", &[2, 0]).unwrap();
        handle.cached_units_done("review-flags", &[0, 3]).unwrap();
        let store = load(root.path()).unwrap();
        let view = &store.snapshot.stages["review-flags"];
        assert_eq!(view.done, BTreeSet::from([0, 2, 3]));
        assert_eq!(view.cached_units, BTreeSet::from([3]));
        assert_eq!(view.numeric_done, 3);
        assert_eq!(store.snapshot.attempts[&attempt].done, view.done);
        let journal = events(root.path(), before, 1000).unwrap();
        assert_eq!(journal.len(), 3);
        for (event, index, done, kind) in [
            (&journal[0], "2", 1, "unit_done"),
            (&journal[1], "0", 2, "unit_done"),
            (&journal[2], "3", 3, "cached_unit_done"),
        ] {
            assert_eq!(event.kind, kind);
            assert_eq!(event.message.as_deref(), Some(index));
            assert_eq!(event.payload["stage"]["numeric_done"], done);
        }

        let checkpoint = fs::read(path(root.path())).unwrap();
        handle.units_done("review-flags", &[2, 0, 3]).unwrap();
        handle.units_done("review-flags", &[]).unwrap();
        assert_eq!(fs::read(path(root.path())).unwrap(), checkpoint);
    }

    #[test]
    fn completed_units_keep_exact_snapshots_and_bounded_journal_payloads() -> Result<()> {
        let (root, handle) = setup();
        handle.set_units("asr:primeline", &[0, 1, 2, 3, 4], "windows")?;
        let units: Vec<_> = (0..2048).collect();
        handle.set_units("review-flags", &units, "scopes")?;
        let attempt = handle.begin_stage("review-flags")?;
        let before = handle.snapshot()?.revision;
        let cached: Vec<_> = units.iter().copied().step_by(2).collect();
        let fresh: Vec<_> = units.iter().copied().skip(1).step_by(2).collect();
        handle.cached_units_done("review-flags", &cached)?;
        handle.units_done("review-flags", &fresh)?;
        fs::write(root.path().join("review-flags.json"), b"[]")?;
        handle.finish_stage("review-flags")?;

        let saved = handle.snapshot()?;
        let stage = &saved.stages["review-flags"];
        assert_eq!(stage.units, units);
        assert_eq!(stage.done, units.iter().copied().collect());
        assert_eq!(stage.cached_units, cached.iter().copied().collect());
        assert_eq!(stage.selected_attempt.as_deref(), Some(attempt.as_str()));
        assert_eq!(saved.attempts[&attempt].fragments, units);
        assert_eq!(saved.attempts[&attempt].done, stage.done);
        let saved_json = serde_json::to_value(&saved)?;

        let store = load(root.path())?;
        let completions: Vec<_> = store
            .events
            .iter()
            .filter(|event| matches!(event.kind.as_str(), "unit_done" | "cached_unit_done"))
            .collect();
        assert_eq!(completions.len(), units.len());
        for event in &store.events {
            assert!(serde_json::to_vec(&event.payload)?.len() < 1500);
            for key in [
                "units",
                "done",
                "cached_units",
                "review_timing",
                "operations",
            ] {
                assert!(event.payload["stage"].get(key).is_none());
            }
            for key in ["fragments", "dependencies", "done"] {
                assert!(event.payload["attempt"].get(key).is_none());
            }
        }
        let first_size = serde_json::to_vec(&completions[0].payload)?.len();
        let last_size = serde_json::to_vec(&completions[units.len() - 1].payload)?.len();
        assert!(last_size.abs_diff(first_size) < 32);
        assert_eq!(
            completions.last().unwrap().payload["stage"]["done_count"],
            units.len()
        );
        let first_page = events(root.path(), before, 1000)?;
        assert_eq!(first_page.len(), 1000);
        let second_page = events(root.path(), first_page.last().unwrap().sequence, 1000)?;
        assert_eq!(second_page.len(), 1000);
        let last_page = events(root.path(), second_page.last().unwrap().sequence, 1000)?;
        assert_eq!(last_page.len(), 49);
        assert_eq!(last_page.last().unwrap().sequence, saved.revision);
        assert!(events(root.path(), saved.revision, 1000)?.is_empty());

        drop(handle);
        let restored = Handle::open(root.path(), &workflow::status(root.path())?)?;
        assert_eq!(serde_json::to_value(restored.snapshot()?)?, saved_json);
        let checkpoint = fs::read(path(root.path()))?;
        restored.units_done("review-flags", &units)?;
        assert_eq!(fs::read(path(root.path()))?, checkpoint);
        Ok(())
    }

    #[test]
    fn legacy_journal_normalizes_readonly_and_persists_on_revision_free_transaction() -> Result<()>
    {
        let (root, handle) = setup();
        handle.set_units("asr:primeline", &[0, 1, 2, 3, 4], "windows")?;
        let units: Vec<_> = (0..256).collect();
        handle.set_units("review-flags", &units, "scopes")?;
        handle.begin_stage("review-flags")?;
        handle.cached_units_done("review-flags", &units)?;
        fs::write(root.path().join("review-flags.json"), b"[]")?;
        handle.finish_stage("review-flags")?;
        let request = control(
            "retained-retry",
            ControlAction::Retry {
                step: "asr:primeline".into(),
                fragments: vec![2, 4],
                parameters: RetryParameters {
                    threads: Some(2),
                    max_in_flight: Some(1),
                },
            },
        );
        enqueue(root.path(), &request)?;
        handle.apply_controls()?;
        handle.transact(|store| {
            store.snapshot.metadata = serde_json::json!({"provider": "paid-review"});
            store.dirty = true;
            Ok(())
        })?;
        let mut legacy = load(root.path())?;
        for event in &mut legacy.events {
            let attempt = event
                .attempt_id
                .as_ref()
                .and_then(|id| legacy.snapshot.attempts.get(id));
            let stage = event
                .step
                .as_deref()
                .or_else(|| attempt.map(|attempt| attempt.step.as_str()))
                .and_then(|step| legacy.snapshot.stages.get(step));
            let payload = event.payload.as_object_mut().unwrap();
            payload.insert("stage".into(), serde_json::to_value(stage)?);
            payload.insert("attempt".into(), serde_json::to_value(attempt)?);
            payload.insert(
                "duration".into(),
                serde_json::json!(legacy.snapshot.duration),
            );
            payload.insert(
                "mode_steps".into(),
                serde_json::json!(legacy.snapshot.mode_steps),
            );
            payload.insert("skipped".into(), serde_json::json!(legacy.snapshot.skipped));
            payload.insert("budget".into(), serde_json::json!(legacy.snapshot.budget));
            payload.insert(
                "auto_runtime_seconds".into(),
                legacy.snapshot.auto_runtime_seconds.into(),
            );
            payload.insert("interrupted".into(), legacy.snapshot.interrupted.into());
            payload.insert("request_id".into(), "provider-reply-123".into());
            payload.insert(
                "metadata".into(),
                serde_json::json!({"paid_reply": "retained"}),
            );
        }
        let snapshot_before = serde_json::to_value(&legacy.snapshot)?;
        let requests_before = serde_json::to_value(&legacy.requests)?;
        let queue_before = legacy.queue.clone();
        let next_attempt_before = legacy.next_attempt;
        let revision_before = legacy.snapshot.revision;
        let receipt_before = serde_json::to_value(&legacy.snapshot.queued[0])?;
        // The fixture is a genuine pre-journal document: inline events only.
        legacy.journal = None;
        let legacy_bytes = serde_json::to_vec(&legacy)?;
        fs::write(path(root.path()), &legacy_bytes)?;
        let _ = fs::remove_file(journal_path(root.path()));

        let readonly = events(root.path(), 0, 1000)?;
        assert_eq!(readonly.len(), legacy.events.len());
        assert_eq!(fs::read(path(root.path()))?, legacy_bytes);
        assert_eq!(
            serde_json::to_value(snapshot(root.path())?)?,
            snapshot_before
        );
        for (old, normalized) in legacy.events.iter().zip(&readonly) {
            assert_eq!(normalized.version, old.version);
            assert_eq!(normalized.sequence, old.sequence);
            assert_eq!(normalized.kind, old.kind);
            assert_eq!(normalized.step, old.step);
            assert_eq!(normalized.attempt_id, old.attempt_id);
            assert_eq!(normalized.message, old.message);
            for key in ["decision", "request_id", "metadata"] {
                assert_eq!(normalized.payload[key], old.payload[key]);
            }
            assert!(serde_json::to_vec(&normalized.payload)?.len() < 1800);
        }
        assert!(load(root.path())?.dirty);
        let (receipt, io) = measure_io(root.path(), || enqueue(root.path(), &request));
        assert_eq!(serde_json::to_value(receipt?)?, receipt_before);
        assert_eq!(io.writes, 1);
        assert!(fs::metadata(path(root.path()))?.len() * 4 < legacy_bytes.len() as u64);
        let persisted = load(root.path())?;
        assert!(!persisted.dirty);
        assert_eq!(persisted.snapshot.revision, revision_before);
        assert_eq!(serde_json::to_value(&persisted.snapshot)?, snapshot_before);
        assert_eq!(serde_json::to_value(&persisted.requests)?, requests_before);
        assert_eq!(persisted.queue, queue_before);
        assert_eq!(persisted.next_attempt, next_attempt_before);
        assert_eq!(
            serde_json::to_value(&persisted.events)?,
            serde_json::to_value(&readonly)?
        );

        fs::write(path(root.path()), &legacy_bytes)?;
        let (result, io) = measure_io(root.path(), || {
            compact_history(root.path())?;
            compact_history(root.path())
        });
        result?;
        assert_eq!(io.writes, 1);
        assert_eq!(
            serde_json::to_value(snapshot(root.path())?)?,
            snapshot_before
        );
        assert_eq!(
            serde_json::to_value(events(root.path(), 0, 1000)?)?,
            serde_json::to_value(readonly)?
        );
        Ok(())
    }

    #[test]
    fn review_event_keeps_only_pertinent_request_metrics() -> Result<()> {
        let (root, handle) = setup();
        handle.begin_stage("review")?;
        let plans: Vec<_> = (0..256)
            .map(|index| ReviewRequestPlan {
                id: format!("r{index}"),
                fragments: (0..128).collect(),
                input_bytes: 4096,
            })
            .collect();
        handle.plan_review_requests(plans, "paid-provider".into())?;
        handle.begin_review_request("r255")?;
        handle.record_review_request_duration("r255", 12.5)?;
        handle.end_review_request("r255", true)?;
        let store = load(root.path())?;
        let event = store
            .events
            .iter()
            .find(|event| event.kind == "review_request_finished")
            .unwrap();
        assert_eq!(event.message.as_deref(), Some("r255"));
        assert_eq!(event.payload["review_request"]["fragment_count"], 128);
        assert_eq!(event.payload["review_request"]["elapsed_seconds"], 12.5);
        assert_eq!(event.payload["review_request"]["succeeded"], true);
        assert!(serde_json::to_vec(&event.payload)?.len() < 1000);
        let timing = store.snapshot.stages["review"]
            .review_timing
            .as_ref()
            .unwrap();
        assert_eq!(timing.requests.len(), 256);
        assert_eq!(timing.requests[255].plan.fragments.len(), 128);

        let mut legacy = event.clone();
        legacy.payload["stage"] = serde_json::to_value(&store.snapshot.stages["review"])?;
        assert!(compact_event(&mut legacy));
        assert_eq!(
            legacy.payload["review_request"],
            event.payload["review_request"]
        );
        assert!(legacy.payload["stage"].get("review_timing").is_none());
        assert!(serde_json::to_vec(&legacy.payload)?.len() < 1000);
        assert!(!compact_event(&mut legacy));
        Ok(())
    }

    #[test]
    fn operation_admits_running_retry_without_changing_selected_ready_state() {
        let (root, handle) = setup();
        handle
            .set_units("asr:primeline", &[0, 1, 2, 3, 4], "windows")
            .unwrap();
        enqueue(
            root.path(),
            &control(
                "operation-retry",
                ControlAction::Retry {
                    step: "asr:primeline".into(),
                    fragments: vec![2],
                    parameters: RetryParameters::default(),
                },
            ),
        )
        .unwrap();
        handle.apply_controls().unwrap();
        let retry = handle.pending_retries().unwrap().pop().unwrap();
        assert!(
            handle
                .operation("asr:primeline", "not running yet")
                .is_err()
        );
        handle.begin_retry(&retry.attempt_id).unwrap();
        handle.operation("asr:primeline", "retry decoding").unwrap();
        let snapshot = handle.snapshot().unwrap();
        let stage = &snapshot.stages["asr:primeline"];
        assert_eq!(stage.status, State::Ready);
        assert_eq!(stage.operation.as_deref(), Some("retry decoding"));
        assert_eq!(snapshot.attempts[&retry.attempt_id].status, State::Running);
        LIVE_STAGES.lock().unwrap().remove(root.path());
    }

    #[test]
    fn generic_operation_telemetry_is_memory_only_and_checkpointed() -> Result<()> {
        let (root, handle) = setup();
        handle.transact(|store| {
            store
                .snapshot
                .stages
                .insert("audio".into(), StageView::new(State::Running));
            emit(store, "test_audio", Some("audio"), None, None);
            Ok(())
        })?;
        let message = r#"operation_metrics:{"normalize":{"calls":1,"failed_calls":0,"inclusive_wall_seconds":2.0,"exclusive_wall_seconds":1.0,"inclusive_cpu_seconds":4.0,"exclusive_cpu_seconds":3.0}}"#;
        let (result, io) = measure_io(root.path(), || -> Result<()> {
            handle.operation("audio", "normalize")?;
            for _ in 0..10 {
                handle.operation("audio", message)?;
            }
            Ok(())
        });
        result?;
        assert_eq!(io.writes, 0);
        assert_eq!(io.reads, 1);
        let view = handle.snapshot()?.stages["audio"].clone();
        assert_eq!(view.operation.as_deref(), Some("normalize"));
        assert_eq!(view.operations["normalize"].calls, 10);
        assert_eq!(view.operations["normalize"].inclusive_wall_seconds, 20.0);
        assert_eq!(view.operations["normalize"].exclusive_wall_seconds, 10.0);
        handle
            .operation("audio", "operation_metrics:{\"bad\":{}}")
            .unwrap_err();
        assert_eq!(
            handle.snapshot()?.stages["audio"].operations,
            view.operations
        );
        handle.operation("audio", "")?;
        handle.set_duration(60.0)?;
        let persisted = load(root.path())?.snapshot.stages["audio"].clone();
        assert_eq!(persisted.operations, view.operations);
        assert!(persisted.operation.is_none());
        handle.transact(|store| {
            let stage = store.snapshot.stages.get_mut("audio").unwrap();
            stage.status = State::Cancelled;
            emit(store, "test_cancel", Some("audio"), None, None);
            Ok(())
        })?;
        assert!(handle.snapshot()?.stages["audio"].operation.is_none());
        LIVE_STAGES.lock().unwrap().remove(root.path());
        assert_eq!(
            handle.snapshot()?.stages["audio"].operations,
            view.operations
        );
        Ok(())
    }

    #[test]
    fn alignment_telemetry_coalesces_without_io_and_resumes_from_checkpoint() -> Result<()> {
        let (root, handle) = setup();
        handle.transact(|store| {
            store
                .snapshot
                .stages
                .insert("alignment".into(), StageView::new(State::Running));
            emit(store, "test_alignment", Some("alignment"), None, None);
            Ok(())
        })?;
        let before = fs::read(path(root.path()))?;
        let message = r#"alignment_metrics:{"window":{"calls":1,"failed_calls":0,"inclusive_wall_seconds":2.0,"exclusive_wall_seconds":1.0,"inclusive_cpu_seconds":4.0,"exclusive_cpu_seconds":3.0,"audio_seconds":28.0}}"#;
        let (result, measurement) = measure_io(root.path(), || {
            handle.operation("alignment", "Window 0: MMS acoustic inference")?;
            handle.operation("alignment", message)?;
            handle.operation("alignment", message)
        });
        result?;
        assert_eq!(fs::read(path(root.path()))?, before);
        assert_eq!(measurement.writes, 0);
        assert_eq!(
            snapshot(root.path())?.stages["alignment"].operations["window"].calls,
            2
        );
        handle.set_duration(60.0)?;
        assert_eq!(
            load(root.path())?.snapshot.stages["alignment"].operations["window"].calls,
            2
        );
        assert!(
            events(root.path(), 0, 1000)?
                .iter()
                .any(|event| event.kind == "alignment_telemetry"
                    && event.payload["operation_metrics"]["calls"] == 2)
        );
        LIVE_OPERATIONS.lock().unwrap().remove(root.path());
        LIVE_OPERATION.lock().unwrap().remove(root.path());
        handle.operation("alignment", message)?;
        assert_eq!(
            handle.snapshot()?.stages["alignment"].operations["window"].calls,
            3
        );
        handle.transact(|store| {
            store.snapshot.stages.get_mut("alignment").unwrap().status = State::Cancelled;
            emit(store, "test_cancel", Some("alignment"), None, None);
            Ok(())
        })?;
        assert_eq!(
            snapshot(root.path())?.stages["alignment"].operations["window"].audio_seconds,
            84.0
        );
        LIVE_OPERATIONS.lock().unwrap().remove(root.path());
        LIVE_OPERATION.lock().unwrap().remove(root.path());
        Ok(())
    }
    #[test]
    fn grouped_completion_validation_is_atomic() {
        let (root, handle) = setup();
        handle
            .set_units("review-flags", &[0, 1, 2], "scopes")
            .unwrap();
        let checkpoint = fs::read(path(root.path())).unwrap();
        for indices in [vec![0, 99], vec![0, 0]] {
            assert!(handle.units_done("review-flags", &indices).is_err());
            assert!(handle.cached_units_done("review-flags", &indices).is_err());
            assert_eq!(fs::read(path(root.path())).unwrap(), checkpoint);
        }
        assert!(handle.units_done("unknown", &[]).is_err());
    }

    #[test]
    fn cached_journal_observes_external_controls_and_rejects_replaced_invalid_state() {
        let (root, handle) = setup();
        handle.snapshot().unwrap();
        let (_, io) = measure_io(root.path(), || {
            for _ in 0..8 {
                assert!(!handle.cancelled("review").unwrap());
                assert_eq!(
                    handle.snapshot().unwrap().stages["review"].status,
                    State::Ready
                );
            }
        });
        assert_eq!((io.reads, io.writes), (0, 0));
        enqueue(
            root.path(),
            &control(
                "external-skip",
                ControlAction::Skip {
                    step: "review".into(),
                },
            ),
        )
        .unwrap();
        assert!(handle.cancelled("review").unwrap());
        assert!(snapshot(root.path()).unwrap().skipped.contains("review"));
        let replacement = root.path().join("invalid-state.json");
        fs::write(&replacement, b"{}").unwrap();
        fs::rename(replacement, path(root.path())).unwrap();
        assert!(handle.snapshot().is_err());
        assert!(handle.cancelled("review").is_err());
    }

    #[test]
    fn cached_journal_detects_in_place_state_changes_and_symlinks() {
        let (root, handle) = setup();
        let bytes = fs::read(path(root.path())).unwrap();
        handle.snapshot().unwrap();
        let mut corrupted = bytes.clone();
        corrupted[0] = b'!';
        fs::write(path(root.path()), &corrupted).unwrap();
        assert!(handle.snapshot().is_err());
        fs::write(path(root.path()), &bytes).unwrap();
        handle.snapshot().unwrap();
        let moved = root.path().join("saved-state.json");
        fs::rename(path(root.path()), &moved).unwrap();
        std::os::unix::fs::symlink(&moved, path(root.path())).unwrap();
        assert!(handle.snapshot().is_err());
        assert!(handle.cancelled("review").is_err());
    }

    #[test]
    fn grouped_completion_recovers_committed_state_not_orphan_partial() {
        let (root, handle) = setup();
        handle
            .set_units("review-flags", &[0, 1, 2], "scopes")
            .unwrap();
        let attempt = handle.begin_stage("review-flags").unwrap();
        handle.units_done("review-flags", &[0, 1]).unwrap();
        let committed = fs::read(path(root.path())).unwrap();
        // A crash before rename can leave either a complete or a torn temporary
        // checkpoint. Neither is authoritative.
        let mut uncommitted = load(root.path()).unwrap();
        uncommitted
            .snapshot
            .stages
            .get_mut("review-flags")
            .unwrap()
            .done
            .insert(2);
        emit(
            &mut uncommitted,
            "unit_done",
            Some("review-flags"),
            None,
            Some("2"),
        );
        let partial = directory(root.path()).join("state.crashed.partial");
        fs::write(&partial, serde_json::to_vec(&uncommitted).unwrap()).unwrap();
        let torn = directory(root.path()).join("state.torn.partial");
        fs::write(&torn, b"{\"snapshot\":").unwrap();
        drop(handle);
        let status = workflow::status(root.path()).unwrap();
        let restored = Handle::open(root.path(), &status).unwrap();
        let recovered = restored.snapshot().unwrap();
        assert_eq!(
            recovered.stages["review-flags"].done,
            BTreeSet::from([0, 1])
        );
        assert_eq!(recovered.attempts[&attempt].done, BTreeSet::from([0, 1]));
        assert_eq!(recovered.attempts[&attempt].status, State::Failed);
        assert!(recovered.stages["review-flags"].active_attempt.is_none());
        let revision = recovered.revision;
        restored.units_done("review-flags", &[0, 1]).unwrap();
        assert_eq!(restored.snapshot().unwrap().revision, revision);
        assert_ne!(fs::read(path(root.path())).unwrap(), committed);
        assert_eq!(
            events(root.path(), revision - 1, 1).unwrap()[0].kind,
            "attempt_interrupted"
        );
    }

    #[test]
    fn grouped_completion_crash_child() {
        let Some(root) = std::env::var_os("SHUM_TEST_CHECKPOINT_ROOT") else {
            return;
        };
        let handle = Handle {
            root: PathBuf::from(root),
            guard: Arc::new(Mutex::new(None)),
            review_clock: Arc::new(Mutex::new(BTreeMap::new())),
        };
        handle.units_done("review-flags", &[0, 1, 2]).unwrap();
        panic!("checkpoint crash injection did not fire");
    }

    #[test]
    fn grouped_completion_process_crash_is_all_or_nothing() {
        for point in ["before_rename", "after_rename"] {
            let (root, handle) = setup();
            handle
                .set_units("review-flags", &[0, 1, 2], "scopes")
                .unwrap();
            let attempt = handle.begin_stage("review-flags").unwrap();
            let before = handle.snapshot().unwrap().revision;
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "execution::tests::grouped_completion_crash_child",
                ])
                .env("SHUM_TEST_CHECKPOINT_ROOT", root.path())
                .env("SHUM_TEST_CHECKPOINT_CRASH", point)
                .output()
                .unwrap();
            assert_eq!(status.status.code(), Some(86), "{:?}", status);
            let committed = load(root.path()).unwrap();
            let expected = if point == "before_rename" {
                BTreeSet::new()
            } else {
                BTreeSet::from([0, 1, 2])
            };
            assert_eq!(committed.snapshot.stages["review-flags"].done, expected);
            assert_eq!(committed.snapshot.attempts[&attempt].done, expected);
            assert_eq!(committed.snapshot.revision, before + expected.len() as u64);
            drop(handle);
            let status = workflow::status(root.path()).unwrap();
            let restored = Handle::open(root.path(), &status).unwrap();
            assert_eq!(
                restored.snapshot().unwrap().stages["review-flags"].done,
                expected
            );
            restored.units_done("review-flags", &[0, 1, 2]).unwrap();
            let recovered = load(root.path()).unwrap();
            assert_eq!(recovered.snapshot.stages["review-flags"].done.len(), 3);
            assert_eq!(
                recovered
                    .events
                    .iter()
                    .filter(|e| e.kind == "unit_done")
                    .count(),
                3
            );
        }
    }

    #[test]
    fn grouped_completion_does_not_lose_external_controls() {
        let (root, handle) = setup();
        handle
            .set_units("review-flags", &[0, 1, 2], "scopes")
            .unwrap();
        let request = ControlRequest {
            version: VERSION,
            request_id: "grouped-control".into(),
            expected_revision: Some(handle.snapshot().unwrap().revision),
            initiator: Initiator::User,
            reason: "cancel preparation".into(),
            evidence: Vec::new(),
            confirmed: true,
            action: ControlAction::Skip {
                step: "review-flags".into(),
            },
        };
        let receipt = enqueue(root.path(), &request).unwrap();
        handle.units_done("review-flags", &[0, 1, 2]).unwrap();
        let store = load(root.path()).unwrap();
        assert_eq!(store.queue, vec![request.request_id.clone()]);
        assert_eq!(store.requests[&request.request_id], request);
        assert_eq!(store.snapshot.queued[0].revision, receipt.revision);
    }

    #[test]
    #[ignore = "synthetic 1155-scope durable I/O benchmark; run explicitly in release mode"]
    fn grouped_completion_scale_benchmark() {
        let units = (0..1155).collect::<Vec<_>>();
        let mut completion_events = None;
        for group_size in [1, 8, 1155] {
            let (root, handle) = setup();
            handle.set_units("review-flags", &units, "scopes").unwrap();
            handle.begin_stage("review-flags").unwrap();
            let start_revision = handle.snapshot().unwrap().revision;
            let mut read_bytes = 0;
            let mut write_bytes = 0;
            let started = Instant::now();
            let (result, io) = measure_io(root.path(), || -> Result<()> {
                for group in units.chunks(group_size) {
                    read_bytes += fs::metadata(path(root.path()))?.len();
                    handle.units_done("review-flags", group)?;
                    write_bytes += fs::metadata(path(root.path()))?.len();
                }
                Ok(())
            });
            result.unwrap();
            let elapsed = started.elapsed();
            let store = load(root.path()).unwrap();
            assert_eq!(
                store.snapshot.stages["review-flags"].done.len(),
                units.len()
            );
            let journal = store
                .events
                .into_iter()
                .filter(|event| event.sequence > start_revision)
                .collect::<Vec<_>>();
            let serialized = serde_json::to_vec(&journal).unwrap();
            if let Some(previous) = &completion_events {
                assert_eq!(&serialized, previous);
            } else {
                completion_events = Some(serialized);
            }
            let counters = load(root.path()).unwrap().journal.unwrap();
            eprintln!(
                "execution-scale scopes={} group={} transactions={} seconds={:.6} logical_read_bytes={} logical_write_bytes={} final_state_bytes={} journal_lines={} journal_bytes={} journal_writes={}",
                units.len(),
                group_size,
                units.chunks(group_size).len(),
                elapsed.as_secs_f64(),
                read_bytes,
                write_bytes,
                fs::metadata(path(root.path())).unwrap().len(),
                counters.lines,
                counters.bytes,
                io.journal_writes,
            );
        }
    }

    #[test]
    fn journal_migration_from_inline_events_is_idempotent() -> Result<()> {
        let (root, handle) = setup();
        handle.set_units("asr:primeline", &[0, 1, 2, 3, 4], "windows")?;
        handle.set_units("review-flags", &[0, 1, 2], "scopes")?;
        handle.unit_done("review-flags", 0)?;
        let mut legacy = load(root.path())?;
        let before = events(root.path(), 0, 1000)?;
        legacy.journal = None;
        let legacy_bytes = serde_json::to_vec(&legacy)?;
        fs::write(path(root.path()), &legacy_bytes)?;
        fs::remove_file(journal_path(root.path()))?;
        drop(handle);

        let restored = Handle::open(root.path(), &workflow::status(root.path())?)?;
        let state: Value = serde_json::from_slice(&fs::read(path(root.path()))?)?;
        assert!(
            state.get("events").is_none(),
            "state.json kept inline events"
        );
        assert!(state.get("journal").is_some(), "state.json has no journal");
        let migrated = fs::read(journal_path(root.path()))?;
        assert_eq!(
            migrated.iter().filter(|byte| **byte == b'\n').count(),
            before.len()
        );
        assert_eq!(
            serde_json::to_value(events(root.path(), 0, 1000)?)?,
            serde_json::to_value(&before)?
        );
        drop(restored);

        // A crashed migration leaves the legacy document plus a complete file.
        fs::write(path(root.path()), &legacy_bytes)?;
        let rebuilt = Handle::open(root.path(), &workflow::status(root.path())?)?;
        assert_eq!(fs::read(journal_path(root.path()))?, migrated);
        let sequences = fs::read_to_string(journal_path(root.path()))?
            .lines()
            .map(|line| serde_json::from_str::<Event>(line).map(|event| event.sequence))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        assert_eq!(sequences.len(), before.len());
        assert!(sequences.windows(2).all(|window| window[0] < window[1]));
        assert_eq!(
            sequences.last().copied(),
            Some(before.last().unwrap().sequence)
        );
        drop(rebuilt);
        Ok(())
    }

    #[test]
    fn journal_truncated_last_line_is_detected_and_repaired() -> Result<()> {
        for torn in [1usize, 12] {
            let (root, handle) = setup();
            for duration in 1..=5 {
                handle.set_duration(duration as f64)?;
            }
            let acknowledged = events(root.path(), 0, 1000)?;
            let lost = acknowledged.last().unwrap().sequence;
            let mut bytes = fs::read(journal_path(root.path()))?;
            bytes.truncate(bytes.len() - torn);
            fs::write(journal_path(root.path()), &bytes)?;

            let readable = events(root.path(), 0, 1000)?;
            assert_eq!(readable.len(), acknowledged.len() - 1);
            assert_eq!(
                serde_json::to_value(&readable)?,
                serde_json::to_value(&acknowledged[..acknowledged.len() - 1])?
            );
            assert_eq!(snapshot(root.path())?.revision, lost);

            let truncated = fs::read(journal_path(root.path()))?;
            let tail = truncated
                .iter()
                .rposition(|byte| *byte == b'\n')
                .map_or(0, |index| index + 1);
            let dropped = truncated.len() - tail;
            handle.set_duration(9.0)?;
            let recovered = events(root.path(), lost - 1, 8)?;
            let event = recovered
                .iter()
                .find(|event| event.kind == "journal_recovered")
                .context("missing recovery event")?;
            let message = event.message.as_deref().unwrap_or_default();
            assert!(
                message.contains(&format!("dropped {dropped} partial bytes")),
                "{message}"
            );
            assert!(
                message.contains(&format!("missing sequences {lost}..={lost}")),
                "{message}"
            );
            assert!(
                message.contains(" 0 events"),
                "a torn last line is bytes, not events: {message}"
            );
            let repaired = fs::read_to_string(journal_path(root.path()))?;
            assert!(repaired.ends_with('\n'));
            for line in repaired.lines() {
                serde_json::from_str::<Event>(line)?;
            }
        }
        Ok(())
    }

    #[test]
    fn journal_append_crash_child() {
        let Some(root) = std::env::var_os("SHUM_TEST_CHECKPOINT_ROOT") else {
            return;
        };
        let handle = Handle {
            root: PathBuf::from(root),
            guard: Arc::new(Mutex::new(None)),
            review_clock: Arc::new(Mutex::new(BTreeMap::new())),
        };
        handle.units_done("review-flags", &[0, 1, 2]).unwrap();
        panic!("checkpoint crash injection did not fire");
    }

    #[test]
    fn compaction_repairs_a_damaged_journal_and_keeps_the_counters_true() -> Result<()> {
        let (root, handle) = setup();
        for duration in 1..=5 {
            handle.set_duration(duration as f64)?;
        }
        let mut bytes = fs::read(journal_path(root.path()))?;
        bytes.extend_from_slice(b"{\"truncated\":");
        fs::write(journal_path(root.path()), &bytes)?;
        let damaged = load(root.path())?.journal.context("missing journal")?;
        assert_ne!(damaged.bytes, bytes.len() as u64);

        compact_history(root.path())?;
        let repaired = load(root.path())?.journal.context("missing journal")?;
        let file = fs::read(journal_path(root.path()))?;
        assert_eq!(repaired.bytes, file.len() as u64);
        assert_eq!(file.last(), Some(&b'\n'));
        assert_eq!(
            repaired.lines,
            file.split(|byte| *byte == b'\n')
                .filter(|line| !line.is_empty())
                .count() as u64
        );
        Ok(())
    }

    #[test]
    fn journal_unacknowledged_tail_is_dropped_not_duplicated() -> Result<()> {
        let (root, handle) = setup();
        handle.set_units("review-flags", &[0, 1, 2], "scopes")?;
        handle.begin_stage("review-flags")?;
        let before = handle.snapshot()?.revision;
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "execution::tests::journal_append_crash_child"])
            .env("SHUM_TEST_CHECKPOINT_ROOT", root.path())
            .env("SHUM_TEST_CHECKPOINT_CRASH", "after_journal_append")
            .output()?;
        assert_eq!(status.status.code(), Some(86), "{:?}", status);
        let committed = load(root.path())?;
        assert_eq!(committed.snapshot.revision, before);
        assert!(
            events(root.path(), 0, 1000)?
                .iter()
                .all(|event| event.sequence <= before)
        );

        handle.units_done("review-flags", &[0, 1, 2])?;
        let store = load(root.path())?;
        assert_eq!(
            store.snapshot.stages["review-flags"].done,
            BTreeSet::from([0, 1, 2])
        );
        let completions = store
            .events
            .iter()
            .filter(|event| event.kind == "unit_done")
            .map(|event| event.message.clone())
            .collect::<Vec<_>>();
        assert_eq!(completions.len(), 3);
        assert_eq!(
            completions,
            vec![Some("0".into()), Some("1".into()), Some("2".into())]
        );
        let sequences = store
            .events
            .iter()
            .map(|event| event.sequence)
            .collect::<Vec<_>>();
        assert!(sequences.windows(2).all(|window| window[0] < window[1]));
        assert_eq!(
            store.journal.as_ref().unwrap().last_sequence,
            store.snapshot.revision
        );
        let recovered = store
            .events
            .iter()
            .find(|event| event.kind == "journal_recovered")
            .context("missing recovery event for the unacknowledged tail")?;
        let message = recovered.message.as_deref().unwrap_or_default();
        assert!(message.contains("dropped 0 partial bytes"), "{message}");
        assert!(
            !message.contains(" 0 events"),
            "the three uncommitted lines must be counted as dropped events: {message}"
        );
        assert_eq!(
            store.journal.as_ref().unwrap().lines,
            store.events.len() as u64
        );
        Ok(())
    }

    #[test]
    fn journal_state_stays_small_while_the_journal_grows() -> Result<()> {
        let (root, handle) = setup();
        handle.set_units("review-flags", &[0], "scopes")?;
        let mut size_after_ten = 0;
        let (result, io) = measure_io(root.path(), || -> Result<()> {
            for index in 0..10_000usize {
                handle.set_units("review-flags", &[index], "scopes")?;
                handle.unit_done("review-flags", index)?;
                if index == 9 {
                    size_after_ten = fs::metadata(path(root.path()))?.len();
                }
            }
            Ok(())
        });
        result?;
        let store = load(root.path())?;
        let journal = store.journal.clone().context("missing journal")?;
        let state_len = fs::metadata(path(root.path()))?.len();
        assert!(state_len < 64 * 1024, "state document is {state_len} bytes");
        assert!(
            state_len.abs_diff(size_after_ten) * 10 <= size_after_ten,
            "state grew from {size_after_ten} to {state_len} bytes"
        );
        assert_eq!(journal.lines, store.snapshot.revision);
        assert_eq!(
            journal.bytes,
            fs::metadata(journal_path(root.path()))?.len()
        );
        assert_eq!(journal.last_sequence, store.snapshot.revision);
        assert!(io.write_bytes <= io.writes * (state_len + 4096));
        assert!(io.journal_writes > 0);

        let mut after = 0;
        let mut sequences = Vec::new();
        loop {
            let page = events(root.path(), after, 1000)?;
            let Some(last) = page.last().map(|event| event.sequence) else {
                break;
            };
            sequences.extend(page.into_iter().map(|event| event.sequence));
            after = last;
        }
        assert_eq!(sequences, (1..=store.snapshot.revision).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn journal_lost_file_is_recovered_loudly_without_inventing_events() -> Result<()> {
        let (root, handle) = setup();
        for duration in 1..=3 {
            handle.set_duration(duration as f64)?;
        }
        let revision = handle.snapshot()?.revision;
        fs::remove_file(journal_path(root.path()))?;
        assert_eq!(snapshot(root.path())?.revision, revision);
        assert!(events(root.path(), 0, 1000)?.is_empty());

        handle.units_done("review-flags", &[])?;
        assert_eq!(handle.snapshot()?.revision, revision + 1);
        let stored = load(root.path())?;
        assert_eq!(stored.events.len(), 1);
        let event = &stored.events[0];
        assert_eq!(event.kind, "journal_recovered");
        assert_eq!(event.sequence, revision + 1);
        let message = event.message.as_deref().unwrap_or_default();
        assert!(
            message.contains(&format!("missing sequences 1..={revision}")),
            "{message}"
        );
        let bytes = fs::read(journal_path(root.path()))?;
        assert!(bytes.ends_with(b"\n"));
        assert_eq!(
            fs::read_to_string(journal_path(root.path()))?
                .lines()
                .count(),
            1
        );
        assert_eq!(
            serde_json::to_value(events(root.path(), 0, 1000)?)?,
            serde_json::to_value(&stored.events)?
        );
        Ok(())
    }

    #[test]
    fn review_latency_lifecycle_is_separate_from_usage_and_fragment_saves() {
        let (_root, handle) = setup();
        handle
            .set_units("review", &[0, 1, 2], "validated replies")
            .unwrap();
        handle.begin_stage("review").unwrap();
        let plan = || {
            vec![ReviewRequestPlan {
                id: "r1".into(),
                fragments: vec![0, 1, 2],
                input_bytes: 123,
            }]
        };
        handle
            .plan_review_requests(plan(), "model-a:low".into())
            .unwrap();
        handle.begin_review_request("r1").unwrap();
        handle.unit_done("review", 0).unwrap();
        assert!(
            handle.snapshot().unwrap().stages["review"]
                .review_timing
                .as_ref()
                .unwrap()
                .requests[0]
                .succeeded
                .is_none()
        );
        handle.end_review_request("r1", false).unwrap();
        let snapshot = handle.snapshot().unwrap();
        let timing = snapshot.stages["review"].review_timing.as_ref().unwrap();
        assert_eq!(timing.requests[0].succeeded, Some(false));
        assert!(timing.requests[0].elapsed_seconds.is_some());
        assert!(timing.forecast(0.0).is_none());
        assert!(handle.end_review_request("r1", true).is_err());
        handle
            .plan_review_requests(plan(), "model-b:high".into())
            .unwrap();
        assert_eq!(
            handle.snapshot().unwrap().stages["review"]
                .review_timing
                .as_ref()
                .unwrap()
                .context,
            "model-b:high"
        );
        assert!(
            handle.snapshot().unwrap().stages["review"]
                .review_timing
                .as_ref()
                .unwrap()
                .requests[0]
                .elapsed_seconds
                .is_none()
        );
        let mut expanded = plan();
        expanded.push(ReviewRequestPlan {
            id: "r2".into(),
            fragments: vec![3],
            input_bytes: 12,
        });
        handle
            .plan_review_requests(expanded, "model-b:high".into())
            .unwrap();
        let snapshot = handle.snapshot().unwrap();
        let timing = snapshot.stages["review"].review_timing.as_ref().unwrap();
        assert_eq!(timing.requests.len(), 2);
        assert!(timing.forecast(0.0).is_none());
        handle.begin_review_request("r1").unwrap();
        assert!(
            handle
                .plan_review_requests(plan(), "model-b:high".into())
                .is_err()
        );
        handle
            .fail_stage("review", State::Cancelled, "cancelled")
            .unwrap();
        let snapshot = handle.snapshot().unwrap();
        let timing = snapshot.stages["review"].review_timing.as_ref().unwrap();
        assert_eq!(timing.requests[0].succeeded, Some(false));
        assert!(timing.requests[0].elapsed_seconds.is_none());
        handle.begin_stage("review").unwrap();
        assert!(
            handle.snapshot().unwrap().stages["review"]
                .review_timing
                .is_none()
        );
    }

    #[test]
    fn cached_completion_is_explicit_and_attempt_scoped() {
        let (_root, handle) = setup();
        handle.set_units("review", &[0, 1], "fragments").unwrap();
        handle.begin_stage("review").unwrap();
        handle.unit_cached("review", 0).unwrap();
        handle.cached_unit_done("review", 0).unwrap();
        let snapshot = handle.snapshot().unwrap();
        assert_eq!(snapshot.stages["review"].numeric_done, 1);
        assert_eq!(snapshot.stages["review"].cached_units, BTreeSet::from([0]));
        handle
            .fail_stage("review", State::Failed, "failed")
            .unwrap();
        handle.begin_stage("review").unwrap();
        assert!(
            handle.snapshot().unwrap().stages["review"]
                .cached_units
                .is_empty()
        );
    }

    #[test]
    fn rejected_review_preserves_provider_latency_without_accepted_completion() {
        let (_root, handle) = setup();
        handle.begin_stage("review").unwrap();
        handle
            .plan_review_requests(
                vec![ReviewRequestPlan {
                    id: "r".into(),
                    fragments: vec![0],
                    input_bytes: 12,
                }],
                "model:low".into(),
            )
            .unwrap();
        assert!(handle.invalidate_review_request("r").is_err());
        handle.begin_review_request("r").unwrap();
        handle.end_review_request("r", true).unwrap();
        let elapsed = handle.snapshot().unwrap().stages["review"]
            .review_timing
            .as_ref()
            .unwrap()
            .requests[0]
            .elapsed_seconds;
        handle.invalidate_review_request("r").unwrap();
        let snapshot = handle.snapshot().unwrap();
        let request = &snapshot.stages["review"]
            .review_timing
            .as_ref()
            .unwrap()
            .requests[0];
        assert_eq!(request.elapsed_seconds, elapsed);
        assert_eq!(request.succeeded, Some(false));
    }

    #[test]
    fn provider_duration_overrides_outer_local_persistence_clock() {
        let (_root, handle) = setup();
        handle.begin_stage("review").unwrap();
        handle
            .plan_review_requests(
                vec![ReviewRequestPlan {
                    id: "r".into(),
                    fragments: vec![0],
                    input_bytes: 100,
                }],
                "model:low".into(),
            )
            .unwrap();
        handle.begin_review_request("r").unwrap();
        handle.record_review_request_duration("r", 12.5).unwrap();
        handle.end_review_request("r", true).unwrap();
        assert_eq!(
            handle.snapshot().unwrap().stages["review"]
                .review_timing
                .as_ref()
                .unwrap()
                .requests[0]
                .elapsed_seconds,
            Some(12.5)
        );
        assert!(handle.record_review_request_duration("r", 14.0).is_err());
    }

    #[test]
    fn cached_ready_run_resets_request_timing_without_losing_usage_ledger() {
        let (_root, handle) = setup();
        let config: crate::config::Config = serde_json::from_value(serde_json::json!({
            "models": [],
            "asr": {"primeline": {"program": "python3", "script": "primeline.py"}},
            "diarization": {"program": "python3", "script": "diarization.py"}
        }))
        .unwrap();
        handle.set_metadata(&config, false).unwrap();
        handle.begin_stage("review").unwrap();
        handle
            .plan_review_requests(
                vec![ReviewRequestPlan {
                    id: "00000".into(),
                    fragments: vec![0],
                    input_bytes: 100,
                }],
                "model:low".into(),
            )
            .unwrap();
        handle.begin_review_request("00000").unwrap();
        handle.end_review_request("00000", true).unwrap();
        let telemetry = crate::llm::ReviewTelemetry {
            requested_model: Some("model".into()),
            requested_reasoning_effort: Some("low".into()),
            model: Some("reported".into()),
            reasoning_effort: None,
            usage: Some(crate::llm::TokenUsage {
                input_tokens: 20,
                output_tokens: 4,
                cached_input_tokens: None,
                cache_write_input_tokens: None,
                reasoning_output_tokens: None,
            }),
        };
        handle
            .record_review("historical-response-id", telemetry.clone())
            .unwrap();
        handle
            .transact(|s| {
                let view = s.snapshot.stages.get_mut("review").unwrap();
                view.status = State::Ready;
                view.active_attempt = None;
                s.dirty = true;
                Ok(())
            })
            .unwrap();
        handle.set_metadata(&config, false).unwrap();
        let snapshot = handle.snapshot().unwrap();
        assert!(snapshot.stages["review"].review_timing.is_none());
        assert_eq!(snapshot.stages["review"].status, State::Ready);
        assert_eq!(snapshot.stages["review"].review, Some(telemetry.clone()));
        assert_eq!(
            snapshot.review_requests["historical-response-id"],
            telemetry
        );
        handle.set_metadata(&config, false).unwrap();
        assert_eq!(handle.snapshot().unwrap().review_requests.len(), 1);
    }

    #[test]
    fn replay_private_review_request_timings() -> Result<()> {
        let Some(input) = std::env::var_os("SHUM_REVIEW_ETA_REPLAY_INPUT") else {
            return Ok(());
        };
        let output = std::env::var_os("SHUM_REVIEW_ETA_REPLAY_OUTPUT")
            .context("SHUM_REVIEW_ETA_REPLAY_OUTPUT is required")?;
        #[derive(Deserialize)]
        struct Row {
            batch_start: usize,
            start_ns: u64,
            end_ns: u64,
            duration_seconds: f64,
            fragments: usize,
            input_bytes: Option<usize>,
            gap_between_calls_seconds: Option<f64>,
        }
        let fixture: Value = serde_json::from_slice(&fs::read(input)?)?;
        let mut rows: Vec<Row> =
            serde_json::from_value(fixture.get("rows").cloned().unwrap_or(fixture.clone()))?;
        rows.sort_by_key(|row| row.start_ns);
        ensure!(!rows.is_empty(), "empty request timing fixture");
        ensure!(
            rows.iter().all(|r| r.fragments > 0
                && r.duration_seconds.is_finite()
                && r.duration_seconds > 0.0
                && r.end_ns >= r.start_ns
                && r.input_bytes.is_none_or(|bytes| bytes > 0)),
            "invalid timing row"
        );
        let include_gaps =
            std::env::var("SHUM_REVIEW_ETA_REPLAY_INCLUDE_GAPS").is_ok_and(|v| v == "1");
        let unknown_bytes = rows.iter().filter(|row| row.input_bytes.is_none()).count();
        let mut timing = ReviewTiming {
            attempt: "private-replay".into(),
            context: "historical-request-timing-replay".into(),
            requests: rows
                .iter()
                .map(|row| ReviewRequestTiming {
                    plan: ReviewRequestPlan {
                        id: format!("{:05}", row.batch_start),
                        fragments: (row.batch_start..row.batch_start + row.fragments).collect(),
                        input_bytes: row.input_bytes.unwrap_or(1000),
                    },
                    started_at_millis: None,
                    elapsed_seconds: None,
                    succeeded: None,
                })
                .collect(),
        };
        let mut checkpoints = Vec::new();
        for (index, row) in rows.iter().enumerate() {
            timing.requests[index].started_at_millis = Some(1);
            let remaining_calls: f64 = rows[index..].iter().map(|row| row.duration_seconds).sum();
            let gaps: f64 = (index..rows.len().saturating_sub(1))
                .map(|i| {
                    rows[i].gap_between_calls_seconds.unwrap_or_else(|| {
                        rows[i + 1].start_ns.saturating_sub(rows[i].end_ns) as f64 / 1e9
                    })
                })
                .sum();
            let region = if index < 3 {
                "startup"
            } else if index + 2 >= rows.len() {
                "final_two"
            } else {
                "middle"
            };
            for fraction in [0.0, 0.5, 0.9] {
                let elapsed = row.duration_seconds * fraction;
                let actual = remaining_calls - elapsed + if include_gaps { gaps } else { 0.0 };
                let forecast = timing.forecast(elapsed);
                let error = forecast.map(|(predicted, _)| (predicted - actual).abs() / actual);
                checkpoints.push(serde_json::json!({
                    "request_index": index, "batch_start": row.batch_start, "region": region,
                    "elapsed_fraction": fraction, "current_elapsed_seconds": elapsed,
                    "predicted_remaining_seconds": forecast.map(|p| p.0),
                    "actual_remaining_seconds": actual,
                    "actual_provider_remaining_seconds": remaining_calls - elapsed,
                    "future_gap_seconds": gaps, "relative_error": error,
                    "category": match error {
                        Some(error) if error <= 0.2 => "available_within_20_percent",
                        Some(_) => "available_over_20_percent",
                        None if index < 3 => "unavailable_warmup",
                        None => "unavailable_unreliable",
                    },
                }));
            }
            timing.requests[index].elapsed_seconds = Some(row.duration_seconds);
            timing.requests[index].succeeded = Some(true);
        }
        let summaries: Vec<Value> = ["all", "startup", "middle", "final_two"].iter().map(|region| {
            let selected: Vec<_> = checkpoints.iter().filter(|row| *region == "all" || row["region"].as_str() == Some(region)).collect();
            let errors: Vec<_> = selected.iter().filter_map(|row| row["relative_error"].as_f64()).collect();
            serde_json::json!({
                "region": region, "checkpoints": selected.len(), "available": errors.len(),
                "unavailable": selected.len() - errors.len(),
                "mean_relative_error": (!errors.is_empty()).then(|| errors.iter().sum::<f64>() / errors.len() as f64),
                "max_relative_error": errors.iter().copied().reduce(f64::max),
                "over_20_percent": errors.iter().filter(|error| **error > 0.2).count(),
            })
        }).collect();
        let report = serde_json::json!({
            "method": "production ReviewTiming::forecast, chronological prefix samples only",
            "timing_method": fixture.get("timing_method"),
            "request_count": rows.len(), "checkpoint_count": checkpoints.len(),
            "include_gap_delays": include_gaps,
            "limitations": {
                "unknown_input_byte_rows": unknown_bytes,
                "unknown_input_bytes_substitute": if unknown_bytes > 0 { Some(1000) } else { None },
                "historical_identity_not_revalidated": true,
                "no_20_percent_guarantee": true,
            },
            "summaries": summaries, "checkpoints": checkpoints,
        });
        let output = PathBuf::from(output);
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&output)?;
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
        serde_json::to_writer_pretty(file, &report)?;
        println!(
            "{}",
            serde_json::json!({"output": output, "summaries": report["summaries"]})
        );
        Ok(())
    }

    #[test]
    fn deterministic_request_forecasts_report_all_checkpoints() {
        for (name, durations) in [
            ("stable", vec![22.0; 10]),
            (
                "variable_10_32",
                vec![10.0, 32.0, 18.0, 22.0, 30.0, 12.0, 26.0, 20.0, 16.0, 28.0],
            ),
            (
                "short_batch_fixed_overhead",
                vec![22.0, 22.0, 22.0, 22.0, 22.0, 22.0, 22.0, 22.0, 22.0, 10.0],
            ),
        ] {
            let mut timing = ReviewTiming {
                attempt: "a1".into(),
                context: "model:low".into(),
                requests: durations
                    .iter()
                    .enumerate()
                    .map(|(i, _)| ReviewRequestTiming {
                        plan: ReviewRequestPlan {
                            id: format!("r{i}"),
                            fragments: if name == "short_batch_fixed_overhead" && i == 9 {
                                vec![36]
                            } else {
                                (i * 4..i * 4 + 4).collect()
                            },
                            input_bytes: if name == "short_batch_fixed_overhead" && i == 9 {
                                25
                            } else {
                                100
                            },
                        },
                        started_at_millis: None,
                        elapsed_seconds: None,
                        succeeded: None,
                    })
                    .collect(),
            };
            for checkpoint in 0..durations.len() {
                let actual: f64 = durations[checkpoint..].iter().sum();
                let forecast = timing.forecast(0.0);
                let relative_error =
                    forecast.map(|(predicted, _)| (predicted - actual).abs() / actual);
                println!(
                    "{}",
                    serde_json::json!({
                        "fixture": name, "checkpoint": checkpoint, "region": if checkpoint < 3 { "early" } else if checkpoint >= 8 { "short_tail" } else { "middle" },
                        "pred_remaining": forecast.map(|p| p.0), "actual_remaining": actual, "relative_error": relative_error,
                    })
                );
                timing.requests[checkpoint].started_at_millis = Some(1);
                for elapsed in [durations[checkpoint] * 0.5, durations[checkpoint] * 0.9] {
                    let forecast = timing.forecast(elapsed);
                    let actual_remaining = actual - elapsed;
                    println!(
                        "{}",
                        serde_json::json!({
                            "fixture": name, "checkpoint": checkpoint, "current_elapsed": elapsed,
                            "actual_remaining": actual_remaining, "pred_remaining": forecast.map(|p| p.0),
                            "relative_error": forecast.map(|p| (p.0 - actual_remaining).abs() / actual_remaining),
                            "region": if checkpoint < 3 { "early" } else if checkpoint >= 8 { "short_tail" } else { "middle" },
                        })
                    );
                }
                if name == "stable" && checkpoint >= 3 {
                    assert_eq!(relative_error, Some(0.0));
                }
                if checkpoint < 3 {
                    assert!(forecast.is_none());
                }
                timing.requests[checkpoint].succeeded = Some(true);
                timing.requests[checkpoint].elapsed_seconds = Some(durations[checkpoint]);
            }
            assert!(timing.forecast(0.0).is_none());
        }
    }

    #[test]
    fn unmatched_short_tail_never_inherits_full_batch_latency() {
        let timing = ReviewTiming {
            attempt: "a1".into(),
            context: "model:low".into(),
            requests: (0..5)
                .map(|i| ReviewRequestTiming {
                    plan: ReviewRequestPlan {
                        id: format!("r{i}"),
                        fragments: if i == 4 {
                            vec![32, 33]
                        } else {
                            (i * 8..i * 8 + 8).collect()
                        },
                        input_bytes: 1000,
                    },
                    started_at_millis: (i == 3).then_some(1),
                    elapsed_seconds: (i < 3).then_some(22.0),
                    succeeded: (i < 3).then_some(true),
                })
                .collect(),
        };
        assert_eq!(timing.typical_request(&timing.requests[3].plan), Some(22.0));
        assert!(timing.typical_request(&timing.requests[4].plan).is_none());
        for elapsed in [0.0, 11.0, 19.8] {
            assert!(timing.forecast(elapsed).is_none());
        }
        let mut byte_mismatch = timing;
        byte_mismatch.requests[4].plan.fragments = (32..40).collect();
        byte_mismatch.requests[4].plan.input_bytes = 100;
        assert!(byte_mismatch.forecast(0.0).is_none());
    }

    #[test]
    fn request_forecast_rejects_unknown_size_stale_and_failed_samples() {
        let mut timing = ReviewTiming {
            attempt: "a1".into(),
            context: "model:low".into(),
            requests: (0..5)
                .map(|i| ReviewRequestTiming {
                    plan: ReviewRequestPlan {
                        id: format!("r{i}"),
                        fragments: vec![i],
                        input_bytes: 100,
                    },
                    started_at_millis: None,
                    elapsed_seconds: (i < 3).then_some(22.0),
                    succeeded: (i < 3).then_some(true),
                })
                .collect(),
        };
        timing.requests[3].started_at_millis = Some(1);
        assert_eq!(timing.forecast(18.0), Some((26.0, 22.0)));
        assert!(timing.forecast(22.0).is_none());
        assert!(timing.forecast(24.0).is_none());
        assert!(timing.forecast(50.0).is_none());
        timing.requests[4].plan.input_bytes = 1000;
        assert!(timing.forecast(0.0).is_none());
        timing.requests[4].plan.input_bytes = 100;
        timing.requests[0].succeeded = Some(false);
        assert!(timing.forecast(0.0).is_none());
    }

    #[test]
    fn review_usage_is_persisted_once_and_survives_reopening() {
        let (root, handle) = setup();
        let telemetry = crate::llm::ReviewTelemetry {
            requested_model: Some("test-model".into()),
            requested_reasoning_effort: Some("low".into()),
            model: None,
            reasoning_effort: None,
            usage: Some(crate::llm::TokenUsage {
                input_tokens: 120,
                output_tokens: 30,
                cached_input_tokens: Some(50),
                cache_write_input_tokens: None,
                reasoning_output_tokens: None,
            }),
        };
        handle
            .record_review("request-1", telemetry.clone())
            .unwrap();
        let revision = handle.snapshot().unwrap().revision;
        handle
            .record_review("request-1", telemetry.clone())
            .unwrap();
        assert_eq!(handle.snapshot().unwrap().revision, revision);
        let reopened = Handle::open(root.path(), &workflow::status(root.path()).unwrap()).unwrap();
        let snapshot = reopened.snapshot().unwrap();
        assert_eq!(snapshot.review_requests.len(), 1);
        assert_eq!(snapshot.stages["review"].review, Some(telemetry.clone()));
        let mut conflicting = telemetry;
        conflicting.usage.as_mut().unwrap().input_tokens = 121;
        assert!(reopened.record_review("request-1", conflicting).is_err());
        assert_eq!(reopened.snapshot().unwrap().review_requests.len(), 1);
        let mut old = serde_json::to_value(snapshot).unwrap();
        old.as_object_mut().unwrap().remove("review_requests");
        let legacy: Snapshot = serde_json::from_value(old).unwrap();
        assert!(legacy.review_requests.is_empty());
    }

    #[test]
    fn metadata_records_ordered_roles_and_effective_sequential_mode() {
        let (root, handle) = setup();
        let mut state = workflow::status(root.path()).unwrap();
        state.asr_roles = vec!["flix".into(), "primeline".into()];
        fs::write(
            workflow::state_path(root.path()),
            serde_json::to_vec(&state).unwrap(),
        )
        .unwrap();
        let mut config: crate::config::Config = serde_json::from_value(serde_json::json!({
            "models": [],
            "asr": {
                "flix": {"program": "python3", "script": "flix.py"},
                "primeline": {"program": "python3", "script": "primeline.py"}
            },
            "diarization": {"program": "python3", "script": "diarization.py"}
        }))
        .unwrap();
        handle.set_metadata(&config, false).unwrap();
        let metadata = handle.snapshot().unwrap().metadata;
        assert_eq!(
            metadata["asr_roles"],
            serde_json::json!(["flix", "primeline"])
        );
        assert_eq!(metadata["sequential_asr"], false);
        assert_eq!(metadata["models"].as_object().unwrap().len(), 2);

        handle.set_metadata(&config, true).unwrap();
        assert_eq!(handle.snapshot().unwrap().metadata["sequential_asr"], true);
        config.resources.sequential_asr_roles = true;
        handle.set_metadata(&config, false).unwrap();
        assert_eq!(handle.snapshot().unwrap().metadata["sequential_asr"], true);
    }

    #[test]
    fn cached_warning_remains_visible_until_stage_reruns_successfully() {
        let (root, handle) = setup();
        handle
            .cached_warning("asr:primeline", "cached ASR model unavailable")
            .unwrap();
        assert_eq!(
            handle.snapshot().unwrap().stages["asr:primeline"]
                .detail
                .as_deref(),
            Some("cached ASR model unavailable")
        );
        let state = workflow::status(root.path()).unwrap();
        let reopened = Handle::open(root.path(), &state).unwrap();
        reopened.reconcile(&state).unwrap();
        assert_eq!(
            reopened.snapshot().unwrap().stages["asr:primeline"]
                .detail
                .as_deref(),
            Some("cached ASR model unavailable")
        );
        reopened.begin_stage("asr:primeline").unwrap();
        assert!(
            reopened.snapshot().unwrap().stages["asr:primeline"]
                .detail
                .is_none()
        );
        reopened.finish_stage("asr:primeline").unwrap();
        assert!(
            reopened.snapshot().unwrap().stages["asr:primeline"]
                .detail
                .is_none()
        );
    }

    fn control(id: &str, action: ControlAction) -> ControlRequest {
        ControlRequest {
            version: 1,
            request_id: id.into(),
            expected_revision: None,
            initiator: Initiator::User,
            reason: "reviewed".into(),
            evidence: vec![],
            confirmed: true,
            action,
        }
    }

    #[test]
    fn resource_restarts_preserve_scope_history_and_runtime_budget() {
        let (root, handle) = setup();
        let step = "asr:primeline";
        handle
            .set_units(step, &[0, 1, 2, 3, 4], "fragments")
            .unwrap();
        let failed = handle.begin_stage(step).unwrap();
        handle.unit_done(step, 0).unwrap();
        handle
            .fail_stage(step, State::Failed, "out of memory")
            .unwrap();
        let restart = handle
            .plan_restart(
                step,
                &[2, 4],
                RetryParameters {
                    threads: Some(1),
                    max_in_flight: Some(1),
                },
                "reduce resource usage",
                vec![serde_json::json!({"oom":true})],
            )
            .unwrap();
        assert_eq!(handle.begin_stage(step).unwrap(), restart);
        assert!(handle.unit_done(step, 0).is_err());
        let snapshot = handle.snapshot().unwrap();
        assert_eq!(snapshot.attempts[&failed].status, State::Failed);
        assert_eq!(snapshot.attempts[&failed].done, BTreeSet::from([0]));
        assert!(
            snapshot.attempts[&failed]
                .artifact
                .as_ref()
                .unwrap()
                .path
                .join("primeline/00000.json")
                .is_file()
        );
        assert!(snapshot.attempts[&restart].dependencies.contains(&failed));
        assert_eq!(snapshot.attempts[&restart].fragments, [2, 4]);
        assert_eq!(
            snapshot
                .attempts
                .values()
                .filter(|attempt| attempt.auto_retry)
                .count(),
            1
        );
        let decision = snapshot.decisions.last().unwrap();
        assert!(
            matches!(&decision.initiator, Initiator::Rule { rule } if rule == "resource-recovery")
        );
        assert_eq!(decision.evidence.last().unwrap()["failed_attempt"], failed);
        handle.record_runtime(&restart, 10).unwrap();
        let revision = handle.snapshot().unwrap().revision;
        handle.record_runtime(&restart, 10).unwrap();
        assert_eq!(handle.snapshot().unwrap().revision, revision);
        handle.record_runtime(&restart, 20).unwrap();
        handle.record_runtime(&restart, 5).unwrap();
        handle.unit_done(step, 2).unwrap();
        handle.unit_done(step, 4).unwrap();
        handle.finish_stage(step).unwrap();
        assert_eq!(handle.snapshot().unwrap().auto_runtime_seconds, 20);
        let reopened = Handle::open(root.path(), &workflow::status(root.path()).unwrap()).unwrap();
        assert_eq!(reopened.snapshot().unwrap().auto_runtime_seconds, 20);
        reopened.begin_stage(step).unwrap();
        reopened
            .fail_stage(step, State::Failed, "out of memory")
            .unwrap();
        let next = reopened
            .plan_restart(
                step,
                &[4],
                RetryParameters::default(),
                "recover remaining fragment",
                vec![],
            )
            .unwrap();
        reopened.begin_stage(step).unwrap();
        reopened.record_runtime(&next, 580).unwrap();
        assert!(reopened.cancelled(step).unwrap());
        let snapshot = reopened.snapshot().unwrap();
        assert_eq!(snapshot.auto_runtime_seconds, 600);
        assert_eq!(snapshot.attempts[&next].status, State::Cancelled);
        assert!(
            reopened
                .plan_restart(
                    step,
                    &[4],
                    RetryParameters::default(),
                    "budget cannot be overridden",
                    vec![]
                )
                .is_err()
        );
    }

    #[test]
    fn imported_graph_replay_and_persistent_skip() {
        let (root, handle) = setup();
        let initial = handle.snapshot().unwrap();
        let asr = initial.stages["asr:primeline"]
            .selected_attempt
            .as_ref()
            .unwrap();
        assert_eq!(
            initial.attempts[asr].dependencies,
            vec![initial.stages["chunks"].selected_attempt.clone().unwrap()]
        );
        let request = control(
            "skip-1",
            ControlAction::Skip {
                step: "asr:primeline".into(),
            },
        );
        let receipt = enqueue(root.path(), &request).unwrap();
        assert_eq!(receipt.state, "queued");
        assert_eq!(
            enqueue(root.path(), &request).unwrap().revision,
            receipt.revision
        );
        assert!(!handle.is_skipped("asr:primeline").unwrap());
        handle.apply_controls().unwrap();
        assert!(handle.is_skipped("asr:primeline").unwrap());
        assert_eq!(
            workflow::status(root.path()).unwrap().stages["asr:primeline"].status,
            State::Skipped
        );
        assert_eq!(
            handle.snapshot().unwrap().stages["review"].status,
            State::Stale
        );
        let reopened = Handle::open(root.path(), &workflow::status(root.path()).unwrap()).unwrap();
        assert!(reopened.is_skipped("asr:primeline").unwrap());
        let restore = control(
            "restore-1",
            ControlAction::Restore {
                step: "asr:primeline".into(),
            },
        );
        enqueue(root.path(), &restore).unwrap();
        reopened.apply_controls().unwrap();
        assert!(!reopened.is_skipped("asr:primeline").unwrap());
        let snapshot = reopened.snapshot().unwrap();
        let page = events(root.path(), 0, 2).unwrap();
        assert_eq!(page.len(), 2);
        let continuation = events(root.path(), page[1].sequence, 100).unwrap();
        assert_eq!(continuation.last().unwrap().sequence, snapshot.revision);
        assert!(
            page.into_iter()
                .chain(continuation)
                .map(|e| e.sequence)
                .eq(1..=snapshot.revision)
        );
    }

    #[test]
    fn scoped_retries_lineage_budget_and_selection() {
        let (root, handle) = setup();
        handle
            .set_units("asr:primeline", &[0, 2, 4], "windows")
            .unwrap();
        assert!(handle.unit_done("asr:primeline", 7).is_err());
        handle.unit_done("asr:primeline", 2).unwrap();
        let one_done = handle.snapshot().unwrap().revision;
        handle.unit_done("asr:primeline", 2).unwrap();
        assert_eq!(handle.snapshot().unwrap().revision, one_done);
        assert_eq!(
            handle.snapshot().unwrap().stages["asr:primeline"]
                .done
                .len(),
            1
        );
        assert!(
            handle
                .numeric_progress("chunks", 101, Some(100), "clips")
                .is_err()
        );
        handle
            .numeric_progress("chunks", 1, Some(100), "clips")
            .unwrap();
        assert_ne!(
            handle.snapshot().unwrap().stages["chunks"].numeric_done,
            100
        );
        let old = handle.snapshot().unwrap().stages["asr:primeline"]
            .selected_attempt
            .clone()
            .unwrap();
        let make_retry = |id: &str| {
            control(
                id,
                ControlAction::Retry {
                    step: "asr:primeline".into(),
                    fragments: vec![2],
                    parameters: RetryParameters {
                        threads: Some(2),
                        max_in_flight: Some(1),
                    },
                },
            )
        };
        assert!(
            enqueue(
                root.path(),
                &control(
                    "bad",
                    ControlAction::Retry {
                        step: "asr:primeline".into(),
                        fragments: vec![3],
                        parameters: RetryParameters::default()
                    }
                )
            )
            .is_err()
        );
        enqueue(root.path(), &make_retry("retry-1")).unwrap();
        handle.apply_controls().unwrap();
        let work = handle.pending_retries().unwrap().pop().unwrap();
        assert_eq!(work.fragments, [2]);
        assert!(
            handle.snapshot().unwrap().attempts[&work.attempt_id]
                .dependencies
                .contains(&old)
        );
        handle.begin_retry(&work.attempt_id).unwrap();
        assert!(handle.retry_unit_done(&work.attempt_id, 3).is_err());
        let folder = handle.retry_output(&work.attempt_id);
        fs::create_dir_all(&folder).unwrap();
        fs::write(
            folder.join("00002.json"),
            br#"{"text":"new","language":"de","segments":[]}"#,
        )
        .unwrap();
        handle.retry_unit_cached(&work.attempt_id, 2).unwrap();
        assert!(
            handle.snapshot().unwrap().stages[&work.step]
                .cached_units
                .contains(&2)
        );
        handle.retry_unit_done(&work.attempt_id, 2).unwrap();
        handle.finish_retry(&work.attempt_id).unwrap();
        assert_eq!(
            handle.snapshot().unwrap().stages["asr:primeline"]
                .selected_attempt
                .as_deref(),
            Some(old.as_str())
        );
        fs::write(root.path().join("review-flags.json"), b"[]").unwrap();
        fs::create_dir_all(root.path().join("reviews")).unwrap();
        fs::write(root.path().join("reviews/00000.json"), b"{}").unwrap();
        fs::write(root.path().join("source.json"), b"{}").unwrap();
        fs::write(root.path().join("source.txt"), b"old transcript").unwrap();
        let old_review = handle.snapshot().unwrap().stages["review"]
            .selected_attempt
            .clone()
            .unwrap();
        handle.select_retry(&work.attempt_id).unwrap();
        assert!(
            fs::read_to_string(root.path().join("primeline/00002.json"))
                .unwrap()
                .contains("new")
        );
        assert!(
            fs::read_to_string(root.path().join("primeline/00000.json"))
                .unwrap()
                .contains("old")
        );
        assert!(
            root.path()
                .join("attempts/review/1/reviews/00000.json")
                .exists()
        );
        assert!(root.path().join("attempts/export/1/source.txt").exists());
        assert_eq!(
            handle.snapshot().unwrap().attempts[&old_review]
                .artifact
                .as_ref()
                .unwrap()
                .path,
            root.path().join("attempts/review/1")
        );
        enqueue(
            root.path(),
            &control(
                "published-select",
                ControlAction::Select {
                    attempt_id: work.attempt_id.clone(),
                },
            ),
        )
        .unwrap();
        handle.apply_controls().unwrap();
        let projected = workflow::status(root.path()).unwrap();
        assert_eq!(projected.stages["asr:primeline"].attempts, 2);
        assert_eq!(projected.stages["review"].status, State::Stale);
        let snapshot = handle.snapshot().unwrap();
        assert_eq!(
            snapshot.attempts[&work.attempt_id]
                .artifact
                .as_ref()
                .unwrap()
                .base_attempt
                .as_deref(),
            Some(old.as_str())
        );
        assert_eq!(snapshot.stages["review"].status, State::Stale);

        for index in 0..3 {
            let mut automatic = make_retry(&format!("auto-{index}"));
            automatic.initiator = Initiator::Rule {
                rule: "quality-v1".into(),
            };
            enqueue(root.path(), &automatic).unwrap();
            handle.apply_controls().unwrap();
        }
        let mut over_budget = make_retry("auto-3");
        over_budget.initiator = Initiator::Rule {
            rule: "quality-v1".into(),
        };
        assert!(enqueue(root.path(), &over_budget).is_err());
        handle
            .transact(|s| {
                s.snapshot.auto_runtime_seconds = 600;
                emit(s, "budget_updated", None, None, None);
                Ok(())
            })
            .unwrap();
        let mut automatic = make_retry("auto-runtime");
        automatic.initiator = Initiator::Rule {
            rule: "quality-v1".into(),
        };
        assert!(enqueue(root.path(), &automatic).is_err());
        automatic.initiator = Initiator::Model {
            model: "m".into(),
            policy_version: "v1".into(),
            confidence: Some(f64::NAN),
        };
        assert!(enqueue(root.path(), &automatic).is_err());
    }

    #[test]
    fn stale_revision_and_invalid_request_do_not_enter_journal() {
        let (root, handle) = setup();
        let before = handle.snapshot().unwrap().revision;
        let mut request = control(
            "bad-id",
            ControlAction::Skip {
                step: "chunks".into(),
            },
        );
        request.expected_revision = Some(before + 1);
        assert!(enqueue(root.path(), &request).is_err());
        request.expected_revision = Some(before);
        request.confirmed = false;
        assert!(enqueue(root.path(), &request).is_err());
        assert_eq!(handle.snapshot().unwrap().revision, before);
    }

    #[test]
    fn archived_legacy_attempts_remain_addressable() {
        let root = tempfile::tempdir().unwrap();
        let archive = root.path().join("attempts").join("asr-primeline").join("1");
        fs::create_dir_all(&archive).unwrap();
        fs::write(archive.join("00000.json"), b"{\"text\":\"old\"}").unwrap();
        let stages = BTreeMap::from([(
            "asr:primeline".into(),
            Stage {
                status: State::Ready,
                attempts: 2,
                fingerprint: "v1".into(),
                output_sha256: Some("current".into()),
                warning: None,
                detail: None,
            },
        )]);
        let status = ProjectStatus {
            schema_version: 2,
            input: root.path().join("source.mp3"),
            input_sha256: "input".into(),
            export_stem: Some("source".into()),
            stages,
            asr_roles: vec!["primeline".into()],
            alignment: None,
            recording_language: None,
            processing: None,
        };
        let handle = Handle::open(root.path(), &status).unwrap();
        let snapshot = handle.snapshot().unwrap();
        let attempts = snapshot
            .attempts
            .values()
            .filter(|a| a.step == "asr:primeline")
            .collect::<Vec<_>>();
        assert_eq!(attempts.len(), 2);
        assert!(attempts.iter().any(|attempt| {
            attempt
                .artifact
                .as_ref()
                .is_some_and(|artifact| artifact.path == archive)
        }));
        assert!(snapshot.stages["asr:primeline"].selected_attempt.is_some());
    }

    #[test]
    fn finishing_a_handle_projects_the_legacy_stage_immediately() {
        let (root, handle) = setup();
        fs::write(root.path().join("audio.wav"), b"new normalized audio").unwrap();
        let previous = handle.snapshot().unwrap().stages["audio"]
            .selected_attempt
            .clone();
        handle.begin_stage("audio").unwrap();
        handle.finish_stage("audio").unwrap();
        let stage = &workflow::status(root.path()).unwrap().stages["audio"];
        assert_eq!(stage.status, State::Ready);
        assert_eq!(stage.attempts, 2);
        let selected = handle.snapshot().unwrap().stages["audio"]
            .selected_attempt
            .clone();
        assert_ne!(selected, previous);
        assert_eq!(
            handle.snapshot().unwrap().attempts[&selected.unwrap()]
                .artifact
                .as_ref()
                .unwrap()
                .sha256,
            stage.output_sha256.clone().unwrap()
        );
    }

    #[test]
    fn checks_link_only_existing_attempts_and_cannot_override_user_skip() {
        let (root, handle) = setup();
        handle.set_units("asr:primeline", &[1], "windows").unwrap();
        let parent = handle.snapshot().unwrap().stages["asr:primeline"]
            .selected_attempt
            .clone()
            .unwrap();
        let check = control(
            "check-1",
            ControlAction::AddCheck {
                step: "asr:primeline".into(),
                dependencies: vec![parent.clone()],
                fragments: vec![1],
            },
        );
        enqueue(root.path(), &check).unwrap();
        handle.apply_controls().unwrap();
        let snapshot = handle.snapshot().unwrap();
        let child = snapshot
            .attempts
            .values()
            .find(|a| a.kind == "check")
            .unwrap();
        assert_eq!(child.dependencies, [parent]);
        assert!(handle.pending_retries().unwrap().is_empty());
        let invalid = control(
            "check-cycle",
            ControlAction::AddCheck {
                step: "asr:primeline".into(),
                dependencies: vec!["a999".into()],
                fragments: vec![1],
            },
        );
        assert!(enqueue(root.path(), &invalid).is_err());
        enqueue(
            root.path(),
            &control(
                "skip-check",
                ControlAction::Skip {
                    step: "asr:primeline".into(),
                },
            ),
        )
        .unwrap();
        handle.apply_controls().unwrap();
        let mut automatic = control(
            "restore-rule",
            ControlAction::Restore {
                step: "asr:primeline".into(),
            },
        );
        automatic.initiator = Initiator::Rule {
            rule: "quality-v1".into(),
        };
        assert!(enqueue(root.path(), &automatic).is_err());
        assert!(handle.is_skipped("asr:primeline").unwrap());
    }

    #[test]
    fn quality_inputs_and_selection_preserve_exact_artifact_versions() {
        let (root, handle) = setup();
        handle
            .set_units("asr:primeline", &[0, 1, 2, 3, 4], "windows")
            .unwrap();
        let original = handle.snapshot().unwrap().stages["asr:primeline"]
            .selected_attempt
            .clone()
            .unwrap();
        enqueue(
            root.path(),
            &control(
                "retry-version",
                ControlAction::Retry {
                    step: "asr:primeline".into(),
                    fragments: vec![2],
                    parameters: RetryParameters::default(),
                },
            ),
        )
        .unwrap();
        handle.apply_controls().unwrap();
        let retry = handle.pending_retries().unwrap().pop().unwrap();
        enqueue(
            root.path(),
            &control(
                "check-old-version",
                ControlAction::AddCheck {
                    step: "asr:primeline".into(),
                    dependencies: vec![original.clone()],
                    fragments: vec![2],
                },
            ),
        )
        .unwrap();
        handle.apply_controls().unwrap();
        handle.begin_retry(&retry.attempt_id).unwrap();
        let folder = handle.retry_output(&retry.attempt_id);
        fs::create_dir_all(&folder).unwrap();
        fs::write(
            folder.join("00002.json"),
            br#"{"text":"new","language":"de","segments":[]}"#,
        )
        .unwrap();
        handle.retry_unit_done(&retry.attempt_id, 2).unwrap();
        handle.finish_retry(&retry.attempt_id).unwrap();
        handle.select_retry(&retry.attempt_id).unwrap();
        let check = handle.pending_checks().unwrap().pop().unwrap();
        assert!(check.step.starts_with("check:"));
        assert!(
            fs::read_to_string(check.input_folders["primeline"].join("00002.json"))
                .unwrap()
                .contains("old")
        );
        handle.begin_check(&check.attempt_id).unwrap();
        let report = crate::quality::inspect_inputs(
            root.path(),
            &crate::quality::Settings::default(),
            false,
            Some(&check.fragments),
            Some(&check.input_folders),
            &|index| handle.check_unit_done(&check.attempt_id, index),
        )
        .unwrap();
        assert_eq!(report.windows.len(), 1);
        assert_eq!(report.windows[0].index, 2);
        let report_file = folder.join("quality.json");
        fs::write(&report_file, serde_json::to_vec(&report).unwrap()).unwrap();
        handle
            .finish_check(&check.attempt_id, &report_file)
            .unwrap();
        assert_eq!(
            handle.snapshot().unwrap().stages[&check.step].status,
            State::Ready
        );
        handle.select_retry(&original).unwrap();
        assert!(
            fs::read_to_string(root.path().join("primeline/00002.json"))
                .unwrap()
                .contains("old")
        );
        assert!(
            fs::read_to_string(folder.join("00002.json"))
                .unwrap()
                .contains("new")
        );
        assert_eq!(
            handle.snapshot().unwrap().stages["asr:primeline"]
                .selected_attempt
                .as_deref(),
            Some(original.as_str())
        );
    }

    fn paired_asr_stage(root: &Path, handle: &Handle) -> Result<String> {
        handle.set_units("asr:primeline", &[0, 1, 2, 3, 4], "windows")?;
        for index in [0, 2] {
            fs::write(
                root.join("primeline")
                    .join(format!("{index:05}.json.alignment.json")),
                test_tdt("old", b"old TDT")?,
            )?;
        }
        fs::write(root.join("primeline/stderr.log"), b"unused worker log")?;
        fs::create_dir(root.join("primeline/diagnostics"))?;
        fs::write(root.join("primeline/diagnostics/large.bin"), [0u8; 4096])?;
        let id = handle.begin_stage("asr:primeline")?;
        handle.finish_stage("asr:primeline")?;
        Ok(id)
    }

    fn plan_check(
        handle: &Handle,
        request: &str,
        dependencies: Vec<String>,
        fragments: Vec<usize>,
    ) -> Result<String> {
        let before = handle.snapshot()?;
        enqueue(
            &handle.root,
            &control(
                request,
                ControlAction::AddCheck {
                    step: "asr:primeline".into(),
                    dependencies,
                    fragments,
                },
            ),
        )?;
        handle.apply_controls()?;
        Ok(handle
            .snapshot()?
            .attempts
            .values()
            .find(|attempt| attempt.kind == "check" && !before.attempts.contains_key(&attempt.id))
            .context("check was not created")?
            .id
            .clone())
    }

    fn plan_retry(handle: &Handle, request: &str, index: usize) -> Result<RetryWork> {
        enqueue(
            &handle.root,
            &control(
                request,
                ControlAction::Retry {
                    step: "asr:primeline".into(),
                    fragments: vec![index],
                    parameters: RetryParameters::default(),
                },
            ),
        )?;
        handle.apply_controls()?;
        handle
            .pending_retries()?
            .pop()
            .context("retry was not created")
    }

    fn write_retry(
        handle: &Handle,
        work: &RetryWork,
        text: &str,
        companion: Option<&[u8]>,
    ) -> Result<()> {
        handle.begin_retry(&work.attempt_id)?;
        let folder = handle.retry_output(&work.attempt_id);
        fs::create_dir_all(&folder)?;
        for index in &work.fragments {
            fs::write(
                folder.join(format!("{index:05}.json")),
                serde_json::to_vec(&serde_json::json!({
                    "text": text, "language": "de", "segments": [],
                }))?,
            )?;
            if let Some(companion) = companion {
                fs::write(
                    folder.join(format!("{index:05}.json.alignment.json")),
                    test_tdt(text, companion)?,
                )?;
            }
            handle.retry_unit_done(&work.attempt_id, *index)?;
        }
        Ok(())
    }

    fn test_tdt(text: &str, tag: &[u8]) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec(&serde_json::json!({
            "source_text_sha256": hex::encode(sha2::Sha256::digest(text.as_bytes())),
            "test_tag": std::str::from_utf8(tag)?,
        }))?)
    }

    fn tdt_tag(path: &Path) -> Result<String> {
        let value: serde_json::Value = serde_json::from_slice(&fs::read(path)?)?;
        Ok(value["test_tag"]
            .as_str()
            .context("missing companion test tag")?
            .to_owned())
    }

    #[test]
    fn asr_snapshot_excludes_logs_and_reuses_recovery_bytes() -> Result<()> {
        use std::os::unix::fs::MetadataExt;
        let (root, handle) = setup();
        let id = paired_asr_stage(root.path(), &handle)?;
        let snapshot = handle.snapshot()?;
        let artifact = snapshot.attempts[&id].artifact.as_ref().unwrap();
        let folder = artifact.path.join("primeline");
        assert_eq!(fs::read_dir(&folder)?.count(), 7);
        assert!(!folder.join("stderr.log").exists());
        assert!(!folder.join("diagnostics").exists());
        assert_eq!(
            tdt_tag(&folder.join("00002.json.alignment.json"))?,
            "old TDT"
        );
        assert_eq!(
            crate::core::hash_file(&artifact.path.join(ASR_VERSION_MANIFEST))?,
            artifact.sha256
        );
        let (stage_hash, fingerprint) =
            workflow::completed_stage_artifact(root.path(), "asr:primeline")?;
        assert_ne!(artifact.sha256, stage_hash);
        assert_eq!(
            workflow::status(root.path())?.stages["asr:primeline"]
                .output_sha256
                .as_deref(),
            Some(stage_hash.as_str())
        );
        let metadata = fs::metadata(folder.join("00002.json"))?;
        let recovered = freeze_asr(
            root.path(),
            "asr:primeline",
            &id,
            &fingerprint,
            &stage_hash,
            None,
        )?;
        assert_eq!(recovered.sha256, artifact.sha256);
        assert_eq!(
            fs::metadata(folder.join("00002.json"))?.ino(),
            metadata.ino()
        );
        fs::write(
            root.path().join("primeline/00002.json"),
            br#"{"text":"changed","language":"de","segments":[]}"#,
        )?;
        assert!(
            freeze_asr(
                root.path(),
                "asr:primeline",
                &id,
                &fingerprint,
                &stage_hash,
                None
            )
            .is_err()
        );
        assert!(fs::read_to_string(folder.join("00002.json"))?.contains("old"));
        Ok(())
    }

    #[test]
    fn checks_reuse_immutable_source_and_consume_only_declared_subset() -> Result<()> {
        use std::os::unix::fs::MetadataExt;
        let (root, handle) = setup();
        let original = paired_asr_stage(root.path(), &handle)?;
        let check_id = plan_check(&handle, "json-subset", vec![original.clone()], vec![2])?;
        let check = handle
            .pending_checks()?
            .into_iter()
            .find(|work| work.attempt_id == check_id)
            .unwrap();
        let input = &check.input_folders["primeline"];
        assert_eq!(
            input,
            &handle.snapshot()?.attempts[&original]
                .artifact
                .as_ref()
                .unwrap()
                .path
                .join("primeline")
        );
        assert!(!root.path().join(".execution/check-inputs").exists());
        let metadata = fs::metadata(input.join("00002.json"))?;
        let retry = plan_retry(&handle, "new-subset-version", 2)?;
        write_retry(&handle, &retry, "new", Some(b"new TDT"))?;
        handle.finish_retry(&retry.attempt_id)?;
        handle.select_retry(&retry.attempt_id)?;
        let reused = handle
            .pending_checks()?
            .into_iter()
            .find(|work| work.attempt_id == check_id)
            .unwrap();
        assert_eq!(reused.input_folders, check.input_folders);
        assert_eq!(
            fs::metadata(input.join("00002.json"))?.ino(),
            metadata.ino()
        );
        assert_eq!(
            fs::metadata(input.join("00002.json"))?.modified()?,
            metadata.modified()?
        );
        assert!(fs::read_to_string(input.join("00002.json"))?.contains("old"));
        handle.begin_check(&check_id)?;
        let report = crate::quality::inspect_inputs(
            root.path(),
            &crate::quality::Settings::default(),
            false,
            Some(&check.fragments),
            Some(&check.input_folders),
            &|index| handle.check_unit_done(&check_id, index),
        )?;
        assert_eq!(report.windows.len(), 1);
        assert_eq!(report.windows[0].index, 2);
        assert_eq!(
            report.sources["primeline/00002.json"],
            crate::core::hash_file(&input.join("00002.json"))?
        );
        assert!(!report.sources.contains_key("primeline/00000.json"));
        assert_eq!(
            handle.snapshot()?.stages["asr:primeline"]
                .selected_attempt
                .as_deref(),
            Some(retry.attempt_id.as_str())
        );
        Ok(())
    }

    #[test]
    fn check_inputs_reject_source_metadata_subset_and_cache_tampering() -> Result<()> {
        for damage in [
            "source",
            "metadata",
            "deleted_metadata",
            "cache",
            "extra",
            "symlink",
            "missing",
        ] {
            let (_root, handle) = setup();
            handle.set_units("asr:primeline", &[0, 1, 2, 3, 4], "windows")?;
            let original = handle.snapshot()?.stages["asr:primeline"]
                .selected_attempt
                .clone()
                .unwrap();
            let retry = plan_retry(&handle, "mixed-cache-version", 2)?;
            write_retry(&handle, &retry, "new", None)?;
            handle.finish_retry(&retry.attempt_id)?;
            handle.select_retry(&retry.attempt_id)?;
            let selected = retry.attempt_id;
            plan_check(&handle, "tamper-check", vec![selected.clone()], vec![0, 2])?;
            let check = handle.pending_checks()?.pop().unwrap();
            let snapshot = handle.snapshot()?;
            let artifact = snapshot.attempts[&selected].artifact.as_ref().unwrap();
            let base_artifact = snapshot.attempts[&original].artifact.as_ref().unwrap();
            assert_eq!(fs::read_dir(&check.input_folders["primeline"])?.count(), 2);
            let cached = check.input_folders["primeline"].join("00002.json");
            match damage {
                "source" => fs::write(base_artifact.path.join("primeline/00000.json"), b"changed")?,
                "metadata" => fs::write(artifact.path.join(ASR_VERSION_MANIFEST), b"{}")?,
                "deleted_metadata" => fs::remove_file(artifact.path.join(ASR_VERSION_MANIFEST))?,
                "cache" => fs::write(&cached, b"changed")?,
                "extra" => fs::write(
                    check.input_folders["primeline"].join("00003.json"),
                    b"unrequested",
                )?,
                "missing" => fs::remove_file(base_artifact.path.join("primeline/00000.json"))?,
                "symlink" => {
                    fs::remove_file(&cached)?;
                    std::os::unix::fs::symlink(artifact.path.join("00002.json"), &cached)?;
                }
                _ => unreachable!(),
            }
            assert!(
                handle.pending_checks().is_err(),
                "accepted {damage} tampering"
            );
        }
        Ok(())
    }

    #[test]
    fn checks_reject_ambiguous_versions_and_missing_declared_fragment() -> Result<()> {
        let (root, handle) = setup();
        let first = handle.snapshot()?.stages["asr:primeline"]
            .selected_attempt
            .clone()
            .unwrap();
        let second = paired_asr_stage(root.path(), &handle)?;
        plan_check(
            &handle,
            "ambiguous-inputs",
            vec![first, second.clone()],
            vec![2],
        )?;
        assert!(
            handle
                .pending_checks()
                .unwrap_err()
                .to_string()
                .contains("ambiguous ASR versions")
        );
        let mut snapshot = handle.snapshot()?;
        let mut check = snapshot
            .attempts
            .values()
            .find(|attempt| attempt.kind == "check")
            .unwrap()
            .clone();
        let partial = freeze_asr(
            root.path(),
            "asr:primeline",
            "a999",
            "asr:primeline",
            "",
            Some(&BTreeSet::from([1])),
        )?;
        let mut input = snapshot.attempts[&second].clone();
        input.id = "a999".into();
        input.artifact = Some(partial);
        snapshot.attempts.insert(input.id.clone(), input);
        check.dependencies = vec!["a999".into()];
        assert!(
            check_inputs(root.path(), &snapshot, &check)
                .unwrap_err()
                .to_string()
                .contains("no fragment 2")
        );
        check.dependencies = vec![snapshot.stages["audio"].selected_attempt.clone().unwrap()];
        assert!(
            check_inputs(root.path(), &snapshot, &check)
                .unwrap_err()
                .to_string()
                .contains("concrete ASR artifact")
        );
        Ok(())
    }

    #[test]
    fn retry_publication_pairs_companions_and_revert_preserves_versions() -> Result<()> {
        let (root, handle) = setup();
        let original = paired_asr_stage(root.path(), &handle)?;
        let paired = plan_retry(&handle, "paired-retry", 2)?;
        write_retry(&handle, &paired, "new", Some(b"new TDT"))?;
        handle.finish_retry(&paired.attempt_id)?;
        handle.select_retry(&paired.attempt_id)?;
        assert_eq!(
            tdt_tag(&root.path().join("primeline/00002.json.alignment.json"))?,
            "new TDT"
        );
        assert_eq!(
            tdt_tag(&root.path().join("primeline/00000.json.alignment.json"))?,
            "old TDT"
        );
        let unpaired = plan_retry(&handle, "unpaired-retry", 2)?;
        write_retry(&handle, &unpaired, "without emissions", None)?;
        handle.finish_retry(&unpaired.attempt_id)?;
        handle.select_retry(&unpaired.attempt_id)?;
        assert!(
            !root
                .path()
                .join("primeline/00002.json.alignment.json")
                .exists()
        );
        assert_eq!(
            tdt_tag(&root.path().join("primeline/00000.json.alignment.json"))?,
            "old TDT"
        );
        assert!(
            fs::read_to_string(root.path().join("primeline/00002.json"))?
                .contains("without emissions")
        );
        handle.select_retry(&original)?;
        assert_eq!(
            tdt_tag(&root.path().join("primeline/00002.json.alignment.json"))?,
            "old TDT"
        );
        handle.select_retry(&paired.attempt_id)?;
        assert_eq!(
            tdt_tag(&root.path().join("primeline/00002.json.alignment.json"))?,
            "new TDT"
        );
        assert!(
            fs::read_to_string(handle.retry_output(&unpaired.attempt_id).join("00002.json"))?
                .contains("without emissions")
        );
        assert_eq!(
            tdt_tag(
                &handle
                    .retry_output(&paired.attempt_id)
                    .join("00002.json.alignment.json")
            )?,
            "new TDT"
        );
        Ok(())
    }

    #[test]
    fn retry_checks_reuse_single_sources_and_only_copy_mixed_requested_json() -> Result<()> {
        use std::os::unix::fs::MetadataExt;
        let (root, handle) = setup();
        let original = paired_asr_stage(root.path(), &handle)?;
        let retry = plan_retry(&handle, "overlay-views", 2)?;
        write_retry(&handle, &retry, "new", Some(b"new TDT"))?;
        handle.finish_retry(&retry.attempt_id)?;
        handle.select_retry(&retry.attempt_id)?;
        let leaf = plan_check(
            &handle,
            "leaf-view",
            vec![retry.attempt_id.clone()],
            vec![2],
        )?;
        let inherited = plan_check(
            &handle,
            "inherited-view",
            vec![retry.attempt_id.clone()],
            vec![0],
        )?;
        let work = handle.pending_checks()?;
        assert_eq!(
            work.iter()
                .find(|check| check.attempt_id == leaf)
                .unwrap()
                .input_folders["primeline"],
            handle.retry_output(&retry.attempt_id)
        );
        assert_eq!(
            work.iter()
                .find(|check| check.attempt_id == inherited)
                .unwrap()
                .input_folders["primeline"],
            handle.snapshot()?.attempts[&original]
                .artifact
                .as_ref()
                .unwrap()
                .path
                .join("primeline")
        );
        assert!(!root.path().join(".execution/check-inputs").exists());
        let mixed = plan_check(
            &handle,
            "mixed-view",
            vec![retry.attempt_id.clone()],
            vec![0, 2],
        )?;
        let check = handle
            .pending_checks()?
            .into_iter()
            .find(|check| check.attempt_id == mixed)
            .unwrap();
        let folder = &check.input_folders["primeline"];
        let files = fs::read_dir(folder)?
            .map(|entry| Ok(entry?.file_name()))
            .collect::<Result<BTreeSet<_>>>()?;
        assert_eq!(
            files,
            BTreeSet::from([
                std::ffi::OsString::from("00000.json"),
                std::ffi::OsString::from("00002.json")
            ])
        );
        assert!(fs::read_to_string(folder.join("00000.json"))?.contains("old"));
        assert!(fs::read_to_string(folder.join("00002.json"))?.contains("new"));
        let before = fs::metadata(folder.join("00002.json"))?;
        let reused = handle
            .pending_checks()?
            .into_iter()
            .find(|check| check.attempt_id == mixed)
            .unwrap();
        assert_eq!(reused.input_folders, check.input_folders);
        let after = fs::metadata(folder.join("00002.json"))?;
        assert_eq!(before.ino(), after.ino());
        assert_eq!(before.modified()?, after.modified()?);
        handle.begin_check(&mixed)?;
        let report = crate::quality::inspect_inputs(
            root.path(),
            &crate::quality::Settings::default(),
            false,
            Some(&check.fragments),
            Some(&check.input_folders),
            &|index| handle.check_unit_done(&mixed, index),
        )?;
        assert_eq!(
            report
                .windows
                .iter()
                .map(|window| window.index)
                .collect::<Vec<_>>(),
            [0, 2]
        );
        assert_eq!(
            report.sources["primeline/00002.json"],
            crate::core::hash_file(&handle.retry_output(&retry.attempt_id).join("00002.json"))?
        );
        Ok(())
    }

    #[test]
    fn legacy_full_snapshot_digest_remains_checked_and_revertible() -> Result<()> {
        let (root, handle) = setup();
        let original = paired_asr_stage(root.path(), &handle)?;
        let artifact = handle.snapshot()?.attempts[&original]
            .artifact
            .clone()
            .unwrap();
        fs::remove_file(artifact.path.join(ASR_VERSION_MANIFEST))?;
        fs::write(
            artifact.path.join("primeline/stderr.log"),
            b"historical unused log",
        )?;
        let sha256 = hash_directory(&artifact.path)?.unwrap();
        handle.transact(|store| {
            store
                .snapshot
                .attempts
                .get_mut(&original)
                .unwrap()
                .artifact
                .as_mut()
                .unwrap()
                .sha256 = sha256;
            emit(store, "legacy_fixture", None, None, None);
            Ok(())
        })?;
        let retry = plan_retry(&handle, "legacy-base-overlay", 2)?;
        write_retry(&handle, &retry, "new", None)?;
        handle.finish_retry(&retry.attempt_id)?;
        handle.select_retry(&retry.attempt_id)?;
        let id = plan_check(
            &handle,
            "legacy-base-check",
            vec![original.clone()],
            vec![2],
        )?;
        let check = handle
            .pending_checks()?
            .into_iter()
            .find(|check| check.attempt_id == id)
            .unwrap();
        assert_eq!(
            check.input_folders["primeline"],
            artifact.path.join("primeline")
        );
        assert!(!root.path().join(".execution/check-inputs").exists());
        handle.select_retry(&original)?;
        assert_eq!(
            tdt_tag(&root.path().join("primeline/00002.json.alignment.json"))?,
            "old TDT"
        );
        assert!(!root.path().join("primeline/stderr.log").exists());
        fs::write(
            artifact.path.join("primeline/stderr.log"),
            b"tampered legacy log",
        )?;
        assert!(handle.pending_checks().is_err());
        Ok(())
    }

    #[test]
    fn new_stage_and_retry_reject_companions_bound_to_different_text() -> Result<()> {
        for kind in ["stage", "retry"] {
            for metadata in ["old_text", "missing_hash"] {
                let (root, handle) = setup();
                let original = paired_asr_stage(root.path(), &handle)?;
                let (id, folder) = if kind == "retry" {
                    let work = plan_retry(&handle, "wrong-text-retry", 2)?;
                    write_retry(&handle, &work, "changed", None)?;
                    (
                        work.attempt_id.clone(),
                        handle.retry_output(&work.attempt_id),
                    )
                } else {
                    let id = handle.begin_stage("asr:primeline")?;
                    let folder = root.path().join("primeline");
                    fs::write(
                        folder.join("00002.json"),
                        br#"{"text":"changed","language":"de","segments":[]}"#,
                    )?;
                    (id, folder)
                };
                let bytes = if metadata == "old_text" {
                    test_tdt("old", b"stale emissions")?
                } else {
                    b"{}".to_vec()
                };
                fs::write(folder.join("00002.json.alignment.json"), bytes)?;
                let result = if kind == "retry" {
                    handle.finish_retry(&id)
                } else {
                    handle.finish_stage("asr:primeline")
                };
                assert!(result.is_err(), "accepted {kind} companion with {metadata}");
                let snapshot = handle.snapshot()?;
                assert_eq!(
                    snapshot.stages["asr:primeline"].selected_attempt.as_deref(),
                    Some(original.as_str())
                );
                assert!(snapshot.attempts[&id].artifact.is_none());
                let frozen = snapshot.attempts[&original]
                    .artifact
                    .as_ref()
                    .unwrap()
                    .path
                    .join("primeline");
                assert!(fs::read_to_string(frozen.join("00002.json"))?.contains("old"));
                assert_eq!(
                    tdt_tag(&frozen.join("00002.json.alignment.json"))?,
                    "old TDT"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn retry_companion_content_and_absence_are_hash_bound() -> Result<()> {
        for damage in ["changed", "removed", "injected"] {
            let (root, handle) = setup();
            let original = paired_asr_stage(root.path(), &handle)?;
            let work = plan_retry(&handle, "companion-tamper", 2)?;
            write_retry(
                &handle,
                &work,
                "new",
                (damage != "injected").then_some(b"new TDT".as_slice()),
            )?;
            handle.finish_retry(&work.attempt_id)?;
            let companion = handle
                .retry_output(&work.attempt_id)
                .join("00002.json.alignment.json");
            if damage == "removed" {
                fs::remove_file(&companion)?;
            } else {
                fs::write(&companion, b"unbound TDT")?;
            }
            assert!(
                handle.select_retry(&work.attempt_id).is_err(),
                "accepted {damage} companion"
            );
            assert_eq!(
                handle.snapshot()?.stages["asr:primeline"]
                    .selected_attempt
                    .as_deref(),
                Some(original.as_str())
            );
            assert_eq!(
                tdt_tag(&root.path().join("primeline/00002.json.alignment.json"))?,
                "old TDT"
            );
            assert!(fs::read_to_string(root.path().join("primeline/00002.json"))?.contains("old"));
        }
        Ok(())
    }

    #[test]
    fn legacy_retry_digest_never_admits_unbound_tdt() -> Result<()> {
        let (root, handle) = setup();
        paired_asr_stage(root.path(), &handle)?;
        let work = plan_retry(&handle, "legacy-retry", 2)?;
        write_retry(&handle, &work, "legacy new", Some(b"unbound legacy TDT"))?;
        handle.finish_retry(&work.attempt_id)?;
        let folder = handle.retry_output(&work.attempt_id);
        fs::remove_file(folder.join(ASR_VERSION_MANIFEST))?;
        let mut hash = sha2::Sha256::new();
        hash.update(2usize.to_le_bytes());
        hash.update(crate::core::hash_file(&folder.join("00002.json"))?.as_bytes());
        handle.transact(|store| {
            store
                .snapshot
                .attempts
                .get_mut(&work.attempt_id)
                .unwrap()
                .artifact
                .as_mut()
                .unwrap()
                .sha256 = hex::encode(hash.finalize());
            emit(store, "legacy_fixture", None, None, None);
            Ok(())
        })?;
        handle.select_retry(&work.attempt_id)?;
        assert!(
            !root
                .path()
                .join("primeline/00002.json.alignment.json")
                .exists()
        );
        assert_eq!(
            tdt_tag(&root.path().join("primeline/00000.json.alignment.json"))?,
            "old TDT"
        );
        Ok(())
    }

    #[test]
    fn stale_failed_cancelled_and_interrupted_retries_never_replace_selected_version() -> Result<()>
    {
        for outcome in ["stale", "failed", "cancelled", "interrupted"] {
            let (root, handle) = setup();
            let first = handle.snapshot()?.stages["asr:primeline"]
                .selected_attempt
                .clone()
                .unwrap();
            let original = paired_asr_stage(root.path(), &handle)?;
            let work = plan_retry(&handle, "inadmissible-retry", 2)?;
            if outcome == "stale" {
                handle.select_retry(&first)?;
            }
            write_retry(&handle, &work, "not selected", Some(b"not selected TDT"))?;
            match outcome {
                "failed" => handle.fail_stage("asr:primeline", State::Failed, "worker failed")?,
                "cancelled" => {
                    enqueue(
                        root.path(),
                        &control(
                            "cancel-retry",
                            ControlAction::CancelAttempt {
                                attempt_id: work.attempt_id.clone(),
                            },
                        ),
                    )?;
                    handle.apply_controls()?;
                    handle.fail_stage("asr:primeline", State::Cancelled, "worker cancelled")?;
                }
                "interrupted" => {
                    let reopened = Handle::open(root.path(), &workflow::status(root.path())?)?;
                    assert_eq!(
                        reopened.snapshot()?.attempts[&work.attempt_id].status,
                        State::Failed
                    );
                    assert!(
                        reopened.snapshot()?.attempts[&work.attempt_id]
                            .artifact
                            .is_none()
                    );
                }
                "stale" => {}
                _ => unreachable!(),
            }
            assert!(
                handle.finish_retry(&work.attempt_id).is_err(),
                "finished {outcome} retry"
            );
            assert!(
                handle.select_retry(&work.attempt_id).is_err(),
                "selected {outcome} retry"
            );
            let expected = if outcome == "stale" {
                &first
            } else {
                &original
            };
            assert_eq!(
                handle.snapshot()?.stages["asr:primeline"]
                    .selected_attempt
                    .as_ref(),
                Some(expected)
            );
            assert!(fs::read_to_string(root.path().join("primeline/00002.json"))?.contains("old"));
        }
        Ok(())
    }

    #[test]
    fn check_materialization_rejects_symlinked_parent_before_creating_files() -> Result<()> {
        let (root, handle) = setup();
        handle.set_units("asr:primeline", &[0, 2], "windows")?;
        let retry = plan_retry(&handle, "unsafe-parent-version", 2)?;
        write_retry(&handle, &retry, "new", None)?;
        handle.finish_retry(&retry.attempt_id)?;
        handle.select_retry(&retry.attempt_id)?;
        plan_check(
            &handle,
            "unsafe-check-parent",
            vec![retry.attempt_id],
            vec![0, 2],
        )?;
        let outside = tempfile::tempdir()?;
        std::os::unix::fs::symlink(outside.path(), root.path().join(".execution/check-inputs"))?;
        assert!(handle.pending_checks().is_err());
        assert_eq!(fs::read_dir(outside.path())?.count(), 0);
        Ok(())
    }

    #[test]
    fn execution_state_cannot_escape_through_directory_symlinks() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(outside.path(), root.path().join(".execution")).unwrap();
        let status = ProjectStatus {
            schema_version: 2,
            input: root.path().join("source.mp3"),
            input_sha256: "input".into(),
            export_stem: Some("source".into()),
            stages: BTreeMap::new(),
            asr_roles: vec!["primeline".into()],
            alignment: None,
            recording_language: None,
            processing: None,
        };
        assert!(Handle::open(root.path(), &status).is_err());
        assert_eq!(fs::read_dir(outside.path()).unwrap().count(), 0);
    }
}
