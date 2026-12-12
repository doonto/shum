use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    audio::{self, Interval},
    config::{Adapter, Config},
    process, resources,
    workflow::{self, Outcome},
};

static WORKER_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, PartialEq)]
enum WorkerOutcome {
    Complete,
    OutOfMemory,
    Cancelled,
}

#[derive(Clone, Copy)]
struct WorkerMode<'a> {
    concurrent: bool,
    offload: bool,
    worker_number: usize,
    worker_count: usize,
    deadline: Option<Instant>,
    benchmark: Option<&'a BenchmarkTelemetry>,
    execution: Option<&'a crate::execution::Handle>,
    retry: Option<&'a crate::execution::RetryWork>,
    task: Option<&'a process::TaskContext>,
}

fn task_context(
    execution: &crate::execution::Handle,
    step: &str,
    total_ms: Option<u64>,
) -> process::TaskContext {
    let cancel = execution.clone();
    let progress = execution.clone();
    let operation = execution.clone();
    let measurements = execution.clone();
    let cancel_step = step.to_owned();
    let progress_step = step.to_owned();
    let operation_step = step.to_owned();
    let measured_step = step.to_owned();
    process::TaskContext::new(
        Some(Arc::new(move || cancel.cancelled(&cancel_step))),
        Some(Arc::new(move |ms| {
            progress.numeric_progress(
                &progress_step,
                ms.min(total_ms.unwrap_or(ms)),
                total_ms,
                "audio ms",
            )
        })),
        Some(Arc::new(move |message| {
            operation.operation(&operation_step, message)
        })),
    )
    .with_measurements(Arc::new(move |phase, done, total| {
        measurements.operation(&measured_step, phase)?;
        measurements.numeric_progress(&measured_step, done, Some(total), "batches")
    }))
}

fn run_diarization(
    config: &Config,
    execution: &crate::execution::Handle,
    output: &Path,
    wav: &Path,
    duration: f64,
    ready: bool,
) -> Result<Diarization> {
    let diarization_path = output.join("diarization.json");
    if process::interrupted() {
        return Err(process::TaskCancelled.into());
    }
    if execution.is_skipped("diarization")? {
        return Ok(Diarization {
            turns: Vec::new(),
            exclusive_turns: Vec::new(),
        });
    }
    if execution.cancelled("diarization")? {
        return Err(process::TaskCancelled.into());
    }
    if !ready {
        execution.begin_stage("diarization")?;
        if !diarization_path.exists() {
            crate::models::verify_local(config.model("diarization"))?;
            let partial = output.join("diarization.partial.json");
            let model = config.model("diarization");
            let mut command = Command::new(&config.diarization.program);
            command
                .arg(&config.diarization.script)
                .args(&config.diarization.args)
                .arg("--model")
                .arg(&model.path)
                .arg("--input")
                .arg(wav)
                .arg("--output")
                .arg(&partial)
                .arg("--threads")
                .arg(config.diarization.threads.to_string());
            let task = task_context(execution, "diarization", None);
            task.report_operation("diarizing audio")?;
            process::run_observed(
                &mut command,
                &output.join("diarization.stdout"),
                &output.join("diarization.stderr"),
                Duration::from_secs(4 * 3600),
                Some(&task),
            )?;
            task.report_operation("validating / saving diarization results")?;
            let dia: Diarization = read_json(&partial)?;
            validate_diarization(&dia, duration)?;
            task.check_cancelled()?;
            preserve_diarization_native(&partial, output)?;
            fs::rename(partial, &diarization_path)?;
        } else {
            execution.operation("diarization", "loading cached diarization results")?;
        }
        let dia: Diarization = read_json(&diarization_path)?;
        validate_diarization(&dia, duration)?;
        execution.finish_stage("diarization")?;
    }
    let diarization: Diarization = read_json(&diarization_path)?;
    validate_diarization(&diarization, duration)?;
    write_diarization_report(output, &diarization)?;
    Ok(diarization)
}

fn admit_diarization_overlap(config: &Config, roles: &[String]) -> Result<bool> {
    let [role] = roles else {
        return Ok(false);
    };
    if !config.resources.overlap_diarization
        || config
            .resources
            .asr_worker_counts
            .get(role)
            .copied()
            .unwrap_or(1)
            != 1
        || config.resources.offload_roles.contains(role)
    {
        return Ok(false);
    }
    let threads = config.asr[role]
        .threads
        .saturating_add(config.diarization.threads);
    if threads > thread::available_parallelism()?.get() {
        return Ok(false);
    }
    let required = config.resources.estimated_peak_mib[role]
        .saturating_add(config.resources.estimated_peak_mib["diarization"])
        .saturating_add(config.resources.reserve_mib);
    Ok(resources::memory()?.available_mib >= required)
}

fn elapsed_seconds(started: Instant) -> u64 {
    let elapsed = started.elapsed();
    elapsed
        .as_secs()
        .saturating_add(u64::from(elapsed.subsec_nanos() != 0))
}

fn auto_asr_task_context(
    execution: &crate::execution::Handle,
    step: &str,
    attempt_id: &str,
    started: Instant,
) -> process::TaskContext {
    let mut task = task_context(execution, step, None);
    let handle = execution.clone();
    let id = attempt_id.to_owned();
    task.cancel = Some(Arc::new(move || {
        handle.record_runtime(&id, elapsed_seconds(started))?;
        handle.attempt_cancelled(&id)
    }));
    task
}

fn plan_oom_restart(
    execution: &crate::execution::Handle,
    role: &str,
    missing: &[usize],
    reason: &str,
    available_mib: u64,
) -> Result<String> {
    execution.plan_restart(
        &format!("asr:{role}"),
        missing,
        crate::execution::RetryParameters {
            threads: None,
            max_in_flight: Some(1),
        },
        reason,
        vec![serde_json::json!({
            "result": "oom-kill",
            "role": role,
            "available_mib": available_mib,
            "missing_fragments": missing,
        })],
    )
}

fn cancellation_outcome(execution: &crate::execution::Handle) -> Result<Outcome> {
    if process::interrupted() || execution.snapshot()?.interrupted {
        execution.interrupt()?;
        Ok(Outcome::Interrupted)
    } else {
        Ok(Outcome::Blocked)
    }
}

fn block_required_descendants(
    job: &workflow::Project,
    source: &str,
    include_source: bool,
    reason: &str,
) -> Result<()> {
    let execution = job.execution();
    let snapshot = execution.snapshot()?;
    let descendants = workflow::descendants_for_mode(
        source,
        &job.status.asr_roles,
        job.status.alignment.is_some(),
        job.status.whole_file(),
    )?;
    for step in descendants {
        if step == source && !include_source {
            continue;
        }
        let stage = snapshot
            .stages
            .get(&step)
            .context("missing descendant stage")?;
        if !matches!(
            stage.status,
            workflow::State::Ready | workflow::State::Skipped | workflow::State::Cancelled
        ) {
            execution.fail_stage(&step, workflow::State::Blocked, reason)?;
        }
    }
    Ok(())
}

fn required_stage_outcome(job: &workflow::Project, source: &str, reason: &str) -> Result<Outcome> {
    let outcome = cancellation_outcome(&job.execution())?;
    if outcome == Outcome::Blocked {
        block_required_descendants(job, source, false, reason)?;
    }
    Ok(outcome)
}

fn retry_task_context(
    execution: &crate::execution::Handle,
    step: &str,
    attempt_id: &str,
) -> process::TaskContext {
    let mut task = task_context(execution, step, None);
    let handle = execution.clone();
    let id = attempt_id.to_owned();
    task.cancel = Some(Arc::new(move || handle.attempt_cancelled(&id)));
    task
}

fn cancelled_worker_or_error(
    task: &process::TaskContext,
    error: anyhow::Error,
) -> Result<WorkerOutcome> {
    if error.is::<process::TaskCancelled>() {
        return Ok(WorkerOutcome::Cancelled);
    }
    match task.check_cancelled() {
        Ok(()) => Err(error),
        Err(cancel) if cancel.is::<process::TaskCancelled>() => Ok(WorkerOutcome::Cancelled),
        Err(cancel) => Err(cancel),
    }
}

fn run_pending_asr_retries(
    job: &mut workflow::Project,
    config: &Config,
    roles: &[String],
    selected: &BTreeSet<String>,
    clips: &Path,
    output: &Path,
    chunks: &[Interval],
) -> Result<()> {
    job.apply_controls()?;
    let execution = job.execution();
    execution.snapshot()?;
    for retry in execution.pending_retries()? {
        if !selected.contains(&retry.step) {
            continue;
        }
        let role = retry
            .step
            .strip_prefix("asr:")
            .with_context(|| format!("unsupported retry step {}", retry.step))?;
        ensure!(
            roles.iter().any(|selected| selected == role),
            "retry role {role} is outside the selected ASR roles"
        );
        let engine = config.asr_engine(role)?;
        let mut retry_config = config.clone();
        let adapter = retry_config
            .asr
            .get_mut(role)
            .with_context(|| format!("missing adapter for retry role {role}"))?;
        if let Some(threads) = retry.parameters.threads {
            adapter.threads = threads;
        }
        if let Some(max_in_flight) = retry.parameters.max_in_flight {
            adapter.max_in_flight = max_in_flight;
        }
        execution.begin_retry(&retry.attempt_id)?;
        let task = retry_task_context(&execution, &retry.step, &retry.attempt_id);
        let run = run_asr(
            &retry_config,
            role,
            engine,
            clips,
            output,
            chunks,
            WorkerMode {
                concurrent: false,
                offload: false,
                worker_number: 0,
                worker_count: 1,
                deadline: None,
                benchmark: None,
                execution: Some(&execution),
                retry: Some(&retry),
                task: Some(&task),
            },
        );
        match run {
            Ok(WorkerOutcome::Complete) => {
                execution.finish_retry(&retry.attempt_id)?;
                job.select_retry(&retry.attempt_id)?;
            }
            Ok(WorkerOutcome::OutOfMemory) => {
                execution.fail_stage(
                    &retry.step,
                    workflow::State::Failed,
                    "retry worker ran out of memory",
                )?;
                bail!("retry {} ran out of memory", retry.attempt_id);
            }
            Ok(WorkerOutcome::Cancelled) => {
                execution.fail_stage(&retry.step, workflow::State::Cancelled, "retry cancelled")?;
                return Err(process::TaskCancelled.into());
            }
            Err(error) => {
                let state = if error.is::<process::TaskCancelled>() {
                    workflow::State::Cancelled
                } else {
                    workflow::State::Failed
                };
                execution.fail_stage(&retry.step, state, &format!("{error:#}"))?;
                return Err(error);
            }
        }
    }
    Ok(())
}

fn run_pending_checks(job: &mut workflow::Project, config: &Config, output: &Path) -> Result<()> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};

    job.apply_controls()?;
    let execution = job.execution();
    let checks = execution.pending_checks()?;
    if !checks.is_empty() {
        let directory = output.join(".execution").join("checks");
        if let Err(error) = fs::DirBuilder::new().mode(0o700).create(&directory)
            && error.kind() != std::io::ErrorKind::AlreadyExists
        {
            return Err(error).context("cannot create owned check directory");
        }
        ensure!(
            directory.is_dir() && !directory.is_symlink(),
            "owned check directory must not be a symlink"
        );
        fs::set_permissions(&directory, fs::Permissions::from_mode(0o700))?;
    }
    for check in checks {
        ensure!(
            check
                .fragments
                .iter()
                .all(|index| *index < config.quality.max_chunks),
            "quality.max_chunks does not cover all planned check fragments"
        );
        ensure!(
            !check.attempt_id.is_empty()
                && check
                    .attempt_id
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-'),
            "invalid check attempt ID"
        );
        let task = retry_task_context(&execution, &check.step, &check.attempt_id);
        task.check_cancelled()?;
        execution.begin_check(&check.attempt_id)?;
        let result = (|| -> Result<()> {
            let report = crate::quality::inspect_inputs(
                output,
                &config.quality,
                false,
                Some(&check.fragments),
                Some(&check.input_folders),
                &|index| {
                    task.check_cancelled()?;
                    execution.check_unit_done(&check.attempt_id, index)
                },
            )?;
            let path = output
                .join(".execution")
                .join("checks")
                .join(format!("{}.json", check.attempt_id));
            let partial = path.with_extension("json.partial");
            ensure!(
                !path.is_symlink() && !partial.is_symlink(),
                "check report paths must not be symlinks"
            );
            write_json_with_temporary(&path, &partial, &report)?;
            execution.finish_check(&check.attempt_id, &path)
        })();
        if let Err(error) = result {
            let state = if error.is::<process::TaskCancelled>() {
                workflow::State::Cancelled
            } else {
                workflow::State::Failed
            };
            execution.fail_stage(&check.step, state, &format!("{error:#}"))?;
            return Err(error);
        }
    }
    Ok(())
}

fn checkpoint_with_checks(
    job: &mut workflow::Project,
    config: &Config,
    output: &Path,
    step: &str,
    outcome: Outcome,
) -> Result<Outcome> {
    match run_pending_checks(job, config, output) {
        Ok(()) => {
            let execution = job.execution();
            if execution.cancelled(step)? || process::interrupted() {
                if matches!(step, "audio" | "chunks" | "review") {
                    required_stage_outcome(job, step, &format!("{step} was cancelled"))
                } else {
                    cancellation_outcome(&execution)
                }
            } else {
                Ok(outcome)
            }
        }
        Err(error) if error.is::<process::TaskCancelled>() => {
            cancellation_outcome(&job.execution())
        }
        Err(error) => Err(error),
    }
}

#[derive(Debug, Deserialize)]
struct CorpusFile {
    path: PathBuf,
    sha256: String,
}

#[derive(Debug, Deserialize)]
struct CorpusWindow {
    index: usize,
    start: f64,
    end: f64,
    #[serde(alias = "frames")]
    samples: usize,
    #[serde(alias = "path")]
    wav_path: PathBuf,
    #[serde(alias = "sha256")]
    wav_sha256: String,
    pcm_sha256: String,
}

#[derive(Debug, Deserialize)]
struct CorpusManifest {
    #[serde(alias = "schema")]
    schema_version: u32,
    #[serde(default, alias = "input_sha256")]
    source_sha256: Option<String>,
    #[serde(alias = "duration_seconds")]
    audio_seconds: f64,
    #[serde(default)]
    audio_duration_seconds: Option<f64>,
    #[serde(default)]
    wav: Option<CorpusFile>,
    #[serde(default)]
    audio_path: Option<PathBuf>,
    #[serde(default)]
    audio_sha256: Option<String>,
    #[serde(alias = "clips")]
    windows: Vec<CorpusWindow>,
}

fn corpus_path(base: &Path, relative: &Path) -> Result<PathBuf> {
    if !relative.is_absolute() {
        ensure!(
            relative
                .components()
                .all(|part| matches!(part, std::path::Component::Normal(_))),
            "corpus path contains traversal or invalid components"
        );
    }
    let path = base.join(relative).canonicalize()?;
    ensure!(path.is_file(), "corpus path is not a file");
    Ok(path)
}

fn pcm_sha256(path: &Path) -> Result<(String, usize)> {
    let mut reader = BufReader::with_capacity(0, File::open(path)?);
    let pcm = audio::read_pcm(&mut reader)?;
    ensure!(
        pcm.sample_rate == 16000 && pcm.channel_count == 1,
        "corpus WAV must be mono 16kHz PCM s16le"
    );
    reader.seek(SeekFrom::Start(pcm.data_start))?;
    let mut digest = Sha256::new();
    let mut remaining = pcm.data_bytes;
    let mut buffer = [0_u8; 64 * 1024];
    while remaining > 0 {
        let count = remaining.min(buffer.len() as u64) as usize;
        reader.read_exact(&mut buffer[..count])?;
        digest.update(&buffer[..count]);
        remaining -= count as u64;
    }
    Ok((
        hex::encode(digest.finalize()),
        usize::try_from(pcm.data_bytes / 2)?,
    ))
}

fn verify_corpus(
    manifest_path: &Path,
    input: &Path,
    output: &Path,
    fresh: bool,
) -> Result<(PathBuf, Vec<Interval>)> {
    let manifest_path = manifest_path
        .canonicalize()
        .context("corpus manifest unavailable")?;
    let base = manifest_path
        .parent()
        .context("corpus manifest has no parent")?;
    let manifest: CorpusManifest = read_json(&manifest_path)?;
    ensure!(
        manifest.schema_version == 1 && manifest.audio_seconds == 1800.0,
        "unsupported corpus manifest or duration"
    );
    let audio = match (manifest.wav, manifest.audio_path, manifest.audio_sha256) {
        (Some(wav), None, None) => wav,
        (None, Some(path), Some(sha256)) => CorpusFile { path, sha256 },
        _ => bail!("corpus manifest requires either wav or audio_path and audio_sha256"),
    };
    let wav = corpus_path(base, &audio.path)?;
    ensure!(
        hash_file(&wav)? == audio.sha256,
        "corpus source WAV hash mismatch"
    );
    let actual_audio_seconds = audio::duration(&wav)?;
    ensure!(
        manifest.audio_seconds <= actual_audio_seconds,
        "corpus selected prefix exceeds source WAV duration"
    );
    if let Some(reported_duration) = manifest.audio_duration_seconds {
        ensure!(
            reported_duration.is_finite()
                && (reported_duration - actual_audio_seconds).abs() <= 1.0 / 16000.0,
            "corpus audio_duration_seconds does not match source WAV"
        );
    }
    if let Some(source_sha256) = manifest.source_sha256 {
        ensure!(
            hash_file(input)? == source_sha256,
            "corpus source input hash mismatch"
        );
    } else {
        ensure!(
            input.canonicalize()? == wav,
            "without source_sha256, benchmark input must be the manifest audio_path WAV"
        );
    }
    let expected = audio::chunks(1800.0, 28.0, 0.8)?;
    ensure!(
        manifest.windows.len() == expected.len(),
        "corpus window count mismatch"
    );
    let mut clips: Option<PathBuf> = None;
    for (i, (window, interval)) in manifest.windows.iter().zip(&expected).enumerate() {
        ensure!(
            window.index == i
                && (window.start - interval.start).abs() < 1e-6
                && (window.end - interval.end).abs() < 1e-6,
            "corpus window index or boundaries mismatch"
        );
        let path = corpus_path(base, &window.wav_path)?;
        ensure!(
            path.file_name().is_some_and(
                |name| name == std::ffi::OsStr::new(&format!("{:05}.wav", window.index))
            ),
            "corpus clip filename mismatch"
        );
        ensure!(
            clips
                .as_deref()
                .is_none_or(|dir| path.parent() == Some(dir)),
            "corpus clips must share a directory"
        );
        clips = Some(path.parent().unwrap().to_path_buf());
        ensure!(
            hash_file(&path)? == window.wav_sha256,
            "corpus window {} WAV hash mismatch",
            window.index
        );
        let (pcm_hash, samples) = pcm_sha256(&path)?;
        ensure!(
            pcm_hash == window.pcm_sha256 && samples == window.samples,
            "corpus window {} PCM hash or sample count mismatch",
            window.index
        );
        ensure!(
            (samples as f64 / 16000.0 - (window.end - window.start)).abs() <= 1.0 / 16000.0,
            "corpus window {} PCM duration mismatch",
            window.index
        );
    }
    let clips = clips.context("corpus has no clips")?;
    let output_parent = output.parent().unwrap_or(Path::new(".")).canonicalize()?;
    let destination = output_parent.join(
        output
            .file_name()
            .context("benchmark output must name a directory")?,
    );
    ensure!(
        !manifest_path.starts_with(&destination)
            && !wav.starts_with(&destination)
            && !clips.starts_with(&destination)
            && !destination.starts_with(&clips)
            && !destination.starts_with(&wav),
        "benchmark output must be separate from corpus files"
    );
    ensure!(
        !fresh || !output.exists(),
        "prepared-corpus benchmark output must be a new directory"
    );
    Ok((clips, expected))
}

#[derive(Debug, Serialize)]
struct WindowTiming {
    worker_id: usize,
    index: usize,
    sent_offset_ms: u128,
    received_offset_ms: u128,
    latency_ms: u128,
    completion_order: usize,
}

#[derive(Debug, Serialize)]
struct WorkerTiming {
    worker_id: usize,
    pid: u32,
    start_offset_ms: u128,
    ready_offset_ms: Option<u128>,
    first_result_offset_ms: Option<u128>,
    finish_offset_ms: Option<u128>,
}

#[derive(Default)]
struct BenchmarkEvents {
    windows: Vec<WindowTiming>,
    failed_indices: BTreeSet<usize>,
    workers: BTreeMap<usize, WorkerTiming>,
    pids: BTreeSet<u32>,
    samples: Vec<resources::BenchmarkSample>,
    monitoring_error: Option<String>,
    resource_stop_reason: Option<String>,
}

struct BenchmarkTelemetry {
    started: Instant,
    deadline: Instant,
    stop: AtomicBool,
    events: Mutex<BenchmarkEvents>,
}

impl BenchmarkTelemetry {
    fn offset(&self) -> u128 {
        self.started.elapsed().as_millis()
    }

    fn fail(&self, index: usize) {
        self.events
            .lock()
            .expect("benchmark events mutex poisoned")
            .failed_indices
            .insert(index);
    }

    fn record_sample(
        &self,
        sample: resources::BenchmarkSample,
        reserve: u64,
        baseline_pswpout: Option<u64>,
        baseline_own_vmswap_kib: u64,
    ) -> Result<()> {
        let new_swap_out =
            resources::new_system_swap_out(baseline_pswpout, sample.system_pswpout_pages)?;
        let low_memory = sample.mem_available_mib < reserve;
        let own_swap_growth = sample.own_vmswap_kib > baseline_own_vmswap_kib;
        let system_pressure = new_swap_out
            && sample.psi_memory_full_avg10_percent
                >= resources::MEMORY_FULL_AVG10_THRESHOLD_PERCENT;
        let mut events = self.events.lock().expect("benchmark events mutex poisoned");
        if low_memory {
            events.resource_stop_reason = Some(format!(
                "effective MemAvailable/cgroup headroom {} MiB fell below {reserve} MiB reserve",
                sample.mem_available_mib
            ));
        } else if own_swap_growth {
            events.resource_stop_reason = Some(format!(
                "worker process-tree VmSwap {} KiB exceeded prelaunch baseline {baseline_own_vmswap_kib} KiB",
                sample.own_vmswap_kib
            ));
        } else if system_pressure {
            events.resource_stop_reason = Some(format!(
                "memory PSI full avg10 {}% reached 1.0% with new system-wide pswpout; threshold is not causal attribution to workers",
                sample.psi_memory_full_avg10_percent
            ));
        }
        events.samples.push(sample);
        if system_pressure || own_swap_growth || low_memory {
            self.stop.store(true, Ordering::Relaxed);
        }
        Ok(())
    }

    fn record_result(
        &self,
        worker_id: usize,
        index: usize,
        sent: Instant,
        received: Instant,
    ) -> Result<()> {
        ensure!(
            received < self.deadline && !self.stop.load(Ordering::Relaxed),
            "late benchmark result excluded"
        );
        let mut events = self.events.lock().expect("benchmark events mutex poisoned");
        ensure!(
            !events.windows.iter().any(|window| window.index == index),
            "duplicate benchmark result {index}"
        );
        let order = events.windows.len();
        events.windows.push(WindowTiming {
            worker_id,
            index,
            sent_offset_ms: sent.duration_since(self.started).as_millis(),
            received_offset_ms: received.duration_since(self.started).as_millis(),
            latency_ms: received.duration_since(sent).as_millis(),
            completion_order: order,
        });
        if let Some(worker) = events.workers.get_mut(&worker_id) {
            worker
                .first_result_offset_ms
                .get_or_insert(received.duration_since(self.started).as_millis());
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct WaitingResources {
    role: String,
    available_mib: u64,
    settings: crate::config::Resources,
    #[serde(default)]
    backend_identity: Option<String>,
}

fn backend_identity(manifest: &JobManifest, role: &str) -> Result<String> {
    let adapter = manifest
        .asr
        .get(role)
        .context("OOM backend adapter is missing")?;
    let model = manifest
        .models
        .iter()
        .find(|model| model.role == role)
        .context("OOM backend model is missing")?;
    Ok(hex::encode(Sha256::digest(serde_json::to_vec(&(
        &adapter.program,
        &adapter.args,
        &adapter.engine,
        adapter.threads,
        adapter.max_in_flight,
        manifest.asr_script_sha256.get(role),
        &model.repo,
        &model.revision,
    ))?)))
}

fn whole_worker_memory_limit(
    available_mib: u64,
    reserve_mib: u64,
    configured: Option<u64>,
) -> Result<u64> {
    let headroom = available_mib.saturating_sub(reserve_mib);
    let limit = configured.map_or(headroom, |limit| limit.min(headroom));
    ensure!(
        limit >= 64,
        "insufficient memory headroom after system reserve for whole-file ASR"
    );
    Ok(limit)
}

fn resume_resource_wait(
    config: &Config,
    manifest: &JobManifest,
    saved: Option<&JobManifest>,
    waiting_path: &Path,
    waiting: &WaitingResources,
    available_mib: u64,
    asr_ready: bool,
) -> Result<()> {
    let current_backend = backend_identity(manifest, &waiting.role)?;
    let previous_backend = if let Some(identity) = &waiting.backend_identity {
        Some(identity.clone())
    } else {
        saved
            .map(|saved| backend_identity(saved, &waiting.role))
            .transpose()?
    };
    let more_whole_headroom = whole_file_processing(manifest)
        && whole_worker_memory_limit(
            available_mib,
            config.resources.reserve_mib,
            config.resources.systemd_memory_limit_mib,
        )
        .ok()
        .zip(
            whole_worker_memory_limit(
                waiting.available_mib,
                waiting.settings.reserve_mib,
                waiting.settings.systemd_memory_limit_mib,
            )
            .ok(),
        )
        .is_some_and(|(current, previous)| current > previous.saturating_add(512));
    ensure!(
        asr_ready
            || config.resources != waiting.settings
            || previous_backend
                .as_ref()
                .is_some_and(|saved| saved != &current_backend)
            || more_whole_headroom
            || (waiting.settings.systemd_memory_limit_mib.is_none()
                && available_mib > waiting.available_mib.saturating_add(512)),
        "job is waiting after OOM in {}; change the backend/resource policy or free enough RAM before resuming (available {} MiB; {} MiB at failure)",
        waiting.role,
        available_mib,
        waiting.available_mib
    );
    fs::remove_file(waiting_path)?;
    Ok(())
}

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

const REVIEW_INSTRUCTION: &str = "Do not use tools or read files. Review the selected ASR hypotheses for each audio interval; any positive number of hypotheses may be available. With one hypothesis there is no cross-model corroboration. With several hypotheses, agreement does not prove accuracy or model independence. Use only their text and advisory review flags, never invent words. Preserve all meaning-bearing details. Never silently delete a conflicting date, time, name, or number to produce cleaner text. Never invent a choice or alternatives between conflicting hypotheses. If a meaning-bearing detail cannot be resolved, set gap=true and retain the recoverable hypothesis; preserve the other recoverable details rather than dropping the whole sentence. gap is a legacy uncertainty flag, not proof of missing text or speaker uncertainty, and does not require a marker in text. A missing diarization turn does not prove there was no speech: do not discard a unique hypothesis on that basis. For German including Swiss dialect, return standard German without changing meaning. Keep Russian in Russian. If speech cannot be recovered, set gap=true. Return strictly JSON: {\"segments\":[{\"index\":integer,\"text\":string,\"language\":\"de|ru|mixed|unknown\",\"gap\":boolean}]}. One entry per index. Never claim to have heard the audio.";

struct ReviewHypothesis<'a> {
    source: &'a str,
    hypothesis: &'a Hypothesis,
}

impl Serialize for ReviewHypothesis<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let warning = !self.hypothesis.out_of_bounds_segments.is_empty();
        let mut value =
            serializer.serialize_struct("ReviewHypothesis", if warning { 4 } else { 3 })?;
        value.serialize_field("source", self.source)?;
        value.serialize_field("language", &self.hypothesis.language)?;
        value.serialize_field("text", &self.hypothesis.text)?;
        if warning {
            value.serialize_field(
                "warnings",
                &["ASR reported text outside this interval; timing is unreliable."],
            )?;
        }
        value.end()
    }
}

fn review_prompt(
    rules: Option<&str>,
    hypotheses: &[Vec<(String, Hypothesis)>],
    flags: &[Vec<&str>],
    start: usize,
    end: usize,
) -> serde_json::Value {
    serde_json::json!({
        "instruction": REVIEW_INSTRUCTION,
        "review_rules": rules,
        "intervals": (start..end).map(|index| serde_json::json!({
            "index": index,
            "hypotheses": hypotheses[index].iter().map(|(source, hypothesis)|
                ReviewHypothesis { source, hypothesis }).collect::<Vec<_>>(),
            "review_flags": flags[index],
        })).collect::<Vec<_>>(),
    })
}

fn pending_review_prompts(
    review_dir: &Path,
    rules: Option<&str>,
    hypotheses: &[Vec<(String, Hypothesis)>],
    flags: &[Vec<&str>],
) -> BTreeMap<usize, String> {
    (0..hypotheses.len())
        .step_by(8)
        .filter(|start| !review_dir.join(format!("{start:05}.json")).exists())
        .map(|start| {
            let end = (start + 8).min(hypotheses.len());
            (
                start,
                review_prompt(rules, hypotheses, flags, start, end).to_string(),
            )
        })
        .collect()
}

#[cfg(test)]
fn legacy_review_prompt(
    rules: Option<&str>,
    chunks: &[Interval],
    hypotheses: &[Vec<(String, Hypothesis)>],
    flags: &[Vec<&str>],
    start: usize,
    end: usize,
) -> serde_json::Value {
    serde_json::json!({
        "instruction": REVIEW_INSTRUCTION,
        "review_rules": rules,
        "intervals": (start..end).map(|index| serde_json::json!({
            "index": index, "start": chunks[index].start, "end": chunks[index].end,
            "hypotheses": hypotheses[index], "review_flags": flags[index],
        })).collect::<Vec<_>>(),
    })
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerDetails {
    pub turns: Vec<Turn>,
    pub participants: Vec<String>,
    pub speaker_change: bool,
    pub overlap: bool,
    pub ambiguous: bool,
}

fn speaker_details(diarization: &Diarization, start: f64, end: f64) -> SpeakerDetails {
    let mut turns = diarization
        .turns
        .iter()
        .filter_map(|turn| {
            let clipped_start = start.max(turn.start);
            let clipped_end = end.min(turn.end);
            (clipped_start < clipped_end).then(|| Turn {
                start: clipped_start,
                end: clipped_end,
                speaker: turn.speaker.clone(),
            })
        })
        .collect::<Vec<_>>();
    turns.sort_by(|a, b| {
        a.start
            .total_cmp(&b.start)
            .then(a.end.total_cmp(&b.end))
            .then(a.speaker.cmp(&b.speaker))
    });
    let participants = turns
        .iter()
        .map(|turn| turn.speaker.clone())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let overlap = turns.iter().enumerate().any(|(i, a)| {
        turns[i + 1..]
            .iter()
            .any(|b| a.speaker != b.speaker && a.start < b.end && b.start < a.end)
    });
    let speaker_change = turns
        .windows(2)
        .any(|pair| pair[0].speaker != pair[1].speaker && pair[0].end <= pair[1].start);
    SpeakerDetails {
        ambiguous: participants.len() > 1,
        turns,
        participants,
        speaker_change,
        overlap,
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct FinalSegment {
    pub start: f64,
    pub end: f64,
    pub speaker: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_details: Option<SpeakerDetails>,
    pub text: String,
    pub language: String,
    pub gap: bool,
    pub hypotheses: Vec<(String, Hypothesis)>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Transcript {
    pub schema_version: u32,
    pub source_sha256: String,
    pub duration: f64,
    pub quality_status: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub limitations: Vec<String>,
    pub models: Vec<crate::models::ModelSpec>,
    pub segments: Vec<FinalSegment>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct JobManifest {
    pub(crate) schema_version: u32,
    pub(crate) input_sha256: String,
    pub(crate) models: Vec<crate::models::ModelSpec>,
    pub(crate) asr: BTreeMap<String, Adapter>,
    pub(crate) asr_script_sha256: BTreeMap<String, String>,
    pub(crate) diarization: Adapter,
    pub(crate) diarization_script_sha256: String,
    pub(crate) llm: crate::config::Llm,
    #[serde(default)]
    pub(crate) review_rules: Option<PathBuf>,
    pub(crate) review_rules_sha256: Option<String>,
    #[serde(
        default = "crate::config::default_asr_roles",
        skip_serializing_if = "crate::config::is_default_asr_roles"
    )]
    pub(crate) asr_roles: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) recording_language: Option<crate::config::RecordingLanguage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) processing: Option<audio::ProcessingPlan>,
}

#[cfg(test)]
fn same_job_after_model_move(existing: &JobManifest, current: &JobManifest) -> bool {
    if existing.models.len() != current.models.len() {
        return false;
    }
    let mut normalized = existing.clone();
    for (old, new) in normalized.models.iter_mut().zip(&current.models) {
        if old.role != new.role || old.repo != new.repo || old.revision != new.revision {
            return false;
        }
        old.path = new.path.clone();
    }
    normalized == *current
}

pub(crate) fn whole_file_processing(manifest: &JobManifest) -> bool {
    manifest
        .processing
        .as_ref()
        .is_some_and(audio::ProcessingPlan::is_whole_file)
}

fn asr_whole_audio_path(output: &Path) -> Result<Option<PathBuf>> {
    let manifest_path = output.join("manifest.json");
    Ok(
        if manifest_path.exists()
            && whole_file_processing(&read_json::<JobManifest>(&manifest_path)?)
        {
            Some(output.join("audio.wav"))
        } else {
            None
        },
    )
}

pub(crate) fn asr_intervals(manifest: &JobManifest, duration: f64) -> Result<Vec<Interval>> {
    let Some(plan) = &manifest.processing else {
        return audio::chunks(duration, 28.0, 0.8);
    };
    ensure!(
        manifest.asr_roles.len() == 1 && manifest.asr_roles[0] == plan.model,
        "saved processing layout belongs to ASR role {}; use an explicit audio rerun to change models",
        plan.model
    );
    plan.validate()?;
    ensure!(
        duration.is_finite() && duration > 0.0,
        "invalid processing duration"
    );
    if let audio::ProcessingMode::WholeFile { max_seconds, .. } = plan.processing {
        ensure!(duration <= max_seconds, "audio exceeds whole-file maximum");
        let adapter = manifest
            .asr
            .get(&plan.model)
            .context("whole-file adapter missing")?;
        ensure!(
            plan.model == "primeline"
                && adapter.script.ends_with("primeline_onnx_worker.py")
                && adapter
                    .args
                    .iter()
                    .any(|arg| arg == "--require-local-attention"),
            "whole-file processing requires the verified primeLine local-attention backend (--require-local-attention)"
        );
        return Ok(vec![Interval {
            start: 0.0,
            end: duration,
        }]);
    }
    match &plan.processing {
        audio::ProcessingMode::Legacy => audio::chunks(duration, 28.0, 0.8),
        audio::ProcessingMode::Bounded { asr, alignment } => {
            ensure!(
                asr == alignment,
                "independent alignment blocks require a validated canonical source partition mapping; this worker contract only accepts complete ASR sources"
            );
            audio::chunks(duration, asr.block_seconds, asr.overlap_seconds)
        }
        audio::ProcessingMode::WholeFile { .. } => unreachable!(),
    }
}

fn selected_processing_plan(
    config: &Config,
    roles: &[String],
    saved: Option<&JobManifest>,
    rerun: Option<&str>,
) -> Result<Option<audio::ProcessingPlan>> {
    if let Some(saved) = saved
        && !matches!(rerun, Some("audio" | "chunks"))
    {
        return Ok(saved.processing.clone());
    }
    config.processing_plan(roles)
}

#[cfg(test)]
#[test]
fn saved_processing_layout_requires_explicit_chunk_rerun() {
    let mut config: Config = toml::from_str(include_str!("../shum.example.toml")).unwrap();
    let plan = audio::ProcessingPlan::new(
        "primeline",
        audio::ProcessingMode::Bounded {
            asr: audio::BlockSettings::new(60.0, 0.8).unwrap(),
            alignment: audio::BlockSettings::new(60.0, 0.8).unwrap(),
        },
    )
    .unwrap();
    config.processing = Some(plan.clone());
    let roles = vec!["primeline".to_owned()];
    let legacy: JobManifest = serde_json::from_value(serde_json::json!({
        "schema_version": 1, "input_sha256": "source",
        "models": [], "asr": {}, "asr_script_sha256": {},
        "diarization": config.diarization,
        "diarization_script_sha256": "diarization",
        "llm": config.llm, "review_rules_sha256": null, "asr_roles": roles,
    }))
    .unwrap();
    for rerun in [
        None,
        Some("asr:primeline"),
        Some("alignment"),
        Some("review"),
        Some("export"),
    ] {
        assert!(
            selected_processing_plan(&config, &roles, Some(&legacy), rerun)
                .unwrap()
                .is_none()
        );
    }
    assert_eq!(
        selected_processing_plan(&config, &roles, Some(&legacy), Some("chunks")).unwrap(),
        Some(plan.clone())
    );
    assert_eq!(
        selected_processing_plan(&config, &roles, None, None).unwrap(),
        Some(plan.clone())
    );
    let mut saved = legacy;
    saved.processing = Some(plan);
    config.processing = None;
    assert_eq!(
        selected_processing_plan(&config, &roles, Some(&saved), None).unwrap(),
        saved.processing
    );
    let intervals = asr_intervals(&saved, 123.25).unwrap();
    assert_eq!(intervals.len(), 3);
    assert_eq!(intervals.last().unwrap().end, 123.25);
    let mut independent = saved.clone();
    independent.processing = Some(
        audio::ProcessingPlan::new(
            "primeline",
            audio::ProcessingMode::Bounded {
                asr: audio::BlockSettings::new(60.0, 0.8).unwrap(),
                alignment: audio::BlockSettings::new(28.0, 0.8).unwrap(),
            },
        )
        .unwrap(),
    );
    assert!(
        asr_intervals(&independent, 123.25)
            .unwrap_err()
            .to_string()
            .contains("canonical source partition")
    );
    let mut whole = saved.clone();
    whole.processing = Some(
        audio::ProcessingPlan::new(
            "primeline",
            audio::ProcessingMode::WholeFile {
                max_seconds: 10800.0,
                min_available_mib: 1,
                alignment: audio::BlockSettings::new(28.0, 0.8).unwrap(),
            },
        )
        .unwrap(),
    );
    let mut adapter = config.asr("primeline").clone();
    adapter.script = PathBuf::from("adapters/asr/primeline_onnx_worker.py");
    adapter.args.clear();
    whole.asr.insert("primeline".into(), adapter.clone());
    assert!(asr_intervals(&whole, 1800.0).is_err());
    adapter.args.push("--require-local-attention".into());
    whole.asr.insert("primeline".into(), adapter);
    assert_eq!(
        asr_intervals(&whole, 1800.0).unwrap(),
        vec![Interval {
            start: 0.0,
            end: 1800.0
        }]
    );
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Decision {
    index: usize,
    text: String,
    language: String,
    gap: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    speaker_correction: Option<SpeakerCorrection>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SpeakerCorrection {
    speaker: String,
    reason: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct Decisions {
    segments: Vec<Decision>,
}

fn validate_review_decisions(
    decisions: &Decisions,
    hypotheses: &[Vec<(String, Hypothesis)>],
    start: usize,
    end: usize,
) -> Result<()> {
    ensure!(
        decisions.segments.len() == end - start,
        "LLM returned wrong number of segments in batch {start}"
    );
    for (index, group) in hypotheses.iter().enumerate().take(end).skip(start) {
        let decision = decisions
            .segments
            .iter()
            .find(|d| d.index == index)
            .context("LLM omitted segment")?;
        ensure!(
            decisions
                .segments
                .iter()
                .filter(|d| d.index == index)
                .count()
                == 1,
            "LLM duplicated segment {index}"
        );
        ensure!(
            decision.speaker_correction.is_none(),
            "speaker corrections require source-linked scope review"
        );
        ensure!(
            ["de", "ru", "mixed", "unknown"].contains(&decision.language.as_str()),
            "LLM returned invalid language"
        );
        ensure!(
            !decision.text.trim().is_empty(),
            "LLM returned empty text for segment {index}"
        );
        let missing = group.iter().all(|(_, h)| h.text.trim().is_empty());
        ensure!(
            !missing || decision.gap,
            "all ASR outputs empty for speech interval {index}, but LLM did not mark a gap"
        );
    }
    Ok(())
}

#[derive(Serialize)]
struct ReviewFlag {
    index: usize,
    flags: Vec<&'static str>,
}

#[derive(Serialize)]
struct BenchmarkReport<'a> {
    role: &'a str,
    engine: &'a str,
    audio_seconds: f64,
    elapsed_seconds: f64,
    real_time_factor: f64,
    window_count: usize,
    worker_count: usize,
    estimated_worker_peak_mib: Option<u64>,
    reserve_mib: u64,
    resource_guard_semantics: &'static str,
    memory_full_avg10_threshold_percent: f64,
    empty_window_count: usize,
    total_characters: usize,
    offload: bool,
    threads: usize,
    max_in_flight: usize,
    adapter_args: &'a [String],
    model_revision: &'a str,
    adapter_sha256: String,
    under_ten_minutes: bool,
    status: &'a str,
    stop_reason: Option<String>,
    completed_indices: Vec<usize>,
    missing_indices: Vec<usize>,
    failed_indices: Vec<usize>,
    preparation_seconds: f64,
    process_cleanup_seconds: f64,
    report_write_offset_ms: u128,
    workers: Vec<WorkerTiming>,
    windows: Vec<WindowTiming>,
    resource_samples: Vec<resources::BenchmarkSample>,
    peak_aggregate_rss_mib: Option<u64>,
    min_mem_available_mib: Option<u64>,
    corpus_manifest: Option<&'a Path>,
    worker_ready_semantics: &'static str,
}

const RESOURCE_GUARD_SEMANTICS: &str = "Stop below 4096 MiB effective MemAvailable/cgroup reserve, on worker process-tree VmSwap growth over prelaunch baseline, or when memory PSI full avg10 reaches 1.0% together with new system pswpout. System pswpout alone is telemetry, not worker attribution. Counter/read errors stop for safety; thresholds do not establish causal attribution.";

#[derive(Serialize)]
struct DiarizationBenchmarkReport<'a> {
    role: &'a str,
    audio_seconds: f64,
    elapsed_seconds: f64,
    real_time_factor: f64,
    turn_count: usize,
    threads: usize,
    adapter_args: &'a [String],
    model_revision: &'a str,
    adapter_sha256: String,
    under_ten_minutes: bool,
}

fn meets_30min_target(elapsed_seconds: f64) -> bool {
    elapsed_seconds < 600.0
}

fn benchmark_status(
    failures: &[String],
    missing: &[usize],
    elapsed: f64,
    resource_stop: bool,
) -> &'static str {
    if resource_stop {
        "resource_stop"
    } else if failures
        .iter()
        .any(|error| error.contains("600-second") || error.contains("late benchmark"))
    {
        "timeout"
    } else if !failures.is_empty() {
        "worker_error"
    } else if !missing.is_empty() || !meets_30min_target(elapsed) {
        "timeout"
    } else {
        "success"
    }
}

pub(crate) fn repeated_fourgram_fraction(text: &str) -> f64 {
    let words: Vec<_> = text.split_whitespace().map(str::to_lowercase).collect();
    let groups = words.windows(4);
    let count = groups.len();
    if count == 0 {
        return 0.0;
    }
    let unique = groups.collect::<BTreeSet<_>>().len();
    (count - unique) as f64 / count as f64
}

fn review_flags(
    chunk: &Interval,
    hypotheses: &[(String, Hypothesis)],
    diarization: &Diarization,
) -> Vec<&'static str> {
    let mut flags = Vec::new();
    if hypotheses
        .iter()
        .any(|(_, hypothesis)| repeated_fourgram_fraction(&hypothesis.text) > 0.5)
    {
        flags.push("repeated_asr_text");
    }
    let speech = diarization
        .turns
        .iter()
        .any(|turn| turn.start < chunk.end && turn.end > chunk.start);
    if !speech
        && hypotheses
            .iter()
            .filter(|(_, hypothesis)| !hypothesis.text.trim().is_empty())
            .count()
            == 1
    {
        flags.push("single_asr_hypothesis_without_diarized_speech");
    }
    flags
}

fn prepare_benchmark_audio(input: &Path, output: &Path) -> Result<(PathBuf, PathBuf)> {
    const AUDIO_SECONDS: f64 = 1800.0;
    ensure!(
        input
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mp3")),
        "benchmark input must be MP3"
    );
    let input = input
        .canonicalize()
        .context("benchmark MP3 is unavailable")?;
    ensure!(
        audio::duration(&input)? >= AUDIO_SECONDS,
        "benchmark requires at least 30 minutes of audio"
    );
    ensure!(
        !output.exists() || fs::read_dir(output)?.next().is_none(),
        "benchmark output must be a new or empty directory (cached results invalidate timing)"
    );
    fs::create_dir_all(output)?;
    let output = output.canonicalize()?;
    let wav = output.join("audio.wav");
    audio::normalize(&input, &wav)?;
    Ok((output, wav))
}

pub struct BenchmarkOptions<'a> {
    pub offload: bool,
    pub workers: usize,
    pub worker_peak_mib: Option<u64>,
    pub corpus_manifest: Option<&'a Path>,
}

pub fn benchmark_asr(
    config: &Config,
    input: &Path,
    output: &Path,
    role: &str,
    options: BenchmarkOptions<'_>,
) -> Result<()> {
    let BenchmarkOptions {
        offload,
        workers,
        worker_peak_mib,
        corpus_manifest,
    } = options;
    const AUDIO_SECONDS: f64 = 1800.0;
    let engine = config.asr_engine(role)?;
    ensure!(
        !offload
            || config
                .resources
                .offload_roles
                .iter()
                .any(|allowed| allowed == role),
        "disk offload is not enabled for {role} in resources.offload_roles"
    );
    ensure!(
        (1..=4).contains(&workers),
        "benchmark workers must be between 1 and 4"
    );
    ensure!(
        worker_peak_mib.is_none_or(|value| value > 0),
        "--worker-peak-mib must be positive"
    );
    let configured_peak = if offload {
        config.resources.offload_estimated_peak_mib.get(role)
    } else {
        config.resources.estimated_peak_mib.get(role)
    };
    let estimate = worker_peak_mib.or(configured_peak.copied());
    let reserve = config.resources.reserve_mib.max(4096);
    if workers > 1 {
        worker_peak_mib.context(
            "multiple benchmark workers require an explicit --worker-peak-mib measured for this engine",
        )?;
    }
    crate::models::verify_local(config.model(role))?;
    let adapter_sha256 = hash_file(&config.asr(role).script)?;
    let prep_started = Instant::now();
    let corpus_hash = corpus_manifest.map(hash_file).transpose()?;
    let (output, clips, chunks) = if let Some(manifest) = corpus_manifest {
        let (clips, chunks) = verify_corpus(manifest, input, output, true)?;
        fs::create_dir_all(output)?;
        (output.canonicalize()?, clips, chunks)
    } else {
        let (output, wav) = prepare_benchmark_audio(input, output)?;
        let chunks = audio::chunks(AUDIO_SECONDS, 28.0, 0.8)?;
        let clips = output.join("clips");
        fs::create_dir_all(&clips)?;
        for (i, chunk) in chunks.iter().enumerate() {
            audio::extract(&wav, chunk, &clips, i)?;
        }
        (output, clips, chunks)
    };
    let preparation_seconds = prep_started.elapsed().as_secs_f64();
    let required = estimate
        .context("benchmark requires an estimated worker peak")?
        .saturating_mul(workers as u64)
        .saturating_add(reserve);
    let preflight = resources::benchmark_sample(0, &[]);
    let admission = preflight
        .as_ref()
        .ok()
        .map(|sample| sample.mem_available_mib);
    let reason = match &preflight {
        Err(error) => Some(format!(
            "resource sampling failed before worker launch: {error:#}"
        )),
        Ok(sample) if sample.mem_available_mib < required => Some(format!(
            "resource stop before worker launch: required {required} MiB including {reserve} MiB reserve, available {} MiB",
            sample.mem_available_mib
        )),
        Ok(_) => None,
    };
    if let Some(reason) = reason {
        let report = BenchmarkReport {
            role,
            engine,
            audio_seconds: AUDIO_SECONDS,
            elapsed_seconds: 0.0,
            real_time_factor: 0.0,
            window_count: chunks.len(),
            worker_count: workers,
            estimated_worker_peak_mib: estimate,
            reserve_mib: reserve,
            resource_guard_semantics: RESOURCE_GUARD_SEMANTICS,
            memory_full_avg10_threshold_percent: resources::MEMORY_FULL_AVG10_THRESHOLD_PERCENT,
            empty_window_count: 0,
            total_characters: 0,
            offload,
            threads: config.asr(role).threads,
            max_in_flight: config.asr(role).max_in_flight,
            adapter_args: &config.asr(role).args,
            model_revision: &config.model(role).revision,
            adapter_sha256,
            under_ten_minutes: false,
            status: "resource_stop",
            stop_reason: Some(reason.clone()),
            completed_indices: vec![],
            missing_indices: (0..chunks.len()).collect(),
            failed_indices: vec![],
            preparation_seconds,
            process_cleanup_seconds: 0.0,
            report_write_offset_ms: 0,
            workers: vec![],
            windows: vec![],
            resource_samples: preflight.into_iter().collect(),
            peak_aggregate_rss_mib: None,
            min_mem_available_mib: admission,
            corpus_manifest,
            worker_ready_semantics: "unavailable on ASR wire; ready_offset_ms is null",
        };
        write_json(&output.join("benchmark.json"), &report)?;
        bail!(
            "{reason}; benchmark saved at {}",
            output.join("benchmark.json").display()
        );
    }
    let initial_sample = preflight?;
    let baseline_pswpout = initial_sample.system_pswpout_pages;
    let baseline_own_vmswap_kib = initial_sample.own_vmswap_kib;
    let started = Instant::now();
    let deadline = started + Duration::from_secs(600);
    let telemetry = BenchmarkTelemetry {
        started,
        deadline,
        stop: AtomicBool::new(false),
        events: Mutex::new(BenchmarkEvents {
            samples: vec![initial_sample],
            ..BenchmarkEvents::default()
        }),
    };
    let failures = thread::scope(|scope| {
        let telemetry_ref = &telemetry;
        let sampler = scope.spawn(move || {
            while !telemetry_ref.stop.load(Ordering::Relaxed) {
                let pids: Vec<_> = telemetry_ref
                    .events
                    .lock()
                    .expect("benchmark events mutex poisoned")
                    .pids
                    .iter()
                    .copied()
                    .collect();
                match resources::benchmark_sample(telemetry_ref.offset(), &pids) {
                    Ok(sample) => {
                        if let Err(error) = telemetry_ref.record_sample(
                            sample,
                            reserve,
                            baseline_pswpout,
                            baseline_own_vmswap_kib,
                        ) {
                            telemetry_ref
                                .events
                                .lock()
                                .expect("benchmark events mutex poisoned")
                                .monitoring_error = Some(format!("{error:#}"));
                            telemetry_ref.stop.store(true, Ordering::Relaxed);
                        }
                    }
                    Err(error) => {
                        telemetry_ref
                            .events
                            .lock()
                            .expect("benchmark events mutex poisoned")
                            .monitoring_error = Some(format!("{error:#}"));
                        telemetry_ref.stop.store(true, Ordering::Relaxed);
                    }
                }
                thread::sleep(Duration::from_millis(200));
            }
        });
        let clips_ref = clips.as_path();
        let output_ref = output.as_path();
        let chunks_ref = chunks.as_slice();
        let handles: Vec<_> = (0..workers)
            .map(|worker_number| {
                scope.spawn(move || {
                    run_asr(
                        config,
                        role,
                        engine,
                        clips_ref,
                        output_ref,
                        chunks_ref,
                        WorkerMode {
                            concurrent: workers > 1,
                            offload,
                            worker_number,
                            worker_count: workers,
                            deadline: Some(deadline),
                            benchmark: Some(telemetry_ref),
                            execution: None,
                            retry: None,
                            task: None,
                        },
                    )
                })
            })
            .collect();
        let mut failures = Vec::new();
        for handle in handles {
            match handle.join() {
                Ok(Ok(WorkerOutcome::Complete)) => {}
                Ok(Ok(WorkerOutcome::OutOfMemory)) => failures.push("worker killed by OOM".into()),
                Ok(Ok(WorkerOutcome::Cancelled)) => failures.push("worker cancelled".into()),
                Ok(Err(error)) => failures.push(format!("{error:#}")),
                Err(_) => failures.push("benchmark worker panicked".into()),
            }
        }
        telemetry.stop.store(true, Ordering::Relaxed);
        if sampler.join().is_err() {
            failures.push("resource sampler panicked".into());
        }
        failures
    });
    let total_elapsed = started.elapsed().as_secs_f64();
    let mut failures = failures;
    if let Err(error) = hash_file(&config.asr(role).script).and_then(|hash| {
        ensure!(
            hash == adapter_sha256,
            "ASR adapter script changed during benchmark"
        );
        Ok(())
    }) {
        failures.push(format!("{error:#}"));
    }
    if let Some(manifest) = corpus_manifest {
        match verify_corpus(manifest, input, &output, false).and_then(|_| hash_file(manifest)) {
            Ok(hash) if Some(&hash) == corpus_hash.as_ref() => {}
            Ok(_) => failures.push("corpus manifest changed during benchmark".into()),
            Err(error) => failures.push(format!("corpus changed during benchmark: {error:#}")),
        }
    }
    let mut empty_window_count = 0;
    let mut total_characters = 0;
    let mut events = telemetry
        .events
        .into_inner()
        .expect("benchmark events mutex poisoned");
    let completed: BTreeSet<_> = events.windows.iter().map(|window| window.index).collect();
    for (i, chunk) in chunks
        .iter()
        .enumerate()
        .filter(|(i, _)| completed.contains(i))
    {
        match read_json::<Hypothesis>(&output.join(role).join(format!("{i:05}.json"))).and_then(
            |hypothesis| {
                validate_hypothesis(&hypothesis, chunk.end - chunk.start)?;
                Ok(hypothesis)
            },
        ) {
            Ok(hypothesis) => {
                empty_window_count += usize::from(hypothesis.text.trim().is_empty());
                total_characters += hypothesis.text.chars().count();
            }
            Err(error) => failures.push(format!("window {i}: {error:#}")),
        }
    }
    let missing: Vec<_> = (0..chunks.len())
        .filter(|i| !completed.contains(i))
        .collect();
    let elapsed = if missing.is_empty() {
        events
            .windows
            .iter()
            .map(|window| window.received_offset_ms)
            .max()
            .unwrap_or(0) as f64
            / 1000.0
    } else {
        total_elapsed
    };
    let monitoring_failed = events.monitoring_error.is_some();
    let resource_stop_reason = events.resource_stop_reason.take();
    if let Some(error) = events.monitoring_error.take() {
        failures.push(error);
    }
    if let Some(reason) = &resource_stop_reason {
        failures.push(reason.clone());
    }
    let status = benchmark_status(
        &failures,
        &missing,
        elapsed,
        monitoring_failed
            || resource_stop_reason.is_some()
            || events
                .samples
                .iter()
                .any(|sample| sample.mem_available_mib < reserve),
    );
    let peak_rss = events
        .samples
        .iter()
        .filter(|sample| sample.tracked_process_count > 0)
        .map(|sample| sample.aggregate_rss_mib)
        .max();
    let min_available = events.samples.iter().map(|s| s.mem_available_mib).min();
    let cleanup_seconds = total_elapsed
        - events
            .windows
            .iter()
            .map(|window| window.received_offset_ms)
            .max()
            .unwrap_or(0) as f64
            / 1000.0;
    let report = BenchmarkReport {
        role,
        engine,
        audio_seconds: AUDIO_SECONDS,
        elapsed_seconds: elapsed,
        real_time_factor: elapsed / AUDIO_SECONDS,
        window_count: chunks.len(),
        worker_count: workers,
        estimated_worker_peak_mib: estimate,
        reserve_mib: reserve,
        resource_guard_semantics: RESOURCE_GUARD_SEMANTICS,
        memory_full_avg10_threshold_percent: resources::MEMORY_FULL_AVG10_THRESHOLD_PERCENT,
        empty_window_count,
        total_characters,
        offload,
        threads: config.asr(role).threads,
        max_in_flight: config.asr(role).max_in_flight,
        adapter_args: &config.asr(role).args,
        model_revision: &config.model(role).revision,
        adapter_sha256,
        under_ten_minutes: status == "success",
        status,
        stop_reason: if status == "success" {
            None
        } else if failures.is_empty() {
            Some("incomplete windows or 600-second benchmark limit".into())
        } else {
            Some(failures.join("; "))
        },
        completed_indices: completed.iter().copied().collect(),
        missing_indices: missing,
        failed_indices: events.failed_indices.into_iter().collect(),
        preparation_seconds,
        process_cleanup_seconds: cleanup_seconds,
        report_write_offset_ms: started.elapsed().as_millis(),
        workers: events.workers.into_values().collect(),
        windows: events.windows,
        resource_samples: events.samples,
        peak_aggregate_rss_mib: peak_rss,
        min_mem_available_mib: min_available,
        corpus_manifest,
        worker_ready_semantics: "unavailable on ASR wire; ready_offset_ms is null",
    };
    write_json(&output.join("benchmark.json"), &report)?;
    println!(
        "{role}: 30 minutes audio in {elapsed:.1} s; RTF {:.3}; under 10 min: {}",
        report.real_time_factor, report.under_ten_minutes
    );
    ensure!(
        report.under_ten_minutes,
        "benchmark {status}: {}; saved at {}",
        report
            .stop_reason
            .as_deref()
            .unwrap_or("incomplete or exceeded deadline"),
        output.join("benchmark.json").display()
    );
    Ok(())
}

pub fn benchmark_diarization(config: &Config, input: &Path, output: &Path) -> Result<()> {
    const AUDIO_SECONDS: f64 = 1800.0;
    crate::models::verify_local(config.model("diarization"))?;
    let adapter_sha256 = hash_file(&config.diarization.script)?;
    let (output, wav) = prepare_benchmark_audio(input, output)?;
    let clips = output.join("clips");
    fs::create_dir_all(&clips)?;
    let sample = audio::extract(
        &wav,
        &Interval {
            start: 0.0,
            end: AUDIO_SECONDS,
        },
        &clips,
        0,
    )?;
    let result = output.join("diarization.partial.json");
    let mut command = Command::new(&config.diarization.program);
    command
        .arg(&config.diarization.script)
        .args(&config.diarization.args)
        .arg("--model")
        .arg(&config.model("diarization").path)
        .arg("--input")
        .arg(&sample)
        .arg("--output")
        .arg(&result)
        .arg("--threads")
        .arg(config.diarization.threads.to_string());
    let started = std::time::Instant::now();
    process::run(
        &mut command,
        &output.join("diarization.stdout"),
        &output.join("diarization.stderr"),
        Duration::from_secs(600),
    )?;
    let elapsed = started.elapsed().as_secs_f64();
    ensure!(
        hash_file(&config.diarization.script)? == adapter_sha256,
        "diarization adapter script changed during benchmark; timing provenance is invalid"
    );
    let turns: Diarization = read_json(&result)?;
    validate_diarization(&turns, AUDIO_SECONDS)?;
    preserve_diarization_native(&result, &output)?;
    fs::rename(result, output.join("diarization.json"))?;
    let report = DiarizationBenchmarkReport {
        role: "diarization",
        audio_seconds: AUDIO_SECONDS,
        elapsed_seconds: elapsed,
        real_time_factor: elapsed / AUDIO_SECONDS,
        turn_count: turns.turns.len(),
        threads: config.diarization.threads,
        adapter_args: &config.diarization.args,
        model_revision: &config.model("diarization").revision,
        adapter_sha256,
        under_ten_minutes: meets_30min_target(elapsed),
    };
    write_json(&output.join("benchmark.json"), &report)?;
    println!(
        "diarization: 30 minutes audio in {elapsed:.1} s; RTF {:.3}; under 10 min: {}",
        report.real_time_factor, report.under_ten_minutes
    );
    ensure!(
        report.under_ten_minutes,
        "diarization exceeded the required 10-minute limit; benchmark saved at {}",
        output.join("benchmark.json").display()
    );
    Ok(())
}

#[cfg(test)]
pub fn transcribe(
    config: &Config,
    input: &Path,
    output: &Path,
    sequential_asr: bool,
) -> Result<()> {
    ensure!(
        transcribe_outcome(config, input, output, sequential_asr)? == Outcome::Complete,
        "project is waiting for LLM review"
    );
    Ok(())
}

pub fn transcribe_outcome(
    config: &Config,
    input: &Path,
    output: &Path,
    sequential_asr: bool,
) -> Result<Outcome> {
    transcribe_step(config, input, output, sequential_asr, None)
}

pub(crate) fn transcribe_step(
    config: &Config,
    input: &Path,
    output: &Path,
    sequential_asr: bool,
    rerun: Option<&str>,
) -> Result<Outcome> {
    transcribe_selected(config, input, output, sequential_asr, rerun, None)
}

pub(crate) fn transcribe_selected(
    config: &Config,
    input: &Path,
    output: &Path,
    sequential_asr: bool,
    rerun: Option<&str>,
    target: Option<workflow::Step>,
) -> Result<Outcome> {
    transcribe_selected_with_language(config, input, output, sequential_asr, rerun, target, None)
}

fn historical_backend_config(
    config: &Config,
    saved: Option<&JobManifest>,
    output: &Path,
    input_hash: &str,
    rerun: Option<&str>,
) -> Result<(Config, bool)> {
    let mut selected = config.clone();
    let Some(saved) = saved else {
        return Ok((selected, false));
    };
    if matches!(rerun, Some("audio" | "chunks" | "asr:primeline"))
        || saved.asr_roles != ["primeline"]
        || !output.join("workflow.json").exists()
    {
        return Ok((selected, false));
    }
    let (Some(old), Some(current)) = (saved.asr.get("primeline"), config.asr.get("primeline"))
    else {
        return Ok((selected, false));
    };
    fn recognition_args(args: &[String]) -> Vec<&str> {
        let mut result = Vec::new();
        let mut index = 0;
        while index < args.len() {
            match args[index].as_str() {
                "--onnx-model" => index += 2,
                "--require-local-attention" => index += 1,
                value => {
                    result.push(value);
                    index += 1;
                }
            }
        }
        result
    }
    if !current
        .args
        .iter()
        .any(|arg| arg == "--require-local-attention")
        || recognition_args(&old.args) != recognition_args(&current.args)
        || old.program != current.program
        || old.engine != current.engine
        || old.threads != current.threads
        || old.max_in_flight != current.max_in_flight
        || saved.input_sha256 != input_hash
        || !saved
            .models
            .iter()
            .find(|model| model.role == "primeline")
            .zip(config.models.iter().find(|model| model.role == "primeline"))
            .is_some_and(|(old, new)| old.repo == new.repo && old.revision == new.revision)
    {
        return Ok((selected, false));
    }
    // An unchanged backend is an ordinary resume, not a predecessor migration.
    if old.args == current.args
        && saved.asr_script_sha256.get("primeline") == Some(&hash_file(Path::new(&current.script))?)
    {
        return Ok((selected, false));
    }
    let state = workflow::status(output)?;
    let Some(stage) = state.stages.get("asr:primeline") else {
        return Ok((selected, false));
    };
    if stage.status != workflow::State::Ready
        || workflow::completed_stage_artifact(output, "asr:primeline")?.0
            != stage.output_sha256.clone().unwrap_or_default()
    {
        return Ok((selected, false));
    }
    if output.join(".execution/state.json").exists() {
        let snapshot = crate::execution::snapshot(output)?;
        if snapshot.attempts.values().any(|attempt| {
            attempt.step == "asr:primeline"
                && matches!(attempt.kind.as_str(), "retry" | "restart")
                && matches!(
                    attempt.status,
                    workflow::State::NotStarted | workflow::State::Running
                )
        }) {
            return Ok((selected, false));
        }
    }
    selected.asr.insert("primeline".into(), old.clone());
    let export_path = tdt_model_manifest(&selected, "primeline")?;
    let export: serde_json::Value = read_json(&export_path)?;
    let known_global = export["version"] == 1
        && export["artifact_sha256"]["encoder-model.onnx"]
            == "f6c7c0f6874c09733cf422617d62378663e57f397e797a5e775ec1659118147a";
    let known_local = export["version"] == 2
        && hash_file(&export_path)?
            == "b1d67c531e956f05d9d4035a08edcd686c126b5cbf917d86f6cc5fb06e0330fc";
    let known_layered = export["version"] == 3
        && hash_file(&export_path)?
            == "71aa0f6621ce2c8c29b505b5b97ec2134f9b50537affaf139933b30ae0ff776a";
    ensure!(
        (known_global || known_local || known_layered)
            && export["source"]["repo"] == "primeline/parakeet-primeline"
            && export["source"]["revision"] == "3f1a9bcb611dfeda53fe74fe5f1a3d5701e8023e"
            && export["source"]["checkpoint_sha256"]
                == "1b7f6e4f5dcffabd44464a4f8afbb0688f71ea972c960e19efce36e73494c80f",
        "historical checkpoint backend is not a known pinned predecessor export"
    );
    Ok((selected, true))
}

pub(crate) fn transcribe_selected_with_language(
    config: &Config,
    input: &Path,
    output: &Path,
    sequential_asr: bool,
    rerun: Option<&str>,
    target: Option<workflow::Step>,
    requested_language: Option<crate::config::RecordingLanguage>,
) -> Result<Outcome> {
    let started = Instant::now();
    ensure!(
        input
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mp3")),
        "input must be MP3"
    );
    if crate::project_storage::is_compacted(output)? {
        ensure!(
            rerun.is_none()
                && target
                    .as_ref()
                    .is_none_or(|step| matches!(step, workflow::Step::Export)),
            "project working data was compacted; transcribe into a new project to run stages"
        );
        if let Some(outcome) =
            workflow::compacted_outcome(config, output, Some(input), requested_language)?
        {
            return Ok(outcome);
        }
    }
    let original_input = input.to_path_buf();
    let input = input.canonicalize().context("input MP3 is unavailable")?;
    let hash = hash_file(&input)?;
    fs::create_dir_all(output).with_context(|| format!("cannot create {}", output.display()))?;
    let output = output
        .canonicalize()
        .context("job directory is unavailable")?;
    let meta = output.join("manifest.json");
    let legacy = if meta.exists() {
        Some(read_json::<JobManifest>(&meta)?)
    } else {
        None
    };
    let (project_config, historical_asr) =
        historical_backend_config(config, legacy.as_ref(), &output, &hash, rerun)?;
    let config = &project_config;
    let recording_language = requested_language.or_else(|| {
        legacy
            .as_ref()
            .and_then(|manifest| manifest.recording_language)
    });
    let mut asr_roles = config.select_asr_roles(config.asr_selection.as_deref())?;
    let processing = if legacy.is_none()
        && output.join("workflow.json").exists()
        && !matches!(rerun, Some("audio" | "chunks"))
    {
        workflow::status(&output)?.processing
    } else {
        selected_processing_plan(config, &asr_roles, legacy.as_ref(), rerun)?
    };
    for step in target
        .as_ref()
        .map(|step| step.as_str())
        .into_iter()
        .chain(rerun)
    {
        if let Some(role) = step.strip_prefix("asr:") {
            ensure!(
                asr_roles.iter().any(|selected| selected == role),
                "{step} is outside the project ASR selection; include {role} with --asr"
            );
        }
    }
    if config.alignment.is_some() {
        ensure!(
            asr_roles.len() == 1,
            "production utterance alignment requires exactly one selected ASR source"
        );
        if !rerun.is_some_and(|step| step != "export")
            && output.join("reviews").exists()
            && workflow::status(&output)?.alignment.is_none()
        {
            bail!(
                "legacy review results are present; use a fresh project or an explicit rerun before enabling utterance alignment"
            );
        }
        if !rerun.is_some_and(|step| step != "export") {
            for review_mapping in [
                output.join("review-flags.json"),
                output.join("reviews/scopes.json"),
            ] {
                if review_mapping.exists() {
                    let saved: Vec<ScopedReviewMapping> = read_json(&review_mapping)?;
                    ensure!(
                        saved.iter().all(|scope| scope.schema_version == 2),
                        "review scope mapping changed; explicit review rerun required"
                    );
                }
            }
        }
    }
    let selected = workflow::prerequisite_steps_for_mode(
        target.as_ref(),
        &asr_roles,
        config.alignment.is_some(),
        processing
            .as_ref()
            .is_some_and(audio::ProcessingPlan::is_whole_file),
    )?;
    let asr_script_sha256 = config
        .asr
        .iter()
        .map(|(role, adapter)| {
            let old = legacy.as_ref();
            if !asr_roles.contains(role) {
                return Ok((
                    role.clone(),
                    old.and_then(|manifest| manifest.asr_script_sha256.get(role))
                        .cloned()
                        .unwrap_or_else(|| "not-selected".into()),
                ));
            }
            Ok((
                role.clone(),
                if historical_asr && role == "primeline" {
                    old.and_then(|manifest| manifest.asr_script_sha256.get(role))
                        .cloned()
                        .context("historical ASR checkpoint lacks script identity")?
                } else {
                    asr_checkpoint_script_hash(
                        &adapter.script,
                        old.and_then(|m| m.asr.get(role))
                            .map(|a| a.script.as_path()),
                        old.and_then(|m| m.asr_script_sha256.get(role))
                            .map(String::as_str),
                    )?
                },
            ))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    let manifest = JobManifest {
        schema_version: 1,
        input_sha256: hash.clone(),
        models: config.models.clone(),
        asr: config.asr.clone(),
        asr_script_sha256,
        diarization: config.diarization.clone(),
        diarization_script_sha256: stage_file_hash(
            &config.diarization.script,
            legacy.as_ref().map(|m| m.diarization.script.as_path()),
            legacy
                .as_ref()
                .map(|m| m.diarization_script_sha256.as_str()),
        )?,
        llm: config.llm.clone(),
        review_rules: config.review_rules.clone(),
        review_rules_sha256: config
            .review_rules
            .as_deref()
            .map(|path| {
                stage_file_hash(
                    path,
                    legacy.as_ref().and_then(|m| m.review_rules.as_deref()),
                    legacy
                        .as_ref()
                        .and_then(|m| m.review_rules_sha256.as_deref()),
                )
            })
            .transpose()?,
        asr_roles: asr_roles.clone(),
        recording_language,
        processing,
    };
    let whole_file = whole_file_processing(&manifest);
    if let Some(step) = rerun {
        workflow::ensure_supported_step(step, whole_file)?;
    }
    let identity = config
        .alignment
        .as_ref()
        .map(workflow::AlignmentIdentity::from_config)
        .transpose()?;
    let mut job = if let Some(identity) = identity {
        workflow::Project::open_with_alignment(
            &output,
            &original_input,
            &manifest,
            legacy.as_ref(),
            rerun,
            Some(identity),
        )?
    } else {
        workflow::Project::open(&output, &original_input, &manifest, legacy.as_ref(), rerun)?
    };
    let _interrupt_guard = process::InterruptGuard::install()?;
    let execution = job.execution();
    execution.set_mode_steps(&selected)?;
    if !job.ready("review") {
        preserve_conversation_response_plan(&execution, &output.join("reviews"))?;
    }
    execution.set_metadata(config, sequential_asr)?;
    let duration = match audio::duration(&input) {
        Ok(duration) => duration,
        Err(error) => {
            job.warning("audio", false, &format!("{error:#}"))?;
            block_required_descendants(&job, "audio", false, "required audio could not be read")?;
            return Err(error);
        }
    };
    execution.set_duration(duration)?;
    let mut planned_chunks = asr_intervals(&manifest, duration)?;
    let audio_total_ms = (duration * 1000.0).ceil() as u64;
    let fragment_ids: Vec<_> = (0..planned_chunks.len()).collect();
    if !whole_file {
        execution.set_units("chunks", &fragment_ids, "fragments")?;
    }
    for role in &asr_roles {
        execution.set_units(&format!("asr:{role}"), &fragment_ids, "fragments")?;
    }
    if config.alignment.is_none() {
        execution.set_units("review", &fragment_ids, "validated replies")?;
        execution.set_units("review-flags", &fragment_ids, "inspected fragments")?;
    }
    execution.set_units("export", &[0, 1], "verified files")?;
    let terminal = crate::terminal::start(execution.clone(), started)?;
    let outcome = (|| -> Result<Outcome> {
        let _quality_refresh = crate::quality::RefreshOnExit {
            project: &output,
            settings: &config.quality,
        };
        for (role, adapter) in &config.asr {
            if !asr_roles.contains(role) {
                continue;
            }
            let step = format!("asr:{role}");
            if File::open(&adapter.script).is_err() {
                job.cached_warning(
                    &step,
                    "ASR adapter is unavailable; using validated cached output",
                )?;
            }
            if config
                .models
                .iter()
                .find(|m| m.role == *role)
                .is_some_and(|m| !m.path.exists())
            {
                job.cached_warning(
                    &step,
                    "ASR model is unavailable; using validated cached output",
                )?;
            }
        }
        if File::open(&config.diarization.script).is_err() {
            job.cached_warning(
                "diarization",
                "diarization adapter is unavailable; using validated cached output",
            )?;
        }
        if config
            .models
            .iter()
            .find(|m| m.role == "diarization")
            .is_some_and(|m| !m.path.exists())
        {
            job.cached_warning(
                "diarization",
                "diarization model is unavailable; using validated cached output",
            )?;
        }
        if config
            .review_rules
            .as_ref()
            .is_some_and(|path| File::open(path).is_err())
        {
            job.cached_warning(
                "review",
                "review rules are unavailable; using validated cached review",
            )?;
        }
        write_json(&meta, &manifest)?;
        let wav = output.join("audio.wav");
        if execution.cancelled("audio")? || process::interrupted() {
            return required_stage_outcome(
                &job,
                "audio",
                "required audio preparation was cancelled",
            );
        }
        let prepare_audio = !job.ready("audio");
        let result = (|| -> Result<()> {
            if prepare_audio {
                job.begin("audio")?;
                let partial = output.join("audio.partial.wav");
                let task = task_context(&execution, "audio", Some(audio_total_ms));
                audio::normalize_observed(&input, &partial, Some(&task))?;
                fs::rename(partial, &wav)?;
                execution.numeric_progress(
                    "audio",
                    audio_total_ms,
                    Some(audio_total_ms),
                    "audio ms",
                )?;
            }
            if whole_file {
                let source_duration = audio::normalized_wav_duration(&wav)?;
                if let Some(audio::ProcessingPlan {
                    processing: audio::ProcessingMode::WholeFile { max_seconds, .. },
                    ..
                }) = &manifest.processing
                {
                    ensure!(
                        source_duration <= *max_seconds,
                        "audio exceeds whole-file maximum"
                    );
                }
                planned_chunks[0].end = source_duration;
            }
            if prepare_audio {
                job.finish("audio")?;
            }
            Ok(())
        })();
        if let Err(error) = result {
            if error.is::<process::TaskCancelled>()
                || execution.cancelled("audio")?
                || process::interrupted()
            {
                return required_stage_outcome(
                    &job,
                    "audio",
                    "required audio preparation was cancelled",
                );
            }
            job.warning("audio", false, &format!("{error:#}"))?;
            block_required_descendants(&job, "audio", false, "required audio preparation failed")?;
            return Err(error);
        }
        if target == Some(workflow::Step::Audio) {
            return checkpoint_with_checks(
                &mut job,
                config,
                &output,
                "audio",
                Outcome::StageComplete,
            );
        }
        let chunks = if whole_file {
            planned_chunks
        } else if selected.contains("chunks") {
            let result = (|| -> Result<Vec<Interval>> {
                let chunks_path = output.join("chunks.json");
                let chunks: Vec<Interval> = if job.ready("chunks") {
                    read_json(&chunks_path)?
                } else {
                    job.begin("chunks")?;
                    let chunks = planned_chunks;
                    write_json(&chunks_path, &chunks)?;
                    chunks
                };
                let clips = output.join("clips");
                crate::quality::auto_refresh(&output, &config.quality);
                fs::create_dir_all(&clips)?;
                for (i, interval) in chunks.iter().enumerate() {
                    if execution.cancelled("chunks")? || process::interrupted() {
                        return Err(process::TaskCancelled.into());
                    }
                    let clip = clips.join(format!("{i:05}.wav"));
                    if !clip.exists() {
                        let task = task_context(&execution, "chunks", None);
                        audio::extract_observed(&wav, interval, &clips, i, Some(&task))?;
                    }
                    let (_, samples) = pcm_sha256(&clip)?;
                    ensure!(samples > 0, "saved fragment {i} has no PCM samples");
                    execution.unit_done("chunks", i)?;
                }
                if !job.ready("chunks") {
                    job.finish("chunks")?;
                }
                Ok(chunks)
            })();
            match result {
                Ok(chunks) => chunks,
                Err(error) => {
                    if error.is::<process::TaskCancelled>()
                        || execution.cancelled("chunks")?
                        || process::interrupted()
                    {
                        return required_stage_outcome(
                            &job,
                            "chunks",
                            "required audio fragments were cancelled",
                        );
                    }
                    job.warning("chunks", false, &format!("{error:#}"))?;
                    block_required_descendants(
                        &job,
                        "chunks",
                        false,
                        "required audio fragments failed",
                    )?;
                    return Err(error);
                }
            }
        } else {
            Vec::new()
        };
        let clips = output.join("clips");
        if target == Some(workflow::Step::Chunks) {
            return checkpoint_with_checks(
                &mut job,
                config,
                &output,
                "chunks",
                Outcome::StageComplete,
            );
        }
        if let Err(error) = run_pending_asr_retries(
            &mut job, config, &asr_roles, &selected, &clips, &output, &chunks,
        ) {
            if error.is::<process::TaskCancelled>() {
                return cancellation_outcome(&execution);
            }
            return Err(error);
        }
        let diarization_ready = job.ready("diarization");
        let overlap = config.resources.overlap_diarization
            && selected.contains("diarization")
            && asr_roles
                .iter()
                .any(|role| selected.contains(format!("asr:{role}").as_str()))
            && !diarization_ready
            && !output.join("diarization.json").exists()
            && !execution.is_skipped("diarization")?
            && asr_roles.iter().any(|role| {
                (0..chunks.len()).any(|i| !output.join(role).join(format!("{i:05}.json")).exists())
            })
            && admit_diarization_overlap(config, &asr_roles)?;
        let mut run_asr_stages = || -> Result<()> {
            if !asr_roles
                .iter()
                .any(|role| selected.contains(format!("asr:{role}").as_str()))
            {
                return Ok(());
            }
            let waiting_path = output.join("waiting-resources.json");
            if waiting_path.exists() {
                let waiting: WaitingResources = read_json(&waiting_path)?;
                crate::config::validate_asr_roles(std::slice::from_ref(&waiting.role))?;
                if selected.contains(format!("asr:{}", waiting.role).as_str()) {
                    resume_resource_wait(
                        config,
                        &manifest,
                        legacy.as_ref(),
                        &waiting_path,
                        &waiting,
                        resources::memory()?.available_mib,
                        job.ready(&format!("asr:{}", waiting.role)),
                    )?;
                } else {
                    eprintln!(
                        "Ignoring saved resource wait for unselected ASR role {}",
                        waiting.role
                    );
                }
            }
            let mut remaining = Vec::new();
            for role in &asr_roles {
                let step = format!("asr:{role}");
                if selected.contains(step.as_str())
                    && !execution.cancelled(&step)?
                    && (!job.ready(&step)
                        || (0..chunks.len())
                            .any(|i| !output.join(role).join(format!("{i:05}.json")).exists()))
                {
                    remaining.push(role.as_str());
                }
            }
            let mut model_errors = Vec::new();
            remaining.retain(|role| {
                if (0..chunks.len())
                    .all(|i| output.join(role).join(format!("{i:05}.json")).exists())
                {
                    return true;
                }
                match crate::models::verify_local(config.model(role)) {
                    Ok(()) => true,
                    Err(error) => {
                        model_errors.push((*role, format!("{error:#}")));
                        false
                    }
                }
            });
            for (role, error) in &model_errors {
                job.warning(&format!("asr:{role}"), false, error)?;
            }
            let mut oom_attempts = BTreeMap::<&str, usize>::new();
            let mut oom_reasons = BTreeMap::<&str, String>::new();
            let mut force_one_worker = sequential_asr;
            let mut force_offload = BTreeSet::<&str>::new();
            while !remaining.is_empty() {
                let budget = resources::memory()?;
                let batch = resources::choose_batch(
                    &remaining,
                    budget,
                    &config.resources,
                    force_one_worker,
                )?;
                let mut auto_attempts = BTreeMap::new();
                for (role, _) in &batch {
                    let step = format!("asr:{role}");
                    job.begin(&step)?;
                    let snapshot = execution.snapshot()?;
                    let id = snapshot.stages[&step]
                        .active_attempt
                        .as_ref()
                        .context("ASR stage has no active attempt after begin")?;
                    if snapshot.attempts[id].auto_retry {
                        auto_attempts.insert(*role, (id.clone(), Instant::now()));
                    }
                    let operation = oom_reasons
                        .remove(role)
                        .unwrap_or_else(|| "loading backend / waiting for first result".into());
                    execution.operation(&step, &operation)?;
                }
                let concurrent = batch.iter().map(|(_, count)| count).sum::<usize>() > 1;
                let modes: BTreeMap<_, _> = batch
                    .iter()
                    .map(|(role, count)| {
                        let offload = config.resources.offload_dir.is_some()
                            && *count == 1
                            && config
                                .resources
                                .offload_roles
                                .iter()
                                .any(|allowed| allowed == role)
                            && (force_offload.contains(role)
                                || (batch.len() == 1
                                    && resources::single_worker_peak_mib(role, &config.resources)
                                        > budget
                                            .available_mib
                                            .saturating_sub(config.resources.reserve_mib)));
                        (*role, offload)
                    })
                    .collect();
                let offload_roles: Vec<_> = batch
                    .iter()
                    .map(|(role, _)| *role)
                    .filter(|role| modes[role])
                    .collect();
                resources::record_admission(
                    &output,
                    &batch,
                    &offload_roles,
                    budget,
                    &config.resources,
                    force_one_worker,
                )?;
                let outcomes = thread::scope(|scope| -> Result<Vec<(&str, WorkerOutcome)>> {
                    let intervals = &chunks;
                    let clips_ref = clips.as_path();
                    let output_ref = output.as_path();
                    let execution_ref = &execution;
                    let completions: BTreeMap<_, _> = batch
                        .iter()
                        .map(|(role, count)| {
                            (
                                *role,
                                Arc::new((AtomicU64::new(*count as u64), AtomicBool::new(false))),
                            )
                        })
                        .collect();
                    let mut handles = Vec::new();
                    for (role, worker_count) in &batch {
                        let engine = config.asr_engine(role)?;
                        for worker_number in 0..*worker_count {
                            let offload = modes[role];
                            let completion = Arc::clone(&completions[role]);
                            let auto_attempt = auto_attempts.get(role).cloned();
                            handles.push((
                                *role,
                                scope.spawn(move || {
                                    let step = format!("asr:{role}");
                                    let task = if let Some((id, started)) = &auto_attempt {
                                        auto_asr_task_context(execution_ref, &step, id, *started)
                                    } else {
                                        task_context(execution_ref, &step, None)
                                    };
                                    let result = run_asr(
                                        config,
                                        role,
                                        engine,
                                        clips_ref,
                                        output_ref,
                                        intervals,
                                        WorkerMode {
                                            concurrent,
                                            offload,
                                            worker_number,
                                            worker_count: *worker_count,
                                            deadline: None,
                                            benchmark: None,
                                            execution: Some(execution_ref),
                                            retry: None,
                                            task: Some(&task),
                                        },
                                    )
                                    .or_else(|error| cancelled_worker_or_error(&task, error));
                                    if let Some((id, started)) = &auto_attempt {
                                        execution_ref
                                            .record_runtime(id, elapsed_seconds(*started))?;
                                    }
                                    if !matches!(result, Ok(WorkerOutcome::Complete)) {
                                        completion.1.store(true, Ordering::SeqCst);
                                    }
                                    if completion.0.fetch_sub(1, Ordering::SeqCst) == 1
                                        && !completion.1.load(Ordering::SeqCst)
                                    {
                                        if let Err(error) = task.check_cancelled() {
                                            return cancelled_worker_or_error(&task, error);
                                        }
                                        for (index, chunk) in intervals.iter().enumerate() {
                                            let value: Hypothesis = read_json(
                                                &output_ref
                                                    .join(role)
                                                    .join(format!("{index:05}.json")),
                                            )?;
                                            validate_hypothesis(&value, chunk.end - chunk.start)?;
                                        }
                                        if let Err(error) =
                                            execution_ref.finish_stage(&format!("asr:{role}"))
                                        {
                                            return cancelled_worker_or_error(&task, error);
                                        }
                                    }
                                    result
                                }),
                            ));
                        }
                    }
                    let mut errors = Vec::new();
                    let mut outcomes = Vec::new();
                    for (role, handle) in handles {
                        match handle.join() {
                            Ok(Ok(outcome)) => outcomes.push((role, outcome)),
                            Ok(Err(err)) => errors.push(err),
                            Err(_) => errors.push(anyhow::anyhow!("ASR worker panicked")),
                        }
                    }
                    if let Some(index) = errors
                        .iter()
                        .position(|error| error.is::<process::TaskCancelled>())
                    {
                        return Err(errors.swap_remove(index));
                    }
                    ensure!(
                        errors.is_empty(),
                        "ASR failed: {}",
                        errors
                            .iter()
                            .map(|error| format!("{error:#}"))
                            .collect::<Vec<_>>()
                            .join("; ")
                    );
                    Ok(outcomes)
                })?;
                for (role, outcome) in outcomes {
                    let step = format!("asr:{role}");
                    if matches!(
                        outcome,
                        WorkerOutcome::Cancelled | WorkerOutcome::OutOfMemory
                    ) && !process::interrupted()
                    {
                        let snapshot = execution.snapshot()?;
                        if !snapshot.skipped.contains(&step)
                            && snapshot.auto_runtime_seconds
                                >= snapshot.budget.max_auto_runtime_seconds
                            && snapshot.stages[&step]
                                .active_attempt
                                .as_ref()
                                .is_some_and(|id| snapshot.attempts[id].auto_retry)
                        {
                            job.warning(&step, false, "automatic retry runtime budget exhausted")?;
                            write_json(
                                &waiting_path,
                                &WaitingResources {
                                    role: role.to_owned(),
                                    available_mib: resources::memory()?.available_mib,
                                    settings: config.resources.clone(),
                                    backend_identity: Some(backend_identity(&manifest, role)?),
                                },
                            )?;
                            bail!(
                                "{role} exceeded the automatic retry runtime budget; job is waiting for resources in {}",
                                waiting_path.display()
                            );
                        }
                    }
                    if outcome == WorkerOutcome::Cancelled {
                        if process::interrupted()
                            || execution.snapshot()?.interrupted
                            || !execution.cancelled(&format!("asr:{role}"))?
                        {
                            return Err(process::TaskCancelled.into());
                        }
                        continue;
                    }
                    if outcome == WorkerOutcome::OutOfMemory {
                        if process::interrupted() || execution.snapshot()?.interrupted {
                            return Err(process::TaskCancelled.into());
                        }
                        if execution.cancelled(&format!("asr:{role}"))? {
                            continue;
                        }
                        eprintln!(
                            "{role}: isolated worker was killed by OOM; previous chunks remain saved"
                        );
                        let attempts = {
                            let count = oom_attempts.entry(role).or_default();
                            *count += 1;
                            *count
                        };
                        let missing: Vec<_> = (0..chunks.len())
                            .filter(|index| {
                                !output.join(role).join(format!("{index:05}.json")).exists()
                            })
                            .collect();
                        if missing.is_empty() {
                            for (index, chunk) in chunks.iter().enumerate() {
                                let hypothesis: Hypothesis =
                                    read_json(&output.join(role).join(format!("{index:05}.json")))?;
                                validate_hypothesis(&hypothesis, chunk.end - chunk.start)?;
                            }
                            execution.finish_stage(&format!("asr:{role}"))?;
                            continue;
                        }
                        let reason = format!(
                            "resource-oom-v1 (initiator: rule): worker OOM; attempt {attempts}; missing fragments {missing:?}"
                        );
                        job.warning(&format!("asr:{role}"), false, &reason)?;
                        oom_reasons.insert(role, reason);
                        force_one_worker = true;
                        if config.resources.offload_dir.is_some()
                            && config
                                .resources
                                .offload_roles
                                .iter()
                                .any(|allowed| allowed == role)
                            && !modes[role]
                        {
                            force_offload.insert(role);
                            eprintln!("{role}: retrying with verified CPU/disk offload");
                        }
                        let snapshot = execution.snapshot()?;
                        let automatic_repeats = snapshot
                            .attempts
                            .values()
                            .filter(|attempt| attempt.auto_retry)
                            .count();
                        let automatic_budget_exhausted = automatic_repeats
                            >= snapshot.budget.max_auto_repeats as usize
                            || snapshot.auto_runtime_seconds
                                >= snapshot.budget.max_auto_runtime_seconds;
                        if whole_file_processing(&manifest)
                            || attempts > config.resources.oom_retries
                            || automatic_budget_exhausted
                        {
                            write_json(
                                &waiting_path,
                                &WaitingResources {
                                    role: role.to_owned(),
                                    available_mib: resources::memory()?.available_mib,
                                    settings: config.resources.clone(),
                                    backend_identity: Some(backend_identity(&manifest, role)?),
                                },
                            )?;
                            bail!(
                                "{role} was killed by OOM after {} attempt(s); job is waiting for resources in {}{}",
                                attempts,
                                waiting_path.display(),
                                if automatic_budget_exhausted {
                                    "; automatic retry budget exhausted"
                                } else {
                                    ""
                                }
                            );
                        }
                        plan_oom_restart(
                            &execution,
                            role,
                            &missing,
                            oom_reasons[role].as_str(),
                            budget.available_mib,
                        )?;
                        let retry_at = Instant::now() + Duration::from_secs(5 * attempts as u64);
                        let task = task_context(&execution, &format!("asr:{role}"), None);
                        while Instant::now() < retry_at {
                            task.check_cancelled()?;
                            thread::sleep(
                                Duration::from_millis(250)
                                    .min(retry_at.saturating_duration_since(Instant::now())),
                            );
                        }
                    }
                }
                let mut next = Vec::new();
                for role in remaining {
                    let step = format!("asr:{role}");
                    if execution.cancelled(&step)? {
                        continue;
                    }
                    let stage_ready = execution
                        .snapshot()?
                        .stages
                        .get(&step)
                        .is_some_and(|stage| stage.status == workflow::State::Ready);
                    if !stage_ready
                        || (0..chunks.len())
                            .any(|i| !output.join(role).join(format!("{i:05}.json")).exists())
                    {
                        next.push(role);
                    }
                }
                remaining = next;
            }
            ensure!(
                model_errors.is_empty(),
                "ASR model integrity failed: {}",
                model_errors
                    .iter()
                    .map(|(role, error)| format!("{role}: {error}"))
                    .collect::<Vec<_>>()
                    .join("; ")
            );
            Ok(())
        };
        let (asr_run, overlapped_diarization) = if overlap {
            thread::scope(|scope| {
                let worker = scope.spawn(|| {
                    run_diarization(
                        config,
                        &execution,
                        &output,
                        &wav,
                        duration,
                        diarization_ready,
                    )
                });
                let asr_run = run_asr_stages();
                let diarization = worker
                    .join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("diarization worker panicked")));
                (asr_run, Some(diarization))
            })
        } else {
            (run_asr_stages(), None)
        };
        if let Err(error) = &asr_run
            && error.is::<process::TaskCancelled>()
        {
            return cancellation_outcome(&execution);
        }
        if asr_run.is_ok() {
            job.status = workflow::status(&output)?;
        }
        if asr_run.is_ok()
            && let Err(error) = run_pending_asr_retries(
                &mut job, config, &asr_roles, &selected, &clips, &output, &chunks,
            )
        {
            if error.is::<process::TaskCancelled>() {
                return cancellation_outcome(&execution);
            }
            return Err(error);
        }
        if asr_run.is_ok()
            && let Err(error) = run_pending_checks(&mut job, config, &output)
        {
            if error.is::<process::TaskCancelled>() {
                return cancellation_outcome(&execution);
            }
            return Err(error);
        }
        if let Some(step) = target
            .as_ref()
            .filter(|step| step.as_str().starts_with("asr:"))
        {
            asr_run?;
            if execution.cancelled(step.as_str())? || process::interrupted() {
                return cancellation_outcome(&execution);
            }
            let role = step
                .as_str()
                .strip_prefix("asr:")
                .context("invalid ASR stage")?;
            for (i, chunk) in chunks.iter().enumerate() {
                validate_hypothesis(
                    &read_json::<Hypothesis>(&output.join(role).join(format!("{i:05}.json")))?,
                    chunk.end - chunk.start,
                )?;
            }
            if !job.ready(step.as_str()) {
                job.finish(step.as_str())?;
            }
            return checkpoint_with_checks(
                &mut job,
                config,
                &output,
                step.as_str(),
                Outcome::StageComplete,
            );
        }
        let diarization_run = if target == Some(workflow::Step::Alignment) {
            Ok(Diarization {
                turns: Vec::new(),
                exclusive_turns: Vec::new(),
            })
        } else if let Some(result) = overlapped_diarization {
            result
        } else {
            run_diarization(
                config,
                &execution,
                &output,
                &wav,
                duration,
                diarization_ready,
            )
        };
        job.status = workflow::status(&output)?;
        if let Err(error) = &diarization_run
            && error.is::<process::TaskCancelled>()
        {
            return cancellation_outcome(&execution);
        }
        if asr_run.is_err() {
            let snapshot = execution.snapshot()?;
            if asr_roles.iter().all(|role| {
                snapshot
                    .stages
                    .get(&format!("asr:{role}"))
                    .is_none_or(|stage| stage.status != workflow::State::Ready)
            }) {
                block_required_descendants(
                    &job,
                    "review-flags",
                    true,
                    "no ASR hypotheses are available after ASR failure",
                )?;
            }
        }
        let diarization = match (asr_run, diarization_run) {
            (Ok(()), Ok(diarization)) => diarization,
            (Err(asr), Ok(_)) => return Err(asr),
            (Ok(()), Err(dia)) => return Err(dia),
            (Err(asr), Err(dia)) => bail!("ASR failed: {asr:#}; diarization failed: {dia:#}"),
        };
        if target == Some(workflow::Step::Diarization) {
            let outcome = if execution.is_skipped("diarization")? {
                Outcome::Blocked
            } else {
                Outcome::StageComplete
            };
            return checkpoint_with_checks(&mut job, config, &output, "diarization", outcome);
        }
        let mut available_roles = Vec::new();
        for role in &asr_roles {
            if !execution.is_skipped(&format!("asr:{role}"))?
                && !execution.cancelled(&format!("asr:{role}"))?
            {
                available_roles.push(role.clone());
            }
        }
        asr_roles = available_roles;
        if asr_roles.is_empty() {
            let reason = "no selected ASR hypotheses are available for review";
            execution.operation("review", reason)?;
            block_required_descendants(&job, "review-flags", true, reason)?;
            return checkpoint_with_checks(&mut job, config, &output, "review", Outcome::Blocked);
        }
        let mut hypotheses = Vec::new();
        for (i, chunk) in chunks.iter().enumerate() {
            let mut group = Vec::new();
            for role in &asr_roles {
                let path = output.join(role).join(format!("{i:05}.json"));
                let hypothesis: Hypothesis = read_json(&path)?;
                validate_hypothesis(&hypothesis, chunk.end - chunk.start)?;
                group.push((role.to_owned(), hypothesis));
            }
            hypotheses.push(group);
        }
        for role in &asr_roles {
            let step = format!("asr:{role}");
            ensure!(
                job.ready(&step),
                "ASR stage {step} is not ready after validating its hypotheses"
            );
        }
        if let Some(settings) = &config.alignment {
            return match run_utterance_workflow(
                &mut job,
                config,
                settings,
                &output,
                &clips,
                &chunks,
                &hypotheses,
                &diarization,
                duration,
                &hash,
                target.as_ref(),
                &manifest,
            ) {
                Err(error) if error.is::<process::TaskCancelled>() => {
                    cancellation_outcome(&execution)
                }
                result => result,
            };
        }
        let new_flags = !job.ready("review-flags");
        if new_flags {
            job.begin("review-flags")?;
        }
        let mut flags_by_chunk = Vec::with_capacity(chunks.len());
        for (i, (chunk, group)) in chunks.iter().zip(&hypotheses).enumerate() {
            if execution.cancelled("review-flags")? || process::interrupted() {
                return cancellation_outcome(&execution);
            }
            flags_by_chunk.push(review_flags(chunk, group, &diarization));
            if new_flags {
                execution.unit_done("review-flags", i)?;
            }
        }
        let review_flags = flags_by_chunk;
        let flagged: Vec<_> = review_flags
            .iter()
            .enumerate()
            .filter(|(_, flags)| !flags.is_empty())
            .map(|(index, flags)| ReviewFlag {
                index,
                flags: flags.clone(),
            })
            .collect();
        if new_flags {
            write_json(&output.join("review-flags.json"), &flagged)?;
            job.finish("review-flags")?;
        }
        if target == Some(workflow::Step::ReviewFlags) {
            if execution.cancelled("review-flags")? || process::interrupted() {
                return cancellation_outcome(&execution);
            }
            return checkpoint_with_checks(
                &mut job,
                config,
                &output,
                "review-flags",
                Outcome::StageComplete,
            );
        }
        if let Err(error) = run_pending_checks(&mut job, config, &output) {
            if error.is::<process::TaskCancelled>() {
                return cancellation_outcome(&execution);
            }
            return Err(error);
        }
        crate::quality::auto_refresh(&output, &config.quality);
        if execution.is_skipped("review")? {
            block_required_descendants(
                &job,
                "review",
                false,
                "review was skipped; verified export requires reviewed text",
            )?;
            return checkpoint_with_checks(&mut job, config, &output, "review", Outcome::Blocked);
        }
        if execution.cancelled("review")? || process::interrupted() {
            return required_stage_outcome(&job, "review", "required review was cancelled");
        }
        let review_dir = output.join("reviews");
        if asr_roles.len() == 1
            && whole_file_processing(&manifest)
            && (!review_dir.exists() || !has_legacy_turn_reviews(&review_dir)?)
        {
            return run_unaligned_conversation_workflow(
                &mut job,
                config,
                &output,
                &hypotheses[0][0],
                &diarization,
                duration,
                &hash,
                target.as_ref(),
            );
        }
        let mut segments = Vec::new();
        fs::create_dir_all(&review_dir)?;
        if !job.ready("review") {
            if job.manual_review_required()? {
                job.warning("review", true, "processing layout changed; paid review requires an explicit `project rerun <project> --step review`")?;
                block_required_descendants(
                    &job,
                    "review",
                    false,
                    "manual review authorization required after layout change",
                )?;
                return checkpoint_with_checks(
                    &mut job,
                    config,
                    &output,
                    "review",
                    Outcome::PendingReview,
                );
            }
            job.begin("review")?;
            if !config.llm.enabled {
                job.warning("review", true, "LLM is not configured; run `project rerun <project> --step review` after configuring it")?;
                block_required_descendants(
                    &job,
                    "review",
                    false,
                    "review is pending configuration",
                )?;
                return checkpoint_with_checks(
                    &mut job,
                    config,
                    &output,
                    "review",
                    Outcome::PendingReview,
                );
            }
        }
        let review_rules = if job.ready("review") {
            None
        } else {
            config
                .review_rules
                .as_ref()
                .map(|path| {
                    fs::read_to_string(path)
                        .with_context(|| format!("cannot read review rules {}", path.display()))
                })
                .transpose()?
        };
        ensure!(
            review_rules.as_ref().is_none_or(|text| text.len() <= 65536),
            "review rules exceed 64 KiB"
        );
        let pending_prompts = if job.ready("review") {
            BTreeMap::new()
        } else {
            pending_review_prompts(
                &review_dir,
                review_rules.as_deref(),
                &hypotheses,
                &review_flags,
            )
        };
        if !job.ready("review") {
            let context = hex::encode(Sha256::digest(serde_json::to_vec(&serde_json::json!([
                "compact-review-context-v1",
                config.llm,
                review_rules,
                asr_roles,
                REVIEW_INSTRUCTION
            ]))?));
            execution.plan_review_requests(
                pending_prompts
                    .iter()
                    .map(|(&start, prompt)| crate::execution::ReviewRequestPlan {
                        id: format!("{start:05}"),
                        fragments: (start..(start + 8).min(chunks.len())).collect(),
                        input_bytes: prompt.len(),
                    })
                    .collect(),
                context,
            )?;
        }
        if !pending_prompts.is_empty() {
            let cached = crate::llm::cached_readiness(&config.llm);
            if cached.is_none()
                && (matches!(
                    config.llm.provider,
                    crate::config::LlmProvider::Codex | crate::config::LlmProvider::Copilot
                ) || config.llm.probe_args.is_some())
            {
                eprintln!("Checking LLM access before review (this may consume provider quota)...");
            }
            let readiness = cached.unwrap_or_else(|| crate::llm::readiness(&config.llm));
            if !matches!(
                readiness,
                crate::llm::Readiness::Ready | crate::llm::Readiness::Unverified
            ) {
                job.warning(
                "review",
                true,
                &format!(
                    "LLM access check: {} Resume when available; no local results were discarded",
                    readiness.help(config.llm.provider)
                ),
            )?;
                block_required_descendants(&job, "review", false, "review access is pending")?;
                return checkpoint_with_checks(
                    &mut job,
                    config,
                    &output,
                    "review",
                    Outcome::PendingReview,
                );
            }
        }
        let review_result = (|| -> Result<()> {
            for start in (0..chunks.len()).step_by(8) {
                let task = task_context(&execution, "review", None);
                task.check_cancelled()?;
                if !job.ready("review") {
                    task.report_operation("reviewing transcript")?;
                }
                let end = (start + 8).min(chunks.len());
                let decisions_path = review_dir.join(format!("{start:05}.json"));
                let partial = decisions_path.with_extension("partial.json");
                let new_decisions = !decisions_path.exists();
                let mut normalize_cached = false;
                let decisions: Decisions = if decisions_path.exists() {
                    let response = fs::read_to_string(&decisions_path)?;
                    normalize_cached = response
                        .trim_matches([' ', '\t', '\r', '\n'])
                        .starts_with("```");
                    if normalize_cached {
                        let raw = original_response_file(&decisions_path)?;
                        fs::write(&raw, response.as_bytes())?;
                    }
                    parse_review_response(&response).with_context(|| {
                        format!("invalid saved LLM response {}", decisions_path.display())
                    })?
                } else {
                    let prompt = pending_prompts
                        .get(&start)
                        .context("missing pending review request prompt")?;
                    if partial.exists() {
                        fs::remove_file(&partial)?;
                    }
                    llm_observed(
                        config,
                        prompt,
                        &partial,
                        &review_dir.join(format!("{start:05}.stderr")),
                        Some(&task),
                        Some((&execution, &format!("{start:05}"))),
                    )?;
                    let result = read_json(&partial);
                    if result.is_err() {
                        execution.invalidate_review_request(&format!("{start:05}"))?;
                    }
                    result?
                };
                let validation = validate_review_decisions(&decisions, &hypotheses, start, end);
                if new_decisions && validation.is_err() {
                    execution.invalidate_review_request(&format!("{start:05}"))?;
                }
                validation?;
                for i in start..end {
                    let decision = decisions
                        .segments
                        .iter()
                        .find(|d| d.index == i)
                        .context("LLM omitted segment")?;
                    let details = speaker_details(&diarization, chunks[i].start, chunks[i].end);
                    let speaker =
                        (details.participants.len() == 1).then(|| details.participants[0].clone());
                    let mut text = decision.text.clone();
                    if let Some(previous) = segments.last() {
                        let previous: &FinalSegment = previous;
                        if previous.end > chunks[i].start
                            && speaker.is_some()
                            && previous.speaker == speaker
                        {
                            text = trim_repeated_prefix(&previous.text, &text);
                        }
                    }
                    if text.is_empty() && !decision.gap {
                        continue;
                    }
                    segments.push(FinalSegment {
                        start: chunks[i].start,
                        end: chunks[i].end,
                        speaker,
                        speaker_details: Some(details),
                        text,
                        language: decision.language.clone(),
                        gap: decision.gap,
                        hypotheses: hypotheses[i].clone(),
                    });
                }
                if new_decisions {
                    fs::rename(&partial, &decisions_path)?;
                } else if normalize_cached {
                    write_json(&decisions_path, &decisions)?;
                }
                for i in start..end {
                    execution.unit_done("review", i)?;
                }
            }
            Ok(())
        })();
        if let Err(err) = review_result {
            if err.is::<process::TaskCancelled>()
                || execution.cancelled("review")?
                || process::interrupted()
            {
                return required_stage_outcome(&job, "review", "required review was cancelled");
            }
            job.warning(
                "review",
                true,
                &format!("{err:#}; resume to retry review, or rerun --step review"),
            )?;
            block_required_descendants(&job, "review", false, "review validation is pending")?;
            return checkpoint_with_checks(
                &mut job,
                config,
                &output,
                "review",
                Outcome::PendingReview,
            );
        }
        if !job.ready("review") {
            if execution.cancelled("review")? || process::interrupted() {
                return required_stage_outcome(&job, "review", "required review was cancelled");
            }
            if let Err(error) = job.finish("review") {
                if execution.cancelled("review")? || process::interrupted() {
                    return required_stage_outcome(&job, "review", "required review was cancelled");
                }
                job.warning("review", true, &format!("{error:#}"))?;
                block_required_descendants(&job, "review", false, "review could not be finalized")?;
                return Err(error);
            }
        }
        if target == Some(workflow::Step::Review) {
            return checkpoint_with_checks(
                &mut job,
                config,
                &output,
                "review",
                Outcome::StageComplete,
            );
        }
        let status = if segments.iter().any(|s| s.gap) || !flagged.is_empty() {
            "needs_audio_review"
        } else {
            "text_reviewed_audio_not_verified"
        };
        let diarization_skipped = execution.is_skipped("diarization")?;
        let transcript = Transcript {
            schema_version: 1,
            source_sha256: hash,
            duration,
            quality_status: status.to_owned(),
            limitations: if diarization_skipped {
                vec!["Diarization was explicitly skipped; speaker labels are unavailable.".into()]
            } else {
                Vec::new()
            },
            models: config
                .models
                .iter()
                .filter(|model| {
                    (model.role == "diarization" && !diarization_skipped)
                        || asr_roles.contains(&model.role)
                })
                .cloned()
                .collect(),
            segments,
        };
        if job.ready("export") {
            if execution.cancelled("export")? || process::interrupted() {
                return cancellation_outcome(&execution);
            }
            return checkpoint_with_checks(&mut job, config, &output, "export", Outcome::Complete);
        }
        if execution.cancelled("export")? || process::interrupted() {
            return cancellation_outcome(&execution);
        }
        job.begin("export")?;
        let exports = job.status.export_paths(&output)?;
        fs::create_dir_all(exports.json.parent().context("export has no directory")?)?;
        let mut exported = serde_json::to_value(&transcript)?;
        exported["schema_version"] = serde_json::json!(2);
        exported["issues"] = serde_json::json!(transcript.segments.iter().enumerate()
            .filter(|(_, segment)| segment.gap).map(|(index, _)| serde_json::json!({
                "kind":"legacy_uncertainty", "segment_indices":[index],
                "reason":"Legacy gap=true does not distinguish uncertain wording, missing text or speaker uncertainty.",
                "provenance":"legacy_review_boolean", "text_recoverability":"unknown",
            })).collect::<Vec<_>>());
        write_json_with_temporary(
            &exports.json,
            &export_partial_path(&exports.json)?,
            &exported,
        )?;
        let _: Transcript = read_json(&exports.json)?;
        execution.unit_done("export", 0)?;
        let mut text = String::new();
        for s in &transcript.segments {
            text.push_str(&format!(
                "[{:02}:{:02}:{:02}] {}: {}\n",
                (s.start as u64) / 3600,
                ((s.start as u64) / 60) % 60,
                (s.start as u64) % 60,
                speaker_display(s),
                clean_legacy_text(&s.text)
            ));
        }
        let text_partial = export_partial_path(&exports.txt)?;
        fs::write(&text_partial, &text)?;
        fs::rename(text_partial, &exports.txt)?;
        ensure!(
            fs::read_to_string(&exports.txt)? == text,
            "exported transcript text differs from verified content"
        );
        execution.unit_done("export", 1)?;
        if execution.cancelled("export")? || process::interrupted() {
            return cancellation_outcome(&execution);
        }
        job.finish("export")?;
        checkpoint_with_checks(&mut job, config, &output, "export", Outcome::Complete)
    })();
    job.finish_execution();
    let finished = terminal.finish(outcome.as_ref().ok().copied());
    let result = match (outcome, finished) {
        (Err(error), Err(finish_error)) => {
            eprintln!("could not finish terminal display: {finish_error:#}");
            Err(error)
        }
        (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
        (Ok(outcome), Ok(())) => {
            if outcome == Outcome::Complete && !config.storage.keep_working_data {
                crate::project_storage::compact_locked(&output)?;
            }
            Ok(outcome)
        }
    };
    drop(job);
    result
}

pub(crate) const TURN_REVIEW_CACHE_VERSION: &str = "protected-turn-review-v2";
// Stable paid-review identity: optional presentation capabilities do not invalidate replies.
const TURN_REVIEW_CACHE_INSTRUCTION: &str = "Do not use tools or read files. Review every supplied source-linked turn scope, including unresolved scopes. Each scope contains one recognition source across one or more windows, not independent corroboration. Cross-window association retains all original source units; repeated text is not certified duplicate speech. Use only its text and advisory flags; do not invent words or claim to have heard audio. Preserve recoverable meaning, names, dates, times and numbers. Preserve the speech language; standard German may replace German dialect without changing meaning. Mark uncertainty using the structured gap boolean, without inserting a compulsory language-specific marker. Return only JSON: {\"segments\":[{\"index\":integer,\"text\":string,\"language\":\"de|ru|mixed|unknown\",\"gap\":boolean}]}. Return exactly one entry per supplied index. Do not return speaker, timing, source, scope or ownership fields. Indices link edits to fixed turn scopes; ownership cannot be changed.";
const UTTERANCE_REVIEW_INSTRUCTION: &str = "Do not use tools or read files. Review source-linked scopes as parts of a conversation, not isolated lines. Diarization labels are acoustic hypotheses. Use supplied text and dialogue continuity to reconstruct grammatical sentences and speaker turns, including answers to questions and short mislabelled monologue fragments. Topic similarity alone does not identify a voice. Preserve genuine exchanges, interruptions and simultaneous independent speech. Use only supplied text and advisory flags; never invent words or claim to have heard audio. Preserve meaning, names, dates, times, numbers and speech language; standard German may replace dialect without changing meaning. Return only JSON: {\"segments\":[{\"index\":integer,\"text\":string,\"language\":\"de|ru|mixed|unknown\",\"gap\":boolean,\"speaker_correction\":{\"speaker\":string,\"reason\":string}}]}. Return exactly one entry per supplied index; keep its words linked to that index, do not move or duplicate text to merge sentences. OPTIONAL speaker_correction may resolve an unresolved scope or replace an assigned single speaker with any supplied speaker_candidate from the recording's known_speakers. For overlap select only one of that scope's original candidates. Explain the conversational evidence in a nonempty reason. Nearby speaker_anchor_indices are advisory acoustic hints, NOT required evidence: a brief reply can belong to a known conversation speaker with no nearby unambiguous acoustic label. Knowing an ID alone is not evidence; if meaning and conversational role do not distinguish the speaker, omit correction and retain assignment or ambiguity. Identical single-speaker confirmation changes nothing. Mark uncertain text with gap. Corrections remain semantic presentation hypotheses, not acoustic certificates. Context is bounded; do not fabricate missing context. Export joins compatible corrected fragments. Never change source ownership, timing, indices or scope fields. Context scopes are advisory only; do not return edits for them.";

#[derive(Clone, Serialize, Deserialize)]
struct ScopedReviewMapping {
    #[serde(default)]
    schema_version: u32,
    index: usize,
    scope_id: String,
    #[serde(default)]
    source_refs: Vec<crate::speaker_attribution::SourceRef>,
    #[serde(default)]
    local_scope_ids: Vec<String>,
    source_units: Vec<crate::speaker_attribution::UnitRef>,
    speakers: Vec<String>,
    activity_island_id: Option<String>,
    flags: Vec<String>,
}

#[derive(Clone)]
struct PreparedReviewScope {
    mapping: ScopedReviewMapping,
    text: String,
    language: Option<String>,
}

// Dialogue context includes alternating speakers: a question's actor is not a
// barrier to identifying the actor answering it. Only source discontinuity and
// the bounded context extent stop lookup; labels remain hypotheses, not proof.
fn contextual_speaker_anchors(mapping: &[ScopedReviewMapping], index: usize) -> Vec<usize> {
    let mut anchors = Vec::with_capacity(4);
    for forward in [false, true] {
        let mut current = index;
        let mut seen = BTreeSet::new();
        for _ in 0..PRESENTATION_MAX_FRAGMENT_WORDS {
            let next = if forward {
                current.checked_add(1).filter(|&i| i < mapping.len())
            } else {
                current.checked_sub(1)
            };
            let Some(next) = next else { break };
            let (left, right) = if forward {
                (current, next)
            } else {
                (next, current)
            };
            if !source_contiguous(&mapping[left], &mapping[right]) {
                break;
            }
            let scope = &mapping[next];
            if scope.speakers.len() == 1 && seen.insert(&scope.speakers[0]) {
                anchors.push(next);
            }
            current = next;
        }
    }
    anchors
}

fn turn_review_prompt(
    mapping: &[ScopedReviewMapping],
    texts: &[String],
    languages: &[Option<String>],
    indices: impl IntoIterator<Item = usize>,
    rules: Option<&str>,
    recording_language: Option<crate::config::RecordingLanguage>,
) -> String {
    let indices: Vec<_> = indices.into_iter().collect();
    let selected: BTreeSet<_> = indices.iter().copied().collect();
    let known_speakers: BTreeSet<_> = mapping.iter().flat_map(|scope| &scope.speakers).collect();
    let anchors: Vec<_> = indices
        .iter()
        .map(|&index| contextual_speaker_anchors(mapping, index))
        .collect();
    let mut covered = selected.clone();
    for (&index, anchors) in indices.iter().zip(&anchors) {
        for &anchor in anchors {
            covered.extend(index.min(anchor)..=index.max(anchor));
        }
    }
    let context_scope = |index: usize| {
        serde_json::json!({
            "index": index, "text": texts[index], "speakers": mapping[index].speakers,
        })
    };
    let mut context: BTreeMap<_, _> = covered
        .difference(&selected)
        .map(|&index| (index, context_scope(index)))
        .collect();
    let mut prompt = serde_json::json!({
        "instruction": UTTERANCE_REVIEW_INSTRUCTION, "review_rules": rules,
        "recording_language": recording_language,
        "known_speakers": known_speakers,
        "context_scopes": context.values().collect::<Vec<_>>(),
        "scopes": indices.iter().zip(&anchors).map(|(&index, anchors)| serde_json::json!({
            "index": index,
            "text": texts[index], "language": languages[index],
            "speakers": mapping[index].speakers,
            "speaker_candidates": if mapping[index].speakers.len() > 1 {
                serde_json::json!(&mapping[index].speakers)
            } else {
                serde_json::json!(&known_speakers)
            },
            "speaker_anchor_indices": anchors,
            "flags": mapping[index].flags,
        })).collect::<Vec<_>>(),
    });
    let base_bytes = prompt.to_string().len();
    let mut remaining = TURN_INPUT_BYTES.saturating_sub(base_bytes);
    // Include whole neighbouring scopes, nearest first, rather than cutting words or
    // restricting context to this transport batch. Mandatory anchor paths are never
    // trimmed: the existing guard rejects a request if those alone exceed its budget.
    let mut neighbours = BTreeMap::new();
    for &index in &indices {
        for forward in [false, true] {
            let mut current = index;
            for distance in 1..=PRESENTATION_MAX_FRAGMENT_WORDS {
                let next = if forward {
                    current.checked_add(1).filter(|&i| i < mapping.len())
                } else {
                    current.checked_sub(1)
                };
                let Some(next) = next else { break };
                let (left, right) = (current.min(next), current.max(next));
                if !source_contiguous(&mapping[left], &mapping[right]) {
                    break;
                }
                neighbours
                    .entry(next)
                    .and_modify(|existing: &mut usize| *existing = (*existing).min(distance))
                    .or_insert(distance);
                current = next;
            }
        }
    }
    let ordered: BTreeSet<_> = neighbours
        .into_iter()
        .map(|(index, distance)| (distance, index))
        .collect();
    for (_, index) in ordered {
        if covered.contains(&index) {
            continue;
        }
        let adjacent = index.checked_sub(1).is_some_and(|left| {
            covered.contains(&left) && source_contiguous(&mapping[left], &mapping[index])
        }) || (index + 1 < mapping.len()
            && covered.contains(&(index + 1))
            && source_contiguous(&mapping[index], &mapping[index + 1]));
        if !adjacent {
            continue;
        }
        let scope = context_scope(index);
        let bytes = scope.to_string().len() + usize::from(!context.is_empty());
        if bytes <= remaining {
            remaining -= bytes;
            context.insert(index, scope);
            covered.insert(index);
        }
    }
    prompt["context_scopes"] = serde_json::Value::Array(context.into_values().collect());
    prompt.to_string()
}

const TURN_INPUT_BYTES: usize = 16 * 1024;
const TURN_OUTPUT_BYTES: usize = 8 * 1024;
const TURN_BATCH_SCOPES: usize = 128;

// UTF-8 bytes are a conservative token upper bound, not provider token accounting.
fn turn_response_bytes(text: &str, index: usize) -> usize {
    serde_json::json!({"index": index, "text": text, "language": "unknown", "gap": false})
        .to_string()
        .len()
        .saturating_add(serde_json::json!(text).to_string().len())
        .saturating_add(192)
}

fn validate_turn_batch_budget(prompt: &str, indices: &[usize], texts: &[String]) -> Result<()> {
    let expected = indices.iter().fold(32usize, |total, &index| {
        total.saturating_add(turn_response_bytes(&texts[index], index))
    });
    ensure!(
        prompt.len() <= TURN_INPUT_BYTES && expected <= TURN_OUTPUT_BYTES,
        "protected scopes {:?} exceed conservative transport budget (input {} / {}, expected output {} / {} bytes); scope and rules retained, explicit larger-budget support required",
        indices,
        prompt.len(),
        TURN_INPUT_BYTES,
        expected,
        TURN_OUTPUT_BYTES
    );
    Ok(())
}

fn turn_review_batches(
    mapping: &[ScopedReviewMapping],
    texts: &[String],
    languages: &[Option<String>],
    indices: &[usize],
    rules: Option<&str>,
    recording_language: Option<crate::config::RecordingLanguage>,
) -> Result<Vec<Vec<usize>>> {
    ensure!(
        mapping.len() == texts.len() && texts.len() == languages.len(),
        "scope transport arrays differ"
    );
    ensure!(
        indices.windows(2).all(|pair| pair[0] < pair[1])
            && indices
                .iter()
                .all(|&index| index < texts.len() && mapping[index].index == index),
        "invalid protected transport indices"
    );
    let mut batches = Vec::new();
    let mut batch = Vec::new();
    let mut output_bytes = 32usize;
    for &index in indices {
        let expected = turn_response_bytes(&texts[index], index);
        let mut candidate = batch.clone();
        candidate.push(index);
        let input_bytes = turn_review_prompt(
            mapping,
            texts,
            languages,
            candidate.iter().copied(),
            rules,
            recording_language,
        )
        .len();
        if !batch.is_empty()
            && (input_bytes > TURN_INPUT_BYTES
                || output_bytes.saturating_add(expected) > TURN_OUTPUT_BYTES
                || candidate.len() > TURN_BATCH_SCOPES)
        {
            batches.push(std::mem::take(&mut batch));
            output_bytes = 32;
        }
        batch.push(index);
        output_bytes = output_bytes.saturating_add(expected);
    }
    if !batch.is_empty() {
        batches.push(batch);
    }
    Ok(batches)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TurnReviewCheckpoint {
    transport_version: u32,
    context: String,
    next_request: usize,
    accepted: Decisions,
    pending: Option<TurnReviewPending>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TurnReviewPending {
    id: String,
    indices: Vec<usize>,
}

fn validate_scoped_subset(
    decisions: &Decisions,
    texts: &[String],
    expected: &[usize],
) -> Result<()> {
    let indices: BTreeSet<_> = decisions.segments.iter().map(|entry| entry.index).collect();
    ensure!(
        indices.len() == decisions.segments.len()
            && indices.iter().all(|index| expected.contains(index)),
        "LLM changed or duplicated scope indices"
    );
    for decision in &decisions.segments {
        validate_scoped_decisions(
            &Decisions {
                segments: vec![decision.clone()],
            },
            texts,
            decision.index,
            decision.index + 1,
        )?;
    }
    Ok(())
}

fn accept_turn_response(
    path: &Path,
    expected: &[usize],
    texts: &[String],
    accepted: &mut Decisions,
    mapping: &[ScopedReviewMapping],
) -> Result<()> {
    let response = parse_scoped_review_response(&fs::read_to_string(path)?)?;
    let indices: BTreeSet<_> = response.segments.iter().map(|entry| entry.index).collect();
    ensure!(
        indices.len() == response.segments.len()
            && indices.iter().all(|index| expected.contains(index)),
        "LLM changed or duplicated scope indices"
    );
    let mut invalid = Vec::new();
    for entry in response.segments {
        let single = Decisions {
            segments: vec![entry.clone()],
        };
        if let Err(error) = validate_scoped_subset(&single, texts, expected)
            .and_then(|_| validate_speaker_corrections(&single, mapping))
        {
            invalid.push(format!("scope {}: {error:#}", entry.index));
            continue;
        }
        if let Some(previous) = accepted.segments.iter().find(|e| e.index == entry.index) {
            ensure!(
                serde_json::to_vec(previous)? == serde_json::to_vec(&entry)?,
                "conflicting validated scope checkpoint"
            );
        } else {
            accepted.segments.push(entry);
        }
    }
    ensure!(
        invalid.is_empty() && indices == expected.iter().copied().collect(),
        "incomplete scope response; validated entries retained; invalid entries: {}",
        invalid.join("; ")
    );
    Ok(())
}

fn recover_last_turn_response(
    directory: &Path,
    checkpoint: &mut TurnReviewCheckpoint,
    texts: &[String],
    mapping: &[ScopedReviewMapping],
) -> Result<()> {
    let Some(last) = checkpoint.next_request.checked_sub(1) else {
        return Ok(());
    };
    let path = directory.join(format!("turn-v1-{last:05}.partial.json"));
    if !path.exists() {
        return Ok(());
    }
    let response = parse_scoped_review_response(&fs::read_to_string(&path)?)?;
    let expected: Vec<_> = response.segments.iter().map(|entry| entry.index).collect();
    if response.segments.iter().all(|entry| {
        checkpoint
            .accepted
            .segments
            .iter()
            .any(|saved| saved.index == entry.index)
    }) {
        return Ok(());
    }
    // A previously rejected optional correction may now satisfy the corrected contract.
    // Still-invalid replies remain missing and follow the ordinary explicit resume path.
    if validate_scoped_subset(&response, texts, &expected).is_err()
        || validate_speaker_corrections(&response, mapping).is_err()
    {
        return Ok(());
    }
    accept_turn_response(&path, &expected, texts, &mut checkpoint.accepted, mapping)
}

fn import_legacy_turn_reviews(
    directory: &Path,
    texts: &[String],
    accepted: &mut Decisions,
) -> Result<()> {
    // Numeric filenames keep their original eight-scope meaning, never a new batch.
    for start in (0..texts.len()).step_by(8) {
        let path = directory.join(format!("{start:05}.json"));
        if !path.exists() {
            continue;
        }
        let legacy = parse_scoped_review_response(&fs::read_to_string(&path)?)?;
        validate_scoped_decisions(&legacy, texts, start, (start + 8).min(texts.len()))?;
        ensure!(
            legacy
                .segments
                .iter()
                .all(|entry| entry.speaker_correction.is_none()),
            "legacy scope response cannot supply a speaker correction"
        );
        for entry in legacy.segments {
            if let Some(existing) = accepted.segments.iter().find(|e| e.index == entry.index) {
                ensure!(
                    serde_json::to_vec(existing)? == serde_json::to_vec(&entry)?,
                    "conflicting validated scope checkpoint"
                );
            } else {
                accepted.segments.push(entry);
            }
        }
    }
    Ok(())
}

fn assemble_turn_review_scopes(scopes: Vec<PreparedReviewScope>) -> Vec<PreparedReviewScope> {
    let mut turns: Vec<PreparedReviewScope> = Vec::new();
    for scope in scopes {
        if let Some(previous) = turns.last_mut()
            && scope.mapping.activity_island_id.is_some()
            && !scope.mapping.speakers.is_empty()
            && previous.mapping.activity_island_id == scope.mapping.activity_island_id
            && previous.mapping.speakers == scope.mapping.speakers
            && previous.language == scope.language
            && previous
                .mapping
                .flags
                .iter()
                .all(|flag| flag != "LocalUnresolved")
            && scope
                .mapping
                .flags
                .iter()
                .all(|flag| flag != "LocalUnresolved")
            && previous
                .mapping
                .source_refs
                .last()
                .zip(scope.mapping.source_refs.first())
                .is_some_and(|(left, right)| {
                    left.source_id == right.source_id
                        && (right.chunk_index == left.chunk_index.saturating_add(1)
                            || (left == right
                                && previous
                                    .mapping
                                    .source_units
                                    .last()
                                    .zip(scope.mapping.source_units.first())
                                    .is_some_and(|(left, right)| {
                                        left.source == right.source
                                            && left.token_byte_range.end
                                                == right.token_byte_range.start
                                    })))
                })
        {
            if !previous.text.ends_with(char::is_whitespace)
                && !scope.text.starts_with(char::is_whitespace)
            {
                previous.text.push(' ');
            }
            previous.text.push_str(&scope.text);
            for reference in scope.mapping.source_refs {
                if previous.mapping.source_refs.last() != Some(&reference) {
                    previous.mapping.source_refs.push(reference);
                }
            }
            previous
                .mapping
                .source_units
                .extend(scope.mapping.source_units);
            previous
                .mapping
                .local_scope_ids
                .extend(scope.mapping.local_scope_ids);
            for flag in scope.mapping.flags {
                if !previous.mapping.flags.contains(&flag) {
                    previous.mapping.flags.push(flag);
                }
            }
        } else {
            turns.push(scope);
        }
    }
    for (index, turn) in turns.iter_mut().enumerate() {
        turn.mapping.index = index;
        turn.mapping.scope_id = format!(
            "turn-scope:{}",
            hex::encode(Sha256::digest(
                turn.mapping.local_scope_ids.join("\0").as_bytes()
            ))
        );
    }
    turns
}

fn prepare_turn_review_scopes(
    sources: &[crate::speaker_attribution::AsrSource<'_>],
    units: &[crate::speaker_attribution::AlignedTextUnit],
    diarization: &Diarization,
    provenance: &crate::speaker_attribution::Provenance,
) -> Result<Vec<PreparedReviewScope>> {
    use crate::speaker_attribution as attribution;
    // Computational windows are sequential source storage, not competing recognitions.
    let mut next_unit = 0;
    let chunk_assemblies = sources
        .iter()
        .enumerate()
        .map(|(index, source)| {
            let first_unit = next_unit;
            while next_unit < units.len() && units[next_unit].reference.source == source.reference {
                next_unit += 1;
            }
            let local_units = &units[first_unit..next_unit];
            attribution::assemble(
                &sources[index..index + 1],
                local_units,
                diarization,
                provenance.clone(),
                attribution::GroupingPolicy::default(),
            )
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    ensure!(
        next_unit == units.len(),
        "alignment units are not ordered by canonical source"
    );
    let scopes = chunk_assemblies
        .iter()
        .map(|assembly| {
            attribution::assemble_review_scopes_with_activity(
                std::slice::from_ref(assembly),
                diarization,
            )
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut local_scopes = Vec::new();
    for (index, scope) in scopes.iter().flat_map(|scopes| &scopes.scopes).enumerate() {
        let protected = scope.protected_projection()?;
        ensure!(
            protected.alternatives.len() == 1,
            "single-source scope has alternatives"
        );
        let alternative = &protected.alternatives[0];
        let source = &scope.alternatives[0].source;
        let speakers = scope
            .activity_island
            .as_ref()
            .map(|island| island.speakers.clone())
            .unwrap_or_default();
        local_scopes.push(PreparedReviewScope {
            mapping: ScopedReviewMapping {
                schema_version: 2,
                index,
                scope_id: scope.id.clone(),
                source_refs: vec![alternative.source_ref.clone()],
                local_scope_ids: vec![scope.id.clone()],
                source_units: scope
                    .reviewed_text_link("")
                    .source_units
                    .into_iter()
                    .cloned()
                    .collect(),
                speakers,
                activity_island_id: scope
                    .activity_island
                    .as_ref()
                    .map(|island| island.id.clone()),
                flags: vec![format!("{:?}", scope.status)],
            },
            text: alternative.text.to_owned(),
            language: source.hypothesis.language.clone(),
        });
    }
    Ok(assemble_turn_review_scopes(local_scopes))
}

fn persist_turn_review_flags(
    job: &mut workflow::Project,
    execution: &crate::execution::Handle,
    output: &Path,
    mapping: &[ScopedReviewMapping],
) -> Result<Duration> {
    let mapping_bytes = serde_json::to_vec(mapping)?;
    // Older paid-review checkpoints also contain a mapping in the review tree.
    // Verify it without rewriting/removing bytes covered by their stage hash.
    let legacy_mapping = output.join("reviews/scopes.json");
    if legacy_mapping.exists() {
        let saved: Vec<ScopedReviewMapping> = read_json(&legacy_mapping)?;
        ensure!(
            serde_json::to_vec(&saved)? == mapping_bytes,
            "review scope mapping changed; explicit review rerun required"
        );
    }
    if job.ready("review-flags") {
        let saved: Vec<ScopedReviewMapping> = read_json(&output.join("review-flags.json"))?;
        ensure!(
            serde_json::to_vec(&saved)? == mapping_bytes,
            "review scope mapping changed; explicit review rerun required"
        );
    }
    let indices: Vec<_> = (0..mapping.len()).collect();
    execution.set_units("review-flags", &indices, "inspected scopes")?;
    execution.set_units("review", &indices, "reviewed scopes")?;
    let mut stage_elapsed = Duration::ZERO;
    if !job.ready("review-flags") {
        let task = task_context(execution, "review-flags", None);
        task.check_cancelled()?;
        let started = Instant::now();
        job.begin("review-flags")?;
        write_json(&output.join("review-flags.json"), &mapping)?;
        task.check_cancelled()?;
        execution.units_done("review-flags", &indices)?;
        job.finish("review-flags")?;
        stage_elapsed = started.elapsed();
    }
    Ok(stage_elapsed)
}

#[derive(Serialize)]
struct ScopedUtterance {
    scope_indices: Vec<usize>,
    speakers: Vec<String>,
    speaker_candidates: Vec<String>,
    presentation_provenance: &'static str,
    activity_island_id: Option<String>,
    presentation: Vec<ScopePresentation>,
    timing: Option<crate::speaker_attribution::PresentationTime>,
    start_hint: Option<PresentationStartHint>,
}

#[derive(Serialize)]
struct ScopePresentation {
    index: usize,
    speakers: Vec<String>,
    provenance: &'static str,
    anchor_scope_indices: Vec<usize>,
    reason: Option<String>,
    timing: Option<crate::speaker_attribution::PresentationTime>,
    start_hint: Option<PresentationStartHint>,
}

#[derive(Clone, Serialize)]
struct PresentationStartHint {
    seconds: f64,
    provenance: &'static str,
    source_unit: crate::speaker_attribution::UnitRef,
}

#[derive(Serialize)]
struct SourceExportEvidence<'a> {
    source_ref: &'a crate::speaker_attribution::SourceRef,
    artifact: PathBuf,
    sha256: String,
    text_sha256: String,
}

#[derive(Serialize)]
struct ExportEvidence<'a> {
    source_sha256: &'a str,
    duration: f64,
    quality_status: &'static str,
    recording_language: Option<crate::config::RecordingLanguage>,
    alignment_language_policy: &'static str,
    limitations: Vec<&'static str>,
    alignment_sha256: Option<String>,
    utterances_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    decoder_emissions: Option<DecoderEmissionIdentity>,
    sources: Vec<SourceExportEvidence<'a>>,
    scopes: &'a [ScopedReviewMapping],
}

#[derive(Serialize)]
struct LegacyUncertaintyIssue {
    kind: &'static str,
    source_ids: Vec<usize>,
    reason: &'static str,
    provenance: &'static str,
    text_recoverability: &'static str,
}

#[derive(Serialize)]
struct LegacyUtteranceExport<'a> {
    schema_version: u32,
    review_contract: &'static str,
    #[serde(flatten)]
    evidence: &'a ExportEvidence<'a>,
    utterances: Vec<ScopedUtterance>,
    reviewed: &'a Decisions,
    issues: Vec<LegacyUncertaintyIssue>,
}

#[derive(Serialize)]
struct ConversationExport<'a> {
    schema_version: u32,
    review_contract: &'static str,
    #[serde(flatten)]
    evidence: &'a ExportEvidence<'a>,
    reviewed: &'a crate::conversation_review::Review,
    turns: Vec<ConversationTurnExport>,
    diagnostics: Vec<crate::conversation_review::Diagnostic>,
}

fn tdt_model_manifest(config: &Config, role: &str) -> Result<PathBuf> {
    tdt_model_manifest_for_adapter(config.asr(role), &config.model(role).path)
}

fn tdt_model_manifest_for_adapter(adapter: &Adapter, model_path: &Path) -> Result<PathBuf> {
    if let Some(pair) = adapter
        .args
        .windows(2)
        .find(|pair| pair[0] == "--onnx-model")
    {
        return Ok(Path::new(&pair[1]).join(".shum-primeline-onnx.json"));
    }
    let pointer = model_path
        .parent()
        .context("ASR model has no parent")?
        .join(".shum-primeline-onnx.json");
    let value: serde_json::Value = read_json(&pointer)?;
    let artifact = value["artifact_dir"]
        .as_str()
        .context("ONNX pointer lacks artifact_dir")?;
    let directory = Path::new(artifact);
    ensure!(
        !directory
            .components()
            .any(|part| matches!(part, std::path::Component::ParentDir)),
        "ONNX artifact directory may not traverse parents"
    );
    Ok(if directory.is_absolute() {
        directory.to_path_buf()
    } else {
        pointer
            .parent()
            .context("ONNX pointer has no parent")?
            .join(directory)
    }
    .join(".shum-primeline-onnx.json"))
}

fn persist_source_partitions(
    path: &Path,
    partition: &serde_json::Value,
    ready: bool,
) -> Result<()> {
    if path.exists() {
        let saved: serde_json::Value = read_json(path)?;
        if saved == *partition {
            return Ok(());
        }
        ensure!(
            !ready,
            "saved canonical source partition changed; explicitly rerun alignment"
        );
    }
    write_json(path, partition)
}

#[allow(clippy::too_many_arguments)]
fn align_whole_source(
    settings: &crate::config::Alignment,
    manifest: &JobManifest,
    output: &Path,
    directory: &Path,
    group: &[(String, Hypothesis)],
    tdt: Option<&crate::utterance_pipeline::TdtInput<'_>>,
    recording_language: Option<crate::config::RecordingLanguage>,
    execution: &crate::execution::Handle,
    task: &process::TaskContext,
) -> Result<Vec<crate::utterance_pipeline::AlignedChunk>> {
    use crate::utterance_pipeline::{self as alignment, RangeSelection};
    ensure!(
        group.len() == 1,
        "whole-file alignment requires one canonical source"
    );
    let wav = output.join("audio.wav");
    let duration = audio::normalized_wav_duration(&wav)?;
    let audio_sha256 = hash_file(&wav)?;
    let plan = manifest
        .processing
        .as_ref()
        .context("whole-file processing plan absent")?;
    let mut windows = plan.layout_geometry(duration)?.alignment;
    for window in &mut windows {
        window.context.start = (window.context.start * 16000.0).round() / 16000.0;
        window.context.end = (window.context.end * 16000.0).round() / 16000.0;
    }
    let Some(tdt) = tdt else {
        execution.set_units("alignment", &[0], "source partitions")?;
        execution.operation(
            "alignment",
            "TDT anchors unavailable: preserving every source unit as unresolved",
        )?;
        execution.unit_done("alignment", 0)?;
        return Ok(Vec::new());
    };
    let metadata: serde_json::Value = read_json(tdt.path)?;
    let tdt_sha256 = hash_file(tdt.path)?;
    let partitions = alignment::anchor_partition(
        &group[0].1.text,
        &metadata,
        &audio_sha256,
        duration,
        &windows,
    )?;
    let source_path = output.join(&group[0].0).join("00000.json");
    let source_artifact_sha256 = hash_file(&source_path)?;
    let canonical: Hypothesis = read_json(&source_path)?;
    ensure!(
        canonical.text == group[0].1.text,
        "canonical source artifact changed"
    );
    let mut runs: Vec<(std::ops::Range<usize>, usize)> = Vec::new();
    for (range, owner) in partitions {
        if let Some(owner) = owner {
            if let Some((previous, previous_owner)) = runs.last_mut()
                && *previous_owner == owner
                && previous.end == range.start
            {
                previous.end = range.end;
            } else {
                runs.push((range, owner));
            }
        }
    }
    let full_source_text_sha256 = metadata["source_text_sha256"]
        .as_str()
        .context("validated TDT source hash missing")?
        .to_owned();
    let selections: Vec<_> = runs
        .iter()
        .map(|(range, owner)| {
            let context = &windows[*owner].context;
            RangeSelection {
                source_id: group[0].0.clone(),
                source_chunk_index: 0,
                source_path: source_path.clone(),
                source_artifact_sha256: source_artifact_sha256.clone(),
                full_source_text_sha256: full_source_text_sha256.clone(),
                text_byte_range: [range.start, range.end],
                source_audio_sha256: audio_sha256.clone(),
                source_audio_duration: duration,
                source_audio_global_offset: 0.0,
                sample_range: [
                    (context.start * 16000.0).round() as u64,
                    (context.end * 16000.0).round() as u64,
                ],
                tdt_sha256: tdt_sha256.clone(),
            }
        })
        .collect();
    let partition_path = directory.join("source-partitions.json");
    let partition = serde_json::json!({
        "schema_version": 3, "source_text_sha256": full_source_text_sha256,
        "source_audio_sha256": audio_sha256, "alignment_layout": windows, "selections": selections,
        "unselected_policy": "retain_explicitly_unresolved", "anchor_semantics": "observed_emissions_not_word_times",
    });
    let ready = execution
        .snapshot()?
        .stages
        .get("alignment")
        .is_some_and(|stage| stage.status == workflow::State::Ready);
    persist_source_partitions(&partition_path, &partition, ready)?;
    let sliced: Vec<_> = runs
        .iter()
        .map(|(range, _)| {
            vec![(
                group[0].0.clone(),
                Hypothesis {
                    text: group[0].1.text[range.clone()].to_owned(),
                    language: group[0].1.language.clone(),
                    segments: Vec::new(),
                    raw_text: None,
                    out_of_bounds_segments: Vec::new(),
                    processing_mode: group[0].1.processing_mode.clone(),
                    model_revision: group[0].1.model_revision.clone(),
                },
            )]
        })
        .collect();
    let inputs: Vec<_> = selections
        .iter()
        .enumerate()
        .map(|(i, selection)| alignment::ChunkInput {
            directory,
            chunk_index: i,
            wav: &wav,
            global_offset: selection.sample_range[0] as f64 / 16000.0,
            hypotheses: &sliced[i],
            tdt: Some(tdt),
            recording_language,
        })
        .collect();
    let ids: Vec<_> = (0..inputs.len().max(1)).collect();
    execution.set_units("alignment", &ids, "checked source ranges")?;
    if inputs.is_empty() {
        execution.unit_done("alignment", 0)?;
    }
    let mut cached_ids = Vec::new();
    let aligned = alignment::align_selected_chunks(
        settings,
        &inputs,
        &selections,
        Some(task),
        |i, cached| {
            if cached {
                cached_ids.push(i);
                Ok(())
            } else {
                if !cached_ids.is_empty() {
                    execution.cached_units_done("alignment", &cached_ids)?;
                    cached_ids.clear();
                }
                execution.unit_done("alignment", i)
            }
        },
    );
    // Keep validated cache hits durable even if a later window fails or is cancelled.
    if !cached_ids.is_empty() {
        execution.cached_units_done("alignment", &cached_ids)?;
    }
    aligned
}

fn merge_whole_source_units(
    source: &crate::speaker_attribution::AsrSource<'_>,
    aligned: &mut [crate::utterance_pipeline::AlignedChunk],
) -> Result<Vec<crate::speaker_attribution::AlignedTextUnit>> {
    use crate::speaker_attribution::{AlignedTextUnit, TextUnitKind, UnitRef};
    let mut selected = BTreeMap::new();
    for chunk in aligned {
        for unit in std::mem::take(&mut chunk.units) {
            ensure!(
                unit.reference.source == source.reference
                    && selected
                        .insert(
                            (
                                unit.reference.token_byte_range.start,
                                unit.reference.token_byte_range.end
                            ),
                            unit
                        )
                        .is_none(),
                "duplicate or foreign canonical source range"
            );
        }
    }
    let mut units: Vec<_> =
        crate::utterance_pipeline::canonical_text_ranges(&source.hypothesis.text)
            .into_iter()
            .enumerate()
            .map(|(index, (range, kind))| {
                let mut unit = selected
                    .remove(&(range.start, range.end))
                    .unwrap_or_else(|| AlignedTextUnit {
                        reference: UnitRef {
                            source: source.reference.clone(),
                            unit_index: index,
                            token_byte_range: range,
                        },
                        kind,
                        timing: None,
                        acoustic_support: None,
                        quality_rejections: if kind == TextUnitKind::Lexical {
                            vec!["no_valid_tdt_source_partition".into()]
                        } else {
                            Vec::new()
                        },
                    });
                unit.reference.unit_index = index;
                unit
            })
            .collect();
    ensure!(
        selected.is_empty(),
        "alignment changed canonical lexical/format source boundaries"
    );
    let mut previous: Option<(usize, crate::speaker_attribution::AcousticInterval)> = None;
    let mut rejected = BTreeSet::new();
    for (index, unit) in units.iter().enumerate() {
        if let Some(support) = &unit.acoustic_support {
            let envelope = support.uncertainty_envelope;
            if let Some((previous_index, previous_envelope)) = previous
                && (envelope.start < previous_envelope.start
                    || envelope.end < previous_envelope.end)
            {
                rejected.insert(previous_index);
                rejected.insert(index);
            }
            previous = Some((index, envelope));
        }
    }
    for index in rejected {
        units[index].acoustic_support = None;
        units[index]
            .quality_rejections
            .push("cross_window_uncertainty_envelope_regression".into());
    }
    Ok(units)
}

fn conversation_sources(
    mapping: &[ScopedReviewMapping],
    texts: &[String],
    languages: &[Option<String>],
    units: &[crate::speaker_attribution::AttributedUnit],
    start_hints: &[Option<PresentationStartHint>],
) -> Vec<crate::conversation_review::Source> {
    let time_index = crate::speaker_attribution::PresentationTimeIndex::new(units);
    mapping
        .iter()
        .enumerate()
        .map(|(id, scope)| {
            let timing = crate::speaker_attribution::presentation_scope_time(
                &scope.source_units,
                &time_index,
            );
            crate::conversation_review::Source {
                id,
                text: texts[id].clone(),
                speakers: scope.speakers.clone(),
                flags: scope.flags.clone(),
                language: languages[id].clone(),
                evidence_bounds: conversation_evidence_bounds(
                    timing.as_ref(),
                    start_hints.get(id).and_then(Option::as_ref),
                ),
                contiguous_previous: id > 0 && source_contiguous(&mapping[id - 1], scope),
            }
        })
        .collect()
}

fn conversation_evidence_bounds(
    timing: Option<&crate::speaker_attribution::PresentationTime>,
    hint: Option<&PresentationStartHint>,
) -> Option<crate::conversation_review::EvidenceBounds> {
    let precise_start = timing
        .filter(|time| time.start_is_scope_boundary)
        .map(|time| time.start);
    let emission_start = hint.filter(|_| precise_start.is_none());
    let start = precise_start
        .or_else(|| emission_start.map(|hint| hint.seconds))
        .or_else(|| timing.map(|time| time.start))?;
    let end = timing.map(|time| time.end).filter(|&end| end >= start);
    Some(crate::conversation_review::EvidenceBounds {
        start,
        end,
        provenance: if let Some(hint) = emission_start {
            if end.is_some() {
                "observed_tdt_emission_start_and_source_evidence_envelope".into()
            } else {
                hint.provenance.into()
            }
        } else {
            timing?.provenance.clone()
        },
        approximate: precise_start.is_none()
            || timing.is_none_or(|time| {
                time.provenance != "verified_word_bounds" || !time.end_is_scope_boundary
            }),
    })
}

fn has_legacy_turn_reviews(directory: &Path) -> Result<bool> {
    for entry in fs::read_dir(directory)? {
        let name = entry?.file_name();
        let Some(name) = name.to_str() else { continue };
        if name == "turn-transport.json"
            || name.starts_with("turn-v1-")
            || name
                .as_bytes()
                .get(..5)
                .is_some_and(|prefix| prefix.iter().all(u8::is_ascii_digit))
                && name.as_bytes().get(5) == Some(&b'.')
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn recover_conversation_response(
    directory: &Path,
    pending: &crate::conversation_review::Pending,
) -> Result<Option<PathBuf>> {
    ensure!(
        pending.id.strip_prefix("conversation-v2-").is_some_and(
            |number| number.len() >= 5 && number.bytes().all(|byte| byte.is_ascii_digit())
        ),
        "invalid pending conversation request ID"
    );
    let output = directory.join(format!("{}.partial.json", pending.id));
    if output.exists() {
        return Ok(Some(output));
    }
    let prefix = format!("{}.partial.response-", pending.id);
    let mut originals = Vec::new();
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if let Some(stamp) = name
            .strip_prefix(&prefix)
            .and_then(|name| name.strip_suffix(".txt"))
            && stamp.split_once('-').is_some_and(|(time, sequence)| {
                !time.is_empty()
                    && !sequence.is_empty()
                    && time.bytes().all(|byte| byte.is_ascii_digit())
                    && sequence.bytes().all(|byte| byte.is_ascii_digit())
            })
        {
            ensure!(
                entry.file_type()?.is_file(),
                "raw conversation response must be a regular file"
            );
            originals.push(entry.path());
        }
    }
    ensure!(
        originals.len() <= 1,
        "multiple originals for pending conversation request; cannot choose safely"
    );
    let Some(raw) = originals.pop() else {
        return Ok(None);
    };
    let response = fs::read_to_string(&raw)?;
    let review = crate::conversation_review::parse_provider(review_response_content(&response)?)
        .with_context(|| {
            format!(
                "invalid saved conversation response; original preserved at {}",
                raw.display()
            )
        })?;
    write_json(&output, &review)?;
    Ok(Some(output))
}

// Legacy checkpoints kept request ownership only in timing, which resume resets.
// Preserve the last issued plan before that reset; raw response bytes stay intact.
fn preserve_conversation_response_plan(
    execution: &crate::execution::Handle,
    directory: &Path,
) -> Result<()> {
    use crate::conversation_review as conversation;
    let path = directory.join("conversation-transport.json");
    if !path.is_file() {
        return Ok(());
    }
    let mut checkpoint: conversation::Checkpoint = read_json(&path)?;
    if checkpoint.pending.is_some() || checkpoint.last_response.is_some() {
        return Ok(());
    }
    if let Some(timing) = execution
        .snapshot()?
        .stages
        .remove("review")
        .and_then(|stage| stage.review_timing)
        && timing.context == checkpoint.context
        && let Some(request) = timing
            .requests
            .into_iter()
            .rev()
            .find(|request| request.started_at_millis.is_some())
        && checkpoint
            .next_request
            .checked_sub(1)
            .is_some_and(|issued| request.plan.id == format!("conversation-v2-{issued:05}"))
    {
        checkpoint.last_response = Some(conversation::Pending {
            id: request.plan.id,
            indices: request.plan.fragments,
        });
        write_json(&path, &checkpoint)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_conversation_review(
    job: &mut workflow::Project,
    config: &Config,
    directory: &Path,
    sources: &[crate::conversation_review::Source],
    mapping: &[ScopedReviewMapping],
    speaker_inventory: &[String],
    rules: Option<&str>,
    recording_language: Option<crate::config::RecordingLanguage>,
) -> Result<crate::conversation_review::Review> {
    use crate::conversation_review as conversation;
    let execution = job.execution();
    let ids: Vec<_> = (0..sources.len()).collect();
    let mut context_parameters = serde_json::json!([
        conversation::CONTRACT,
        conversation::INSTRUCTION,
        config.llm,
        rules,
        sources,
        mapping,
        recording_language,
    ]);
    if !speaker_inventory.is_empty() {
        context_parameters
            .as_array_mut()
            .expect("conversation context is an array")
            .push(serde_json::json!([
                "advisory-speaker-inventory-v1",
                speaker_inventory
            ]));
    }
    let context = hex::encode(Sha256::digest(serde_json::to_vec(&context_parameters)?));
    let path = directory.join("conversation-transport.json");
    let mut migrated_context = false;
    let mut checkpoint = if path.exists() {
        let mut checkpoint: conversation::Checkpoint = read_json(&path)?;
        ensure!(
            checkpoint.schema_version == 2,
            "unsupported conversation checkpoint schema"
        );
        if !job.ready("review") && checkpoint.context != context {
            let mut compatible = false;
            for instruction in [
                conversation::PREVIOUS_INSTRUCTION,
                conversation::LEGACY_INSTRUCTION,
            ] {
                let previous_context =
                    hex::encode(Sha256::digest(serde_json::to_vec(&serde_json::json!([
                        conversation::CONTRACT,
                        instruction,
                        config.llm,
                        rules,
                        sources,
                        mapping,
                        recording_language,
                    ]))?));
                compatible |= checkpoint.context == previous_context;
            }
            ensure!(
                compatible && speaker_inventory.is_empty(),
                "conversation review context changed; explicit review rerun required"
            );
            checkpoint.context = context.clone();
            migrated_context = true;
        }
        checkpoint
    } else {
        ensure!(
            !job.ready("review"),
            "completed conversation review checkpoint is missing"
        );
        conversation::Checkpoint {
            schema_version: 2,
            context: context.clone(),
            next_request: 0,
            accepted: conversation::Review::default(),
            _legacy_processed: None,
            pending: None,
            last_response: None,
        }
    };
    conversation::validate(&checkpoint.accepted)?;
    if migrated_context {
        // Reapply original model decisions, including speakers previously withdrawn
        // by the old validator. Request order determines authoritative replacements.
        for issued in 0..checkpoint.next_request {
            let response_path = directory.join(format!("conversation-v2-{issued:05}.partial.json"));
            if response_path.is_file() {
                let response = fs::read_to_string(&response_path)?;
                let review = conversation::parse(review_response_content(&response)?)?;
                conversation::accept(review, &mut checkpoint.accepted);
            }
        }
        write_json(&path, &checkpoint)?;
    }
    let had_pending_response = checkpoint.pending.is_some();
    if let Some(pending) = &checkpoint.pending {
        let issued = checkpoint
            .next_request
            .checked_sub(1)
            .context("pending conversation request was never issued")?;
        ensure!(
            pending.id == format!("conversation-v2-{issued:05}"),
            "pending conversation request ID differs from issued request"
        );
        ensure!(
            !pending.indices.is_empty()
                && pending
                    .indices
                    .windows(2)
                    .all(|pair| pair[0].checked_add(1) == Some(pair[1]))
                && pending.indices.iter().all(|id| ids.contains(id)),
            "invalid pending conversation sources"
        );
        // A malformed raw response leaves this exact request pending; it is never
        // converted into uncertain audio or silently replaced by another paid call.
        if let Some(response_path) = recover_conversation_response(directory, pending)? {
            let response = fs::read_to_string(&response_path)?;
            let review = conversation::parse(review_response_content(&response)?)?;
            conversation::accept(review, &mut checkpoint.accepted);
            checkpoint.last_response = checkpoint.pending.take();
            write_json(&path, &checkpoint)?;
        } else {
            checkpoint.pending = None;
            write_json(&path, &checkpoint)?;
        }
    }
    if !had_pending_response
        && checkpoint.last_response.is_none()
        && let Some(issued) = checkpoint.next_request.checked_sub(1)
    {
        let plan = conversation::Pending {
            id: format!("conversation-v2-{issued:05}"),
            indices: ids.clone(),
        };
        if recover_conversation_response(directory, &plan)?.is_some() {
            checkpoint.last_response = Some(plan);
        }
    }
    if !had_pending_response
        && let Some(plan) = &checkpoint.last_response
        && !plan.indices.is_empty()
        && plan.indices.iter().all(|id| ids.contains(id))
        && plan
            .indices
            .windows(2)
            .all(|pair| pair[0].checked_add(1) == Some(pair[1]))
        && checkpoint
            .next_request
            .checked_sub(1)
            .is_some_and(|issued| plan.id == format!("conversation-v2-{issued:05}"))
        && let Some(response_path) = recover_conversation_response(directory, plan)?
    {
        let response = fs::read_to_string(&response_path)?;
        let review = conversation::parse(review_response_content(&response)?)?;
        if conversation::accept(review, &mut checkpoint.accepted) {
            write_json(&path, &checkpoint)?;
        }
    }
    let mut coverage = conversation::coverage(&checkpoint.accepted, &ids);
    execution.reconcile_review_coverage(&coverage.covered, true)?;
    while !coverage.complete() {
        ensure!(
            config.llm.enabled,
            "{}; LLM review requires configuration",
            coverage.warning()
        );
        if checkpoint.last_response.is_some() || !checkpoint.accepted.turns.is_empty() {
            if job.ready("review") {
                job.begin("review")?;
                execution.reconcile_review_coverage(&coverage.covered, true)?;
            }
            let warning = coverage.warning();
            job.warning("review", true, &warning)?;
            job.archive_incomplete_review_export()?;
            // Completed descendants of an old partial review are not valid.
            for step in workflow::descendants_for_mode(
                "review",
                &job.status.asr_roles,
                job.status.alignment.is_some(),
                job.status.whole_file(),
            )? {
                if step != "review" && !execution.is_skipped(&step)? {
                    execution.fail_stage(&step, workflow::State::Blocked, &warning)?;
                }
            }
            execution.plan_restart(
                "review", &ids, crate::execution::RetryParameters::default(), &warning,
                vec![serde_json::json!({"covered": coverage.covered.len(), "total": coverage.total,
                    "missing_count": coverage.missing.len(), "missing_ids": coverage.missing.iter().take(20).collect::<Vec<_>>(),
                    "response": checkpoint.last_response.as_ref().map(|plan| &plan.id)})],
            ).with_context(|| warning.clone())?;
            job.begin("review")?;
            execution.reconcile_review_coverage(&coverage.covered, true)?;
        }
        let id = format!("conversation-v2-{:05}", checkpoint.next_request);
        let prompt = if speaker_inventory.is_empty() {
            conversation::prompt(sources, rules, recording_language)
        } else {
            conversation::prompt_with_inventory(
                sources,
                speaker_inventory,
                rules,
                recording_language,
            )
        };
        execution.plan_review_requests(
            vec![crate::execution::ReviewRequestPlan {
                id: id.clone(),
                fragments: ids.clone(),
                input_bytes: prompt.len(),
            }],
            context.clone(),
        )?;
        // The actual review is the only inference. Provider failures are reported
        // from it, not from a separate paid readiness probe.
        let task = task_context(&execution, "review", None);
        task.check_cancelled()?;
        let response_path = directory.join(format!("{id}.partial.json"));
        checkpoint.next_request += 1;
        checkpoint.pending = Some(conversation::Pending {
            id: id.clone(),
            indices: ids.clone(),
        });
        write_json(&path, &checkpoint)?;
        llm_observed(
            config,
            &prompt,
            &response_path,
            &directory.join(format!("{id}.stderr")),
            Some(&task),
            Some((&execution, &id)),
        )?;
        let response = fs::read_to_string(&response_path)?;
        let review = conversation::parse(review_response_content(&response)?)?;
        conversation::accept(review, &mut checkpoint.accepted);
        checkpoint.last_response = checkpoint.pending.take();
        write_json(&path, &checkpoint)?;
        coverage = conversation::coverage(&checkpoint.accepted, &ids);
        execution.reconcile_review_coverage(&coverage.covered, false)?;
        if !coverage.complete() {
            execution.invalidate_review_request(&id)?;
        }
    }
    conversation::validate(&checkpoint.accepted)?;
    Ok(checkpoint.accepted)
}

#[derive(Serialize)]
struct ConversationTurnExport {
    source_ids: Vec<usize>,
    speakers: Vec<String>,
    text: String,
    language: String,
    speaker_basis: Option<String>,
    issues: Vec<crate::conversation_review::Issue>,
    presentation_provenance: &'static str,
    timing: Option<crate::speaker_attribution::PresentationTime>,
    start_hint: Option<PresentationStartHint>,
    #[serde(skip_serializing_if = "Option::is_none")]
    decoder_timing_evidence: Option<DecoderTurnEvidence>,
}

fn project_conversation_turns(
    review: &crate::conversation_review::Review,
    scopes: &[ScopedReviewMapping],
    units: &[crate::speaker_attribution::AttributedUnit],
    hints: &[Option<PresentationStartHint>],
) -> Vec<ConversationTurnExport> {
    let timing_index = crate::speaker_attribution::PresentationTimeIndex::new(units);
    let mut references = vec![0u8; scopes.len()];
    for id in review.turns.iter().flat_map(|turn| &turn.source_ids) {
        if let Some(count) = references.get_mut(*id) {
            *count = count.saturating_add(1);
        }
    }
    review
        .turns
        .iter()
        .map(|turn| {
            let resolved = !turn.source_ids.is_empty()
                && turn.source_ids.iter().all(|&id| id < scopes.len())
                && turn.source_ids.windows(2).all(|pair| {
                    pair[0].checked_add(1) == Some(pair[1])
                        && source_contiguous(&scopes[pair[0]], &scopes[pair[1]])
                });
            let mut timing = None;
            // Shared links remain valid provenance but cannot locate individual turns.
            let timing_resolved = resolved && turn.source_ids.iter().all(|&id| references[id] == 1);
            if timing_resolved {
                for (position, &id) in turn.source_ids.iter().enumerate() {
                    let source_time = crate::speaker_attribution::presentation_scope_time(
                        &scopes[id].source_units,
                        &timing_index,
                    );
                    if position == 0 {
                        timing = source_time;
                    } else {
                        merge_presentation_time(&mut timing, &source_time);
                    }
                }
            }
            ConversationTurnExport {
                source_ids: turn.source_ids.clone(),
                speakers: turn.speakers.clone(),
                text: turn.text.clone(),
                language: turn.language.clone(),
                speaker_basis: turn.speaker_basis.clone(),
                issues: turn.issues.clone(),
                presentation_provenance: if resolved {
                    "llm_source_linked_conversation_hypothesis"
                } else {
                    "llm_unresolved_source_links"
                },
                timing,
                start_hint: if timing_resolved {
                    turn.source_ids
                        .first()
                        .and_then(|&id| hints.get(id))
                        .cloned()
                        .flatten()
                } else {
                    None
                },
                decoder_timing_evidence: None,
            }
        })
        .collect()
}

fn render_conversation_turns(
    turns: &[ConversationTurnExport],
    scopes: &[ScopedReviewMapping],
) -> Result<String> {
    let mut text = String::new();
    let mut start = 0;
    while start < turns.len() {
        let mut end = start + 1;
        while end < turns.len()
            && turns[start].speakers.len() == 1
            && turns[end].speakers == turns[start].speakers
            && turns[end - 1].presentation_provenance != "llm_unresolved_source_links"
            && turns[end].presentation_provenance != "llm_unresolved_source_links"
            && !turns[start].source_ids.iter().any(|&id| {
                scopes.get(id).is_some_and(|scope| {
                    scope.flags.iter().any(|flag| flag == "unaligned_text_part")
                })
            })
            && turns[end - 1]
                .source_ids
                .last()
                .zip(turns[end].source_ids.first())
                .is_some_and(|(&left, &right)| {
                    left.checked_add(1) == Some(right)
                        && scopes
                            .get(left)
                            .zip(scopes.get(right))
                            .is_some_and(|(left, right)| source_contiguous(left, right))
                })
        {
            end += 1;
        }
        let mut timing = turns[start].timing.clone();
        for turn in &turns[start + 1..end] {
            merge_presentation_time(&mut timing, &turn.timing);
        }
        let precise_start = timing
            .as_ref()
            .filter(|time| time.start_is_scope_boundary)
            .map(|time| time.start);
        let first =
            precise_start.or_else(|| turns[start].start_hint.as_ref().map(|hint| hint.seconds));
        let last = timing
            .as_ref()
            .map(|time| time.end)
            .filter(|&last| first.is_some_and(|first| last >= first));
        let approximate = precise_start.is_none()
            || timing.as_ref().is_none_or(|time| {
                time.provenance != "verified_word_bounds" || !time.end_is_scope_boundary
            });
        let label = match turns[start].speakers.as_slice() {
            [] => "?".to_owned(),
            [speaker] => speaker.clone(),
            speakers => speakers.join(" + "),
        };
        text.push_str(&format!(
            "{} {label}: ",
            format_presentation_range(first, last, approximate)
        ));
        let mut written = false;
        let mut previous_unrecoverable = false;
        for turn in &turns[start..end] {
            let unrecoverable = (turn.text.is_empty() || turn.text == "[неразборчиво]")
                && turn
                    .issues
                    .iter()
                    .any(|issue| issue.kind == "unrecoverable_text");
            if unrecoverable && previous_unrecoverable {
                continue;
            }
            if written {
                text.push(' ');
            }
            if unrecoverable {
                text.push_str("[неразборчиво]");
            } else {
                text.push_str(&turn.text);
            }
            written = true;
            previous_unrecoverable = unrecoverable;
        }
        text.push('\n');
        start = end;
    }
    Ok(text)
}

fn clean_legacy_text(text: &str) -> String {
    crate::conversation_review::normalize_whitespace(text)
}

fn legacy_uncertainty_issues(reviewed: &Decisions) -> Vec<LegacyUncertaintyIssue> {
    reviewed.segments.iter().filter(|decision| decision.gap).map(|decision| LegacyUncertaintyIssue {
        kind: "legacy_uncertainty",
        source_ids: vec![decision.index],
        reason: "Legacy gap=true does not distinguish uncertain wording, missing text or speaker uncertainty.",
        provenance: "legacy_review_boolean",
        text_recoverability: "unknown",
    }).collect()
}

// Parts preserve original UTF-8 bytes. Their boundaries are textual, never acoustic.
fn unaligned_conversation_sources(
    source: &crate::speaker_attribution::SourceRef,
    hypothesis: &Hypothesis,
) -> (
    Vec<ScopedReviewMapping>,
    Vec<crate::conversation_review::Source>,
) {
    const MAX_TEXT_PART_WORDS: usize = 64;
    let text = &hypothesis.text;
    let mut ranges = Vec::new();
    let mut start = 0;
    let mut word_start = None;
    let mut words = 0;
    let mut boundary = false;
    for (offset, character) in text.char_indices() {
        if character.is_whitespace() {
            if let Some(word_start) = word_start.take() {
                words += 1;
                let word = &text[word_start..offset];
                boundary |= ends_sentence(word) || word.ends_with(';');
            }
            boundary |= character == '\n' && words > 0;
        } else {
            if boundary || (word_start.is_none() && words >= MAX_TEXT_PART_WORDS) {
                ranges.push(start..offset);
                start = offset;
                words = 0;
                boundary = false;
            }
            word_start.get_or_insert(offset);
        }
    }
    if start < text.len() {
        ranges.push(start..text.len());
    }
    let mut mapping = Vec::with_capacity(ranges.len());
    let mut sources = Vec::with_capacity(ranges.len());
    for (id, range) in ranges.into_iter().enumerate() {
        let scope_id = format!(
            "unaligned-text-part:{}:{}:{}:{}",
            source.source_id, source.chunk_index, range.start, range.end
        );
        sources.push(crate::conversation_review::Source {
            id,
            text: text[range.clone()].to_owned(),
            speakers: Vec::new(),
            flags: vec!["unaligned_text_part".into()],
            language: hypothesis.language.clone(),
            evidence_bounds: None,
            contiguous_previous: id > 0,
        });
        mapping.push(ScopedReviewMapping {
            schema_version: 2,
            index: id,
            scope_id: scope_id.clone(),
            source_refs: vec![source.clone()],
            local_scope_ids: vec![scope_id],
            source_units: vec![crate::speaker_attribution::UnitRef {
                source: source.clone(),
                unit_index: id,
                token_byte_range: range,
            }],
            speakers: Vec::new(),
            activity_island_id: None,
            flags: vec!["unaligned_text_part".into()],
        });
    }
    (mapping, sources)
}

#[derive(Serialize)]
struct DecoderEmissionIdentity {
    artifact: PathBuf,
    sha256: String,
    model_manifest_sha256: String,
}

#[derive(Serialize)]
struct DecoderLexicalMatch {
    source_unit: crate::speaker_attribution::UnitRef,
    reviewed_byte_range: std::ops::Range<usize>,
    emission_token_indices: Vec<usize>,
}

#[derive(Serialize)]
struct DecoderTurnEvidence {
    provenance: &'static str,
    matched_lexical_spans: Vec<DecoderLexicalMatch>,
    unmatched_reviewed_lexical_ranges: Vec<std::ops::Range<usize>>,
    native_start_turn_indices: Vec<usize>,
    native_end_turn_indices: Vec<usize>,
    word_boundaries_verified: bool,
    speaker_identity_verified: bool,
}

struct PresentationLexeme {
    range: std::ops::Range<usize>,
    normalized: String,
    unit_index: usize,
}

fn presentation_lexemes(text: &str) -> Vec<PresentationLexeme> {
    crate::utterance_pipeline::canonical_text_ranges(text)
        .into_iter()
        .enumerate()
        .filter(|(_, (_, kind))| *kind == crate::speaker_attribution::TextUnitKind::Lexical)
        .map(|(unit_index, (range, _))| PresentationLexeme {
            normalized: text[range.clone()].to_lowercase(),
            range,
            unit_index,
        })
        .collect()
}

// Sparse all-optimal LCS: citation-constrained lexical pairs, never character similarity
// or proportional allocation. A pair is forced only when its optimum rank is unique.
fn forced_presentation_pairs(
    pairs: &mut [(usize, usize, usize, usize)],
    source_len: usize,
) -> Vec<(usize, usize)> {
    fn prefix(tree: &[usize], mut position: usize) -> usize {
        let mut best = 0;
        while position > 0 {
            best = best.max(tree[position]);
            position &= position - 1;
        }
        best
    }
    fn record(tree: &mut [usize], mut position: usize, value: usize) {
        position += 1;
        while position < tree.len() {
            tree[position] = tree[position].max(value);
            position += position & position.wrapping_neg();
        }
    }
    let mut tree = vec![0; source_len + 1];
    let mut start = 0;
    let mut optimum = 0;
    while start < pairs.len() {
        let mut end = start + 1;
        while end < pairs.len() && pairs[end].0 == pairs[start].0 {
            end += 1;
        }
        for pair in &mut pairs[start..end] {
            pair.2 = prefix(&tree, pair.1) + 1;
            optimum = optimum.max(pair.2);
        }
        for pair in &pairs[start..end] {
            record(&mut tree, pair.1, pair.2);
        }
        start = end;
    }
    tree.fill(0);
    let mut end = pairs.len();
    while end > 0 {
        let mut start = end - 1;
        while start > 0 && pairs[start - 1].0 == pairs[end - 1].0 {
            start -= 1;
        }
        for pair in &mut pairs[start..end] {
            pair.3 = prefix(&tree, source_len - 1 - pair.1) + 1;
        }
        for pair in &pairs[start..end] {
            record(&mut tree, source_len - 1 - pair.1, pair.3);
        }
        end = start;
    }
    let mut ranks = vec![None; optimum + 1];
    let mut counts = vec![0u8; optimum + 1];
    for &(reviewed, source, left, right) in pairs.iter() {
        if left + right - 1 == optimum {
            counts[left] = counts[left].saturating_add(1);
            ranks[left] = Some((reviewed, source));
        }
    }
    ranks
        .into_iter()
        .zip(counts)
        .filter_map(|(pair, count)| (count == 1).then_some(pair).flatten())
        .collect()
}

pub(crate) fn unaligned_timing_fingerprint(
    output: &Path,
    manifest: &JobManifest,
) -> Result<Option<(String, String)>> {
    let Some(role) = manifest.asr_roles.first() else {
        return Ok(None);
    };
    let path = output.join(role).join("00000.json.alignment.json");
    if !path.exists() {
        return Ok(None);
    }
    let adapter = manifest.asr.get(role).context("timing adapter missing")?;
    let model = manifest
        .models
        .iter()
        .find(|model| model.role == *role)
        .context("timing source model missing")?;
    let model_manifest = tdt_model_manifest_for_adapter(adapter, &model.path)?;
    Ok(Some((hash_file(&path)?, hash_file(&model_manifest)?)))
}

fn project_decoder_conversation_timing(
    output: &Path,
    config: &Config,
    source: &crate::speaker_attribution::SourceRef,
    text: &str,
    scopes: &[ScopedReviewMapping],
    native: &Diarization,
    turns: &mut [ConversationTurnExport],
) -> Result<Option<DecoderEmissionIdentity>> {
    let artifact = Path::new(&source.source_id).join("00000.json.alignment.json");
    let path = output.join(&artifact);
    if !path.exists() {
        return Ok(None);
    }
    let metadata: serde_json::Value = read_json(&path)?;
    let wav = output.join("audio.wav");
    let duration = audio::normalized_wav_duration(&wav)?;
    let canonical = crate::utterance_pipeline::anchor_partition(
        text,
        &metadata,
        &hash_file(&wav)?,
        duration,
        &[],
    )?;
    let manifest: JobManifest = read_json(&output.join("manifest.json"))?;
    let model = manifest
        .models
        .iter()
        .find(|model| model.role == source.source_id)
        .context("decoder timing source model missing")?;
    let model_manifest_sha256 = hash_file(&tdt_model_manifest(config, &source.source_id)?)?;
    ensure!(
        metadata["model"]["repo"] == model.repo
            && metadata["model"]["revision"] == model.revision
            && metadata["model"]["artifact_manifest_sha256"] == model_manifest_sha256,
        "decoder timing model identity mismatch"
    );
    let identity = DecoderEmissionIdentity {
        artifact,
        sha256: hash_file(&path)?,
        model_manifest_sha256,
    };
    if metadata["token_text_mapping"]["status"] != "exact" {
        return Ok(Some(identity));
    }
    validate_diarization(native, duration)?;
    let tokens = metadata["tokens"]
        .as_array()
        .context("validated emission tokens missing")?;
    ensure!(
        tokens
            .iter()
            .all(|token| token["token"].as_str().is_some_and(|text| !text.is_empty())),
        "decoder timing contains empty emission tokens"
    );
    let original: Vec<_> = canonical
        .into_iter()
        .enumerate()
        .filter(|(_, (range, _))| {
            text[range.clone()]
                .chars()
                .next()
                .is_some_and(char::is_alphanumeric)
        })
        .map(|(unit_index, (range, _))| PresentationLexeme {
            normalized: text[range.clone()].to_lowercase(),
            range,
            unit_index,
        })
        .collect();
    let mut by_spelling: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (index, lexeme) in original.iter().enumerate() {
        by_spelling
            .entry(&lexeme.normalized)
            .or_default()
            .push(index);
    }
    let mut reviewed = Vec::new();
    let mut pairs = Vec::new();
    for (turn_index, turn) in turns.iter().enumerate() {
        let cited: Vec<_> = turn
            .source_ids
            .iter()
            .filter_map(|&id| scopes.get(id))
            .flat_map(|scope| &scope.source_units)
            .filter(|reference| reference.source == *source)
            .map(|reference| &reference.token_byte_range)
            .collect();
        let cited_start = cited
            .iter()
            .map(|range| range.start)
            .min()
            .unwrap_or(text.len());
        let cited_end = cited.iter().map(|range| range.end).max().unwrap_or(0);
        for lexeme in presentation_lexemes(&turn.text) {
            let reviewed_index = reviewed.len();
            if let Some(candidates) = by_spelling
                .get(lexeme.normalized.as_str())
                .filter(|_| !cited.is_empty())
            {
                let first =
                    candidates.partition_point(|&index| original[index].range.start < cited_start);
                let last =
                    candidates.partition_point(|&index| original[index].range.start < cited_end);
                for &index in &candidates[first..last] {
                    if cited.iter().any(|range| {
                        range.start <= original[index].range.start
                            && original[index].range.end <= range.end
                    }) {
                        pairs.push((reviewed_index, index, 0, 0));
                    }
                }
            }
            reviewed.push((turn_index, lexeme.range));
        }
    }
    let forced = forced_presentation_pairs(&mut pairs, original.len());
    let mut matches: Vec<Vec<DecoderLexicalMatch>> = (0..turns.len()).map(|_| Vec::new()).collect();
    let mut matched_reviewed = vec![false; reviewed.len()];
    let mut token_owners = vec![None; tokens.len()];
    let mut shared_tokens = vec![false; tokens.len()];
    for (reviewed_index, source_index) in forced {
        let (turn_index, reviewed_range) = &reviewed[reviewed_index];
        let lexeme = &original[source_index];
        let first = tokens.partition_point(|token| {
            token["text_byte_range"][1].as_u64().unwrap() <= lexeme.range.start as u64
        });
        let last = first
            + tokens[first..].partition_point(|token| {
                token["text_byte_range"][0].as_u64().unwrap() < lexeme.range.end as u64
            });
        let emission_token_indices: Vec<_> = (first..last).collect();
        for &index in &emission_token_indices {
            if token_owners[index].is_some_and(|owner| owner != *turn_index) {
                shared_tokens[index] = true;
            }
            token_owners[index] = Some(*turn_index);
        }
        matched_reviewed[reviewed_index] = true;
        matches[*turn_index].push(DecoderLexicalMatch {
            source_unit: crate::speaker_attribution::UnitRef {
                source: source.clone(),
                unit_index: lexeme.unit_index,
                token_byte_range: lexeme.range.clone(),
            },
            reviewed_byte_range: reviewed_range.clone(),
            emission_token_indices,
        });
    }
    let mut unmatched: Vec<Vec<_>> = (0..turns.len()).map(|_| Vec::new()).collect();
    for (index, (turn_index, range)) in reviewed.into_iter().enumerate() {
        if !matched_reviewed[index] {
            unmatched[turn_index].push(range);
        }
    }
    for (turn_index, turn) in turns.iter_mut().enumerate() {
        let lexical_matches = std::mem::take(&mut matches[turn_index]);
        // A subword token spanning different reviewed turns cannot locate their split.
        let mut located = lexical_matches.iter().filter(|matched| {
            !matched.emission_token_indices.is_empty()
                && matched
                    .emission_token_indices
                    .iter()
                    .all(|&index| !shared_tokens[index])
        });
        let first_match = located.next();
        let last_match = located.next_back().or(first_match);
        let first = first_match
            .and_then(|matched| matched.emission_token_indices.first())
            .map(|&index| tokens[index]["emission_seconds"].as_f64().unwrap());
        let last = last_match
            .and_then(|matched| matched.emission_token_indices.last())
            .map(|&index| tokens[index]["emission_seconds"].as_f64().unwrap());
        let enclosing = |point: Option<f64>| -> Vec<usize> {
            native
                .turns
                .iter()
                .enumerate()
                .filter_map(|(index, interval)| {
                    point
                        .filter(|&point| interval.start <= point && point <= interval.end)
                        .map(|_| index)
                })
                .collect()
        };
        let native_start_turn_indices = enclosing(first);
        let native_end_turn_indices = enclosing(last);
        let start = (!native_start_turn_indices.is_empty())
            .then(|| {
                native_start_turn_indices
                    .iter()
                    .chain(&native_end_turn_indices)
                    .map(|&index| native.turns[index].start)
                    .reduce(f64::min)
            })
            .flatten();
        let end = (!native_end_turn_indices.is_empty())
            .then(|| {
                native_start_turn_indices
                    .iter()
                    .chain(&native_end_turn_indices)
                    .map(|&index| native.turns[index].end)
                    .reduce(f64::max)
            })
            .flatten();
        if let Some(matched) = first_match {
            turn.start_hint = start.or(first).map(|seconds| PresentationStartHint {
                seconds,
                provenance: if start.is_some() {
                    "decoder_emission_native_speech_start"
                } else {
                    "observed_tdt_emission_anchor_not_word_onset"
                },
                source_unit: matched.source_unit.clone(),
            });
        }
        if let Some((start, end)) = start.zip(end).filter(|(start, end)| start < end) {
            turn.timing = Some(crate::speaker_attribution::PresentationTime {
                start,
                end,
                provenance: "decoder_emission_native_speech_envelope".into(),
                start_is_scope_boundary: false,
                end_is_scope_boundary: false,
            });
        }
        turn.decoder_timing_evidence = Some(DecoderTurnEvidence {
            provenance: "citation_constrained_all_optimal_lexical_source_association",
            matched_lexical_spans: lexical_matches,
            unmatched_reviewed_lexical_ranges: std::mem::take(&mut unmatched[turn_index]),
            native_start_turn_indices,
            native_end_turn_indices,
            word_boundaries_verified: false,
            speaker_identity_verified: false,
        });
    }
    Ok(Some(identity))
}

#[allow(clippy::too_many_arguments)]
fn run_unaligned_conversation_workflow(
    job: &mut workflow::Project,
    config: &Config,
    output: &Path,
    hypothesis: &(String, Hypothesis),
    diarization: &Diarization,
    duration: f64,
    input_hash: &str,
    target: Option<&workflow::Step>,
) -> Result<Outcome> {
    let execution = job.execution();
    let recording_language = job.status.recording_language;
    let source = crate::speaker_attribution::SourceRef {
        source_id: hypothesis.0.clone(),
        chunk_index: 0,
    };
    let (mapping, sources) = unaligned_conversation_sources(&source, &hypothesis.1);
    let ids: Vec<_> = (0..sources.len()).collect();
    execution.set_units("review", &ids, "reviewed text parts")?;
    // Native activity labels supply a vocabulary, not ownership of any ASR bytes.
    let speaker_inventory: Vec<_> = diarization
        .turns
        .iter()
        .chain(&diarization.exclusive_turns)
        .map(|turn| turn.speaker.as_str())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(str::to_owned)
        .collect();
    let directory = output.join("reviews");
    fs::create_dir_all(&directory)?;
    if !job.ready("review") {
        if job.manual_review_required()? {
            job.warning(
                "review",
                true,
                "processing layout changed; paid review requires an explicit `project rerun <project> --step review`",
            )?;
            block_required_descendants(
                job,
                "review",
                false,
                "manual review authorization required after layout change",
            )?;
            return checkpoint_with_checks(job, config, output, "review", Outcome::PendingReview);
        }
        job.begin("review")?;
        if !config.llm.enabled && !directory.join("conversation-transport.json").is_file() {
            job.warning(
                "review",
                true,
                "LLM review requires configuration; original ASR text is saved",
            )?;
            block_required_descendants(job, "review", false, "review requires configuration")?;
            return checkpoint_with_checks(job, config, output, "review", Outcome::PendingReview);
        }
    }
    let rules = if job.ready("review") {
        None
    } else {
        config
            .review_rules
            .as_ref()
            .map(fs::read_to_string)
            .transpose()?
    };
    ensure!(
        rules.as_ref().is_none_or(|text| text.len() <= 65536),
        "review rules exceed 64 KiB"
    );
    let review = match run_conversation_review(
        job,
        config,
        &directory,
        &sources,
        &mapping,
        &speaker_inventory,
        rules.as_deref(),
        recording_language,
    ) {
        Ok(review) => review,
        Err(error) if error.is::<process::TaskCancelled>() => {
            return required_stage_outcome(job, "review", "conversation review was cancelled");
        }
        Err(error) => {
            job.warning(
                "review",
                true,
                &format!("{error:#}; saved local results retained"),
            )?;
            block_required_descendants(job, "review", false, "conversation review pending")?;
            return checkpoint_with_checks(job, config, output, "review", Outcome::PendingReview);
        }
    };
    if !job.ready("review") {
        job.finish("review")?;
    }
    if target == Some(&workflow::Step::Review) {
        return checkpoint_with_checks(job, config, output, "review", Outcome::StageComplete);
    }
    if job.ready("export") {
        return checkpoint_with_checks(job, config, output, "export", Outcome::Complete);
    }
    let task = task_context(&execution, "export", None);
    task.check_cancelled()?;
    job.begin("export")?;
    let exports = job.status.export_paths(output)?;
    fs::create_dir_all(exports.json.parent().context("export has no parent")?)?;
    let artifact = Path::new(&source.source_id).join("00000.json");
    let hints = vec![None; mapping.len()];
    let mut turns = project_conversation_turns(&review, &mapping, &[], &hints);
    let decoder_emissions = project_decoder_conversation_timing(
        output,
        config,
        &source,
        &hypothesis.1.text,
        &mapping,
        diarization,
        &mut turns,
    )?;
    let evidence = ExportEvidence {
        source_sha256: input_hash,
        duration,
        quality_status: "text_reviewed_audio_not_verified",
        recording_language,
        alignment_language_policy: "no_alignment_decoder_emissions_are_not_word_bounds",
        limitations: vec![
            "No acoustic word alignment was performed; decoder emissions are observed anchors, not word starts or ends.",
            "Source byte ranges partition the original ASR text; they are textual boundaries, not speaker turns.",
            "Native speaker labels are an advisory inventory, not evidence that any label owns a text part.",
            "Dialogue turns and speaker assignments are LLM hypotheses; source links may be shared by multiple turns.",
            "ASR corrections and reviewed text have no word timing; audio accuracy and voice identity are not certified.",
            "TXT ~ marks approximate Native speech envelopes enclosing located decoder emissions, or an emission-only start hint when a speech boundary is unavailable.",
            "Lexical source association is constrained by citations and review order; ambiguous repetitions and edited words have no invented emission anchors.",
            "Emission latency, pauses and overlapping Native intervals leave timing uncertain; envelopes do not certify reviewed utterance boundaries or voice identity.",
        ],
        alignment_sha256: None,
        utterances_sha256: None,
        decoder_emissions,
        sources: vec![SourceExportEvidence {
            source_ref: &source,
            sha256: hash_file(&output.join(&artifact))?,
            text_sha256: hex::encode(Sha256::digest(hypothesis.1.text.as_bytes())),
            artifact,
        }],
        scopes: &mapping,
    };
    let text = render_conversation_turns(&turns, &mapping)?;
    let document = ConversationExport {
        schema_version: 4,
        review_contract: crate::conversation_review::CONTRACT,
        evidence: &evidence,
        reviewed: &review,
        turns,
        diagnostics: crate::conversation_review::diagnostics(&review, &sources),
    };
    write_json_with_temporary(
        &exports.json,
        &export_partial_path(&exports.json)?,
        &document,
    )?;
    let partial = export_partial_path(&exports.txt)?;
    fs::write(&partial, &text)?;
    fs::rename(partial, &exports.txt)?;
    ensure!(
        fs::read_to_string(&exports.txt)? == text,
        "conversation TXT verification failed"
    );
    execution.units_done("export", &[0, 1])?;
    task.check_cancelled()?;
    job.finish("export")?;
    checkpoint_with_checks(job, config, output, "export", Outcome::Complete)
}

#[allow(clippy::too_many_arguments)]
fn run_utterance_workflow(
    job: &mut workflow::Project,
    config: &Config,
    settings: &crate::config::Alignment,
    output: &Path,
    clips: &Path,
    chunks: &[Interval],
    hypotheses: &[Vec<(String, Hypothesis)>],
    diarization: &Diarization,
    duration: f64,
    input_hash: &str,
    target: Option<&workflow::Step>,
    manifest: &JobManifest,
) -> Result<Outcome> {
    use crate::speaker_attribution as attribution;
    let execution = job.execution();
    let recording_language = job.status.recording_language;
    let mixed = recording_language == Some(crate::config::RecordingLanguage::Mixed);
    let ids: Vec<_> = (0..chunks.len()).collect();
    // Whole-source alignment owns range IDs, not the single canonical ASR chunk.
    // Reassigning chunk IDs here would discard completed ranges on every resume.
    if mixed || !whole_file_processing(manifest) {
        execution.set_units("alignment", &ids, "checked windows")?;
    }
    execution.set_units("utterances", &ids, "assembled windows")?;
    let directory = output.join("alignments");
    fs::create_dir_all(&directory)?;
    let wavs: Vec<_> = ids
        .iter()
        .map(|i| {
            if whole_file_processing(manifest) {
                output.join("audio.wav")
            } else {
                clips.join(format!("{i:05}.wav"))
            }
        })
        .collect();
    let metadata: Vec<_> = hypotheses
        .iter()
        .enumerate()
        .map(|(i, group)| {
            output
                .join(&group[0].0)
                .join(format!("{i:05}.json.alignment.json"))
        })
        .collect();
    let manifests = hypotheses
        .iter()
        .enumerate()
        .map(|(i, group)| {
            if metadata[i].exists() && !mixed {
                tdt_model_manifest(config, &group[0].0).map(Some)
            } else {
                Ok(None)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let tdt: Vec<_> = hypotheses
        .iter()
        .enumerate()
        .map(|(i, group)| {
            manifests[i]
                .as_ref()
                .map(|manifest| crate::utterance_pipeline::TdtInput {
                    path: &metadata[i],
                    source_id: &group[0].0,
                    source_text: &group[0].1.text,
                    model_manifest: manifest,
                })
        })
        .collect();
    let inputs: Vec<_> = ids
        .iter()
        .map(|&i| crate::utterance_pipeline::ChunkInput {
            directory: &directory,
            chunk_index: i,
            wav: &wavs[i],
            global_offset: chunks[i].start,
            hypotheses: &hypotheses[i],
            tdt: tdt[i].as_ref(),
            recording_language,
        })
        .collect();
    let task = task_context(&execution, "alignment", None);
    if !job.ready("alignment") {
        job.begin("alignment")?;
    }
    let aligned = if mixed {
        execution.operation(
            "alignment",
            "Mixed recording: retaining text without a universal single-language alignment claim",
        )?;
        Ok(Vec::new())
    } else if whole_file_processing(manifest) {
        align_whole_source(
            settings,
            manifest,
            output,
            &directory,
            &hypotheses[0],
            tdt[0].as_ref(),
            recording_language,
            &execution,
            &task,
        )
    } else {
        let mut cached_ids = Vec::new();
        let aligned =
            crate::utterance_pipeline::align_chunks(settings, &inputs, Some(&task), |i, cached| {
                if cached {
                    if cached_ids.is_empty() {
                        execution.operation("alignment", "validating cached window")?;
                    }
                    cached_ids.push(i);
                    Ok(())
                } else {
                    if !cached_ids.is_empty() {
                        execution.cached_units_done("alignment", &cached_ids)?;
                        cached_ids.clear();
                    }
                    execution.operation("alignment", "saving checked window")?;
                    execution.unit_done("alignment", i)
                }
            });
        let cached_completion = if cached_ids.is_empty() {
            Ok(())
        } else {
            execution.cached_units_done("alignment", &cached_ids)
        };
        cached_completion.and(aligned)
    };
    let aligned = match aligned {
        Ok(aligned) => aligned,
        Err(error) if error.is::<process::TaskCancelled>() => {
            return required_stage_outcome(job, "alignment", "alignment was cancelled");
        }
        Err(error) => {
            job.warning("alignment", false, &format!("{error:#}"))?;
            block_required_descendants(job, "alignment", false, "alignment failed validation")?;
            return Err(error);
        }
    };
    let windows = if whole_file_processing(manifest) {
        vec![attribution::AcousticInterval {
            start: 0.0,
            end: audio::normalized_wav_duration(&wavs[0])?,
        }]
    } else if mixed {
        inputs
            .iter()
            .map(|input| {
                task.check_cancelled()?;
                let duration = audio::normalized_wav_duration(input.wav)?;
                execution.unit_done("alignment", input.chunk_index)?;
                Ok(attribution::AcousticInterval {
                    start: input.global_offset,
                    end: input.global_offset + duration,
                })
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        aligned.iter().map(|chunk| chunk.window).collect()
    };
    let sources: Vec<_> = hypotheses
        .iter()
        .enumerate()
        .map(|(i, group)| attribution::AsrSource {
            reference: attribution::SourceRef {
                source_id: group[0].0.clone(),
                chunk_index: i,
            },
            hypothesis: &group[0].1,
            window: windows[i],
        })
        .collect();
    let mut aligned = aligned;
    let units: Vec<_> = if mixed {
        crate::utterance_pipeline::retain_unaligned_sources(&sources)
    } else if whole_file_processing(manifest) {
        merge_whole_source_units(&sources[0], &mut aligned)?
    } else {
        aligned
            .iter_mut()
            .flat_map(|chunk| std::mem::take(&mut chunk.units))
            .collect()
    };
    let alignment_path = output.join("alignment.json");
    if !job.ready("alignment") {
        let output_windows = if mixed {
            windows.iter().enumerate().map(|(index, window)| Ok(serde_json::json!({
                "chunk_index": index, "window": window, "audio_sha256": hash_file(&wavs[index])?,
                "worker_language": null, "reason": "mixed_requires_per_unit_language_evidence",
            }))).collect::<Result<Vec<_>>>()?
        } else {
            aligned
                .iter()
                .enumerate()
                .map(|(i, chunk)| {
                    Ok(serde_json::json!({
                        "chunk_index": if whole_file_processing(manifest) { 0 } else { i }, "window": chunk.window,
                        "output_revision": chunk.identity.output_revision,
                        "audio_sha256": chunk.identity.audio_sha256,
                        "output_sha256": chunk.output_sha256,
                        "worker_language": crate::utterance_pipeline::projected_language(
                            hypotheses[if whole_file_processing(manifest) { 0 } else { i }][0].1.language.as_deref(), recording_language)?,
                    }))
                })
                .collect::<Result<Vec<_>>>()?
        };
        write_json(
            &alignment_path,
            &serde_json::json!({
                "schema_version": if whole_file_processing(manifest) { 3 } else { 1 }, "units": units,
                "windows": output_windows,
                "recording_language": recording_language,
                "language_policy": if mixed { "mixed_retained_without_single_language_alignment" }
                    else { "canonical_language_or_explicit_recording_choice" },
            }),
        )?;
        job.finish("alignment")?;
    }
    if target == Some(&workflow::Step::Alignment) {
        return checkpoint_with_checks(job, config, output, "alignment", Outcome::StageComplete);
    }
    let task = task_context(&execution, "utterances", None);
    task.check_cancelled()?;
    let provenance = attribution::Provenance {
        audio_id: input_hash.to_owned(),
        alignment_revision: hash_file(&alignment_path)?,
        activity_revision: hex::encode(Sha256::digest(serde_json::to_vec(diarization)?)),
    };
    let utterances_path = output.join("utterances.json");
    if !job.ready("utterances") {
        let assembly = attribution::assemble(
            &sources,
            &units,
            diarization,
            provenance.clone(),
            attribution::GroupingPolicy::default(),
        )?;
        job.begin("utterances")?;
        let persisted = assembly.persisted();
        persisted.validate_sources(&sources)?;
        let mut document = serde_json::to_value(&persisted)?;
        document["assembly_algorithm_version"] =
            serde_json::json!(crate::utterance_pipeline::CANONICAL_ASSEMBLY_CACHE_VERSION);
        write_json(&utterances_path, &document)?;
        for &i in &ids {
            execution.unit_done("utterances", i)?;
        }
        task.check_cancelled()?;
        job.finish("utterances")?;
    }
    if target == Some(&workflow::Step::Utterances) {
        return checkpoint_with_checks(job, config, output, "utterances", Outcome::StageComplete);
    }
    let turns = prepare_turn_review_scopes(&sources, &units, diarization, &provenance)?;
    let scope_texts: Vec<_> = turns.iter().map(|turn| turn.text.clone()).collect();
    let languages: Vec<_> = turns.iter().map(|turn| turn.language.clone()).collect();
    let scope_mapping: Vec<_> = turns.into_iter().map(|turn| turn.mapping).collect();
    let review_dir = output.join("reviews");
    let scope_ids: Vec<_> = (0..scope_mapping.len()).collect();
    let _ = persist_turn_review_flags(job, &execution, output, &scope_mapping)?;
    if target == Some(&workflow::Step::ReviewFlags) {
        return checkpoint_with_checks(job, config, output, "review-flags", Outcome::StageComplete);
    }
    fs::create_dir_all(&review_dir)?;
    if !job.ready("review") {
        if job.manual_review_required()? {
            job.warning(
                "review",
                true,
                "processing layout changed; paid review requires an explicit `project rerun <project> --step review`",
            )?;
            block_required_descendants(
                job,
                "review",
                false,
                "manual review authorization required after layout change",
            )?;
            return checkpoint_with_checks(job, config, output, "review", Outcome::PendingReview);
        }
        job.begin("review")?;
        if !config.llm.enabled && !review_dir.join("conversation-transport.json").is_file() {
            job.warning(
                "review",
                true,
                "LLM review requires configuration; local utterances are saved",
            )?;
            block_required_descendants(job, "review", false, "review requires configuration")?;
            return checkpoint_with_checks(job, config, output, "review", Outcome::PendingReview);
        }
    }
    let rules = if job.ready("review") {
        None
    } else {
        config
            .review_rules
            .as_ref()
            .map(fs::read_to_string)
            .transpose()?
    };
    ensure!(
        rules.as_ref().is_none_or(|text| text.len() <= 65536),
        "review rules exceed 64 KiB"
    );
    let persisted: attribution::PersistedAttribution = read_json(&utterances_path)?;
    persisted.validate_sources(&sources)?;
    let start_hints = presentation_start_hints(&scope_mapping, &sources, &inputs)?;
    let legacy_review = has_legacy_turn_reviews(&review_dir)?;
    let conversation_sources = if legacy_review {
        Vec::new()
    } else {
        conversation_sources(
            &scope_mapping,
            &scope_texts,
            &languages,
            &persisted.units,
            &start_hints,
        )
    };
    let mut conversation_reviewed = None;
    let context = if legacy_review {
        hex::encode(Sha256::digest(serde_json::to_vec(&serde_json::json!([
            TURN_REVIEW_CACHE_VERSION,
            config.llm,
            rules,
            scope_mapping,
            recording_language,
            TURN_REVIEW_CACHE_INSTRUCTION
        ]))?))
    } else {
        String::new()
    };
    let mut reviewed = Decisions {
        segments: Vec::new(),
    };
    let review_result = (|| -> Result<()> {
        if !legacy_review {
            conversation_reviewed = Some(run_conversation_review(
                job,
                config,
                &review_dir,
                &conversation_sources,
                &scope_mapping,
                &[],
                rules.as_deref(),
                recording_language,
            )?);
            return Ok(());
        }
        let checkpoint_path = review_dir.join("turn-transport.json");
        let mut checkpoint = if checkpoint_path.exists() {
            let saved: TurnReviewCheckpoint = read_json(&checkpoint_path)?;
            ensure!(
                saved.transport_version == 1,
                "unsupported turn transport checkpoint"
            );
            ensure!(
                job.ready("review") || saved.context == context,
                "review context changed; explicit review rerun required"
            );
            saved
        } else {
            TurnReviewCheckpoint {
                transport_version: 1,
                context: context.clone(),
                next_request: 0,
                accepted: Decisions {
                    segments: Vec::new(),
                },
                pending: None,
            }
        };
        validate_scoped_subset(&checkpoint.accepted, &scope_texts, &scope_ids)?;
        validate_speaker_corrections(&checkpoint.accepted, &scope_mapping)?;
        import_legacy_turn_reviews(&review_dir, &scope_texts, &mut checkpoint.accepted)?;
        recover_last_turn_response(&review_dir, &mut checkpoint, &scope_texts, &scope_mapping)?;
        if let Some(pending) = checkpoint.pending.take() {
            ensure!(
                pending.indices.windows(2).all(|pair| pair[0] < pair[1])
                    && pending
                        .indices
                        .iter()
                        .all(|index| scope_ids.contains(index)),
                "invalid pending protected indices"
            );
            if let Some(path) = recover_pending_turn_response(&review_dir, &pending)? {
                let validation = accept_turn_response(
                    &path,
                    &pending.indices,
                    &scope_texts,
                    &mut checkpoint.accepted,
                    &scope_mapping,
                );
                write_json(&checkpoint_path, &checkpoint)?;
                validation?;
            }
        }
        if !job.ready("review") {
            write_json(&checkpoint_path, &checkpoint)?;
        }
        execution.cached_units_done(
            "review",
            &checkpoint
                .accepted
                .segments
                .iter()
                .map(|entry| entry.index)
                .collect::<Vec<_>>(),
        )?;
        let done: BTreeSet<_> = checkpoint
            .accepted
            .segments
            .iter()
            .map(|e| e.index)
            .collect();
        let missing: Vec<_> = scope_ids
            .iter()
            .copied()
            .filter(|i| !done.contains(i))
            .collect();
        let batches = turn_review_batches(
            &scope_mapping,
            &scope_texts,
            &languages,
            &missing,
            rules.as_deref(),
            recording_language,
        )?;
        let requests: Vec<_> = batches
            .into_iter()
            .enumerate()
            .map(|(offset, indices)| {
                let id = format!("turn-v1-{:05}", checkpoint.next_request + offset);
                let prompt = turn_review_prompt(
                    &scope_mapping,
                    &scope_texts,
                    &languages,
                    indices.iter().copied(),
                    rules.as_deref(),
                    recording_language,
                );
                (id, indices, prompt)
            })
            .collect();
        for (_, indices, prompt) in &requests {
            validate_turn_batch_budget(prompt, indices, &scope_texts)?;
        }
        if !requests.is_empty() {
            ensure!(
                !job.ready("review"),
                "completed review has missing validated scopes"
            );
            execution.plan_review_requests(
                requests
                    .iter()
                    .map(
                        |(id, indices, prompt)| crate::execution::ReviewRequestPlan {
                            id: id.clone(),
                            fragments: indices.clone(),
                            input_bytes: prompt.len(),
                        },
                    )
                    .collect(),
                context.clone(),
            )?;
            let readiness = crate::llm::cached_readiness(&config.llm)
                .unwrap_or_else(|| crate::llm::readiness(&config.llm));
            ensure!(
                matches!(
                    readiness,
                    crate::llm::Readiness::Ready | crate::llm::Readiness::Unverified
                ),
                "LLM access is pending: {}",
                readiness.help(config.llm.provider)
            );
        }
        for (id, indices, prompt) in requests {
            let task = task_context(&execution, "review", None);
            task.check_cancelled()?;
            let partial = review_dir.join(format!("{id}.partial.json"));
            checkpoint.next_request += 1;
            checkpoint.pending = Some(TurnReviewPending {
                id: id.clone(),
                indices: indices.clone(),
            });
            write_json(&checkpoint_path, &checkpoint)?;
            llm_observed(
                config,
                &prompt,
                &partial,
                &review_dir.join(format!("{id}.stderr")),
                Some(&task),
                Some((&execution, &id)),
            )?;
            let validation = accept_turn_response(
                &partial,
                &indices,
                &scope_texts,
                &mut checkpoint.accepted,
                &scope_mapping,
            );
            checkpoint.pending = None;
            write_json(&checkpoint_path, &checkpoint)?;
            execution.units_done(
                "review",
                &checkpoint
                    .accepted
                    .segments
                    .iter()
                    .filter(|e| indices.contains(&e.index))
                    .map(|e| e.index)
                    .collect::<Vec<_>>(),
            )?;
            if validation.is_err() {
                execution.invalidate_review_request(&id)?;
            }
            validation?;
        }
        checkpoint
            .accepted
            .segments
            .sort_by_key(|entry| entry.index);
        validate_scoped_decisions(&checkpoint.accepted, &scope_texts, 0, scope_ids.len())?;
        reviewed = checkpoint.accepted;
        Ok(())
    })();
    if let Err(error) = review_result {
        if error.is::<process::TaskCancelled>() {
            return required_stage_outcome(job, "review", "scope review was cancelled");
        }
        job.warning(
            "review",
            true,
            &format!("{error:#}; saved local results retained"),
        )?;
        block_required_descendants(job, "review", false, "scope review validation pending")?;
        return checkpoint_with_checks(job, config, output, "review", Outcome::PendingReview);
    }
    if !job.ready("review") {
        job.finish("review")?;
    }
    if target == Some(&workflow::Step::Review) {
        return checkpoint_with_checks(job, config, output, "review", Outcome::StageComplete);
    }
    if job.ready("export") {
        return checkpoint_with_checks(job, config, output, "export", Outcome::Complete);
    }
    let task = task_context(&execution, "export", None);
    task.check_cancelled()?;
    job.begin("export")?;
    let exports = job.status.export_paths(output)?;
    fs::create_dir_all(exports.json.parent().context("export has no parent")?)?;
    let evidence = ExportEvidence {
        source_sha256: input_hash,
        duration,
        quality_status: "text_reviewed_audio_not_verified",
        recording_language,
        alignment_language_policy: if mixed { "mixed_retained_without_single_language_alignment" }
            else { "canonical_language_or_explicit_recording_choice" },
        limitations: vec![
            "Acoustic support and native actor assignments do not certify lexical presence or word bounds.",
            "LLM edits are linked to original source units; edited text has no word timing.",
            "Unresolved source text and uncertain overlap-window repetitions are retained.",
            "Presentation speaker corrections and grammatical attachments are inference, not acoustic attribution; scope/source ownership remains unchanged.",
            "Presentation times are envelopes of justified source evidence, not edited word boundaries; untimed fragments remain untimed.",
            "TXT ~ marks approximate evidence or emission-anchor timing, never certified utterance or edited-word boundaries; token emissions supply start hints only.",
        ].into_iter().chain(mixed.then_some(
            "Mixed recording: no universal single-language alignment was performed; per-unit language evidence is unavailable, so source text remains unresolved."
        )).collect(),
        alignment_sha256: Some(hash_file(&alignment_path)?),
        utterances_sha256: Some(hash_file(&utterances_path)?),
        decoder_emissions: None,
        sources: sources
            .iter()
            .map(|source| {
                let relative = Path::new(&source.reference.source_id)
                    .join(format!("{:05}.json", source.reference.chunk_index));
                Ok(SourceExportEvidence {
                    source_ref: &source.reference,
                    sha256: hash_file(&output.join(&relative))?,
                    text_sha256: hex::encode(Sha256::digest(source.hypothesis.text.as_bytes())),
                    artifact: relative,
                })
            })
            .collect::<Result<Vec<_>>>()?,
        scopes: &scope_mapping,
    };
    let json_partial = export_partial_path(&exports.json)?;
    let text = if let Some(review) = &conversation_reviewed {
        let turns =
            project_conversation_turns(review, &scope_mapping, &persisted.units, &start_hints);
        let text = render_conversation_turns(&turns, &scope_mapping)?;
        let document = ConversationExport {
            schema_version: 4,
            review_contract: crate::conversation_review::CONTRACT,
            evidence: &evidence,
            reviewed: review,
            turns,
            diagnostics: crate::conversation_review::diagnostics(review, &conversation_sources),
        };
        write_json_with_temporary(&exports.json, &json_partial, &document)?;
        text
    } else {
        let utterances = project_turn_utterances(
            &scope_mapping,
            &reviewed,
            &persisted.units,
            diarization,
            &start_hints,
        )?;
        let text = render_turn_utterances(&utterances, &reviewed)?;
        let document = LegacyUtteranceExport {
            schema_version: 3,
            review_contract: "legacy-protected-scopes",
            evidence: &evidence,
            utterances,
            reviewed: &reviewed,
            issues: legacy_uncertainty_issues(&reviewed),
        };
        write_json_with_temporary(&exports.json, &json_partial, &document)?;
        text
    };
    let partial = export_partial_path(&exports.txt)?;
    fs::write(&partial, &text)?;
    fs::rename(partial, &exports.txt)?;
    ensure!(
        fs::read_to_string(&exports.txt)? == text,
        "utterance TXT verification failed"
    );
    execution.unit_done("export", 0)?;
    execution.unit_done("export", 1)?;
    task.check_cancelled()?;
    job.finish("export")?;
    checkpoint_with_checks(job, config, output, "export", Outcome::Complete)
}

// Token emissions are observed decoder anchors, not word onsets and never word ends.
fn presentation_start_hints(
    scopes: &[ScopedReviewMapping],
    sources: &[crate::speaker_attribution::AsrSource<'_>],
    inputs: &[crate::utterance_pipeline::ChunkInput<'_>],
) -> Result<Vec<Option<PresentationStartHint>>> {
    ensure!(
        sources.len() == inputs.len(),
        "presentation emission input count mismatch"
    );
    let mut source_indices = BTreeMap::new();
    let mut emissions = Vec::with_capacity(sources.len());
    for (source, input) in sources.iter().zip(inputs) {
        source_indices.insert(&source.reference, source);
        let mut indexed = BTreeMap::new();
        if let Some(tdt) = &input.tdt {
            ensure!(
                tdt.source_id == source.reference.source_id
                    && tdt.source_text == source.hypothesis.text,
                "presentation emission source identity mismatch"
            );
            let metadata: serde_json::Value = read_json(tdt.path)?;
            let duration = audio::normalized_wav_duration(input.wav)?;
            let ranges = crate::utterance_pipeline::anchor_partition(
                &source.hypothesis.text,
                &metadata,
                &hash_file(input.wav)?,
                duration,
                &[],
            )?;
            if metadata["token_text_mapping"]["status"] == "exact" {
                let tokens = metadata["tokens"]
                    .as_array()
                    .context("validated TDT tokens missing")?;
                let mut token_index = 0;
                for (unit_index, (range, _)) in ranges.iter().enumerate() {
                    while token_index < tokens.len()
                        && tokens[token_index]["text_byte_range"][1]
                            .as_u64()
                            .is_some_and(|end| end <= range.start as u64)
                    {
                        token_index += 1;
                    }
                    if let Some(token) = tokens.get(token_index)
                        && token["text_byte_range"][0]
                            .as_u64()
                            .is_some_and(|start| start < range.end as u64)
                    {
                        let seconds = token["emission_seconds"]
                            .as_f64()
                            .context("validated TDT emission missing")?
                            + source.window.start;
                        indexed.insert((unit_index, range.start, range.end), seconds);
                    }
                }
            }
        }
        emissions.push((&source.reference, indexed));
    }
    let emissions: BTreeMap<_, _> = emissions.into_iter().collect();
    // Classification is from canonical source bytes, never from the reviewed replacement.
    Ok(scopes
        .iter()
        .map(|scope| {
            let first = scope.source_units.iter().find(|reference| {
                source_indices
                    .get(&reference.source)
                    .and_then(|source| {
                        source
                            .hypothesis
                            .text
                            .get(reference.token_byte_range.clone())
                    })
                    .is_none_or(|text| text.chars().any(char::is_alphanumeric))
            })?;
            let seconds = emissions.get(&first.source)?.get(&(
                first.unit_index,
                first.token_byte_range.start,
                first.token_byte_range.end,
            ))?;
            Some(PresentationStartHint {
                seconds: *seconds,
                provenance: "observed_tdt_emission_anchor_not_word_onset",
                source_unit: first.clone(),
            })
        })
        .collect())
}

// Presentation only: fixed review indices and all original acoustic assignments stay untouched.
const PRESENTATION_MAX_PAUSE_SECONDS: f64 = 1.0;
const PRESENTATION_MAX_FRAGMENT_WORDS: usize = 12;

fn ends_sentence(text: &str) -> bool {
    text.trim_end()
        .trim_end_matches(['"', '\'', '»', '”', ')', ']'])
        .ends_with(['.', '?', '!', '…'])
}

fn source_contiguous(left: &ScopedReviewMapping, right: &ScopedReviewMapping) -> bool {
    left.source_units
        .last()
        .zip(right.source_units.first())
        .is_some_and(|(a, b)| {
            a.source.source_id == b.source.source_id
                && ((a.source == b.source
                    && a.unit_index.checked_add(1) == Some(b.unit_index)
                    && a.token_byte_range.end <= b.token_byte_range.start)
                    || a.source.chunk_index.checked_add(1) == Some(b.source.chunk_index))
        })
}

// A coactive boundary is not an exclusive competing turn. This index is presentation-only;
// it neither upgrades acoustic attribution nor changes explicit overlap scope ownership.
struct PresentationActivity<'a> {
    turns: &'a [Turn],
    by_speaker: BTreeMap<&'a str, Vec<(f64, f64)>>,
}

impl<'a> PresentationActivity<'a> {
    fn new(diarization: &'a Diarization) -> Self {
        let mut by_speaker: BTreeMap<&str, Vec<(f64, f64)>> = BTreeMap::new();
        for turn in &diarization.turns {
            by_speaker
                .entry(&turn.speaker)
                .or_default()
                .push((turn.start, turn.end));
        }
        for intervals in by_speaker.values_mut() {
            intervals.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
            let mut written = 0;
            for read in 0..intervals.len() {
                let interval = intervals[read];
                if written > 0 && intervals[written - 1].1 >= interval.0 {
                    intervals[written - 1].1 = intervals[written - 1].1.max(interval.1);
                } else {
                    intervals[written] = interval;
                    written += 1;
                }
            }
            intervals.truncate(written);
        }
        Self {
            turns: &diarization.turns,
            by_speaker,
        }
    }

    fn covers(&self, speaker: &str, start: f64, end: f64) -> bool {
        let Some(intervals) = self.by_speaker.get(speaker) else {
            return false;
        };
        let index = intervals.partition_point(|interval| interval.1 <= start);
        intervals
            .get(index)
            .is_some_and(|interval| interval.0 <= start && interval.1 >= end)
    }

    fn competing_activity(&self, speaker: &str, start: f64, end: f64) -> bool {
        self.turns
            .iter()
            .any(|turn| turn.speaker != speaker && turn.start < end && turn.end > start)
    }

    fn compatible(&self, speaker: &str, start: f64, end: f64) -> bool {
        !self.turns.iter().any(|turn| {
            turn.speaker != speaker
                && turn.start < end
                && turn.end > start
                && !self.covers(speaker, start.max(turn.start), end.min(turn.end))
        })
    }
}

fn presentation_continuity(
    scopes: &[ScopedReviewMapping],
    presentation: &[ScopePresentation],
    start: usize,
    end: usize,
    speaker: &str,
    activity: &PresentationActivity<'_>,
) -> bool {
    if !(start..end).all(|i| source_contiguous(&scopes[i], &scopes[i + 1])) {
        return false;
    }
    for i in start..end {
        if scopes[i]
            .source_units
            .last()
            .zip(scopes[i + 1].source_units.first())
            .is_some_and(|(a, b)| a.source != b.source)
            && !(presentation[i].timing.is_some() && presentation[i + 1].timing.is_some())
            && !(scopes[i].activity_island_id.is_some()
                && scopes[i].activity_island_id == scopes[i + 1].activity_island_id)
        {
            return false;
        }
    }
    let mut evidence_islands = scopes[start..=end]
        .iter()
        .filter(|scope| !scope.speakers.is_empty());
    let first_island = evidence_islands
        .next()
        .and_then(|scope| scope.activity_island_id.as_deref());
    let mut shared_island_count = 1;
    let shared_island = first_island.is_some()
        && evidence_islands.all(|scope| {
            shared_island_count += 1;
            scope.activity_island_id.as_deref() == first_island
        })
        && shared_island_count > 1;
    let mut bounds: Option<(f64, f64)> = None;
    for scope in &presentation[start..=end] {
        if let Some(time) = &scope.timing {
            if scope.provenance == "unresolved"
                && activity.competing_activity(speaker, time.start, time.end)
                && !activity.covers(speaker, time.start, time.end)
            {
                return false;
            }
            if let Some((_, previous_end)) = bounds
                && time.start > previous_end + PRESENTATION_MAX_PAUSE_SECONDS
                && !shared_island
            {
                return false;
            }
            bounds = Some(bounds.map_or((time.start, time.end), |(a, b)| {
                (a.min(time.start), b.max(time.end))
            }));
        }
    }
    bounds.is_none_or(|(start, end)| activity.compatible(speaker, start, end))
}

fn merge_presentation_time(
    left: &mut Option<crate::speaker_attribution::PresentationTime>,
    right: &Option<crate::speaker_attribution::PresentationTime>,
) {
    match (left.as_mut(), right) {
        (Some(a), Some(b)) => {
            a.start_is_scope_boundary &= a.start <= b.start;
            let end_is_scope_boundary = b.end_is_scope_boundary && b.end >= a.end;
            a.start = a.start.min(b.start);
            a.end = a.end.max(b.end);
            a.end_is_scope_boundary = end_is_scope_boundary;
            if a.provenance != b.provenance {
                a.provenance = "mixed_verified_word_and_speech_support_envelope".into();
            }
        }
        (Some(a), None) => a.end_is_scope_boundary = false,
        (None, Some(b)) => {
            let mut time = b.clone();
            time.start_is_scope_boundary = false;
            *left = Some(time);
        }
        (None, None) => {}
    }
}

struct AmbiguousPhrase {
    start: usize,
    end: usize,
    speaker_candidates: Vec<String>,
}

// Keep grammatical text together without inventing ownership when the safe attachment
// checks fail. Source-linked scope attribution is retained verbatim inside each phrase.
fn bounded_ambiguous_phrases(
    scopes: &[ScopedReviewMapping],
    decisions: &[&Decision],
    presentation: &[ScopePresentation],
    activity: &PresentationActivity<'_>,
) -> Vec<AmbiguousPhrase> {
    const MAX_SCOPES: usize = 12;
    const MAX_WORDS: usize = 48;
    let mut phrases = Vec::new();
    let mut start = 0;
    while start < scopes.len() {
        let mut end = start;
        let mut phase: Option<&[String]> = None;
        let mut words = 0;
        let mut unresolved_words = 0;
        let mut has_unresolved = false;
        let mut last_evidence: Option<(usize, f64)> = None;
        let mut bounds: Option<(f64, f64)> = None;
        while end < scopes.len() {
            let current = &presentation[end];
            let next_words = decisions[end].text.split_whitespace().count();
            if end > start {
                if ends_sentence(&decisions[end - 1].text)
                    || !source_contiguous(&scopes[end - 1], &scopes[end])
                    || end - start == MAX_SCOPES
                    || words + next_words > MAX_WORDS
                {
                    break;
                }
                if !current.speakers.is_empty()
                    && phase.is_some_and(|speakers| speakers != current.speakers.as_slice())
                {
                    break;
                }
                if let Some(time) = &current.timing
                    && let Some((previous, previous_end)) = last_evidence
                    && time.start > previous_end + PRESENTATION_MAX_PAUSE_SECONDS
                    && !(scopes[previous].activity_island_id.is_some()
                        && scopes[previous].activity_island_id == scopes[end].activity_island_id)
                {
                    break;
                }
            }
            if !current.speakers.is_empty() {
                phase = Some(&current.speakers);
            }
            words += next_words;
            if current.speakers.is_empty() {
                has_unresolved = true;
                unresolved_words += next_words;
            }
            if let Some(time) = &current.timing {
                last_evidence = Some((end, time.end));
                bounds = Some(bounds.map_or((time.start, time.end), |(a, b)| {
                    (a.min(time.start), b.max(time.end))
                }));
            }
            end += 1;
        }
        if end - start > 1 && has_unresolved && unresolved_words <= PRESENTATION_MAX_FRAGMENT_WORDS
        {
            let mut candidates: BTreeSet<&str> = presentation[start..end]
                .iter()
                .flat_map(|scope| scope.speakers.iter().map(String::as_str))
                .collect();
            if let Some((start_time, end_time)) = bounds {
                candidates.extend(
                    activity
                        .turns
                        .iter()
                        .filter(|turn| turn.start < end_time && turn.end > start_time)
                        .map(|turn| turn.speaker.as_str()),
                );
            }
            // Neighbouring actor phases remain separate, but are explicit candidates for
            // an unlocated grammatical fragment at their shared source boundary.
            if end < scopes.len()
                && !ends_sentence(&decisions[end - 1].text)
                && source_contiguous(&scopes[end - 1], &scopes[end])
            {
                candidates.extend(presentation[end].speakers.iter().map(String::as_str));
            }
            phrases.push(AmbiguousPhrase {
                start,
                end: end - 1,
                speaker_candidates: candidates.into_iter().map(str::to_owned).collect(),
            });
        }
        start = end;
    }
    phrases
}

fn project_turn_utterances(
    scopes: &[ScopedReviewMapping],
    reviewed: &Decisions,
    units: &[crate::speaker_attribution::AttributedUnit],
    diarization: &Diarization,
    start_hints: &[Option<PresentationStartHint>],
) -> Result<Vec<ScopedUtterance>> {
    validate_speaker_corrections(reviewed, scopes)?;
    let mut decisions = vec![None; scopes.len()];
    for decision in &reviewed.segments {
        ensure!(
            decision.index < decisions.len() && decisions[decision.index].is_none(),
            "missing, duplicate or unknown reviewed scope in presentation"
        );
        decisions[decision.index] = Some(decision);
    }
    ensure!(
        decisions.iter().all(Option::is_some),
        "missing reviewed scope in presentation"
    );
    let decisions: Vec<_> = decisions.into_iter().flatten().collect();
    let timing_index = crate::speaker_attribution::PresentationTimeIndex::new(units);
    let activity = PresentationActivity::new(diarization);
    let mut presentation: Vec<_> = scopes
        .iter()
        .enumerate()
        .map(|(index, scope)| {
            let correction = decisions[index]
                .speaker_correction
                .as_ref()
                .filter(|correction| scope.speakers.as_slice() != [correction.speaker.as_str()]);
            ScopePresentation {
                index: scope.index,
                speakers: correction
                    .map_or_else(|| scope.speakers.clone(), |c| vec![c.speaker.clone()]),
                provenance: if correction.is_some() {
                    "llm_contextual_speaker_correction"
                } else if scope.speakers.is_empty() {
                    "unresolved"
                } else {
                    "acoustic_scope"
                },
                anchor_scope_indices: Vec::new(),
                reason: correction.map(|c| c.reason.clone()),
                timing: crate::speaker_attribution::presentation_scope_time(
                    &scope.source_units,
                    &timing_index,
                ),
                start_hint: start_hints.get(index).cloned().flatten(),
            }
        })
        .collect();
    let mut start = 0;
    while start < scopes.len() {
        if !presentation[start].speakers.is_empty() {
            start += 1;
            continue;
        }
        let mut end = start;
        while end + 1 < scopes.len()
            && presentation[end + 1].speakers.is_empty()
            && !ends_sentence(&decisions[end].text)
            && source_contiguous(&scopes[end], &scopes[end + 1])
        {
            end += 1;
        }
        let short_fragment = end - start < 3
            && decisions[start..=end]
                .iter()
                .map(|d| d.text.split_whitespace().count())
                .sum::<usize>()
                <= PRESENTATION_MAX_FRAGMENT_WORDS;
        if short_fragment {
            let left = start.checked_sub(1).filter(|&i| {
                !ends_sentence(&decisions[i].text)
                    && presentation[i].speakers.len() == 1
                    && presentation[i].provenance == "acoustic_scope"
                    && presentation_continuity(
                        scopes,
                        &presentation,
                        i,
                        end,
                        &presentation[i].speakers[0],
                        &activity,
                    )
            });
            let right = (end + 1 < scopes.len()).then_some(end + 1).filter(|&i| {
                !ends_sentence(&decisions[end].text)
                    && start.checked_sub(1).is_none_or(|previous| {
                        ends_sentence(&decisions[previous].text)
                            || !source_contiguous(&scopes[previous], &scopes[start])
                            || presentation[previous].speakers.len() <= 1
                    })
                    && presentation[i].speakers.len() == 1
                    && presentation[i].provenance == "acoustic_scope"
                    && presentation_continuity(
                        scopes,
                        &presentation,
                        start,
                        i,
                        &presentation[i].speakers[0],
                        &activity,
                    )
            });
            let anchors: Vec<_> = left.into_iter().chain(right).collect();
            if let Some(&anchor) = anchors.first()
                && anchors
                    .iter()
                    .all(|&i| presentation[i].speakers == presentation[anchor].speakers)
                && presentation_continuity(
                    scopes,
                    &presentation,
                    left.unwrap_or(start),
                    right.unwrap_or(end),
                    &presentation[anchor].speakers[0],
                    &activity,
                )
            {
                let speakers = presentation[anchor].speakers.clone();
                let anchor_indices: Vec<_> = anchors.iter().map(|&i| scopes[i].index).collect();
                for scope in &mut presentation[start..=end] {
                    scope.speakers = speakers.clone();
                    scope.provenance = "grammatical_fragment_attachment";
                    scope.anchor_scope_indices = anchor_indices.clone();
                }
            }
        }
        start = end + 1;
    }
    let mut ambiguous_phrases =
        bounded_ambiguous_phrases(scopes, &decisions, &presentation, &activity);
    let mut ambiguous_index = 0;
    let mut utterances: Vec<ScopedUtterance> = Vec::new();
    for (position, scope_presentation) in presentation.into_iter().enumerate() {
        let previous_position = position.saturating_sub(1);
        while ambiguous_phrases
            .get(ambiguous_index)
            .is_some_and(|phrase| position > phrase.end)
        {
            ambiguous_index += 1;
        }
        let ambiguous_start = ambiguous_phrases
            .get(ambiguous_index)
            .filter(|phrase| phrase.start <= position && position <= phrase.end)
            .map(|phrase| phrase.start);
        let merge = utterances.last().is_some_and(|previous| {
            if previous.presentation.is_empty() {
                return false;
            }
            if let Some(start) = ambiguous_start {
                return previous.presentation_provenance == "ambiguous_grammatical_phrase"
                    && previous.scope_indices.first() == Some(&scopes[start].index);
            }
            if previous.presentation_provenance == "ambiguous_grammatical_phrase" {
                return false;
            }
            if previous.speakers != scope_presentation.speakers
                || !source_contiguous(&scopes[previous_position], &scopes[position])
            {
                return false;
            }
            if previous.speakers.is_empty() {
                return !ends_sentence(&decisions[previous_position].text)
                    && previous
                        .timing
                        .as_ref()
                        .zip(scope_presentation.timing.as_ref())
                        .is_none_or(|(a, b)| b.start <= a.end + PRESENTATION_MAX_PAUSE_SECONDS);
            }
            if previous.speakers.len() != 1 {
                return false;
            }
            // Final source-linked actor continuity defines a monologue, not sentences,
            // acoustic islands or a one-second pause. Preserve an actual intervening
            // exclusive voice in a gap unless review explicitly resolved that boundary.
            let contextual_boundary = previous
                .presentation
                .last()
                .is_some_and(|p| p.provenance == "llm_contextual_speaker_correction")
                || scope_presentation.provenance == "llm_contextual_speaker_correction";
            let gap_has_competing_voice = previous
                .timing
                .as_ref()
                .zip(scope_presentation.timing.as_ref())
                .is_some_and(|(a, b)| {
                    b.start > a.end && !activity.compatible(&previous.speakers[0], a.end, b.start)
                });
            contextual_boundary || !gap_has_competing_voice
        });
        if merge {
            let previous = utterances.last_mut().expect("checked previous utterance");
            previous.scope_indices.push(scope_presentation.index);
            merge_presentation_time(&mut previous.timing, &scope_presentation.timing);
            if previous.activity_island_id != scopes[position].activity_island_id {
                previous.activity_island_id = None;
            }
            previous.presentation.push(scope_presentation);
        } else {
            utterances.push(ScopedUtterance {
                scope_indices: vec![scope_presentation.index],
                speakers: if ambiguous_start.is_some() {
                    Vec::new()
                } else {
                    scope_presentation.speakers.clone()
                },
                speaker_candidates: if ambiguous_start.is_some() {
                    std::mem::take(&mut ambiguous_phrases[ambiguous_index].speaker_candidates)
                } else {
                    Vec::new()
                },
                presentation_provenance: if ambiguous_start.is_some() {
                    "ambiguous_grammatical_phrase"
                } else {
                    "source_linked_phrase"
                },
                activity_island_id: scopes[position].activity_island_id.clone(),
                timing: scope_presentation.timing.clone(),
                start_hint: scope_presentation.start_hint.clone(),
                presentation: vec![scope_presentation],
            });
        }
    }
    Ok(utterances)
}

fn format_presentation_range(start: Option<f64>, end: Option<f64>, approximate: bool) -> String {
    fn minute_second(seconds: f64) -> Option<String> {
        (seconds.is_finite() && seconds >= 0.0).then(|| {
            let seconds = seconds.floor() as u64;
            format!("{:02}:{:02}", seconds / 60, seconds % 60)
        })
    }
    let Some(start) = start.and_then(minute_second) else {
        return "[Unknown time]".into();
    };
    let marker = if approximate { "~" } else { "" };
    match end.and_then(minute_second) {
        Some(end) => format!("[{marker}{start}–{end}]"),
        None => format!("[{marker}{start}]"),
    }
}

fn render_turn_utterances(utterances: &[ScopedUtterance], reviewed: &Decisions) -> Result<String> {
    let decisions: BTreeMap<_, _> = reviewed.segments.iter().map(|d| (d.index, d)).collect();
    let mut text = String::new();
    for utterance in utterances {
        let label = match utterance.speakers.as_slice() {
            [] => "?".to_owned(),
            [speaker] => speaker.clone(),
            speakers => speakers.join(" + "),
        };
        let precise_start = utterance
            .timing
            .as_ref()
            .filter(|time| time.start_is_scope_boundary)
            .map(|time| time.start);
        let start =
            precise_start.or_else(|| utterance.start_hint.as_ref().map(|hint| hint.seconds));
        let end = utterance
            .timing
            .as_ref()
            .map(|time| time.end)
            .filter(|end| start.is_some_and(|start| *end >= start));
        let approximate = precise_start.is_none()
            || utterance.timing.as_ref().is_none_or(|time| {
                time.provenance != "verified_word_bounds" || !time.end_is_scope_boundary
            });
        let range = format_presentation_range(start, end, approximate);
        text.push_str(&range);
        text.push(' ');
        text.push_str(&label);
        text.push_str(": ");
        for (position, index) in utterance.scope_indices.iter().enumerate() {
            let decision = decisions
                .get(index)
                .context("missing reviewed scope in utterance")?;
            if position > 0 {
                text.push(' ');
            }
            text.push_str(&clean_legacy_text(&decision.text));
        }
        text.push('\n');
    }
    Ok(text)
}

fn validate_speaker_corrections(
    decisions: &Decisions,
    mapping: &[ScopedReviewMapping],
) -> Result<()> {
    let known: BTreeSet<_> = mapping.iter().flat_map(|scope| &scope.speakers).collect();
    for decision in &decisions.segments {
        if let Some(correction) = &decision.speaker_correction {
            let scope = mapping
                .get(decision.index)
                .context("speaker correction changed scope index")?;
            ensure!(
                scope.index == decision.index,
                "speaker correction changed scope index"
            );
            if scope.speakers.len() > 1 {
                ensure!(
                    scope.speakers.contains(&correction.speaker),
                    "overlap correction must select an original speaker candidate"
                );
            }
            ensure!(
                known.contains(&correction.speaker),
                "speaker correction uses unknown speaker"
            );
            ensure!(
                !correction.reason.trim().is_empty(),
                "speaker correction requires a contextual reason"
            );
        }
    }
    Ok(())
}

fn validate_scoped_decisions(
    decisions: &Decisions,
    text: &[String],
    start: usize,
    end: usize,
) -> Result<()> {
    ensure!(
        decisions.segments.len() == end - start,
        "LLM scope count mismatch"
    );
    let indices: BTreeSet<_> = decisions
        .segments
        .iter()
        .map(|decision| decision.index)
        .collect();
    ensure!(
        indices == (start..end).collect(),
        "LLM changed or duplicated scope indices"
    );
    for decision in &decisions.segments {
        ensure!(
            ["de", "ru", "mixed", "unknown"].contains(&decision.language.as_str()),
            "invalid scope language"
        );
        ensure!(
            !decision.text.trim().is_empty() || decision.gap,
            "empty scope text requires structured gap"
        );
        ensure!(
            !text[decision.index].trim().is_empty() || decision.gap,
            "empty recognition requires structured gap"
        );
    }

    Ok(())
}

fn parse_scoped_review_response(response: &str) -> Result<Decisions> {
    use serde::de::{self, MapAccess, Visitor};

    struct ScopedDecision {
        index: usize,
        text: String,
        language: String,
        gap: bool,
        speaker_correction: Option<SpeakerCorrection>,
    }

    impl<'de> Deserialize<'de> for ScopedDecision {
        fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            #[derive(Deserialize)]
            #[serde(field_identifier, rename_all = "snake_case")]
            enum Field {
                Index,
                Text,
                Language,
                Gap,
                SpeakerCorrection,
            }

            struct ScopedDecisionVisitor;

            impl<'de> Visitor<'de> for ScopedDecisionVisitor {
                type Value = ScopedDecision;

                fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                    formatter.write_str("a source-linked scope decision object")
                }

                fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
                where
                    A: MapAccess<'de>,
                {
                    let mut index = None;
                    let mut text = None;
                    let mut language = None;
                    let mut gap = None;
                    // Track presence separately so repeated null corrections also fail.
                    let mut speaker_correction: Option<Option<SpeakerCorrection>> = None;
                    while let Some(field) = map.next_key::<Field>()? {
                        match field {
                            Field::Index => {
                                if index.is_some() {
                                    return Err(de::Error::duplicate_field("index"));
                                }
                                index = Some(map.next_value()?);
                            }
                            Field::Text => {
                                if text.is_some() {
                                    return Err(de::Error::duplicate_field("text"));
                                }
                                text = Some(map.next_value()?);
                            }
                            Field::Language => {
                                if language.is_some() {
                                    return Err(de::Error::duplicate_field("language"));
                                }
                                language = Some(map.next_value()?);
                            }
                            Field::Gap => {
                                // Consume and type-check every value, even after a true flag.
                                let value: bool = map.next_value()?;
                                gap = Some(gap.unwrap_or(false) || value);
                            }
                            Field::SpeakerCorrection => {
                                if speaker_correction.is_some() {
                                    return Err(de::Error::duplicate_field("speaker_correction"));
                                }
                                speaker_correction = Some(map.next_value()?);
                            }
                        }
                    }
                    Ok(ScopedDecision {
                        index: index.ok_or_else(|| de::Error::missing_field("index"))?,
                        text: text.ok_or_else(|| de::Error::missing_field("text"))?,
                        language: language.ok_or_else(|| de::Error::missing_field("language"))?,
                        // Omitted certainty is unknown, never an implicit all-clear.
                        gap: gap.unwrap_or(true),
                        speaker_correction: speaker_correction.flatten(),
                    })
                }
            }

            deserializer.deserialize_map(ScopedDecisionVisitor)
        }
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct ScopedDecisions {
        segments: Vec<ScopedDecision>,
    }
    let decisions: ScopedDecisions = serde_json::from_str(review_response_content(response)?)
        .context("scope review must preserve indices and source ownership; gap values must be boolean and speaker_correction must be structured")?;
    Ok(Decisions {
        segments: decisions
            .segments
            .into_iter()
            .map(|decision| Decision {
                index: decision.index,
                text: decision.text,
                language: decision.language,
                gap: decision.gap,
                speaker_correction: decision.speaker_correction,
            })
            .collect(),
    })
}

fn run_asr(
    config: &Config,
    role: &str,
    engine: &str,
    clips: &Path,
    output: &Path,
    chunks: &[Interval],
    mode: WorkerMode,
) -> Result<WorkerOutcome> {
    let model = config.model(role);
    let adapter = config.asr(role);
    let whole_wav = asr_whole_audio_path(output)?;
    ensure!(
        whole_wav.is_none() || chunks.len() == 1,
        "whole-file ASR has exactly one source"
    );
    let restart = if mode.retry.is_none() {
        mode.execution
            .map(|execution| {
                let snapshot = execution.snapshot()?;
                let step = format!("asr:{role}");
                let view = snapshot.stages.get(&step).context("missing ASR stage")?;
                Ok::<_, anyhow::Error>(
                    view.active_attempt
                        .as_ref()
                        .and_then(|id| snapshot.attempts.get(id))
                        .filter(|attempt| attempt.kind == "restart")
                        .map(|attempt| {
                            (
                                attempt.fragments.iter().copied().collect::<BTreeSet<_>>(),
                                attempt.parameters.max_in_flight,
                            )
                        }),
                )
            })
            .transpose()?
            .flatten()
    } else {
        None
    };
    let max_in_flight = restart
        .as_ref()
        .and_then(|(_, limit)| *limit)
        .unwrap_or(adapter.max_in_flight);
    let folder = mode
        .retry
        .zip(mode.execution)
        .map(|(retry, execution)| execution.retry_output(&retry.attempt_id))
        .unwrap_or_else(|| output.join(role));
    fs::create_dir_all(&folder)?;
    let mut pending = Vec::new();
    for (i, chunk) in chunks.iter().enumerate() {
        if restart
            .as_ref()
            .is_some_and(|(assigned, _)| !assigned.contains(&i))
        {
            if mode.worker_number == 0 {
                let value: Hypothesis = read_json(&folder.join(format!("{i:05}.json")))?;
                validate_hypothesis(&value, chunk.end - chunk.start)?;
            }
            continue;
        }
        if mode
            .retry
            .is_some_and(|retry| !retry.fragments.contains(&i))
        {
            continue;
        }
        if i % mode.worker_count != mode.worker_number {
            continue;
        }
        let path = folder.join(format!("{i:05}.json"));
        if path.exists() {
            let value: Hypothesis = read_json(&path)?;
            validate_hypothesis(&value, chunk.end - chunk.start)?;
            observe_asr_unit(mode, role, i, true)?;
            continue;
        }
        // A companion without its canonical reply belongs to an interrupted run.
        // Cached replies keep their paired metadata; fresh replies start unpaired.
        let companion = folder.join(format!("{i:05}.json.alignment.json"));
        match fs::remove_file(&companion) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error).context("cannot discard orphaned ASR companion"),
        }
        pending.push((i, chunk));
    }
    if pending.is_empty() {
        return Ok(WorkerOutcome::Complete);
    }
    if whole_wav.is_some() {
        let manifest: JobManifest = read_json(&output.join("manifest.json"))?;
        manifest
            .processing
            .as_ref()
            .context("whole-file ASR plan missing")?
            .admit_asr(Some(resources::memory()?.available_mib))?;
    }
    let offload_dir = if mode.offload {
        let path = config
            .resources
            .offload_dir
            .as_deref()
            .context("offload directory not configured")?;
        resources::prepare_offload_dir(path, config.resources.offload_min_free_mib)?;
        Some(path)
    } else {
        None
    };
    let started = std::time::Instant::now();
    let stderr = folder.join(if mode.worker_count == 1 {
        "worker.stderr".to_owned()
    } else {
        format!("worker-{:02}.stderr", mode.worker_number)
    });
    let unit = config.resources.supervise_asr_with_systemd.then(|| {
        format!(
            "shum-asr-{role}-{}-{}",
            std::process::id(),
            WORKER_ID.fetch_add(1, Ordering::Relaxed)
        )
    });
    let mut command = if let Some(unit) = &unit {
        let mut command = Command::new("systemd-run");
        command.args([
            "--user",
            "--quiet",
            "--pipe",
            "--wait",
            "--unit",
            unit,
            "--property",
            "MemoryAccounting=yes",
        ]);
        let memory_limit = if whole_wav.is_some() {
            Some(whole_worker_memory_limit(
                resources::memory()?.available_mib,
                config.resources.reserve_mib,
                config.resources.systemd_memory_limit_mib,
            )?)
        } else {
            config.resources.systemd_memory_limit_mib
        };
        if let Some(limit) = memory_limit {
            command.args(["--property", &format!("MemoryMax={limit}M")]);
        }
        if let Some(limit) = config.resources.systemd_swap_limit_mib {
            command.args(["--property", &format!("MemorySwapMax={limit}M")]);
        }
        command.arg(&adapter.program);
        command
    } else {
        Command::new(&adapter.program)
    };
    command
        .arg(&adapter.script)
        .args(&adapter.args)
        .arg("--engine")
        .arg(engine)
        .arg("--model")
        .arg(&model.path)
        .arg("--threads")
        .arg(adapter.threads.to_string())
        .arg("--serve");
    let capture_alignment = config.alignment.as_ref().is_some_and(|settings| {
        settings
            .capture_tdt_roles
            .iter()
            .any(|selected| selected == role)
    }) || (config.alignment.is_none()
        && whole_wav.is_some()
        && role == "primeline"
        && adapter.script.ends_with("primeline_onnx_worker.py")
        && adapter
            .args
            .iter()
            .any(|arg| arg == "--require-local-attention")
        && (!output.join("reviews").exists()
            || !has_legacy_turn_reviews(&output.join("reviews"))?));
    if capture_alignment {
        command.arg("--alignment-metadata");
    }
    if let Some(path) = offload_dir {
        command.arg("--offload-dir").arg(path);
    }
    if let Some(task) = mode.task {
        task.check_cancelled()?;
    }
    process::configure_owned_command(&mut command);
    let child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(File::create(&stderr)?)
        .spawn()
        .with_context(|| format!("cannot start {role} worker"))?;
    let pid = child.id();
    let mut owned = process::OwnedProcess::new(child, unit.clone());
    if let Some(benchmark) = mode.benchmark {
        benchmark
            .events
            .lock()
            .expect("benchmark events mutex poisoned")
            .workers
            .insert(
                mode.worker_number,
                WorkerTiming {
                    worker_id: mode.worker_number,
                    pid,
                    start_offset_ms: started.duration_since(benchmark.started).as_millis(),
                    ready_offset_ms: None,
                    first_result_offset_ms: None,
                    finish_offset_ms: None,
                },
            );
        benchmark
            .events
            .lock()
            .expect("benchmark events mutex poisoned")
            .pids
            .insert(pid);
    }
    let mut stdin = owned
        .child_mut()
        .stdin
        .take()
        .context("ASR worker stdin missing")?;
    let stdout = owned
        .child_mut()
        .stdout
        .take()
        .context("ASR worker stdout missing")?;
    let (sender, receiver) = mpsc::channel();
    let reader = thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if sender.send(line).is_err() {
                break;
            }
        }
    });
    let mut observed_peak_mib: Option<u64> = None;
    let run = (|| -> Result<()> {
        let mut pending = pending.into_iter().peekable();
        let mut in_flight = BTreeMap::new();
        let mut pause_for_ram = false;
        let mut inference_started = false;
        while (!pause_for_ram && pending.peek().is_some()) || !in_flight.is_empty() {
            if let Some(task) = mode.task {
                task.check_cancelled()?;
            }
            while !pause_for_ram
                && in_flight.len() < max_in_flight
                && let Some((i, chunk)) = pending.next()
            {
                if let Some(task) = mode.task {
                    task.check_cancelled()?;
                }
                if mode.deadline.is_some_and(|limit| Instant::now() >= limit) {
                    bail!("{role} exceeded the 600-second benchmark limit");
                }
                if mode
                    .benchmark
                    .is_some_and(|benchmark| benchmark.stop.load(Ordering::Relaxed))
                {
                    bail!(
                        "{role} resource stop: MemAvailable fell below benchmark reserve or sampling failed"
                    );
                }
                let clip = whole_wav
                    .clone()
                    .unwrap_or_else(|| clips.join(format!("{i:05}.wav")))
                    .canonicalize()?;
                let mut request = serde_json::json!({"input": clip});
                if max_in_flight > 1 || mode.benchmark.is_some() {
                    request["index"] = serde_json::json!(i);
                }
                if capture_alignment {
                    request["output"] = serde_json::json!(folder.join(format!("{i:05}.json")));
                }
                writeln!(stdin, "{request}")?;
                stdin.flush()?;
                in_flight.insert(i, (chunk, Instant::now()));
            }
            let waiting = *in_flight
                .keys()
                .next()
                .context("no ASR request in flight")?;
            let window_started = in_flight
                .get(&waiting)
                .context("missing in-flight ASR window")?
                .1;
            let timeout = Duration::from_millis(250)
                .min(if whole_wav.is_some() {
                    Duration::MAX
                } else {
                    Duration::from_secs(1800).saturating_sub(window_started.elapsed())
                })
                .min(mode.deadline.map_or(Duration::MAX, |limit| {
                    limit.saturating_duration_since(Instant::now())
                }));
            let line = match receiver.recv_timeout(timeout) {
                Ok(line) => {
                    line.with_context(|| format!("{role} chunk {waiting}: worker stdout failed"))?
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Some(task) = mode.task {
                        task.check_cancelled()?;
                    }
                    if whole_wav.is_none() && window_started.elapsed() >= Duration::from_secs(1800)
                    {
                        bail!(
                            "{role} chunk {waiting}: worker timed out after 1800 seconds; see {}",
                            stderr.display()
                        );
                    }
                    if mode.deadline.is_some_and(|limit| Instant::now() >= limit) {
                        bail!("{role} exceeded the 600-second benchmark limit on chunk {waiting}");
                    }
                    if mode
                        .benchmark
                        .is_some_and(|benchmark| benchmark.stop.load(Ordering::Relaxed))
                    {
                        bail!("{role} resource stop: MemAvailable below reserve or sampler failed");
                    }
                    continue;
                }
                Err(error) => bail!(
                    "{role} chunk {waiting}: worker timed out or exited ({error}); see {}",
                    stderr.display()
                ),
            };
            let received = Instant::now();
            if let Some(task) = mode.task {
                task.check_cancelled()?;
            }
            if mode.deadline.is_some_and(|limit| received >= limit) {
                bail!("{role} exceeded the 600-second benchmark limit on chunk {waiting}");
            }
            if mode
                .benchmark
                .is_some_and(|benchmark| benchmark.stop.load(Ordering::Relaxed))
            {
                bail!("{role} resource stop before result acceptance");
            }
            let response: serde_json::Value = serde_json::from_str(&line).with_context(|| {
                if let Some(benchmark) = mode.benchmark {
                    benchmark.fail(waiting);
                }
                format!(
                    "{role} chunk {waiting}: invalid worker JSON; see {}",
                    stderr.display()
                )
            })?;
            if max_in_flight > 1
                && response.get("index").is_none()
                && let Some(error) = response.get("error")
            {
                if let Some(benchmark) = mode.benchmark {
                    benchmark.fail(waiting);
                }
                bail!(
                    "{role} worker failed while chunk {waiting} was in flight: {error}; see {}",
                    stderr.display()
                );
            }
            let i = if max_in_flight > 1
                || (mode.benchmark.is_some() && response.get("index").is_some())
            {
                response
                    .get("index")
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|value| usize::try_from(value).ok())
                    .with_context(|| {
                        if let Some(benchmark) = mode.benchmark {
                            benchmark.fail(waiting);
                        }
                        "ASR response must contain a nonnegative window index"
                    })?
            } else {
                waiting
            };
            let (chunk, window_started) = in_flight.remove(&i).with_context(|| {
                if let Some(benchmark) = mode.benchmark {
                    benchmark.fail(i);
                }
                format!("{role} returned unexpected or duplicate chunk {i}")
            })?;
            if let Some(error) = response.get("error") {
                if let Some(benchmark) = mode.benchmark {
                    benchmark.fail(i);
                }
                bail!("{role} chunk {i}: {error}; see {}", stderr.display());
            }
            let mut value: Hypothesis = serde_json::from_value(response).with_context(|| {
                if let Some(benchmark) = mode.benchmark {
                    benchmark.fail(i);
                }
                format!("{role} chunk {i}: invalid hypothesis")
            })?;
            value.processing_mode = Some(
                if mode.offload {
                    "disk_offload"
                } else {
                    "standard"
                }
                .to_owned(),
            );
            value.model_revision = Some(model.revision.clone());
            if role == "flix" {
                let discarded = clip_whisper_timestamps(&mut value, chunk.end - chunk.start);
                if discarded > 0 {
                    eprintln!(
                        "flix chunk {i}: {discarded} timestamp(s) exceeded the audio; original text and timestamps preserved for review"
                    );
                }
            }
            validate_hypothesis(&value, chunk.end - chunk.start).inspect_err(|_| {
                if let Some(benchmark) = mode.benchmark {
                    benchmark.fail(i);
                }
            })?;
            if !inference_started {
                if let Some(task) = mode.task {
                    task.report_operation("ASR inference")?;
                }
                inference_started = true;
            }
            let result_path = folder.join(format!("{i:05}.json"));
            write_json(&result_path, &value).inspect_err(|_| {
                if let Some(benchmark) = mode.benchmark {
                    benchmark.fail(i);
                }
            })?;
            observe_asr_unit(mode, role, i, false)?;
            if let Some(benchmark) = mode.benchmark
                && let Err(error) =
                    benchmark.record_result(mode.worker_number, i, window_started, received)
            {
                fs::remove_file(&result_path).context("cannot remove excluded benchmark result")?;
                return Err(error);
            }
            resources::record_window(
                output,
                resources::WindowEvent {
                    role,
                    index: i,
                    audio_seconds: chunk.end - chunk.start,
                    elapsed_ms: window_started.elapsed().as_millis(),
                    mode: if mode.offload {
                        "disk_offload"
                    } else {
                        "standard"
                    },
                    characters: value.text.chars().count(),
                    repeated_fourgram_fraction: repeated_fourgram_fraction(&value.text),
                },
            )?;
            if let Some(unit) = &unit
                && let Some(peak) = resources::systemd_memory_peak(unit)?
            {
                observed_peak_mib = Some(observed_peak_mib.unwrap_or(0).max(peak));
            }
            if mode.benchmark.is_none()
                && mode.concurrent
                && resources::memory()?.available_mib < config.resources.reserve_mib
            {
                eprintln!(
                    "{role}: RAM below reserve after chunk {i}; draining in-flight requests before next batch"
                );
                pause_for_ram = true;
            }
        }
        Ok(())
    })();
    drop(stdin);
    let exit = if run.is_err() {
        owned.stop()?;
        owned.child_mut().wait()?
    } else {
        match process::wait_child_observed(&mut owned, Duration::from_secs(60), mode.task)? {
            Some(exit) => exit,
            None => {
                owned.stop()?;
                bail!(
                    "{role} worker exceeded the 60-second shutdown timeout; see {}",
                    stderr.display()
                );
            }
        }
    };
    if let Some(benchmark) = mode.benchmark {
        let mut events = benchmark
            .events
            .lock()
            .expect("benchmark events mutex poisoned");
        events.pids.remove(&pid);
        if let Some(worker) = events.workers.get_mut(&mode.worker_number) {
            worker.finish_offset_ms = Some(benchmark.offset());
        }
    }
    reader
        .join()
        .map_err(|_| anyhow::anyhow!("ASR reader thread panicked"))?;
    let service_result = unit
        .as_ref()
        .map(|unit| resources::systemd_result(unit))
        .transpose()?;
    if let Some(unit) = &unit
        && let Some(peak) = resources::systemd_memory_peak(unit)?
    {
        observed_peak_mib = Some(observed_peak_mib.unwrap_or(0).max(peak));
    }
    let outcome = if service_result.as_deref() == Some("oom-kill") {
        "oom-kill"
    } else if run
        .as_ref()
        .err()
        .is_some_and(|error| error.is::<process::TaskCancelled>())
    {
        "cancelled"
    } else if run.is_err() || !exit.success() {
        "error"
    } else {
        "success"
    };
    resources::record_worker(
        output,
        role,
        started.elapsed().as_millis(),
        observed_peak_mib,
        if mode.offload {
            "disk_offload"
        } else {
            "standard"
        },
        outcome,
    )?;
    if outcome == "oom-kill" {
        return Ok(WorkerOutcome::OutOfMemory);
    }
    run?;
    ensure!(
        exit.success(),
        "{role} worker failed with {exit}; see {}",
        stderr.display()
    );
    Ok(WorkerOutcome::Complete)
}

fn observe_asr_unit(mode: WorkerMode<'_>, role: &str, index: usize, cached: bool) -> Result<()> {
    if let Some(execution) = mode.execution {
        if let Some(retry) = mode.retry {
            if cached {
                execution.retry_unit_cached(&retry.attempt_id, index)?;
            } else {
                execution.retry_unit_done(&retry.attempt_id, index)?;
            }
        } else if cached {
            execution.unit_cached(&format!("asr:{role}"), index)?;
        } else {
            execution.unit_done(&format!("asr:{role}"), index)?;
        }
    }
    Ok(())
}

#[cfg(test)]
fn llm(config: &Config, prompt: &str, output: &Path, stderr: &Path) -> Result<()> {
    llm_observed(config, prompt, output, stderr, None, None)
}

fn llm_observed(
    config: &Config,
    prompt: &str,
    output: &Path,
    stderr: &Path,
    task: Option<&process::TaskContext>,
    execution: Option<(&crate::execution::Handle, &str)>,
) -> Result<()> {
    let raw = original_response_file(output)?;
    let report = |telemetry: &crate::llm::ReviewTelemetry| -> Result<()> {
        crate::onboarding::atomic_private_write(
            &raw.with_extension("usage.json"),
            &serde_json::to_string_pretty(telemetry)?,
        )?;
        if let Some((execution, _)) = execution {
            execution.record_review(
                raw.file_name()
                    .and_then(|name| name.to_str())
                    .context("invalid review response filename")?,
                telemetry.clone(),
            )?;
        }
        Ok(())
    };
    if let Some((execution, id)) = execution {
        execution.begin_review_request(id)?;
    }
    let record_duration = |elapsed: Duration| -> Result<()> {
        if let Some((execution, id)) = execution {
            execution.record_review_request_duration(id, elapsed.as_secs_f64())?;
        }
        Ok(())
    };
    let provider_result = if execution.is_some() {
        crate::llm::review_observed_timed(
            &config.llm,
            prompt,
            &raw,
            stderr,
            task,
            Some(&report),
            Some(&record_duration),
        )
    } else {
        crate::llm::review_observed(&config.llm, prompt, &raw, stderr, task, Some(&report))
    };
    if let Some((execution, id)) = execution {
        execution.end_review_request(id, provider_result.is_ok())?;
    }
    provider_result?;
    let result = (|| -> Result<()> {
        let response = fs::read_to_string(&raw)
            .with_context(|| format!("cannot read original LLM response {}", raw.display()))?;
        if serde_json::from_str::<serde_json::Value>(prompt)?
            .get("review_contract")
            .and_then(serde_json::Value::as_str)
            == Some(crate::conversation_review::CONTRACT)
        {
            let review =
                crate::conversation_review::parse_provider(review_response_content(&response)?)
                    .with_context(|| {
                        format!(
                            "invalid conversation LLM response; original preserved at {}",
                            raw.display()
                        )
                    })?;
            write_json(output, &review)?;
            return Ok(());
        }
        let is_scoped = serde_json::from_str::<serde_json::Value>(prompt)?
            .get("instruction")
            .and_then(serde_json::Value::as_str)
            == Some(UTTERANCE_REVIEW_INSTRUCTION);
        let decisions = if is_scoped {
            parse_scoped_review_response(&response)
        } else {
            parse_review_response(&response)
        }
        .with_context(|| {
            format!(
                "invalid LLM response; original preserved at {}",
                raw.display()
            )
        })?;
        write_json(output, &decisions)?;
        Ok(())
    })();
    if result.is_err()
        && let Some((execution, id)) = execution
    {
        execution.invalidate_review_request(id)?;
    }
    result
}

fn recover_pending_turn_response(
    directory: &Path,
    pending: &TurnReviewPending,
) -> Result<Option<PathBuf>> {
    ensure!(
        pending
            .id
            .strip_prefix("turn-v1-")
            .is_some_and(|n| n.len() == 5 && n.bytes().all(|b| b.is_ascii_digit())),
        "invalid pending turn response ID"
    );
    let output = directory.join(format!("{}.partial.json", pending.id));
    if output.exists() {
        return Ok(Some(output));
    }
    let prefix = format!("{}.partial.response-", pending.id);
    let mut originals = Vec::new();
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if let Some(stamp) = name
            .strip_prefix(&prefix)
            .and_then(|n| n.strip_suffix(".txt"))
            && stamp.split_once('-').is_some_and(|(time, sequence)| {
                !time.is_empty()
                    && !sequence.is_empty()
                    && time.bytes().all(|b| b.is_ascii_digit())
                    && sequence.bytes().all(|b| b.is_ascii_digit())
            })
        {
            ensure!(
                entry.file_type()?.is_file(),
                "raw turn response must be a regular file"
            );
            originals.push(entry.path());
        }
    }
    ensure!(
        originals.len() <= 1,
        "multiple originals for pending turn response; cannot choose safely"
    );
    let Some(raw) = originals.pop() else {
        return Ok(None);
    };
    let decisions =
        parse_scoped_review_response(&fs::read_to_string(&raw)?).with_context(|| {
            format!(
                "invalid saved LLM response; original preserved at {}",
                raw.display()
            )
        })?;
    let indices: BTreeSet<_> = decisions.segments.iter().map(|d| d.index).collect();
    ensure!(
        indices.len() == decisions.segments.len()
            && indices.iter().all(|i| pending.indices.contains(i)),
        "saved raw response changed or duplicated pending indices"
    );
    write_json(&output, &decisions)?;
    Ok(Some(output))
}

fn original_response_file(output: &Path) -> Result<PathBuf> {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let raw = output.with_extension(format!(
        "response-{stamp}-{}.txt",
        WORKER_ID.fetch_add(1, Ordering::Relaxed)
    ));
    use std::os::unix::fs::OpenOptionsExt;
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&raw)?;
    Ok(raw)
}

fn parse_review_response(response: &str) -> Result<Decisions> {
    serde_json::from_str(review_response_content(response)?)
        .context("LLM response must be pure JSON or one fully fenced json block")
}

fn review_response_content(response: &str) -> Result<&str> {
    let text = response.trim_matches([' ', '\t', '\r', '\n']);
    // Copilot may expose its final-channel closing marker after otherwise pure JSON.
    // This recognizes only that transport envelope; JSON deserialization still
    // rejects extra documents, arbitrary prose and markers embedded in strings.
    let text = if let Some(body) = text.strip_prefix("<final>") {
        body.strip_suffix("</final>")
            .context("unclosed final response envelope")?
            .trim()
    } else {
        text.strip_suffix("</final>").unwrap_or(text).trim()
    };
    let content = if let Some(body) = text
        .strip_prefix("```json\n")
        .or_else(|| text.strip_prefix("```json\r\n"))
        .or_else(|| text.strip_prefix("```\n"))
        .or_else(|| text.strip_prefix("```\r\n"))
    {
        body.strip_suffix("\n```")
            .or_else(|| body.strip_suffix("\r\n```"))
            .context("LLM JSON fence must wrap the entire response and have a closing fence")?
    } else {
        text
    };
    Ok(content)
}

pub(crate) fn hash_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buf = [0_u8; 65536];
    loop {
        let len = file.read(&mut buf)?;
        if len == 0 {
            break;
        }
        hash.update(&buf[..len]);
    }
    Ok(hex::encode(hash.finalize()))
}

fn stage_file_hash(
    path: &Path,
    previous_path: Option<&Path>,
    previous_hash: Option<&str>,
) -> Result<String> {
    match hash_file(path) {
        Ok(hash) => Ok(hash),
        Err(error)
            if error.downcast_ref::<std::io::Error>().is_some_and(|io| {
                matches!(
                    io.kind(),
                    std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied
                )
            }) =>
        {
            if previous_path == Some(path)
                && let Some(hash) = previous_hash
            {
                return Ok(hash.to_owned());
            }
            Ok(format!("unavailable:{}", path.display()))
        }
        Err(error) => Err(error).with_context(|| format!("cannot fingerprint {}", path.display())),
    }
}

fn compatible_asr_checkpoint_hash(current: String, previous: Option<&str>) -> String {
    const PREDECESSOR: &str = "b79921833792dc8114d9fb7285851125892e01c42211582b453c0976bbbd9eb5";
    const METADATA_ONLY: &str = "5711211aa86c64e817b30c3d40a51da060b03a69dd696e59baf0744c498b6a1d";
    // This exact directed pair passed predecessor/current canonical-output differential tests.
    if current == METADATA_ONLY && previous == Some(PREDECESSOR) {
        PREDECESSOR.to_owned()
    } else {
        current
    }
}

fn asr_checkpoint_script_hash(
    path: &Path,
    previous_path: Option<&Path>,
    previous_hash: Option<&str>,
) -> Result<String> {
    Ok(compatible_asr_checkpoint_hash(
        stage_file_hash(path, previous_path, previous_hash)?,
        previous_hash,
    ))
}

fn trim_repeated_prefix(previous: &str, current: &str) -> String {
    let left: Vec<_> = previous.split_whitespace().collect();
    let right: Vec<_> = current.split_whitespace().collect();
    for count in (1..=left.len().min(right.len()).min(12)).rev() {
        if left[left.len() - count..]
            .iter()
            .zip(&right[..count])
            .all(|(a, b)| {
                a.trim_matches(|c: char| !c.is_alphanumeric())
                    .eq_ignore_ascii_case(b.trim_matches(|c: char| !c.is_alphanumeric()))
            })
        {
            return right[count..].join(" ");
        }
    }
    current.to_owned()
}

fn clip_whisper_timestamps(value: &mut Hypothesis, duration: f64) -> usize {
    let mut in_bounds = Vec::new();
    for mut segment in std::mem::take(&mut value.segments) {
        if segment.start >= duration {
            value.out_of_bounds_segments.push(segment);
        } else {
            if segment.end > duration {
                // Subtracting absolute clip bounds can lose sub-sample precision.
                if segment.end > duration + 1e-6 {
                    value.out_of_bounds_segments.push(segment.clone());
                }
                segment.end = duration;
            }
            in_bounds.push(segment);
        }
    }
    if !value.out_of_bounds_segments.is_empty() {
        value.raw_text = Some(std::mem::take(&mut value.text));
        value.text = in_bounds.iter().map(|s| s.text.as_str()).collect();
    }
    value.segments = in_bounds;
    value.out_of_bounds_segments.len()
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

fn speaker_display(segment: &FinalSegment) -> String {
    if let Some(details) = &segment.speaker_details
        && details.ambiguous
    {
        return format!("ambiguous [{}]", details.participants.join(" + "));
    }
    segment
        .speaker
        .clone()
        .unwrap_or_else(|| "неизвестный".into())
}

fn preserve_diarization_native(partial: &Path, output: &Path) -> Result<()> {
    for suffix in ["native", "normalization"] {
        let mut name = partial.as_os_str().to_os_string();
        name.push(format!(".{suffix}.json"));
        let sidecar = PathBuf::from(name);
        if sidecar.exists() {
            fs::rename(sidecar, output.join(format!("diarization.{suffix}.json")))?;
        }
    }
    Ok(())
}

fn write_diarization_report(output: &Path, diarization: &Diarization) -> Result<()> {
    let paths = workflow::diarization_export_paths(output)?;
    fs::create_dir_all(
        paths
            .json
            .parent()
            .context("diarization report has no directory")?,
    )?;
    write_json_with_temporary(&paths.json, &export_partial_path(&paths.json)?, diarization)?;
    let mut text = String::from("Speaker intervals (seconds; overlapping turns are preserved)\n");
    for turn in &diarization.turns {
        text.push_str(&format!(
            "{:.3} - {:.3}  {}\n",
            turn.start, turn.end, turn.speaker
        ));
    }
    if diarization.turns.is_empty() {
        text.push_str("No speaker turns detected.\n");
    }
    let partial = export_partial_path(&paths.txt)?;
    fs::write(&partial, text)?;
    fs::rename(partial, paths.txt)?;
    Ok(())
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T> {
    serde_json::from_reader(
        File::open(path).with_context(|| format!("missing {}", path.display()))?,
    )
    .with_context(|| format!("invalid JSON in {}", path.display()))
}

pub(crate) fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let temp = path.with_extension("partial");
    write_json_with_temporary(path, &temp, value)
}

fn export_partial_path(path: &Path) -> Result<PathBuf> {
    let mut name = path
        .file_name()
        .context("export has no filename")?
        .to_os_string();
    name.push(".partial");
    Ok(path.with_file_name(name))
}

fn write_json_with_temporary<T: Serialize>(path: &Path, temp: &Path, value: &T) -> Result<()> {
    let mut file = File::create(temp)?;
    serde_json::to_writer_pretty(&mut file, value)?;
    file.sync_all()?;
    fs::rename(temp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    fn legacy_turn_review_prompt(
        mapping: &[super::ScopedReviewMapping],
        texts: &[String],
        languages: &[Option<String>],
        indices: &[usize],
        rules: Option<&str>,
        recording_language: Option<crate::config::RecordingLanguage>,
    ) -> String {
        serde_json::json!({
            "instruction": super::TURN_REVIEW_CACHE_INSTRUCTION, "review_rules": rules,
            "recording_language": recording_language,
            "scopes": indices.iter().map(|&index| serde_json::json!({
                "index": index, "scope_id": mapping[index].scope_id,
                "sources": mapping[index].source_refs,
                "text": texts[index], "language": languages[index],
                "flags": mapping[index].flags,
            })).collect::<Vec<_>>(),
        })
        .to_string()
    }

    fn transport_size_distribution(values: &[usize]) -> serde_json::Value {
        let mut sorted = values.to_vec();
        sorted.sort_unstable();
        assert!(!sorted.is_empty());
        let median = (sorted[(sorted.len() - 1) / 2] + sorted[sorted.len() / 2]) as f64 / 2.0;
        serde_json::json!({
            "count": sorted.len(),
            "total_bytes": sorted.iter().sum::<usize>(),
            "min_bytes": sorted[0],
            "median_bytes": median,
            "p90_bytes": sorted[(sorted.len() * 9).div_ceil(10) - 1],
            "max_bytes": sorted[sorted.len() - 1],
        })
    }

    fn expected_turn_batch_bytes(indices: &[usize], texts: &[String]) -> usize {
        32 + indices
            .iter()
            .map(|&i| super::turn_response_bytes(&texts[i], i))
            .sum::<usize>()
    }

    #[cfg(target_os = "linux")]
    fn preparation_process_usage() -> anyhow::Result<(f64, libc::c_long)> {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // getrusage initializes the output on success.
        let result = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
        anyhow::ensure!(
            result == 0,
            "getrusage failed: {}",
            std::io::Error::last_os_error()
        );
        let usage = unsafe { usage.assume_init() };
        let cpu = usage.ru_utime.tv_sec as f64
            + usage.ru_utime.tv_usec as f64 / 1e6
            + usage.ru_stime.tv_sec as f64
            + usage.ru_stime.tv_usec as f64 / 1e6;
        Ok((cpu, usage.ru_maxrss))
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "opt-in cached 1155-scope preparation only; requires SHUM_REVIEW_PREPARATION_FIXTURE and SHUM_REVIEW_PREPARATION_TEMP_ROOT"]
    fn actual_cached_turn_review_preparation() -> anyhow::Result<()> {
        use crate::speaker_attribution as attribution;
        #[derive(serde::Deserialize)]
        struct CachedWindow {
            chunk_index: usize,
            window: attribution::AcousticInterval,
        }
        #[derive(serde::Deserialize)]
        struct CachedAlignment {
            units: Vec<attribution::AlignedTextUnit>,
            windows: Vec<CachedWindow>,
        }
        let fixture =
            PathBuf::from(std::env::var("SHUM_REVIEW_PREPARATION_FIXTURE")?).canonicalize()?;
        let temp_root =
            PathBuf::from(std::env::var("SHUM_REVIEW_PREPARATION_TEMP_ROOT")?).canonicalize()?;
        anyhow::ensure!(
            !temp_root.starts_with(&fixture)
                && !temp_root.starts_with(PathBuf::from(env!("CARGO_MANIFEST_DIR"))),
            "benchmark output must be outside the fixture and repository"
        );
        let loading = std::time::Instant::now();
        let alignment_path = fixture.join("alignment.json");
        let alignment: CachedAlignment = super::read_json(&alignment_path)?;
        let saved: attribution::PersistedAttribution =
            super::read_json(&fixture.join("utterances.json"))?;
        let saved_mapping: Vec<super::ScopedReviewMapping> =
            super::read_json(&fixture.join("reviews/scopes.json"))?;
        let saved_flags: Vec<super::ScopedReviewMapping> =
            super::read_json(&fixture.join("review-flags.json"))?;
        let diarization: super::Diarization = super::read_json(&fixture.join("diarization.json"))?;
        let mut manifest: super::JobManifest = super::read_json(&fixture.join("manifest.json"))?;
        let saved_status: workflow::ProjectStatus =
            super::read_json(&fixture.join("workflow.json"))?;
        anyhow::ensure!(
            manifest.review_rules.is_none() && manifest.review_rules_sha256.is_none(),
            "this cached benchmark requires the specified fixture's absent review rules"
        );
        anyhow::ensure!(
            alignment.windows.len() == 123
                && alignment.units.len() == 8304
                && saved_mapping.len() == 1155
                && saved.source_refs.len() == 123,
            "benchmark requires the specified canonical 1155-scope fixture"
        );
        anyhow::ensure!(
            alignment
                .windows
                .iter()
                .enumerate()
                .all(|(index, window)| window.chunk_index == index),
            "cached windows are not canonical ordered indices"
        );
        let mut hypotheses = Vec::new();
        for reference in &saved.source_refs {
            let path = std::path::Path::new(&reference.source_id);
            anyhow::ensure!(
                path.components().count() == 1
                    && matches!(
                        path.components().next(),
                        Some(std::path::Component::Normal(_))
                    )
                    && reference.chunk_index < alignment.windows.len(),
                "invalid cached source path or window"
            );
            hypotheses.push(super::read_json::<super::Hypothesis>(
                &fixture
                    .join(path)
                    .join(format!("{:05}.json", reference.chunk_index)),
            )?);
        }
        let sources: Vec<_> = saved
            .source_refs
            .iter()
            .zip(&hypotheses)
            .map(|(reference, hypothesis)| attribution::AsrSource {
                reference: reference.clone(),
                hypothesis,
                window: alignment.windows[reference.chunk_index].window,
            })
            .collect();
        saved.validate_sources(&sources)?;
        let cache_loading_seconds = loading.elapsed().as_secs_f64();
        let temporary = tempfile::tempdir_in(temp_root)?;
        let output = temporary.path().join("project");
        let input = temporary.path().join("isolated-input.bin");
        std::fs::write(&input, b"isolated cached preparation benchmark")?;
        manifest.input_sha256 = super::hash_file(&input)?;
        let mut job = workflow::Project::open_with_alignment(
            &output,
            &input,
            &manifest,
            None,
            None,
            saved_status.alignment.clone(),
        )?;
        let execution = job.execution();
        let before = preparation_process_usage()?;
        let started = std::time::Instant::now();
        let assembly = attribution::assemble(
            &sources,
            &alignment.units,
            &diarization,
            attribution::Provenance {
                audio_id: saved.provenance.audio_id.clone(),
                alignment_revision: super::hash_file(&alignment_path)?,
                activity_revision: hex::encode(sha2::Sha256::digest(serde_json::to_vec(
                    &diarization,
                )?)),
            },
            attribution::GroupingPolicy::default(),
        )?;
        let assembly_seconds = started.elapsed().as_secs_f64();
        let scopes_started = std::time::Instant::now();
        let turns = super::prepare_turn_review_scopes(
            &sources,
            &alignment.units,
            &diarization,
            &assembly.provenance,
        )?;
        let texts: Vec<_> = turns.iter().map(|turn| turn.text.clone()).collect();
        let languages: Vec<_> = turns.iter().map(|turn| turn.language.clone()).collect();
        let mapping: Vec<_> = turns.into_iter().map(|turn| turn.mapping).collect();
        let scopes_seconds = scopes_started.elapsed().as_secs_f64();
        let persistence_started = std::time::Instant::now();
        let (persistence, execution_io) =
            execution::measure_io(&output, || -> anyhow::Result<std::time::Duration> {
                let flags_elapsed =
                    super::persist_turn_review_flags(&mut job, &execution, &output, &mapping)?;
                Ok(flags_elapsed)
            });
        let flags_stage_seconds = persistence?.as_secs_f64();
        let persistence_seconds = persistence_started.elapsed().as_secs_f64();
        let transport_started = std::time::Instant::now();
        let indices: Vec<_> = (0..mapping.len()).collect();
        let batches = super::turn_review_batches(
            &mapping,
            &texts,
            &languages,
            &indices,
            None,
            manifest.recording_language,
        )?;
        let mut input_bytes = 0usize;
        for batch in &batches {
            let prompt = super::turn_review_prompt(
                &mapping,
                &texts,
                &languages,
                batch.iter().copied(),
                None,
                manifest.recording_language,
            );
            super::validate_turn_batch_budget(&prompt, batch, &texts)?;
            input_bytes += prompt.len();
        }
        let transport_seconds = transport_started.elapsed().as_secs_f64();
        let full_preparation_seconds = started.elapsed().as_secs_f64();
        let after = preparation_process_usage()?;
        anyhow::ensure!(
            assembly.persisted() == saved,
            "whole-recording cached assembly changed"
        );
        anyhow::ensure!(
            serde_json::to_vec(&mapping)? == serde_json::to_vec(&saved_mapping)?
                && serde_json::to_vec(&mapping)? == serde_json::to_vec(&saved_flags)?,
            "prepared mapping or advisory flags differ from saved canonical mapping"
        );
        let original: Vec<_> = alignment.units.iter().map(|unit| &unit.reference).collect();
        let retained: Vec<_> = mapping
            .iter()
            .flat_map(|scope| &scope.source_units)
            .collect();
        anyhow::ensure!(
            original == retained,
            "original source-unit conservation/order changed"
        );
        anyhow::ensure!(
            batches.concat() == indices,
            "transport lost or reordered protected indices"
        );
        let persisted_flags: Vec<super::ScopedReviewMapping> =
            super::read_json(&output.join("review-flags.json"))?;
        anyhow::ensure!(
            serde_json::to_vec(&persisted_flags)? == serde_json::to_vec(&mapping)?,
            "isolated durable flags differ"
        );
        let snapshot = execution.snapshot()?;
        anyhow::ensure!(
            snapshot.stages["review-flags"].done.len() == 1155,
            "isolated execution did not complete every prepared scope"
        );
        fn json_hash<T: serde::Serialize>(value: &T) -> anyhow::Result<String> {
            Ok(hex::encode(sha2::Sha256::digest(serde_json::to_vec(
                value,
            )?)))
        }
        let scope_ids: Vec<_> = mapping.iter().map(|scope| &scope.scope_id).collect();
        let saved_scope_ids: Vec<_> = saved_mapping.iter().map(|scope| &scope.scope_id).collect();
        let flags: Vec<_> = mapping.iter().map(|scope| &scope.flags).collect();
        let original_flags: Vec<_> = saved_flags.iter().map(|scope| &scope.flags).collect();
        let compact_sizes: Vec<_> = batches
            .iter()
            .map(|batch| {
                super::turn_review_prompt(
                    &mapping,
                    &texts,
                    &languages,
                    batch.iter().copied(),
                    None,
                    manifest.recording_language,
                )
                .len()
            })
            .collect();
        let compact_outputs: Vec<_> = batches
            .iter()
            .map(|batch| expected_turn_batch_bytes(batch, &texts))
            .collect();
        let legacy_batches: Vec<_> = indices.chunks(8).collect();
        let legacy_sizes: Vec<_> = legacy_batches
            .iter()
            .map(|batch| {
                legacy_turn_review_prompt(
                    &mapping,
                    &texts,
                    &languages,
                    batch,
                    None,
                    manifest.recording_language,
                )
                .len()
            })
            .collect();
        let legacy_outputs: Vec<_> = legacy_batches
            .iter()
            .map(|batch| expected_turn_batch_bytes(batch, &texts))
            .collect();
        anyhow::ensure!(
            legacy_sizes.iter().sum::<usize>() == 429215,
            "legacy reconstruction differs from saved diagnostic request-plan bytes"
        );
        let mut retained_reviews = super::Decisions {
            segments: Vec::new(),
        };
        super::import_legacy_turn_reviews(&fixture.join("reviews"), &texts, &mut retained_reviews)?;
        let retained_indices: std::collections::BTreeSet<_> = retained_reviews
            .segments
            .iter()
            .map(|entry| entry.index)
            .collect();
        let eligible_checkpoints = (0..mapping.len())
            .step_by(8)
            .filter(|start| {
                fixture
                    .join("reviews")
                    .join(format!("{start:05}.json"))
                    .exists()
            })
            .count();
        let remaining: Vec<_> = indices
            .iter()
            .copied()
            .filter(|index| !retained_indices.contains(index))
            .collect();
        let remaining_batches = super::turn_review_batches(
            &mapping,
            &texts,
            &languages,
            &remaining,
            None,
            manifest.recording_language,
        )?;
        anyhow::ensure!(
            remaining_batches.concat() == remaining,
            "resume planning changed missing protected indices"
        );
        let remaining_sizes: Vec<_> = remaining_batches
            .iter()
            .map(|batch| {
                super::turn_review_prompt(
                    &mapping,
                    &texts,
                    &languages,
                    batch.iter().copied(),
                    None,
                    manifest.recording_language,
                )
                .len()
            })
            .collect();
        let remaining_outputs: Vec<_> = remaining_batches
            .iter()
            .map(|batch| expected_turn_batch_bytes(batch, &texts))
            .collect();
        let legacy_pending_sizes: Vec<_> = legacy_batches
            .iter()
            .zip(&legacy_sizes)
            .filter(|(batch, _)| batch.iter().any(|index| !retained_indices.contains(index)))
            .map(|(_, &size)| size)
            .collect();
        let legacy_pending_outputs: Vec<_> = legacy_batches
            .iter()
            .filter(|batch| batch.iter().any(|index| !retained_indices.contains(index)))
            .map(|batch| expected_turn_batch_bytes(batch, &texts))
            .collect();
        let instruction_value_bytes = serde_json::json!(super::UTTERANCE_REVIEW_INSTRUCTION)
            .to_string()
            .len();
        let useful_text_json_bytes: usize = texts
            .iter()
            .map(|text| serde_json::json!(text).to_string().len())
            .sum();
        let legacy_identifier_metadata_bytes: usize = mapping
            .iter()
            .map(|scope| {
                serde_json::json!(scope.scope_id).to_string().len()
                    + serde_json::json!(scope.source_refs).to_string().len()
            })
            .sum();
        let transport = serde_json::json!({
            "full_legacy_input": transport_size_distribution(&legacy_sizes),
            "full_legacy_expected_output": transport_size_distribution(&legacy_outputs),
            "full_compact_input": transport_size_distribution(&compact_sizes),
            "full_compact_expected_output": transport_size_distribution(&compact_outputs),
            "eligible_legacy_checkpoints": eligible_checkpoints,
            "retained_validated_scopes": retained_indices.len(),
            "remaining_scopes": remaining.len(),
            "remaining_legacy_input": transport_size_distribution(&legacy_pending_sizes),
            "remaining_legacy_expected_output": transport_size_distribution(&legacy_pending_outputs),
            "remaining_compact_input": transport_size_distribution(&remaining_sizes),
            "remaining_compact_expected_output": transport_size_distribution(&remaining_outputs),
            "input_budget_bytes": super::TURN_INPUT_BYTES,
            "expected_output_budget_bytes": super::TURN_OUTPUT_BYTES,
            "baseline_useful_text_json_bytes": useful_text_json_bytes,
            "baseline_nontext_json_bytes": legacy_sizes.iter().sum::<usize>() - useful_text_json_bytes,
            "baseline_instruction_json_bytes": instruction_value_bytes * legacy_batches.len(),
            "compact_instruction_json_bytes": instruction_value_bytes * batches.len(),
            "removed_identifier_metadata_value_bytes": legacy_identifier_metadata_bytes,
            "interpretation": "Serialized byte accounting and conservative planning estimates, not provider tokens, costs, or certified output lengths; CLI/provider system overhead is unmeasured."
        });
        println!(
            "{}",
            serde_json::json!({
                "benchmark": "cached_canonical_turn_review_preparation",
                "cache_loading_seconds": cache_loading_seconds,
                "whole_recording_assembly_seconds": assembly_seconds,
                "protected_scope_preparation_seconds": scopes_seconds,
                "durable_preparation_seconds": persistence_seconds,
                "review_flags_stage_window_seconds": flags_stage_seconds,
                "historical_flags_stage_seconds": 764,
                "compact_transport_planning_seconds": transport_seconds,
                "full_preparation_seconds": full_preparation_seconds,
                "preparation_cpu_seconds": after.0 - before.0,
                "process_peak_rss_kib": after.1,
                "process_peak_rss_before_preparation_kib": before.1,
                "windows": sources.len(), "original_source_units": original.len(),
                "protected_scopes": mapping.len(), "planned_requests": batches.len(),
                "compact_input_bytes": input_bytes,
                "execution_snapshot_logical_json_bytes": serde_json::to_vec(&snapshot)?.len(),
                "preparation_execution_reads": execution_io.reads,
                "preparation_execution_read_bytes": execution_io.read_bytes,
                "preparation_execution_writes": execution_io.writes,
                "preparation_execution_write_bytes": execution_io.write_bytes,
                "saved_mapping_and_flags_equal": true, "ordered_source_units_equal": true,
                "canonical_mapping_sha256": json_hash(&mapping)?,
                "saved_canonical_mapping_sha256": json_hash(&saved_mapping)?,
                "scope_ids_sha256": json_hash(&scope_ids)?,
                "saved_scope_ids_sha256": json_hash(&saved_scope_ids)?,
                "source_references_sha256": json_hash(&retained)?,
                "original_source_references_sha256": json_hash(&original)?,
                "advisory_flags_sha256": json_hash(&flags)?,
                "saved_advisory_flags_sha256": json_hash(&original_flags)?,
                "transport": transport,
                "limitations": [
                    "Upstream canonical JSON is cached; no audio, adapters, models or provider calls.",
                    "Saved 764-second baseline covers only the preparation persistence loop, not full assembly.",
                    "Flags stage window includes begin/finish wrappers; the historical integer-second execution clock has coarser boundaries.",
                    "RSS is the process lifetime peak, not isolated allocation; byte size is not physical disk I/O.",
                    "Transport measurement includes all scopes with no new inference; user rules are not loaded.",
                    "Isolated execution is fresh; the saved mapping is preloaded for production compatibility validation."
                ]
            })
        );
        Ok(())
    }

    fn synthetic_turn_scopes(count: usize, sources: usize) -> Vec<super::ScopedReviewMapping> {
        (0..count)
            .map(|index| super::ScopedReviewMapping {
                schema_version: 2,
                index,
                scope_id: format!("turn-scope:{}", "a".repeat(64)),
                source_refs: vec![crate::speaker_attribution::SourceRef {
                    source_id: format!("recognizer-{}", index % sources),
                    chunk_index: index / sources,
                }],
                local_scope_ids: vec![format!("local-{index}")],
                source_units: Vec::new(),
                speakers: vec![format!("actor-{}", index % 3)],
                activity_island_id: Some(format!("island-{index}")),
                flags: vec!["LocalUnresolved".into()],
            })
            .collect()
    }

    #[test]
    fn turn_transport_size_budgets_and_synthetic_payload() -> anyhow::Result<()> {
        for sources in [1, 2, 5] {
            for length in [24, 1200] {
                let mapping = synthetic_turn_scopes(1155, sources);
                let texts = vec!["Synthetic text only. ".repeat(length / 20 + 1); mapping.len()];
                let languages = vec![Some("de".to_owned()); mapping.len()];
                let indices: Vec<_> = (0..mapping.len()).collect();
                let rules = Some("Preserve synthetic numbers 123 and all names.");
                let batches = super::turn_review_batches(
                    &mapping, &texts, &languages, &indices, rules, None,
                )?;
                assert_eq!(batches.concat(), indices);
                let mut compact_bytes = 0;
                for batch in &batches {
                    let prompt = super::turn_review_prompt(
                        &mapping,
                        &texts,
                        &languages,
                        batch.iter().copied(),
                        rules,
                        None,
                    );
                    compact_bytes += prompt.len();
                    assert!(prompt.len() <= super::TURN_INPUT_BYTES);
                    assert!(
                        32 + batch
                            .iter()
                            .map(|&i| super::turn_response_bytes(&texts[i], i))
                            .sum::<usize>()
                            <= super::TURN_OUTPUT_BYTES
                    );
                    let value: serde_json::Value = serde_json::from_str(&prompt)?;
                    assert_eq!(value["review_rules"], serde_json::json!(rules));
                    for (entry, &index) in value["scopes"].as_array().unwrap().iter().zip(batch) {
                        assert_eq!(entry["index"], index);
                        assert_eq!(entry["text"], texts[index]);
                        assert_eq!(entry["flags"], serde_json::json!(mapping[index].flags));
                        assert!(entry.get("scope_id").is_none());
                        assert!(entry.get("sources").is_none());
                        assert_eq!(
                            entry["speakers"],
                            serde_json::json!(mapping[index].speakers)
                        );
                        assert!(entry["speaker_candidates"].is_array());
                    }
                }
                let legacy_bytes: usize = indices
                    .chunks(8)
                    .map(|batch| {
                        legacy_turn_review_prompt(&mapping, &texts, &languages, batch, rules, None)
                            .len()
                    })
                    .sum();
                println!(
                    "synthetic sources={sources} text_bytes={} scopes=1155 legacy_calls=145 new_calls={} legacy_bytes={legacy_bytes} compact_bytes={compact_bytes} reduction={:.2}%",
                    texts[0].len(),
                    batches.len(),
                    100.0 * (1.0 - compact_bytes as f64 / legacy_bytes as f64)
                );
                if length == 24 {
                    assert!(batches.len() < 145);
                    assert!(compact_bytes < legacy_bytes);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn turn_transport_sparse_indices_rules_and_oversized_scopes() -> anyhow::Result<()> {
        let mapping = synthetic_turn_scopes(5, 2);
        let texts = vec!["x".repeat(super::TURN_INPUT_BYTES * 2); 5];
        let languages = vec![None; 5];
        let batches = super::turn_review_batches(
            &mapping,
            &texts,
            &languages,
            &[0, 2, 4],
            Some("Keep every word"),
            None,
        )?;
        assert_eq!(batches, vec![vec![0], vec![2], vec![4]]);
        for batch in batches {
            let prompt = super::turn_review_prompt(
                &mapping,
                &texts,
                &languages,
                batch,
                Some("Keep every word"),
                None,
            );
            let value: serde_json::Value = serde_json::from_str(&prompt)?;
            assert_eq!(
                value["scopes"][0]["text"].as_str().unwrap().len(),
                texts[0].len()
            );
            assert!(prompt.len() > super::TURN_INPUT_BYTES);
        }
        assert!(
            super::turn_review_batches(&mapping, &texts, &languages, &[2, 2], None, None).is_err()
        );
        assert!(
            super::turn_review_batches(&mapping, &texts, &languages, &[5], None, None).is_err()
        );
        Ok(())
    }

    #[test]
    fn turn_transport_oversized_guard_blocks_without_truncation() -> anyhow::Result<()> {
        let mapping = synthetic_turn_scopes(1, 1);
        let texts = vec!["x".repeat(super::TURN_OUTPUT_BYTES)];
        let languages = vec![None];
        let prompt = super::turn_review_prompt(&mapping, &texts, &languages, [0], None, None);
        assert!(prompt.len() < super::TURN_INPUT_BYTES);
        let error = super::validate_turn_batch_budget(&prompt, &[0], &texts).unwrap_err();
        assert!(error.to_string().contains("scope and rules retained"));
        let texts = vec!["Short".into()];
        let rules = "rule ".repeat(super::TURN_INPUT_BYTES);
        let prompt =
            super::turn_review_prompt(&mapping, &texts, &languages, [0], Some(&rules), None);
        assert!(super::validate_turn_batch_budget(&prompt, &[0], &texts).is_err());
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&prompt)?["review_rules"],
            rules
        );
        Ok(())
    }

    #[test]
    fn conversation_bounds_retain_evidence_and_emission_fallback_without_word_times() {
        assert!(super::conversation_evidence_bounds(None, None).is_none());
        let time = crate::speaker_attribution::PresentationTime {
            start: 2.0,
            end: 3.0,
            provenance: "speech_support_envelope".into(),
            start_is_scope_boundary: false,
            end_is_scope_boundary: false,
        };
        let support = super::conversation_evidence_bounds(Some(&time), None).unwrap();
        assert_eq!(support.start, 2.0);
        assert_eq!(support.end, Some(3.0));
        assert!(support.approximate);
        let hint = super::PresentationStartHint {
            seconds: 1.5,
            provenance: "observed_tdt_emission_anchor_not_word_onset",
            source_unit: crate::speaker_attribution::UnitRef {
                source: crate::speaker_attribution::SourceRef {
                    source_id: "recognizer".into(),
                    chunk_index: 0,
                },
                unit_index: 0,
                token_byte_range: 0..1,
            },
        };
        let combined = super::conversation_evidence_bounds(Some(&time), Some(&hint)).unwrap();
        assert_eq!(combined.start, 1.5);
        assert_eq!(combined.end, Some(3.0));
        assert!(combined.approximate);
        assert_eq!(
            combined.provenance,
            "observed_tdt_emission_start_and_source_evidence_envelope"
        );
        let emission = super::conversation_evidence_bounds(None, Some(&hint)).unwrap();
        assert_eq!(emission.end, None);
        assert_eq!(emission.provenance, hint.provenance);
    }

    #[test]
    fn conversation_saved_raw_recovers_exact_request_without_legacy_selection() -> anyhow::Result<()>
    {
        let directory = tempfile::tempdir()?;
        let pending = crate::conversation_review::Pending {
            id: "conversation-v2-00007".into(),
            indices: vec![3, 4],
        };
        let raw = directory
            .path()
            .join("conversation-v2-00007.partial.response-123-4.txt");
        std::fs::write(&raw, "malformed transport")?;
        assert!(super::recover_conversation_response(directory.path(), &pending).is_err());
        assert!(
            !directory
                .path()
                .join("conversation-v2-00007.partial.json")
                .exists()
        );
        let reply = r#"{"schema_version":2,"turns":[{"source_ids":[3,4],"speakers":[],"text":"Recovered whole turn","language":"mixed","issues":[]}]}"#;
        std::fs::write(&raw, reply)?;
        let normalized = super::recover_conversation_response(directory.path(), &pending)?.unwrap();
        assert_eq!(
            normalized.file_name().unwrap(),
            "conversation-v2-00007.partial.json"
        );
        let review: crate::conversation_review::Review = super::read_json(&normalized)?;
        assert_eq!(review.turns[0].source_ids, vec![3, 4]);
        assert_eq!(std::fs::read_to_string(&raw)?, reply);
        assert!(!super::has_legacy_turn_reviews(directory.path())?);
        std::fs::write(
            directory.path().join("turn-v1-00000.partial.json"),
            "paid legacy",
        )?;
        assert!(super::has_legacy_turn_reviews(directory.path())?);
        Ok(())
    }

    #[test]
    fn conversation_render_groups_monologue_but_not_unknown_overlap_or_source_break()
    -> anyhow::Result<()> {
        let mut scopes = synthetic_turn_scopes(6, 1);
        for (id, scope) in scopes.iter_mut().enumerate() {
            scope
                .source_units
                .push(crate::speaker_attribution::UnitRef {
                    source: scope.source_refs[0].clone(),
                    unit_index: 0,
                    token_byte_range: 0..1,
                });
            if id == 5 {
                scope.source_units[0].source.source_id = "other-recognizer".into();
            }
        }
        let actors = [
            vec!["A"],
            vec!["A"],
            vec![],
            vec![],
            vec!["A", "B"],
            vec!["A"],
        ];
        let turns: Vec<_> = actors
            .into_iter()
            .enumerate()
            .map(|(id, speakers)| super::ConversationTurnExport {
                source_ids: vec![id],
                speakers: speakers.into_iter().map(str::to_owned).collect(),
                text: format!("Sentence {id}."),
                language: "mixed".into(),
                speaker_basis: None,
                issues: Vec::new(),
                presentation_provenance: "llm_source_linked_conversation_hypothesis",
                timing: None,
                start_hint: None,
                decoder_timing_evidence: None,
            })
            .collect();
        let text = super::render_conversation_turns(&turns, &scopes)?;
        assert_eq!(text.lines().count(), 5);
        assert!(
            text.lines()
                .next()
                .unwrap()
                .ends_with("A: Sentence 0. Sentence 1.")
        );
        assert_eq!(text.matches("?:").count(), 2);
        assert!(text.contains("A + B: Sentence 4."));
        assert!(!text.contains("[Gap]"));
        Ok(())
    }

    #[test]
    fn consecutive_unrecoverable_groups_render_one_marker_and_retain_all_issues()
    -> anyhow::Result<()> {
        let (scopes, _, _, _) = phrase_fixture(&[
            ("source one", &["A"], None),
            ("source two", &["A"], None),
            ("source three", &["A"], None),
            ("source four", &["A"], None),
        ]);
        let turns: Vec<_> = (0..4)
            .map(|id| super::ConversationTurnExport {
                source_ids: vec![id],
                speakers: vec!["A".into()],
                text: if id == 2 {
                    "Recoverable words.".into()
                } else {
                    String::new()
                },
                language: "mixed".into(),
                speaker_basis: None,
                issues: if id == 2 {
                    Vec::new()
                } else {
                    vec![crate::conversation_review::Issue {
                        kind: "unrecoverable_text".into(),
                        source_ids: vec![id],
                        reason: "Explicit unresolved wording".into(),
                    }]
                },
                presentation_provenance: "llm_source_linked_conversation_hypothesis",
                timing: None,
                start_hint: None,
                decoder_timing_evidence: None,
            })
            .collect();
        let text = super::render_conversation_turns(&turns, &scopes)?;
        assert!(text.ends_with("A: [неразборчиво] Recoverable words. [неразборчиво]\n"));
        assert_eq!(turns.iter().map(|t| t.issues.len()).sum::<usize>(), 3);
        assert_eq!(
            turns
                .iter()
                .flat_map(|t| &t.source_ids)
                .copied()
                .collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );
        Ok(())
    }

    #[test]
    fn legacy_uncertainty_is_not_missing_text_and_paid_decisions_are_unchanged()
    -> anyhow::Result<()> {
        let review = super::Decisions {
            segments: vec![super::Decision {
                index: 0,
                text: "  A  recoverable hypothesis  ".into(),
                language: "de".into(),
                gap: true,
                speaker_correction: None,
            }],
        };
        let before = serde_json::to_vec(&review)?;
        assert_eq!(
            super::clean_legacy_text(&review.segments[0].text),
            "A recoverable hypothesis"
        );
        assert_eq!(
            super::clean_legacy_text("literal [Gap] source label"),
            "literal [Gap] source label"
        );
        let issues = super::legacy_uncertainty_issues(&review);
        assert_eq!(issues[0].kind, "legacy_uncertainty");
        assert_eq!(issues[0].text_recoverability, "unknown");
        assert_eq!(serde_json::to_vec(&review)?, before);
        Ok(())
    }

    #[test]
    fn turn_transport_legacy_eight_scope_checkpoints_and_tail() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let texts = vec!["synthetic".to_owned(); 19];
        for (start, end) in [(0, 8), (16, 19)] {
            let decisions = super::Decisions {
                segments: (start..end)
                    .map(|index| super::Decision {
                        index,
                        text: texts[index].clone(),
                        language: "de".into(),
                        gap: false,
                        speaker_correction: None,
                    })
                    .collect(),
            };
            super::write_json(&dir.path().join(format!("{start:05}.json")), &decisions)?;
        }
        let mut accepted = super::Decisions {
            segments: Vec::new(),
        };
        super::import_legacy_turn_reviews(dir.path(), &texts, &mut accepted)?;
        let bytes = serde_json::to_vec(&accepted)?;
        super::import_legacy_turn_reviews(dir.path(), &texts, &mut accepted)?;
        assert_eq!(serde_json::to_vec(&accepted)?, bytes);
        assert_eq!(
            accepted
                .segments
                .iter()
                .map(|e| e.index)
                .collect::<Vec<_>>(),
            (0..8).chain(16..19).collect::<Vec<_>>()
        );
        accepted.segments[0].text = "conflicting edit".into();
        assert!(super::import_legacy_turn_reviews(dir.path(), &texts, &mut accepted).is_err());
        Ok(())
    }

    #[test]
    fn turn_transport_partial_checkpoint_strictness_and_replay() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("turn-v1-00000.partial.json");
        let texts = vec!["one".into(), "two".into(), String::new(), "four".into()];
        let mapping = synthetic_turn_scopes(texts.len(), 1);
        let mut accepted = super::Decisions {
            segments: Vec::new(),
        };
        std::fs::write(
            &path,
            r#"{"segments":[{"index":0,"text":"one","language":"de","gap":false},{"index":2,"text":"","language":"unknown","gap":false}]}"#,
        )?;
        assert!(
            super::accept_turn_response(&path, &[0, 2, 3], &texts, &mut accepted, &mapping)
                .is_err()
        );
        assert_eq!(accepted.segments.len(), 1);
        let checkpoint_path = dir.path().join("turn-transport.json");
        super::write_json(
            &checkpoint_path,
            &super::TurnReviewCheckpoint {
                transport_version: 1,
                context: "synthetic-context".into(),
                next_request: 1,
                accepted,
                pending: None,
            },
        )?;
        let mut checkpoint: super::TurnReviewCheckpoint = super::read_json(&checkpoint_path)?;
        // Replaying an already charged response only revalidates; no transport/usage call.
        assert!(
            super::accept_turn_response(
                &path,
                &[0, 2, 3],
                &texts,
                &mut checkpoint.accepted,
                &mapping
            )
            .is_err()
        );
        assert_eq!(checkpoint.accepted.segments.len(), 1);
        assert_eq!(checkpoint.next_request, 1);
        let done: std::collections::BTreeSet<_> = checkpoint
            .accepted
            .segments
            .iter()
            .map(|e| e.index)
            .collect();
        let missing: Vec<_> = [0, 2, 3]
            .into_iter()
            .filter(|i| !done.contains(i))
            .collect();
        assert_eq!(missing, vec![2, 3]);
        std::fs::write(
            &path,
            r#"{"segments":[{"index":2,"text":"","language":"unknown","gap":true},{"index":3,"text":"four","language":"de","gap":false}]}"#,
        )?;
        super::accept_turn_response(&path, &missing, &texts, &mut checkpoint.accepted, &mapping)?;
        assert_eq!(checkpoint.accepted.segments.len(), 3);
        for response in [
            r#"{"segments":[{"index":1,"text":"two","language":"de","gap":false}]}"#,
            r#"{"segments":[{"index":2,"text":"","language":"unknown","gap":true},{"index":2,"text":"","language":"unknown","gap":true}]}"#,
            r#"{"segments":[{"index":2,"text":"","language":"unknown","gap":true,"speaker":"actor"}]}"#,
            r#"{"segments":[{"index":2,"text":"","language":"unknown","gap":true}],"ownership":"changed"}"#,
        ] {
            std::fs::write(&path, response)?;
            assert!(
                super::accept_turn_response(
                    &path,
                    &missing,
                    &texts,
                    &mut checkpoint.accepted,
                    &mapping
                )
                .is_err()
            );
            assert_eq!(checkpoint.accepted.segments.len(), 3);
        }
        Ok(())
    }

    #[test]
    fn utterance_review_protects_ownership_and_structures_gaps() {
        let text = vec!["Guten Tag".to_owned(), String::new()];
        let valid = super::parse_scoped_review_response(
            r#"{"segments":[{"index":0,"text":"Guten Tag","language":"de","gap":true},{"index":1,"text":"","language":"unknown","gap":true}]}"#,
        ).unwrap();
        super::validate_scoped_decisions(&valid, &text, 0, 2).unwrap();
        assert!(super::parse_scoped_review_response(
            r#"{"segments":[{"index":0,"text":"Guten Tag","language":"de","gap":false,"speaker":"invented"}]}"#,
        ).is_err());
        let duplicate = super::parse_scoped_review_response(
            r#"{"segments":[{"index":0,"text":"A","language":"de","gap":false},{"index":0,"text":"B","language":"de","gap":false}]}"#,
        ).unwrap();
        assert!(super::validate_scoped_decisions(&duplicate, &text, 0, 2).is_err());
    }

    type PhraseFixtureEntry<'a> = (&'a str, &'a [&'a str], Option<(f64, f64)>);

    fn phrase_fixture(
        entries: &[PhraseFixtureEntry<'_>],
    ) -> (
        Vec<super::ScopedReviewMapping>,
        super::Decisions,
        Vec<crate::speaker_attribution::AttributedUnit>,
        super::Diarization,
    ) {
        use crate::speaker_attribution as a;
        let source = a::SourceRef {
            source_id: "original-recognition".into(),
            chunk_index: 0,
        };
        let mut scopes = Vec::new();
        let mut units = Vec::new();
        let mut decisions = Vec::new();
        let mut turns = Vec::new();
        let mut cursor = 0;
        for (index, (text, speakers, time)) in entries.iter().enumerate() {
            let reference = a::UnitRef {
                source: source.clone(),
                unit_index: index,
                token_byte_range: cursor..cursor + text.len(),
            };
            cursor += text.len() + 1;
            let speakers: Vec<_> = speakers.iter().map(|s| (*s).to_owned()).collect();
            scopes.push(super::ScopedReviewMapping {
                schema_version: 2,
                index,
                scope_id: format!("fixed-{index}"),
                source_refs: vec![source.clone()],
                local_scope_ids: vec![format!("local-{index}")],
                source_units: vec![reference.clone()],
                speakers: speakers.clone(),
                activity_island_id: (speakers.len() == 1)
                    .then(|| format!("island-{}", speakers[0])),
                flags: Vec::new(),
            });
            let interval = time.map(|(start, end)| a::AcousticInterval { start, end });
            units.push(a::AttributedUnit {
                id: format!("unit-{index}"),
                reference,
                acoustic_interval: None,
                timing_granularity: interval.map(|_| a::TimingGranularity::SpeechSupportedUnit),
                acoustic_support: interval.map(|interval| a::AcousticSupport {
                    uncertainty_envelope: interval,
                    regions: vec![interval],
                    coordinate_space: a::TimeSpace::Global,
                    provenance: a::SupportProvenance {
                        vad_revision: "fixture-vad".into(),
                        lexical_validation_revision: "fixture-mapping".into(),
                        anchor_source_id: source.source_id.clone(),
                    },
                    eligibility: a::SupportEligibility::ActorOnlyCompositeProposal,
                }),
                status: if speakers.len() == 1 {
                    a::AttributionStatus::Single
                } else {
                    a::AttributionStatus::Unaligned
                },
                speakers: speakers.clone(),
                activity: Vec::new(),
                coverage_gaps: Vec::new(),
                actor_attribution: a::ActorAttribution::Unresolved,
                presence_status: a::PresenceStatus::UnverifiedRecognition,
                kind: a::TextUnitKind::Lexical,
            });
            decisions.push(super::Decision {
                index,
                text: (*text).into(),
                language: "de".into(),
                gap: false,
                speaker_correction: None,
            });
            if let Some(interval) = interval {
                turns.extend(speakers.iter().map(|speaker| super::Turn {
                    start: interval.start,
                    end: interval.end,
                    speaker: speaker.clone(),
                }));
            }
        }
        (
            scopes,
            super::Decisions {
                segments: decisions,
            },
            units,
            super::Diarization {
                turns,
                exclusive_turns: Vec::new(),
            },
        )
    }

    #[test]
    fn reviewed_user_phrases_join_without_changing_source_or_paid_decisions() -> anyhow::Result<()>
    {
        let (scopes, reviewed, units, mut diarization) = phrase_fixture(&[
            (
                "Nein, das war gestern und ist schon wieder",
                &["speaker_2"],
                Some((55.6, 57.125)),
            ),
            ("passiert.", &[], Some((57.18, 57.925))),
            (
                "Ja, was ist geschehen?",
                &["speaker_1"],
                Some((58.16, 59.505)),
            ),
            ("Ich bedaure", &[], None),
            (
                "die vielen Ausgaben, die ich gemacht",
                &["speaker_2"],
                Some((62.36, 64.145)),
            ),
            ("habe in", &[], None),
            ("letzten Jahr.", &["speaker_2"], Some((64.48, 65.225))),
        ]);
        // Actual native boundary: the second actor joins for the final four milliseconds
        // of the unresolved suffix, while speaker_2 covers the whole justified envelope.
        diarization.turns.retain(|turn| turn.start >= 61.0);
        diarization.turns.extend([
            super::Turn {
                start: 53.161,
                end: 58.079,
                speaker: "speaker_2".into(),
            },
            super::Turn {
                start: 57.921,
                end: 60.979,
                speaker: "speaker_1".into(),
            },
        ]);
        let original_scopes = serde_json::to_vec(&scopes)?;
        let original_review = serde_json::to_vec(&reviewed)?;
        let original_units = units.clone();
        let mut hints = vec![None; scopes.len()];
        for (index, seconds) in [(0, 55.6), (3, 61.52)] {
            hints[index] = Some(super::PresentationStartHint {
                seconds,
                provenance: "observed_tdt_emission_anchor_not_word_onset",
                source_unit: scopes[index].source_units[0].clone(),
            });
        }
        let utterances =
            super::project_turn_utterances(&scopes, &reviewed, &units, &diarization, &hints)?;
        assert_eq!(
            utterances
                .iter()
                .map(|u| u.scope_indices.clone())
                .collect::<Vec<_>>(),
            [vec![0, 1], vec![2], vec![3, 4, 5, 6]]
        );
        assert_eq!(utterances[0].speakers, ["speaker_2"]);
        assert_eq!(utterances[2].speakers, ["speaker_2"]);
        assert_eq!(utterances[2].presentation[0].anchor_scope_indices, [4]);
        assert_eq!(utterances[2].presentation[2].anchor_scope_indices, [4, 6]);
        assert!(utterances[2].presentation[0].timing.is_none());
        assert!(
            !utterances[2]
                .timing
                .as_ref()
                .unwrap()
                .start_is_scope_boundary
        );
        let text = super::render_turn_utterances(&utterances, &reviewed)?;
        assert!(text.contains("speaker_2: Nein, das war gestern und ist schon wieder passiert."));
        assert!(text.contains("[~01:01–01:05] speaker_2: Ich bedaure die vielen Ausgaben, die ich gemacht habe in letzten Jahr."));
        assert_eq!(serde_json::to_vec(&scopes)?, original_scopes);
        assert_eq!(serde_json::to_vec(&reviewed)?, original_review);
        assert_eq!(units, original_units);
        Ok(())
    }

    #[test]
    fn presentation_attaches_prefix_interior_suffix_and_coalesces_continuous_actor()
    -> anyhow::Result<()> {
        let (scopes, reviewed, units, native) = phrase_fixture(&[
            ("Ich bedaure", &[], None),
            ("die Ausgaben", &["actor"], Some((1.0, 2.0))),
            ("im letzten", &[], None),
            ("Jahr", &["actor"], Some((2.2, 3.0))),
            ("bis heute.", &[], None),
            ("Das bleibt.", &["actor"], Some((3.3, 4.0))),
        ]);
        let utterances = super::project_turn_utterances(&scopes, &reviewed, &units, &native, &[])?;
        assert_eq!(utterances.len(), 1);
        assert_eq!(utterances[0].scope_indices, [0, 1, 2, 3, 4, 5]);
        assert_eq!(utterances[0].speakers, ["actor"]);
        for position in [0, 2, 4] {
            assert_eq!(
                utterances[0].presentation[position].provenance,
                "grammatical_fragment_attachment"
            );
        }
        assert!(
            super::render_turn_utterances(&utterances, &reviewed)?
                .contains("Ich bedaure die Ausgaben im letzten Jahr bis heute. Das bleibt.")
        );
        assert!(
            super::render_turn_utterances(&utterances, &reviewed)?.starts_with("[Unknown time]")
        );
        Ok(())
    }

    #[test]
    fn presentation_keeps_conflicts_overlap_distant_and_unconnected_sources_explicit()
    -> anyhow::Result<()> {
        let (scopes, reviewed, units, native) = phrase_fixture(&[
            ("Ich denke", &["a"], Some((1.0, 2.0))),
            ("aber", &[], None),
            ("Du nicht.", &["b"], Some((2.3, 3.0))),
            ("Beide", &["a", "b"], Some((3.2, 3.8))),
            ("reden.", &[], None),
            ("Weiter", &["a"], Some((4.0, 4.5))),
            ("weg.", &[], Some((10.0, 11.0))),
        ]);
        let utterances = super::project_turn_utterances(&scopes, &reviewed, &units, &native, &[])?;
        let ownership: Vec<_> = utterances.iter().flat_map(|u| &u.presentation).collect();
        assert!(ownership[1].speakers.is_empty());
        assert_eq!(ownership[3].speakers, ["a", "b"]);
        assert!(ownership[4].speakers.is_empty());
        assert!(ownership[6].speakers.is_empty());
        assert_eq!(
            utterances
                .iter()
                .flat_map(|u| &u.scope_indices)
                .copied()
                .collect::<Vec<_>>(),
            (0..7).collect::<Vec<_>>()
        );
        let (mut scopes, reviewed, units, native) =
            phrase_fixture(&[("Weiter", &["a"], Some((1.0, 2.0))), ("hier.", &[], None)]);
        scopes[1].source_units[0].source.source_id = "different-source".into();
        let groups = super::project_turn_utterances(&scopes, &reviewed, &units, &native, &[])?;
        assert_eq!(groups.len(), 2);
        assert!(groups[1].speakers.is_empty());
        Ok(())
    }

    #[test]
    fn presentation_rejects_intervening_native_actor_and_unbounded_unknown_ownership()
    -> anyhow::Result<()> {
        let (scopes, reviewed, units, mut native) = phrase_fixture(&[
            ("Der Satz", &["a"], Some((1.0, 1.5))),
            ("geht", &[], None),
            ("weiter.", &["a"], Some((2.0, 2.5))),
        ]);
        native.turns.push(super::Turn {
            start: 1.6,
            end: 1.9,
            speaker: "b".into(),
        });
        let groups = super::project_turn_utterances(&scopes, &reviewed, &units, &native, &[])?;
        assert!(
            groups
                .iter()
                .flat_map(|g| &g.presentation)
                .find(|p| p.index == 1)
                .unwrap()
                .speakers
                .is_empty()
        );
        let (scopes, reviewed, units, native) = phrase_fixture(&[
            ("Ein Satz", &["a"], Some((1.0, 2.0))),
            (
                "eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn",
                &[],
                None,
            ),
        ]);
        let groups = super::project_turn_utterances(&scopes, &reviewed, &units, &native, &[])?;
        assert_eq!(groups.len(), 2);
        assert!(groups[1].speakers.is_empty());
        Ok(())
    }

    #[test]
    fn presentation_coactive_competitor_requires_full_fragment_candidate_coverage()
    -> anyhow::Result<()> {
        let (scopes, reviewed, units, _) = phrase_fixture(&[
            ("Es", &["a"], Some((1.0, 1.5))),
            ("bleibt.", &[], Some((1.5, 2.5))),
        ]);
        let native = super::Diarization {
            turns: vec![
                super::Turn {
                    start: 1.6,
                    end: 1.8,
                    speaker: "b".into(),
                },
                super::Turn {
                    start: 1.3,
                    end: 1.9,
                    speaker: "a".into(),
                },
                super::Turn {
                    start: 1.0,
                    end: 1.4,
                    speaker: "a".into(),
                },
            ],
            exclusive_turns: Vec::new(),
        };
        // Competing activity is entirely coactive, but candidate activity does not locate
        // the complete unresolved support envelope. Its silence tail is not ownership evidence.
        let groups = super::project_turn_utterances(&scopes, &reviewed, &units, &native, &[])?;
        assert_eq!(groups.len(), 1);
        assert!(groups[0].speakers.is_empty());
        assert_eq!(groups[0].scope_indices, [0, 1]);
        assert_eq!(groups[0].speaker_candidates, ["a", "b"]);
        assert_eq!(groups[0].presentation[0].speakers, ["a"]);
        assert!(groups[0].presentation[1].speakers.is_empty());
        assert_eq!(groups[0].presentation[1].provenance, "unresolved");
        Ok(())
    }

    #[test]
    fn unfinished_overlap_phrase_does_not_borrow_the_next_single_actor() -> anyhow::Result<()> {
        let (scopes, reviewed, units, native) = phrase_fixture(&[
            (
                "Gestern",
                &["speaker_1", "speaker_2"],
                Some((53.36, 53.665)),
            ),
            ("Sie,", &[], None),
            (
                "meine Damen",
                &["speaker_1", "speaker_2"],
                Some((54.12, 54.705)),
            ),
            ("und Herren,", &[], None),
            (
                "Nein, das war gestern und ist schon wieder",
                &["speaker_2"],
                Some((55.6, 57.125)),
            ),
            ("passiert.", &[], Some((57.18, 57.925))),
            (
                "Ja, was ist geschehen?",
                &["speaker_1"],
                Some((58.16, 59.505)),
            ),
        ]);
        let original = serde_json::to_vec(&scopes)?;
        let groups = super::project_turn_utterances(&scopes, &reviewed, &units, &native, &[])?;
        assert_eq!(
            groups
                .iter()
                .map(|group| group.scope_indices.clone())
                .collect::<Vec<_>>(),
            [vec![0, 1, 2, 3], vec![4, 5], vec![6]]
        );
        assert!(groups[0].speakers.is_empty());
        assert_eq!(groups[0].speaker_candidates, ["speaker_1", "speaker_2"]);
        assert_eq!(
            groups[0].presentation_provenance,
            "ambiguous_grammatical_phrase"
        );
        assert_eq!(
            groups[0].presentation[0].speakers,
            ["speaker_1", "speaker_2"]
        );
        assert!(groups[0].presentation[3].speakers.is_empty());
        assert_eq!(groups[0].presentation[3].provenance, "unresolved");
        assert_eq!(groups[1].speakers, ["speaker_2"]);
        assert_eq!(groups[2].speakers, ["speaker_1"]);
        let text = super::render_turn_utterances(&groups, &reviewed)?;
        assert!(text.contains("?: Gestern Sie, meine Damen und Herren,"));
        assert!(text.contains("speaker_2: Nein, das war gestern und ist schon wieder passiert."));
        assert!(!text.contains("speaker_2: und Herren,"));
        assert_eq!(serde_json::to_vec(&scopes)?, original);
        Ok(())
    }

    #[test]
    fn uncertain_vehicle_sentence_preserves_scoped_actors_and_question_answer_boundaries()
    -> anyhow::Result<()> {
        let (scopes, reviewed, units, mut native) = phrase_fixture(&[
            ("Das ist", &[], None),
            ("das Auto, das", &["speaker_2"], Some((66.46, 67.03))),
            ("ich", &[], None),
            ("gekauft", &["speaker_2"], Some((67.32, 67.825))),
            ("habe, das ist noch alle", &[], None),
            ("viel kauft", &["speaker_2"], Some((68.86, 70.905))),
            ("gewesen.", &[], Some((71.385, 71.545))),
            ("Was meinst du?", &["speaker_1"], Some((72.0, 73.0))),
            ("Das Auto.", &["speaker_2"], Some((74.0, 75.0))),
        ]);
        native.turns.push(super::Turn {
            start: 68.0,
            end: 68.5,
            speaker: "speaker_1".into(),
        });
        let original = serde_json::to_vec(&scopes)?;
        let original_units = units.clone();
        let groups = super::project_turn_utterances(&scopes, &reviewed, &units, &native, &[])?;
        assert_eq!(
            groups
                .iter()
                .map(|group| group.scope_indices.clone())
                .collect::<Vec<_>>(),
            [vec![0, 1, 2, 3, 4, 5, 6], vec![7], vec![8]]
        );
        assert!(groups[0].speakers.is_empty());
        assert_eq!(groups[0].speaker_candidates, ["speaker_1", "speaker_2"]);
        for position in [1, 3, 5] {
            assert_eq!(groups[0].presentation[position].speakers, ["speaker_2"]);
        }
        assert!(groups[0].presentation[4].speakers.is_empty());
        assert_eq!(groups[0].presentation[4].provenance, "unresolved");
        assert_eq!(groups[1].speakers, ["speaker_1"]);
        assert_eq!(groups[2].speakers, ["speaker_2"]);
        let text = super::render_turn_utterances(&groups, &reviewed)?;
        assert!(text.contains(
            "?: Das ist das Auto, das ich gekauft habe, das ist noch alle viel kauft gewesen."
        ));
        assert!(text.contains("speaker_1: Was meinst du?"));
        assert!(text.contains("speaker_2: Das Auto."));
        assert_eq!(serde_json::to_vec(&scopes)?, original);
        assert_eq!(units, original_units);
        Ok(())
    }

    #[test]
    fn same_island_monologue_keeps_natural_pauses_but_exclusive_actor_change_splits()
    -> anyhow::Result<()> {
        let (scopes, reviewed, units, _) = phrase_fixture(&[
            ("Wir sprechen weiter.", &["actor"], Some((0.75, 20.25))),
            ("Jetzt folgt der Schluss.", &["actor"], Some((35.6, 120.9))),
        ]);
        let mut native = super::Diarization {
            turns: vec![super::Turn {
                start: 0.5,
                end: 121.0,
                speaker: "actor".into(),
            }],
            exclusive_turns: Vec::new(),
        };
        let hints = vec![
            Some(super::PresentationStartHint {
                seconds: 0.75,
                provenance: "observed_tdt_emission_anchor_not_word_onset",
                source_unit: scopes[0].source_units[0].clone(),
            }),
            None,
        ];
        let groups = super::project_turn_utterances(&scopes, &reviewed, &units, &native, &hints)?;
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].scope_indices, [0, 1]);
        assert_eq!(groups[0].speakers, ["actor"]);
        assert_eq!(groups[0].timing.as_ref().unwrap().start, 0.75);
        assert_eq!(groups[0].timing.as_ref().unwrap().end, 120.9);
        assert_eq!(
            super::render_turn_utterances(&groups, &reviewed)?,
            "[~00:00–02:00] actor: Wir sprechen weiter. Jetzt folgt der Schluss.\n"
        );
        native.turns = vec![
            super::Turn {
                start: 0.5,
                end: 20.5,
                speaker: "actor".into(),
            },
            super::Turn {
                start: 25.0,
                end: 30.0,
                speaker: "other".into(),
            },
            super::Turn {
                start: 35.0,
                end: 121.0,
                speaker: "actor".into(),
            },
        ];
        let groups = super::project_turn_utterances(&scopes, &reviewed, &units, &native, &hints)?;
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].scope_indices, [0]);
        assert_eq!(groups[1].scope_indices, [1]);
        Ok(())
    }

    #[test]
    fn consecutive_monologue_sentences_cross_islands_and_keep_one_time_range() -> anyhow::Result<()>
    {
        let (mut mapping, reviewed, units, _) = phrase_fixture(&[
            (
                "Мне надо структуру делать.",
                &["speaker_1"],
                Some((188.0, 195.0)),
            ),
            (
                "При первичной консультации нужна структура,",
                &["speaker_1"],
                Some((201.0, 205.0)),
            ),
            ("хотя бы минимальная.", &["speaker_1"], Some((207.0, 216.0))),
            (
                "Где пишу про пациента.",
                &["speaker_1"],
                Some((218.0, 222.0)),
            ),
            ("И план терапии.", &["speaker_1"], Some((235.0, 246.0))),
            (
                "Можно по-разному делать.",
                &["speaker_1"],
                Some((257.0, 258.0)),
            ),
            ("Вопрос?", &["speaker_2"], Some((260.0, 262.0))),
            ("Ответ.", &["speaker_1"], Some((263.0, 266.0))),
        ]);
        for (index, scope) in mapping.iter_mut().enumerate() {
            scope.activity_island_id = Some(format!("different-island-{index}"));
        }
        let native = super::Diarization {
            turns: vec![
                super::Turn {
                    start: 188.0,
                    end: 258.0,
                    speaker: "speaker_1".into(),
                },
                super::Turn {
                    start: 260.0,
                    end: 262.0,
                    speaker: "speaker_2".into(),
                },
                super::Turn {
                    start: 263.0,
                    end: 266.0,
                    speaker: "speaker_1".into(),
                },
            ],
            exclusive_turns: Vec::new(),
        };
        let hints = vec![Some(super::PresentationStartHint {
            seconds: 188.0,
            provenance: "observed_tdt_emission_anchor_not_word_onset",
            source_unit: mapping[0].source_units[0].clone(),
        })];
        let paragraphs =
            super::project_turn_utterances(&mapping, &reviewed, &units, &native, &hints)?;
        assert_eq!(paragraphs.len(), 3);
        assert_eq!(paragraphs[0].scope_indices, [0, 1, 2, 3, 4, 5]);
        assert_eq!(paragraphs[0].timing.as_ref().unwrap().start, 188.0);
        assert_eq!(paragraphs[0].timing.as_ref().unwrap().end, 258.0);
        let txt = super::render_turn_utterances(&paragraphs, &reviewed)?;
        assert!(txt.starts_with(
            "[~03:08–04:18] speaker_1: Мне надо структуру делать. При первичной консультации"
        ));
        assert_eq!(txt.lines().count(), 3);
        Ok(())
    }

    #[test]
    fn untimed_grammatical_fragment_keeps_same_island_phrase_across_pause() -> anyhow::Result<()> {
        let (scopes, reviewed, units, _) = phrase_fixture(&[
            ("Ich habe gekauft", &["actor"], Some((66.46, 67.825))),
            ("habe in", &[], None),
            ("letzten Jahr.", &["actor"], Some((68.86, 69.485))),
        ]);
        let native = super::Diarization {
            turns: vec![super::Turn {
                start: 60.191,
                end: 70.239,
                speaker: "actor".into(),
            }],
            exclusive_turns: Vec::new(),
        };
        let groups = super::project_turn_utterances(&scopes, &reviewed, &units, &native, &[])?;
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].scope_indices, [0, 1, 2]);
        assert_eq!(groups[0].speakers, ["actor"]);
        assert_eq!(
            groups[0].presentation[1].provenance,
            "grammatical_fragment_attachment"
        );
        assert!(scopes[1].speakers.is_empty());
        Ok(())
    }

    #[test]
    fn presentation_minute_precision_and_missing_evidence_do_not_invent_boundaries()
    -> anyhow::Result<()> {
        use crate::speaker_attribution as a;
        assert_eq!(
            super::format_presentation_range(Some(59.999), Some(3600.123), false),
            "[00:59–60:00]"
        );
        assert_eq!(
            super::format_presentation_range(Some(6000.999), None, true),
            "[~100:00]"
        );
        assert_eq!(
            super::format_presentation_range(None, None, false),
            "[Unknown time]"
        );
        assert_eq!(
            super::format_presentation_range(Some(f64::NAN), Some(1.0), false),
            "[Unknown time]"
        );
        let (scopes, reviewed, mut units, native) = phrase_fixture(&[("Hallo.", &["actor"], None)]);
        units[0].acoustic_interval = Some(a::AcousticInterval {
            start: 59.999,
            end: 3600.123,
        });
        units[0].timing_granularity = Some(a::TimingGranularity::VerifiedWord);
        let groups = super::project_turn_utterances(&scopes, &reviewed, &units, &native, &[])?;
        assert_eq!(
            super::render_turn_utterances(&groups, &reviewed)?,
            "[00:59–60:00] actor: Hallo.\n"
        );
        units[0].acoustic_interval = None;
        let groups = super::project_turn_utterances(&scopes, &reviewed, &units, &native, &[])?;
        assert!(groups[0].timing.is_none());
        assert_eq!(
            super::render_turn_utterances(&groups, &reviewed)?,
            "[Unknown time] actor: Hallo.\n"
        );
        let hints = vec![Some(super::PresentationStartHint {
            seconds: 59.999,
            provenance: "observed_tdt_emission_anchor_not_word_onset",
            source_unit: scopes[0].source_units[0].clone(),
        })];
        let groups = super::project_turn_utterances(&scopes, &reviewed, &units, &native, &hints)?;
        assert_eq!(
            super::render_turn_utterances(&groups, &reviewed)?,
            "[~00:59] actor: Hallo.\n"
        );
        Ok(())
    }

    #[test]
    fn optional_contextual_speaker_correction_is_validated_without_rewriting_acoustics()
    -> anyhow::Result<()> {
        let (scopes, mut reviewed, units, native) = phrase_fixture(&[
            ("Frage?", &["a"], Some((1.0, 2.0))),
            ("Ich antworte.", &[], None),
            ("Weiter.", &["b"], Some((3.0, 4.0))),
            ("Beide.", &["a", "b"], Some((4.2, 4.5))),
        ]);
        let legacy = serde_json::to_value(&reviewed)?;
        assert!(legacy["segments"][1].get("speaker_correction").is_none());
        let prompt = super::turn_review_prompt(
            &scopes,
            &reviewed
                .segments
                .iter()
                .map(|d| d.text.clone())
                .collect::<Vec<_>>(),
            &vec![None; scopes.len()],
            [1],
            None,
            None,
        );
        let prompt: serde_json::Value = serde_json::from_str(&prompt)?;
        assert_eq!(prompt["known_speakers"], serde_json::json!(["a", "b"]));
        assert_eq!(prompt["context_scopes"][0]["text"], "Frage?");
        assert_eq!(prompt["context_scopes"][1]["text"], "Weiter.");
        let parsed = super::parse_scoped_review_response(
            r#"{"segments":[{"index":1,"text":"Ich antworte.","language":"de","gap":false,"speaker_correction":{"speaker":"b","reason":"Answer continues the next speaker's context"}}]}"#,
        )?;
        reviewed.segments[1] = parsed.segments[0].clone();
        super::validate_speaker_corrections(&reviewed, &scopes)?;
        let groups = super::project_turn_utterances(&scopes, &reviewed, &units, &native, &[])?;
        let correction = groups
            .iter()
            .flat_map(|g| &g.presentation)
            .find(|p| p.index == 1)
            .unwrap();
        assert_eq!(correction.speakers, ["b"]);
        assert_eq!(correction.provenance, "llm_contextual_speaker_correction");
        assert!(scopes[1].speakers.is_empty());
        assert!(units[1].speakers.is_empty());
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("paid-scope-response.json");
        let texts: Vec<_> = reviewed.segments.iter().map(|d| d.text.clone()).collect();
        let mut accepted = super::Decisions {
            segments: Vec::new(),
        };
        super::write_json(&path, &parsed)?;
        super::accept_turn_response(&path, &[1], &texts, &mut accepted, &scopes)?;
        let paid_bytes = serde_json::to_vec(&accepted)?;
        super::accept_turn_response(&path, &[1], &texts, &mut accepted, &scopes)?;
        assert_eq!(serde_json::to_vec(&accepted)?, paid_bytes);
        let mut conflicting: serde_json::Value = serde_json::to_value(&parsed)?;
        conflicting["segments"][0]["speaker_correction"]["speaker"] = serde_json::json!("a");
        super::write_json(&path, &conflicting)?;
        assert!(super::accept_turn_response(&path, &[1], &texts, &mut accepted, &scopes).is_err());
        assert_eq!(serde_json::to_vec(&accepted)?, paid_bytes);
        for (index, speaker, reason) in [
            (1, "unknown", "context"),
            (1, "b", ""),
            (3, "unknown", "context"),
        ] {
            let mut invalid: super::Decisions =
                serde_json::from_value(serde_json::to_value(&reviewed)?)?;
            invalid.segments[index].speaker_correction = Some(super::SpeakerCorrection {
                speaker: speaker.into(),
                reason: reason.into(),
            });
            assert!(super::validate_speaker_corrections(&invalid, &scopes).is_err());
        }
        for response in [
            r#"{"segments":[{"index":1,"text":"x","language":"de","gap":false,"speaker_correction":{"speaker":["a"],"reason":"context"}}]}"#,
            r#"{"segments":[{"index":1,"text":"x","language":"de","gap":false,"speaker_correction":{"speaker":"a","reason":"context","ownership":"changed"}}]}"#,
            r#"{"segments":[{"index":1,"text":"x","language":"de","gap":false,"source_units":[]}] }"#,
        ] {
            assert!(super::parse_scoped_review_response(response).is_err());
        }
        Ok(())
    }

    #[test]
    fn single_label_monologue_correction_is_explicit_and_preserves_original_evidence()
    -> anyhow::Result<()> {
        let (mapping, mut reviewed, units, native) = phrase_fixture(&[
            (
                "Система создаёт документ.",
                &["speaker_1"],
                Some((1.0, 2.0)),
            ),
            ("Пациент видит запись.", &["speaker_1"], Some((2.0, 3.0))),
            (
                "Документ содержит сведения.",
                &["speaker_1"],
                Some((3.0, 4.0)),
            ),
            ("Он указывает дату, время", &["speaker_2"], Some((4.0, 5.0))),
            ("и текст какой-то.", &["speaker_2"], Some((5.0, 6.0))),
            (
                "Эти сведения сохраняются.",
                &["speaker_1"],
                Some((6.0, 7.0)),
            ),
            ("Так работает документ.", &["speaker_1"], Some((7.0, 8.0))),
            ("Можно изменить дату?", &["speaker_2"], Some((8.0, 9.0))),
            ("Да, можно.", &["speaker_1"], Some((9.0, 10.0))),
        ]);
        let original_mapping = serde_json::to_vec(&mapping)?;
        let original_units = units.clone();
        let original_native = serde_json::to_vec(&native)?;
        let texts: Vec<_> = reviewed.segments.iter().map(|d| d.text.clone()).collect();
        let uncorrected =
            super::project_turn_utterances(&mapping, &reviewed, &units, &native, &[])?;
        for presentation in uncorrected.iter().flat_map(|g| &g.presentation) {
            assert_eq!(presentation.speakers, mapping[presentation.index].speakers);
        }
        let prompt: serde_json::Value = serde_json::from_str(&super::turn_review_prompt(
            &mapping,
            &texts,
            &vec![None; mapping.len()],
            [3, 4],
            None,
            None,
        ))?;
        for scope in prompt["scopes"].as_array().unwrap() {
            assert_eq!(
                scope["speaker_candidates"],
                serde_json::json!(["speaker_1", "speaker_2"])
            );
            let anchors = scope["speaker_anchor_indices"].as_array().unwrap();
            assert!(anchors.contains(&serde_json::json!(2)));
            assert!(anchors.contains(&serde_json::json!(5)));
        }
        let context: Vec<_> = prompt["context_scopes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s["index"].as_u64().unwrap() as usize)
            .collect();
        assert_eq!(context, [0, 1, 2, 5, 6, 7, 8]);
        let parsed = super::parse_scoped_review_response(
            r#"{"segments":[{"index":3,"text":"Он указывает дату, время","language":"ru","gap":false,"speaker_correction":{"speaker":"speaker_1","reason":"Scopes 2 and 5 continue speaker_1's explanation of the document; Он refers back to that document, not a reply."}},{"index":4,"text":"и текст какой-то.","language":"ru","gap":false,"speaker_correction":{"speaker":"speaker_1","reason":"Completes the list begun in scope 3 between speaker_1 anchors 2 and 5."}}]}"#,
        )?;
        let dir = tempfile::tempdir()?;
        let reply = dir.path().join("single-replacement.json");
        super::write_json(&reply, &parsed)?;
        let mut accepted = super::Decisions {
            segments: Vec::new(),
        };
        super::accept_turn_response(&reply, &[3, 4], &texts, &mut accepted, &mapping)?;
        let accepted_bytes = serde_json::to_vec(&accepted)?;
        super::accept_turn_response(&reply, &[3, 4], &texts, &mut accepted, &mapping)?;
        assert_eq!(serde_json::to_vec(&accepted)?, accepted_bytes);
        for decision in accepted.segments {
            let index = decision.index;
            reviewed.segments[index] = decision;
        }
        let corrected = super::project_turn_utterances(&mapping, &reviewed, &units, &native, &[])?;
        assert_eq!(corrected[0].scope_indices, [0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(corrected[0].speakers, ["speaker_1"]);
        assert_eq!(corrected[1].scope_indices, [7]);
        assert_eq!(corrected[1].speakers, ["speaker_2"]);
        assert_eq!(corrected[2].scope_indices, [8]);
        for presentation in corrected.iter().flat_map(|g| &g.presentation) {
            if [3, 4].contains(&presentation.index) {
                assert_eq!(presentation.provenance, "llm_contextual_speaker_correction");
            } else {
                assert_eq!(presentation.speakers, mapping[presentation.index].speakers);
            }
        }
        assert_eq!(
            reviewed
                .segments
                .iter()
                .map(|d| d.text.clone())
                .collect::<Vec<_>>(),
            texts
        );
        assert_eq!(serde_json::to_vec(&mapping)?, original_mapping);
        assert_eq!(units, original_units);
        assert_eq!(serde_json::to_vec(&native)?, original_native);
        Ok(())
    }

    #[test]
    fn semantic_replacement_accepts_known_distant_actors_but_rejects_unknown_ids()
    -> anyhow::Result<()> {
        let (mut mapping, mut response, _, _) = phrase_fixture(&[
            ("Beginning.", &["a"], None),
            ("Mislabelled", &["b"], None),
            ("continuation.", &["b"], None),
            ("Conclusion.", &["a"], None),
            ("Unrelated actor.", &["c"], None),
        ]);
        response.segments[1].speaker_correction = Some(super::SpeakerCorrection {
            speaker: "a".into(),
            reason: "Continuation between a anchors 0 and 3".into(),
        });
        super::validate_speaker_corrections(&response, &mapping)?;
        response.segments[1]
            .speaker_correction
            .as_mut()
            .unwrap()
            .speaker = "unknown".into();
        assert!(super::validate_speaker_corrections(&response, &mapping).is_err());
        response.segments[1]
            .speaker_correction
            .as_mut()
            .unwrap()
            .speaker = "a".into();
        mapping[0].source_units[0].source.source_id = "unrelated-left".into();
        mapping[3].source_units[0].source.source_id = "unrelated-right".into();
        super::validate_speaker_corrections(&response, &mapping)?;
        mapping[1].speakers.clear();
        super::validate_speaker_corrections(&response, &mapping)?;
        let mut entries = vec![("Anchor.", &["a"][..], None)];
        entries.extend(
            (0..super::PRESENTATION_MAX_FRAGMENT_WORDS + 1)
                .map(|_| ("Long assigned run.", &["b"][..], None)),
        );
        let (mapping, mut response, _, _) = phrase_fixture(&entries);
        let index = mapping.len() - 1;
        response.segments[index].speaker_correction = Some(super::SpeakerCorrection {
            speaker: "a".into(),
            reason: "Actor a exists elsewhere".into(),
        });
        super::validate_speaker_corrections(&response, &mapping)?;
        let texts: Vec<_> = response.segments.iter().map(|d| d.text.clone()).collect();
        let prompt: serde_json::Value = serde_json::from_str(&super::turn_review_prompt(
            &mapping,
            &texts,
            &vec![None; mapping.len()],
            [index],
            None,
            None,
        ))?;
        assert_eq!(
            prompt["scopes"][0]["speaker_candidates"],
            serde_json::json!(["a", "b"])
        );
        Ok(())
    }

    #[test]
    fn dialogue_answers_can_use_actor_context_across_questions_without_reassigning_by_default()
    -> anyhow::Result<()> {
        let (mapping, mut response, units, native) = phrase_fixture(&[
            ("Nee.", &["patient"], None),
            ("Haben Sie ein Gerät zu Hause?", &["doctor"], None),
            ("Wahrscheinlich schon.", &[], None),
            ("Es wäre sinnvoll.", &["doctor"], None),
            ("Ja.", &[], None),
            ("Messen Sie morgen.", &["doctor"], None),
            ("Mache ich.", &["patient"], None),
        ]);
        let originals = serde_json::to_vec(&mapping)?;
        let uncorrected =
            super::project_turn_utterances(&mapping, &response, &units, &native, &[])?;
        assert!(
            uncorrected
                .iter()
                .flat_map(|p| &p.presentation)
                .all(|s| s.provenance != "llm_contextual_speaker_correction")
        );
        for index in [2, 4] {
            response.segments[index].speaker_correction = Some(super::SpeakerCorrection {
                speaker: "patient".into(),
                reason: "Answer to the doctor's question in the supplied conversation context"
                    .into(),
            });
        }
        super::validate_speaker_corrections(&response, &mapping)?;
        let texts: Vec<_> = response.segments.iter().map(|d| d.text.clone()).collect();
        let prompt: serde_json::Value = serde_json::from_str(&super::turn_review_prompt(
            &mapping,
            &texts,
            &vec![None; mapping.len()],
            [2, 4],
            None,
            None,
        ))?;
        assert!(
            prompt["scopes"][0]["speaker_candidates"]
                .as_array()
                .unwrap()
                .contains(&serde_json::json!("patient"))
        );
        assert!(
            prompt["context_scopes"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s["index"] == 0)
        );
        let corrected = super::project_turn_utterances(&mapping, &response, &units, &native, &[])?;
        assert!(
            corrected
                .iter()
                .flat_map(|p| &p.presentation)
                .filter(|s| [2, 4].contains(&s.index))
                .all(|s| s.speakers == ["patient"])
        );
        assert_eq!(serde_json::to_vec(&mapping)?, originals);
        Ok(())
    }

    #[test]
    fn monologue_review_context_crosses_transport_and_source_window_boundaries()
    -> anyhow::Result<()> {
        let entries: Vec<_> = (0..11)
            .map(|index| {
                (
                    "Complete sentence.",
                    if [4, 5].contains(&index) {
                        &["b"][..]
                    } else {
                        &["a"][..]
                    },
                    None,
                )
            })
            .collect();
        let (mut mapping, _, _, _) = phrase_fixture(&entries);
        for (index, scope) in mapping.iter_mut().enumerate() {
            scope.source_units[0].source.chunk_index = index / 4;
            scope.source_refs[0].chunk_index = index / 4;
        }
        let texts = vec!["Complete sentence. ".repeat(35); mapping.len()];
        let languages = vec![None; mapping.len()];
        let indices: Vec<_> = (0..mapping.len()).collect();
        let batches =
            super::turn_review_batches(&mapping, &texts, &languages, &indices, None, None)?;
        assert!(batches.len() > 1);
        let batch = batches.iter().find(|batch| batch.contains(&4)).unwrap();
        let prompt = super::turn_review_prompt(
            &mapping,
            &texts,
            &languages,
            batch.iter().copied(),
            None,
            None,
        );
        assert!(prompt.len() <= super::TURN_INPUT_BYTES);
        let value: serde_json::Value = serde_json::from_str(&prompt)?;
        let scope = value["scopes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["index"] == 4)
            .unwrap();
        assert_eq!(scope["speaker_candidates"], serde_json::json!(["a", "b"]));
        for anchor in [3, 6] {
            if !batch.contains(&anchor) {
                assert!(
                    value["context_scopes"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|s| s["index"] == anchor)
                );
            }
        }
        assert!(!batch.contains(&3) || !batch.contains(&6));
        let presented: std::collections::BTreeSet<_> = value["context_scopes"]
            .as_array()
            .unwrap()
            .iter()
            .chain(value["scopes"].as_array().unwrap())
            .map(|s| s["index"].as_u64().unwrap() as usize)
            .collect();
        assert!(presented.contains(&2) && presented.contains(&7));
        assert_eq!(batches.concat(), indices);
        Ok(())
    }

    #[test]
    fn monologue_context_is_byte_bounded_without_truncating_protected_scopes() -> anyhow::Result<()>
    {
        let entries: Vec<_> = (0..41)
            .map(|index| {
                (
                    "Whole scope.",
                    if index == 20 { &["b"][..] } else { &["a"][..] },
                    None,
                )
            })
            .collect();
        let (mapping, _, _, _) = phrase_fixture(&entries);
        let mut texts = vec!["Whole sentence. ".repeat(90); mapping.len()];
        texts[19] = "Left anchor.".into();
        texts[20] = "Mislabelled fragment.".into();
        texts[21] = "Right anchor.".into();
        let prompt = super::turn_review_prompt(
            &mapping,
            &texts,
            &vec![None; mapping.len()],
            [20],
            None,
            None,
        );
        assert!(prompt.len() <= super::TURN_INPUT_BYTES);
        let value: serde_json::Value = serde_json::from_str(&prompt)?;
        let context = value["context_scopes"].as_array().unwrap();
        assert!(context.len() > 2);
        assert!(context.len() < 2 * super::PRESENTATION_MAX_FRAGMENT_WORDS);
        let mut presented = std::collections::BTreeSet::from([20]);
        for scope in context {
            let index = scope["index"].as_u64().unwrap() as usize;
            assert!(index.abs_diff(20) <= super::PRESENTATION_MAX_FRAGMENT_WORDS);
            assert_eq!(scope["text"], texts[index]);
            presented.insert(index);
        }
        let first = *presented.first().unwrap();
        let last = *presented.last().unwrap();
        assert_eq!(presented, (first..=last).collect());
        assert_eq!(value["scopes"][0]["text"], texts[20]);
        Ok(())
    }

    #[test]
    fn overlap_context_crosses_unresolved_fragments_and_recovers_saved_reply() -> anyhow::Result<()>
    {
        let (mut mapping, mut reply, _, _) = phrase_fixture(&[
            ("Нет, только", &["a", "b"], None),
            ("у", &[], None),
            ("первичного,", &[], None),
            ("только у", &[], None),
            ("первичного,", &["a"], None),
            ("Другая реплика.", &["b"], None),
        ]);
        reply.segments[0].speaker_correction = Some(super::SpeakerCorrection {
            speaker: "a".into(),
            reason:
                "The contiguous continuation through scopes 1–3 reaches single speaker a at scope 4"
                    .into(),
        });
        super::validate_speaker_corrections(&reply, &mapping)?;
        let texts: Vec<_> = reply.segments.iter().map(|d| d.text.clone()).collect();
        let prompt: serde_json::Value = serde_json::from_str(&super::turn_review_prompt(
            &mapping,
            &texts,
            &vec![None; mapping.len()],
            [0],
            None,
            None,
        ))?;
        assert_eq!(
            prompt["scopes"][0]["speaker_candidates"],
            serde_json::json!(["a", "b"])
        );
        assert!(
            prompt["context_scopes"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s["index"] == 4)
        );
        let dir = tempfile::tempdir()?;
        super::write_json(&dir.path().join("turn-v1-00005.partial.json"), &reply)?;
        let mut checkpoint = super::TurnReviewCheckpoint {
            transport_version: 1,
            context: "bound-context".into(),
            next_request: 6,
            accepted: super::Decisions {
                segments: reply.segments[1..].to_vec(),
            },
            pending: None,
        };
        super::recover_last_turn_response(dir.path(), &mut checkpoint, &texts, &mapping)?;
        assert_eq!(checkpoint.accepted.segments.len(), reply.segments.len());
        assert!(
            checkpoint
                .accepted
                .segments
                .iter()
                .any(|d| d.index == 0 && d.speaker_correction.is_some())
        );
        super::recover_last_turn_response(dir.path(), &mut checkpoint, &texts, &mapping)?;
        assert_eq!(checkpoint.accepted.segments.len(), reply.segments.len());
        mapping[2].speakers = vec!["b".into()];
        super::validate_speaker_corrections(&reply, &mapping)?;
        mapping[2].speakers.clear();
        mapping[2].source_units[0].source.source_id = "unrelated".into();
        super::validate_speaker_corrections(&reply, &mapping)?;
        Ok(())
    }

    #[test]
    fn same_speaker_confirmation_recovers_text_without_changing_acoustic_presentation()
    -> anyhow::Result<()> {
        let (mut mapping, mut response, units, native) = phrase_fixture(&[
            ("Пациент либо", &["speaker_1"], Some((1.0, 2.0))),
            ("продолжает.", &["speaker_2"], Some((3.0, 4.0))),
        ]);
        let baseline = serde_json::to_value(super::project_turn_utterances(
            &mapping,
            &response,
            &units,
            &native,
            &[],
        )?)?;
        response.segments[0].speaker_correction = Some(super::SpeakerCorrection {
            speaker: "speaker_1".into(),
            reason: "Continues the same speaker's thought".into(),
        });
        super::validate_speaker_corrections(&response, &mapping)?;
        let confirmed = serde_json::to_value(super::project_turn_utterances(
            &mapping,
            &response,
            &units,
            &native,
            &[],
        )?)?;
        assert_eq!(confirmed, baseline);
        let dir = tempfile::tempdir()?;
        super::write_json(&dir.path().join("turn-v1-00028.partial.json"), &response)?;
        let mut checkpoint = super::TurnReviewCheckpoint {
            transport_version: 1,
            context: "unchanged".into(),
            next_request: 29,
            accepted: super::Decisions {
                segments: vec![response.segments[1].clone()],
            },
            pending: None,
        };
        let texts: Vec<_> = response.segments.iter().map(|d| d.text.clone()).collect();
        super::recover_last_turn_response(dir.path(), &mut checkpoint, &texts, &mapping)?;
        assert_eq!(checkpoint.accepted.segments.len(), 2);
        assert_eq!(
            checkpoint
                .accepted
                .segments
                .iter()
                .find(|d| d.index == 0)
                .unwrap()
                .text,
            "Пациент либо"
        );
        response.segments[0]
            .speaker_correction
            .as_mut()
            .unwrap()
            .speaker = "unknown".into();
        mapping[1].source_units[0].source.source_id = "unrelated".into();
        assert!(super::validate_speaker_corrections(&response, &mapping).is_err());
        Ok(())
    }

    #[test]
    fn scoped_gap_duplicates_use_boolean_or_and_preserve_other_fields() -> anyhow::Result<()> {
        for (flags, expected) in [
            (r#""gap":false,"gap":true"#, true),
            (r#""gap":true,"gap":false"#, true),
            (r#""gap":false,"gap":false"#, false),
            (r#""gap":true,"gap":true"#, true),
            (r#""gap":false,"gap":true,"gap":false"#, true),
            (r#""gap":false"#, false),
        ] {
            let response = format!(
                r#"{{"segments":[{{"index":431,"text":"  Arznein. Und ich ","language":"de",{flags},"speaker_correction":{{"speaker":"speaker_2","reason":"  Continues the prior reply.  "}}}}]}}"#
            );
            let parsed = super::parse_scoped_review_response(&response)?;
            assert_eq!(parsed.segments.len(), 1);
            let decision = &parsed.segments[0];
            assert_eq!(decision.index, 431);
            assert_eq!(decision.text, "  Arznein. Und ich ");
            assert_eq!(decision.language, "de");
            assert_eq!(decision.gap, expected, "{flags}");
            let correction = decision.speaker_correction.as_ref().unwrap();
            assert_eq!(correction.speaker, "speaker_2");
            assert_eq!(correction.reason, "  Continues the prior reply.  ");
        }
        Ok(())
    }

    #[test]
    fn scoped_missing_gap_is_unknown_without_changing_content() -> anyhow::Result<()> {
        let parsed = super::parse_scoped_review_response(
            r#"{"segments":[{"index":243,"text":"почему спрашиваю, я","language":"ru"},{"index":251,"text":"меня это","language":"ru","speaker_correction":{"speaker":"speaker_2","reason":"Продолжает ответ пациентки."}}]}"#,
        )?;
        assert_eq!(parsed.segments.len(), 2);
        assert_eq!(parsed.segments[0].index, 243);
        assert_eq!(parsed.segments[0].text, "почему спрашиваю, я");
        assert_eq!(parsed.segments[0].language, "ru");
        assert!(parsed.segments[0].gap);
        assert!(parsed.segments[0].speaker_correction.is_none());
        assert_eq!(parsed.segments[1].index, 251);
        assert_eq!(parsed.segments[1].text, "меня это");
        assert_eq!(parsed.segments[1].language, "ru");
        assert!(parsed.segments[1].gap);
        let correction = parsed.segments[1].speaker_correction.as_ref().unwrap();
        assert_eq!(correction.speaker, "speaker_2");
        assert_eq!(correction.reason, "Продолжает ответ пациентки.");
        Ok(())
    }

    #[test]
    fn scoped_gap_normalization_rejects_wrong_types_even_after_true() {
        for field in [
            r#""gap":"true""#,
            r#""gap":null"#,
            r#""gap":1"#,
            r#""gap":[]"#,
            r#""gap":{}"#,
            r#""gap":true,"gap":"false""#,
            r#""gap":true,"gap":null"#,
            r#""gap":true,"gap":0"#,
            r#""gap":false,"gap":"true""#,
        ] {
            let response =
                format!(r#"{{"segments":[{{"index":0,"text":"x","language":"de",{field}}}]}}"#);
            assert!(
                super::parse_scoped_review_response(&response).is_err(),
                "{field}"
            );
        }
    }

    #[test]
    fn scoped_gap_normalization_rejects_other_schema_violations() {
        for response in [
            r#"{"segments":[{"index":0,"index":0,"text":"x","language":"de"}]}"#,
            r#"{"segments":[{"index":0,"text":"x","text":"x","language":"de"}]}"#,
            r#"{"segments":[{"index":0,"text":"x","language":"de","language":"de"}]}"#,
            r#"{"segments":[{"index":0,"text":"x","language":"de","speaker_correction":null,"speaker_correction":null}]}"#,
            r#"{"segments":[{"index":0,"text":"x","language":"de","speaker_correction":{"speaker":"a","reason":"context"},"speaker_correction":{"speaker":"a","reason":"context"}}]}"#,
            r#"{"segments":[{"index":0,"text":"x","language":"de","speaker_correction":{"speaker":"a","speaker":"a","reason":"context"}}]}"#,
            r#"{"segments":[{"index":0,"text":"x","language":"de","speaker_correction":{"speaker":"a","reason":"context","reason":"context"}}]}"#,
            r#"{"segments":[],"segments":[]}"#,
            r#"{"segments":[],"ownership":"changed"}"#,
            r#"{"segments":[{"index":0,"text":"x","language":"de","speaker":"a"}]}"#,
            r#"{"segments":[{"index":0,"text":"x","language":"de","source_units":[]}]}"#,
            r#"{"segments":[{"index":0,"text":"x","language":"de","speaker_correction":{"speaker":"a","reason":"context","ownership":"changed"}}]}"#,
            r#"{"segments":[{"index":"0","text":"x","language":"de"}]}"#,
            r#"{"segments":[{"index":0,"text":true,"language":"de"}]}"#,
            r#"{"segments":[{"index":0,"text":"x","language":null}]}"#,
            r#"{"segments":[{"index":0,"text":"x","language":"de","speaker_correction":{"speaker":[],"reason":"context"}}]}"#,
            r#"{"segments":[{"index":0,"text":"x","language":"de","speaker_correction":{"speaker":"a","reason":false}}]}"#,
            r#"{"segments":[{"text":"x","language":"de"}]}"#,
            r#"{"segments":[{"index":0,"language":"de"}]}"#,
            r#"{"segments":[{"index":0,"text":"x"}]}"#,
            r#"{"segments":[[0,"x","de",true,null]]}"#,
            r#"{"segments":[{"index":0,"text":"x","language":"de"}]}{"segments":[]}"#,
            r#"{"segments":[{"index":0,"text":"x","language":"de"}]} trailing prose"#,
        ] {
            assert!(
                super::parse_scoped_review_response(response).is_err(),
                "{response}"
            );
        }
    }

    #[test]
    fn pending_raw_recovery_normalizes_gaps_and_preserves_original_bytes() -> anyhow::Result<()> {
        for flags in [
            r#", "gap":false,"gap":true"#,
            r#", "gap":true,"gap":false"#,
            "",
        ] {
            let temp = tempfile::tempdir()?;
            let pending = super::TurnReviewPending {
                id: "turn-v1-00014".into(),
                indices: vec![431],
            };
            let raw = temp.path().join("turn-v1-00014.partial.response-123-1.txt");
            let content = format!(
                "\r\n{{\"segments\":[{{\"index\":431,\"text\":\"Arznein. Und ich \",\"language\":\"de\"{flags}}}]}}\n"
            );
            fs::write(&raw, &content)?;
            let output = super::recover_pending_turn_response(temp.path(), &pending)?.unwrap();
            let recovered = super::parse_scoped_review_response(&fs::read_to_string(&output)?)?;
            assert_eq!(recovered.segments.len(), 1);
            assert_eq!(recovered.segments[0].index, 431);
            assert_eq!(recovered.segments[0].text, "Arznein. Und ich ");
            assert_eq!(recovered.segments[0].language, "de");
            assert!(recovered.segments[0].gap);
            assert!(recovered.segments[0].speaker_correction.is_none());
            assert_eq!(fs::read(&raw)?, content.as_bytes());
        }
        Ok(())
    }

    #[test]
    fn final_transport_envelopes_preserve_json_and_reject_trailing_payloads() -> anyhow::Result<()>
    {
        let json = r#"{"segments":[{"index":0,"text":"literal </final> inside text","language":"de","gap":false}]}"#;
        for response in [
            json.to_owned(),
            format!("{json}</final>"),
            format!("<final>{json}</final>"),
            format!("<final>\n```json\n{json}\n```\n</final>"),
        ] {
            let parsed = super::parse_scoped_review_response(&response)?;
            assert_eq!(parsed.segments[0].text, "literal </final> inside text");
            assert_eq!(parsed.segments[0].index, 0);
        }
        for response in [
            format!("{json} prose</final>"),
            format!("{json}{json}</final>"),
            format!("<final>{json}"),
            format!("{json}</final></final>"),
            format!("<analysis>{json}</analysis>"),
        ] {
            assert!(super::parse_scoped_review_response(&response).is_err());
        }
        Ok(())
    }

    #[test]
    fn pending_raw_recovery_is_bound_to_request_and_preserves_original() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let pending = super::TurnReviewPending {
            id: "turn-v1-00015".into(),
            indices: vec![0],
        };
        let raw = temp.path().join("turn-v1-00015.partial.response-123-1.txt");
        let content = r#"{"segments":[{"index":0,"text":"Paid answer","language":"de","gap":false}]}</final>"#;
        fs::write(&raw, content)?;
        let output = super::recover_pending_turn_response(temp.path(), &pending)?.unwrap();
        let accepted = super::parse_scoped_review_response(&fs::read_to_string(&output)?)?;
        assert_eq!(accepted.segments[0].text, "Paid answer");
        assert_eq!(fs::read_to_string(&raw)?, content);
        fs::remove_file(&output)?;
        fs::write(
            temp.path().join("turn-v1-00015.partial.response-124-2.txt"),
            content,
        )?;
        assert!(super::recover_pending_turn_response(temp.path(), &pending).is_err());
        fs::remove_file(temp.path().join("turn-v1-00015.partial.response-124-2.txt"))?;
        let wrong = super::TurnReviewPending {
            id: pending.id,
            indices: vec![1],
        };
        assert!(super::recover_pending_turn_response(temp.path(), &wrong).is_err());
        assert!(!output.exists());
        Ok(())
    }

    #[test]
    #[ignore = "local saved-reply recovery smoke; requires SHUM_SAVED_REVIEW_PROJECT or SHUM_SAVED_REVIEW_PROJECTS"]
    fn recover_actual_saved_overlap_reply_without_provider() -> anyhow::Result<()> {
        use anyhow::Context;
        let roots: Vec<_> = match std::env::var_os("SHUM_SAVED_REVIEW_PROJECTS") {
            Some(paths) => std::env::split_paths(&paths).collect(),
            None => vec![PathBuf::from(
                std::env::var_os("SHUM_SAVED_REVIEW_PROJECT")
                    .context("set SHUM_SAVED_REVIEW_PROJECT or SHUM_SAVED_REVIEW_PROJECTS")?,
            )],
        };
        anyhow::ensure!(!roots.is_empty(), "no saved review project roots supplied");
        for root in roots {
            let mapping: Vec<super::ScopedReviewMapping> =
                super::read_json(&root.join("review-flags.json"))?;
            let mut hypotheses = BTreeMap::new();
            for unit in mapping.iter().flat_map(|scope| &scope.source_units) {
                if !hypotheses.contains_key(&unit.source) {
                    let hypothesis: Hypothesis = super::read_json(
                        &root
                            .join(&unit.source.source_id)
                            .join(format!("{:05}.json", unit.source.chunk_index)),
                    )?;
                    hypotheses.insert(unit.source.clone(), hypothesis);
                }
            }
            let mut texts = Vec::with_capacity(mapping.len());
            for scope in &mapping {
                let mut text = String::new();
                for unit in &scope.source_units {
                    let hypothesis = hypotheses.get(&unit.source).context("missing ASR source")?;
                    text.push_str(
                        hypothesis
                            .text
                            .get(unit.token_byte_range.clone())
                            .context("saved scope is not an exact canonical UTF-8 range")?,
                    );
                }
                texts.push(text);
            }
            let mut checkpoint: super::TurnReviewCheckpoint =
                super::read_json(&root.join("reviews/turn-transport.json"))?;
            let before = checkpoint.accepted.segments.len();
            let existing: Vec<_> = checkpoint
                .accepted
                .segments
                .iter()
                .map(serde_json::to_vec)
                .collect::<std::result::Result<_, _>>()?;
            let existing_indices: BTreeSet<_> = checkpoint
                .accepted
                .segments
                .iter()
                .map(|decision| decision.index)
                .collect();
            if checkpoint.pending.is_none() {
                let last = checkpoint
                    .next_request
                    .checked_sub(1)
                    .context("no saved request")?;
                let path = root
                    .join("reviews")
                    .join(format!("turn-v1-{last:05}.partial.json"));
                let saved = super::parse_scoped_review_response(&fs::read_to_string(&path)?)?;
                let expected_new = saved
                    .segments
                    .iter()
                    .filter(|d| !existing_indices.contains(&d.index))
                    .count();
                assert!(expected_new > 0);
                super::recover_last_turn_response(
                    &root.join("reviews"),
                    &mut checkpoint,
                    &texts,
                    &mapping,
                )?;
                assert_eq!(checkpoint.accepted.segments.len(), before + expected_new);
                for (previous, accepted) in existing.iter().zip(&checkpoint.accepted.segments) {
                    assert_eq!(previous, &serde_json::to_vec(accepted)?);
                }
                println!(
                    "Recovered {} saved semantic corrections: {before} -> {}; no provider invoked",
                    root.display(),
                    checkpoint.accepted.segments.len()
                );
                continue;
            }
            let pending = checkpoint
                .pending
                .take()
                .context("no pending saved reply")?;
            let new_count = pending
                .indices
                .iter()
                .filter(|index| !existing_indices.contains(*index))
                .count();
            let temp = tempfile::tempdir()?;
            let prefix = format!("{}.partial.response-", pending.id);
            let mut originals = Vec::new();
            for entry in fs::read_dir(root.join("reviews"))? {
                let entry = entry?;
                if entry
                    .file_name()
                    .to_str()
                    .is_some_and(|name| name.starts_with(&prefix) && name.ends_with(".txt"))
                {
                    let original = entry.path();
                    let copy = temp.path().join(entry.file_name());
                    let bytes = fs::read(&original)?;
                    fs::copy(&original, &copy)?;
                    originals.push((original, copy, bytes));
                }
            }
            let normalized = super::recover_pending_turn_response(temp.path(), &pending)?
                .context("raw reply not recovered")?;
            assert_eq!(originals.len(), 1);
            let raw_decisions =
                super::parse_scoped_review_response(std::str::from_utf8(&originals[0].2)?)?;
            let recovered = super::parse_scoped_review_response(&fs::read_to_string(&normalized)?)?;
            assert_eq!(
                serde_json::to_vec(&recovered)?,
                serde_json::to_vec(&raw_decisions)?
            );
            super::validate_scoped_subset(&recovered, &texts, &pending.indices)?;
            super::validate_speaker_corrections(&recovered, &mapping)?;
            super::accept_turn_response(
                &normalized,
                &pending.indices,
                &texts,
                &mut checkpoint.accepted,
                &mapping,
            )?;
            assert_eq!(checkpoint.accepted.segments.len(), before + new_count);
            for (previous, accepted) in existing.iter().zip(&checkpoint.accepted.segments) {
                assert_eq!(*previous, serde_json::to_vec(accepted)?);
            }
            for decision in &recovered.segments {
                let accepted = checkpoint
                    .accepted
                    .segments
                    .iter()
                    .find(|accepted| accepted.index == decision.index)
                    .context("pending scope was not accepted")?;
                assert_eq!(serde_json::to_vec(accepted)?, serde_json::to_vec(decision)?);
            }
            assert!(pending.indices.iter().all(|index| {
                checkpoint
                    .accepted
                    .segments
                    .iter()
                    .any(|decision| decision.index == *index)
            }));
            for (original, copy, bytes) in &originals {
                assert_eq!(&fs::read(original)?, bytes);
                assert_eq!(&fs::read(copy)?, bytes);
            }
            let gap_indices: Vec<_> = recovered
                .segments
                .iter()
                .filter(|decision| decision.gap)
                .map(|decision| decision.index)
                .collect();
            println!(
                "Recovered {} pending {}: {} raw scopes, {} uncertain scopes {:?}; accepted {before} -> {} ({new_count} new); original bytes and existing decisions preserved; no provider invoked",
                root.display(),
                pending.id,
                recovered.segments.len(),
                gap_indices.len(),
                gap_indices,
                checkpoint.accepted.segments.len()
            );
        }
        Ok(())
    }

    #[test]
    fn contextual_overlap_fragment_becomes_one_phrase_without_erasing_acoustic_conflict()
    -> anyhow::Result<()> {
        let (scopes, mut reviewed, units, mut native) = phrase_fixture(&[
            ("Es hat", &["speaker_1", "speaker_2"], Some((129.1, 129.4))),
            (
                "gestern angefangen, komm her.",
                &["speaker_2"],
                Some((129.5, 130.8)),
            ),
            ("Andere Stimme.", &["speaker_3"], Some((132.0, 133.0))),
        ]);
        let original_scopes = serde_json::to_vec(&scopes)?;
        let original_units = units.clone();
        let uncorrected = super::project_turn_utterances(&scopes, &reviewed, &units, &native, &[])?;
        assert_eq!(uncorrected[0].speakers, ["speaker_1", "speaker_2"]);
        let response = super::parse_scoped_review_response(
            r#"{"segments":[{"index":0,"text":"Es hat","language":"de","gap":false,"speaker_correction":{"speaker":"speaker_2","reason":"Es hat is the grammatical beginning of the adjacent speaker_2 sentence gestern angefangen, komm her."}}]}"#,
        )?;
        let temp = tempfile::tempdir()?;
        let reply = temp.path().join("reply.json");
        super::write_json(&reply, &response)?;
        let texts: Vec<_> = reviewed.segments.iter().map(|d| d.text.clone()).collect();
        let mut accepted = super::Decisions {
            segments: Vec::new(),
        };
        super::accept_turn_response(&reply, &[0], &texts, &mut accepted, &scopes)?;
        reviewed.segments[0] = accepted.segments.remove(0);
        native.turns = vec![
            super::Turn {
                start: 129.0,
                end: 129.45,
                speaker: "speaker_1".into(),
            },
            super::Turn {
                start: 129.5,
                end: 131.0,
                speaker: "speaker_2".into(),
            },
        ];
        let hints = vec![
            Some(super::PresentationStartHint {
                seconds: 129.1,
                provenance: "observed_tdt_emission_anchor_not_word_onset",
                source_unit: scopes[0].source_units[0].clone(),
            }),
            None,
            None,
        ];
        let grouped = super::project_turn_utterances(&scopes, &reviewed, &units, &native, &hints)?;
        assert_eq!(grouped[0].scope_indices, [0, 1]);
        assert_eq!(grouped[0].speakers, ["speaker_2"]);
        assert_eq!(
            grouped[0].presentation[0].provenance,
            "llm_contextual_speaker_correction"
        );
        assert!(
            super::render_turn_utterances(&grouped, &reviewed)?
                .contains("[~02:09–02:10] speaker_2: Es hat gestern angefangen, komm her.\n")
        );
        assert_eq!(serde_json::to_vec(&scopes)?, original_scopes);
        assert_eq!(units, original_units);
        reviewed.segments[0]
            .speaker_correction
            .as_mut()
            .unwrap()
            .speaker = "speaker_3".into();
        assert!(super::validate_speaker_corrections(&reviewed, &scopes).is_err());
        reviewed.segments[0]
            .speaker_correction
            .as_mut()
            .unwrap()
            .speaker = "speaker_1".into();
        super::validate_speaker_corrections(&reviewed, &scopes)?;
        Ok(())
    }

    #[test]
    fn emission_start_hints_validate_original_bytes_audio_and_do_not_create_ends()
    -> anyhow::Result<()> {
        use crate::speaker_attribution as a;
        let temp = tempfile::tempdir()?;
        let wav = temp.path().join("source.wav");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&32036u32.to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&16000u32.to_le_bytes());
        bytes.extend_from_slice(&32000u32.to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&32000u32.to_le_bytes());
        bytes.resize(32044, 0);
        fs::write(&wav, bytes)?;
        let text = "Ich bedaure Käufe";
        let source_ref = a::SourceRef {
            source_id: "recognition".into(),
            chunk_index: 0,
        };
        let hypothesis: Hypothesis = serde_json::from_value(serde_json::json!({
            "text": text, "language": "de",
        }))?;
        let sources = [a::AsrSource {
            reference: source_ref.clone(),
            hypothesis: &hypothesis,
            window: a::AcousticInterval {
                start: 10.0,
                end: 11.0,
            },
        }];
        let groups = [("recognition".into(), hypothesis.clone())];
        let metadata_path = temp.path().join("source.alignment.json");
        let tdt = crate::utterance_pipeline::TdtInput {
            path: &metadata_path,
            source_id: "recognition",
            source_text: text,
            model_manifest: temp.path(),
        };
        let inputs = [crate::utterance_pipeline::ChunkInput {
            directory: temp.path(),
            chunk_index: 0,
            wav: &wav,
            global_offset: 10.0,
            hypotheses: &groups,
            tdt: Some(&tdt),
            recording_language: None,
        }];
        let mut metadata = serde_json::json!({
            "schema_version": 1, "kind": "tdt_token_emission_anchors",
            "source_text_sha256": hex::encode(sha2::Sha256::digest(text.as_bytes())),
            "audio": {"sha256": super::hash_file(&wav)?, "sample_rate": 16000, "duration_seconds": 1.0},
            "coordinates": {"unit": "seconds", "origin": "input_wav_start", "window_start": 0.0,
                "window_end": 1.0, "global_offset": 0.0},
            "token_text_mapping": {"status": "exact", "range_unit": "utf8_bytes"},
            "tokens": [
                {"token": "Ich ", "text_byte_range": [0,4], "emission_seconds": 0.1},
                {"token": "bedaure ", "text_byte_range": [4,12], "emission_seconds": 0.4},
                {"token": "Käufe", "text_byte_range": [12,18], "emission_seconds": 0.7},
            ]
        });
        super::write_json(&metadata_path, &metadata)?;
        let (mut scopes, _, _, _) = phrase_fixture(&[(text, &[], None)]);
        scopes[0].source_refs = vec![source_ref.clone()];
        scopes[0].source_units = crate::utterance_pipeline::canonical_text_ranges(text)
            .into_iter()
            .enumerate()
            .map(|(unit_index, (token_byte_range, _))| a::UnitRef {
                source: source_ref.clone(),
                unit_index,
                token_byte_range,
            })
            .collect();
        let hints = super::presentation_start_hints(&scopes, &sources, &inputs)?;
        assert_eq!(hints[0].as_ref().unwrap().seconds, 10.1);
        assert_eq!(
            hints[0].as_ref().unwrap().source_unit,
            scopes[0].source_units[0]
        );
        scopes[0].source_units[0].token_byte_range.end += 1;
        assert!(super::presentation_start_hints(&scopes, &sources, &inputs)?[0].is_none());
        metadata["tokens"][1]["emission_seconds"] = serde_json::json!(0.05);
        super::write_json(&metadata_path, &metadata)?;
        assert!(super::presentation_start_hints(&scopes, &sources, &inputs).is_err());
        metadata["tokens"][1]["emission_seconds"] = serde_json::json!(0.4);
        metadata["audio"]["sha256"] = serde_json::json!("different-audio");
        super::write_json(&metadata_path, &metadata)?;
        assert!(super::presentation_start_hints(&scopes, &sources, &inputs).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires SHUM_SINGLE_PRIMELINE_FIXTURE_DIR with saved public corrected long project"]
    fn actual_saved_long_turn_review_assembly() -> anyhow::Result<()> {
        use anyhow::Context;
        let project = PathBuf::from(std::env::var("SHUM_SINGLE_PRIMELINE_FIXTURE_DIR")?)
            .join("enabled-cli/projects/public-30min-fresh-corrected");
        let locals: Vec<serde_json::Value> =
            super::read_json(&project.join("reviews/scopes.json"))?;
        let mut prepared = Vec::new();
        for local in locals {
            let mut local = local;
            local["schema_version"] = serde_json::json!(2);
            local["source_refs"] = serde_json::json!([local["source_ref"]]);
            local["local_scope_ids"] = serde_json::json!([local["scope_id"]]);
            let mapping: super::ScopedReviewMapping = serde_json::from_value(local)?;
            let source = &mapping.source_refs[0];
            let hypothesis: Hypothesis = super::read_json(
                &project
                    .join(&source.source_id)
                    .join(format!("{:05}.json", source.chunk_index)),
            )?;
            assert!(mapping.source_units.windows(2).all(|pair| {
                pair[0].source == pair[1].source
                    && pair[0].token_byte_range.end == pair[1].token_byte_range.start
            }));
            let first = mapping.source_units.first().unwrap();
            let last = mapping.source_units.last().unwrap();
            let text = hypothesis
                .text
                .get(first.token_byte_range.start..last.token_byte_range.end)
                .context("saved scope is not an exact canonical UTF-8 range")?
                .to_owned();
            prepared.push(super::PreparedReviewScope {
                mapping,
                text,
                language: hypothesis.language,
            });
        }
        let before: Vec<_> = prepared
            .iter()
            .flat_map(|scope| scope.mapping.source_units.clone())
            .collect();
        let turns = super::assemble_turn_review_scopes(prepared.clone());
        let after: Vec<_> = turns
            .iter()
            .flat_map(|scope| scope.mapping.source_units.clone())
            .collect();
        assert_eq!(before, after);
        assert_eq!(prepared.len(), 238);
        assert_eq!(turns.len(), 219);
        assert_eq!(
            turns
                .iter()
                .filter(|turn| turn.mapping.source_refs.len() > 1)
                .count(),
            19
        );
        let repeated = super::assemble_turn_review_scopes(prepared);
        assert_eq!(
            serde_json::to_vec(&turns.iter().map(|turn| &turn.mapping).collect::<Vec<_>>())?,
            serde_json::to_vec(
                &repeated
                    .iter()
                    .map(|turn| &turn.mapping)
                    .collect::<Vec<_>>()
            )?
        );
        eprintln!(
            "Saved long project: 238 local scopes -> 219 protected pre-review turns, 19 cross-window associations; all {} original unit references retained in order",
            before.len()
        );
        Ok(())
    }

    #[test]
    fn turn_review_preserves_crosswindow_context_and_intervening_barriers() -> anyhow::Result<()> {
        use crate::speaker_attribution::{SourceRef, UnitRef};
        let make = |index: usize, text: &str, island: Option<&str>, speakers: &[&str]| {
            let reference = SourceRef {
                source_id: "opaque-selected-source".into(),
                chunk_index: index,
            };
            super::PreparedReviewScope {
                mapping: super::ScopedReviewMapping {
                    schema_version: 2,
                    index,
                    scope_id: format!("local-{index}"),
                    source_refs: vec![reference.clone()],
                    local_scope_ids: vec![format!("local-{index}")],
                    source_units: vec![UnitRef {
                        source: reference,
                        unit_index: 0,
                        token_byte_range: 0..text.len(),
                    }],
                    speakers: speakers
                        .iter()
                        .map(|speaker| (*speaker).to_owned())
                        .collect(),
                    activity_island_id: island.map(str::to_owned),
                    flags: vec![
                        if island.is_some() {
                            "SourceSupported"
                        } else {
                            "LocalUnresolved"
                        }
                        .into(),
                    ],
                },
                text: text.into(),
                language: None,
            }
        };
        let turns = super::assemble_turn_review_scopes(vec![
            make(0, "Über die Chancen,", Some("island-a"), &["actor-a"]),
            make(1, "Chancen und Filme.", Some("island-a"), &["actor-a"]),
            make(2, "Ja.", Some("reply"), &["actor-b"]),
            make(3, "Weiter.", Some("island-a"), &["actor-a"]),
            make(4, "Beide.", Some("overlap"), &["actor-a", "actor-b"]),
            make(5, "Unklar!", None, &[]),
            make(6, "Danach.", Some("island-a"), &["actor-a"]),
        ]);
        assert_eq!(turns.len(), 6);
        assert_eq!(turns[0].text, "Über die Chancen, Chancen und Filme.");
        assert_eq!(turns[0].mapping.source_refs.len(), 2);
        assert_eq!(turns[0].mapping.source_units.len(), 2);
        assert_eq!(turns[0].mapping.local_scope_ids, ["local-0", "local-1"]);
        assert_eq!(
            turns
                .iter()
                .map(|turn| turn.text.as_str())
                .collect::<Vec<_>>(),
            [
                "Über die Chancen, Chancen und Filme.",
                "Ja.",
                "Weiter.",
                "Beide.",
                "Unklar!",
                "Danach."
            ]
        );
        let mapping: Vec<_> = turns.iter().map(|turn| turn.mapping.clone()).collect();
        let text: Vec<_> = turns.iter().map(|turn| turn.text.clone()).collect();
        let reviewed = super::Decisions {
            segments: text
                .iter()
                .enumerate()
                .map(|(index, text)| super::Decision {
                    index,
                    text: text.clone(),
                    language: "de".into(),
                    gap: false,
                    speaker_correction: None,
                })
                .collect(),
        };
        let grouped = super::project_turn_utterances(
            &mapping,
            &reviewed,
            &[],
            &super::Diarization {
                turns: Vec::new(),
                exclusive_turns: Vec::new(),
            },
            &[],
        )?;
        assert_eq!(
            grouped
                .iter()
                .flat_map(|turn| &turn.scope_indices)
                .copied()
                .collect::<Vec<_>>(),
            (0..6).collect::<Vec<_>>()
        );
        assert!(
            grouped
                .iter()
                .any(|turn| turn.speakers == ["actor-a", "actor-b"])
        );
        assert!(grouped.iter().any(|turn| turn.speakers.is_empty()));
        let prompt =
            super::turn_review_prompt(&mapping, &text, &vec![None; text.len()], 0..1, None, None);
        let projection: serde_json::Value = serde_json::from_str(&prompt)?;
        assert_eq!(projection["scopes"].as_array().unwrap().len(), 1);
        assert!(projection["scopes"][0].get("sources").is_none());
        assert!(projection["scopes"][0].get("scope_id").is_none());
        assert_eq!(mapping[0].source_refs.len(), 2);
        assert!(projection["scopes"][0].get("source_units").is_none());
        assert!(projection["scopes"][0].get("start").is_none());
        let temp = tempfile::tempdir()?;
        let script = temp.path().join("review.py");
        fs::write(
            &script,
            r#"import json,pathlib,sys
p=json.load(sys.stdin)
assert len(p['scopes'])==1
assert p['scopes'][0]['text']=='Über die Chancen, Chancen und Filme.'
pathlib.Path(sys.argv[1]).write_text(json.dumps({'segments':[{'index':0,'text':p['scopes'][0]['text'],'language':'de','gap':False}]}))
"#,
        )?;
        let config = serde_json::from_value(serde_json::json!({
            "program":"python3","args":[script,"{output}"],"provider":"custom","enabled":true
        }))?;
        let output = temp.path().join("review.json");
        crate::llm::review(&config, &prompt, &output, &temp.path().join("stderr"))?;
        let decisions = super::parse_scoped_review_response(&fs::read_to_string(output)?)?;
        super::validate_scoped_decisions(&decisions, &text, 0, 1)?;
        assert_eq!(decisions.segments[0].text, text[0]);
        Ok(())
    }

    #[test]
    fn utterance_workflow_single_opaque_source_targets_resume_and_exports() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path();
        let package = root.join("packages/alignment");
        fs::create_dir_all(&package)?;
        for name in ["__init__.py", "core.py", "backends.py"] {
            fs::write(package.join(name), "")?;
        }
        fs::write(
            package.join("worker.py"),
            r#"import argparse,hashlib,json,pathlib,re
p=argparse.ArgumentParser()
p.add_argument('--batch-request')
p.add_argument('--progress-events',action='store_true');a=p.parse_args()
batch=json.loads(pathlib.Path(a.batch_request).read_text());resources=batch['resources']
with pathlib.Path(a.batch_request).with_name('launches').open('a') as f:f.write('launch\n')
for entry in batch['requests']:
    if a.progress_events:
        print(json.dumps({'event':'progress','key':entry['key'],'operation':'runtime_load'}),flush=True)
    r=entry['request']
    sources=[]
    for s in r['sources']:
        refs=[{'kind':'lexical' if m.group().isalnum() else 'format',
               'text':m.group(),'char_range':[m.start(),m.end()],
               'byte_range':[len(s['text'][:m.start()].encode()),len(s['text'][:m.end()].encode())]}
              for m in re.finditer(r'\w+|[^\w]+',s['text'])]
        units=[dict(ref,index=i,word_start=None,word_end=None,candidate_proposals=[],
                    speech_support_regions=[],global_speech_support_regions=[],
                    uncertainty_envelope=None,global_uncertainty_envelope=None,
                    quality_rejections=['synthetic_unresolved'],presenceUnverified=True,
                    timestamp_precision='unresolved')
               for i,ref in enumerate(ref for ref in refs if ref['kind']=='lexical')]
        sources.append(dict(s,format_refs=refs,units=units))
    result={'schema_version':1,'kind':'canonical_acoustic_support','audio':r['audio'],
            'coordinates':{'unit':'seconds','origin':'input_wav_start',
                           'global_offset':r['audio']['global_offset']},
            'warnings':[],'presenceUnverified':True,'certified_word_timing_count':0,
            'sources':sources,'model_provenance':{key:resources.get(key) for key in
               ('mms','vad','whisper','xlsr','runtime_packages','calibration')}}
    encoded=json.dumps(result).encode();pathlib.Path(entry['output']).write_bytes(encoded)
    print(json.dumps({'key':entry['key'],'output_sha256':hashlib.sha256(encoded).hexdigest()}),flush=True)
"#,
        )?;
        let resource = root.join("resources.json");
        super::write_json(
            &resource,
            &serde_json::json!({
                "schema_version":1, "mms":{"sha256":"a".repeat(64)},
                "vad":{"sha256":"b".repeat(64)}, "score_boundary":-8.0,
                "calibration":{"provenance":"synthetic"}, "language_codes":{}, "runtime_packages":{}
            }),
        )?;
        let asr = root.join("asr.py");
        fs::write(
            &asr,
            r#"import argparse,hashlib,json,pathlib,sys
p=argparse.ArgumentParser()
for key in ('engine','model','threads'):p.add_argument('--'+key)
p.add_argument('--onnx-model')
p.add_argument('--alignment-metadata',action='store_true')
p.add_argument('--serve',action='store_true');a=p.parse_args()
with pathlib.Path(__file__).with_name('asr-launches').open('a') as f:f.write('launch\n')
for line in sys.stdin:
 r=json.loads(line);response={'text':'Guten Tag','language':None,'segments':[]}
 if a.alignment_metadata:
  assert pathlib.Path(r['output']).is_absolute()
  pathlib.Path(r['output']+'.alignment.json').write_text(json.dumps({'source_text_sha256':hashlib.sha256(response['text'].encode()).hexdigest()}))
 if 'index' in r:response['index']=r['index']
 print(json.dumps(response),flush=True)
"#,
        )?;
        let dia = root.join("dia.py");
        fs::write(
            &dia,
            r#"import argparse,json,pathlib
p=argparse.ArgumentParser()
for key in ('model','input','output','threads'):p.add_argument('--'+key)
a=p.parse_args();pathlib.Path(a.output).write_text(json.dumps({'turns':[],'exclusive_turns':[]}))
"#,
        )?;
        let llm = root.join("llm.py");
        fs::write(
            &llm,
            r#"import json,pathlib,sys
p=json.load(sys.stdin)
with pathlib.Path(__file__).with_name('llm-launches').open('a') as f:f.write('launch\n')
if p.get('review_contract') == 'conversation-v2':
 reply={'schema_version':2,'turns':[{'source_ids':[s['id'] for s in p['sources']],'speakers':p['sources'][0]['speakers'],'text':' '.join(s['text'] for s in p['sources']),'language':'de','issues':[]}]}
else:
 reply={'segments':[{'index':s['index'],'text':s['text'],'language':'de','gap':False} for s in p['scopes']]}
pathlib.Path(sys.argv[1]).write_text(json.dumps(reply))
"#,
        )?;
        let mut models = Vec::new();
        for role in ["opaque-source", "diarization"] {
            let directory = root.join(role);
            fs::create_dir_all(&directory)?;
            fs::write(directory.join("weights"), b"synthetic")?;
            super::write_json(
                &directory.join(".shum-manifest.json"),
                &serde_json::json!({
                    "repo":role, "revision":"test", "files":{"weights":super::hash_file(&directory.join("weights"))?}
                }),
            )?;
            models.push(ModelSpec {
                role: role.into(),
                repo: role.into(),
                revision: "test".into(),
                path: directory,
            });
        }
        let mut config: Config = serde_json::from_value(serde_json::json!({
            "models":models, "asr":{"opaque-source":{"program":"python3","script":asr,"engine":"whisper","threads":1}},
            "diarization":{"program":"python3","script":dia,"threads":1},
            "llm":{"program":"python3","args":[llm,"{output}"],"provider":"custom","enabled":true},
            "alignment":{"program":"python3","package_root":package.parent(),"resources":resource}
        }))?;
        config.storage.keep_working_data = true;
        config.asr_selection = Some(vec!["opaque-source".into()]);
        config.resources.reserve_mib = 0;
        config
            .resources
            .estimated_peak_mib
            .insert("opaque-source".into(), 1);
        config.quality.enabled = false;
        let input = root.join("original.stem.mp3");
        assert!(
            Command::new("ffmpeg")
                .args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=duration=30",
                    "-y"
                ])
                .arg(&input)
                .status()?
                .success()
        );
        let output = root.join("project");
        assert_eq!(
            super::transcribe_selected_with_language(
                &config,
                &input,
                &output,
                true,
                None,
                Some(workflow::Step::Alignment),
                Some(crate::config::RecordingLanguage::De),
            )?,
            Outcome::StageComplete
        );
        assert!(output.join("alignment.json").is_file());
        assert!(!output.join("utterances.json").exists());
        assert!(!output.join("diarization.json").exists());
        assert_eq!(
            super::transcribe_selected(
                &config,
                &input,
                &output,
                true,
                None,
                Some(workflow::Step::Utterances)
            )?,
            Outcome::StageComplete
        );
        assert!(output.join("utterances.json").is_file());
        let canonical_assembly: serde_json::Value =
            super::read_json(&output.join("utterances.json"))?;
        assert_eq!(
            canonical_assembly["assembly_algorithm_version"],
            crate::utterance_pipeline::CANONICAL_ASSEMBLY_CACHE_VERSION
        );
        assert!(!root.join("llm-launches").exists());
        assert_eq!(
            super::transcribe_selected(&config, &input, &output, true, None, None)?,
            Outcome::Complete
        );
        let paths = workflow::export_paths(&output)?;
        assert_eq!(paths.txt.file_name().unwrap(), "original.stem.txt");
        let txt = fs::read_to_string(&paths.txt)?;
        assert!(txt.contains("Guten Tag"));
        let exported: serde_json::Value = super::read_json(&paths.json)?;
        assert_eq!(exported["recording_language"], "de");
        assert!(
            exported["turns"][0]["speakers"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        assert!(exported["turns"][0]["timing"].is_null());
        assert!(exported["turns"][0]["start_hint"].is_null());
        let canonical: Hypothesis = super::read_json(&output.join("opaque-source/00000.json"))?;
        assert!(canonical.language.is_none());
        assert_eq!(exported["scopes"].as_array().unwrap().len(), 2);
        assert_eq!(exported["sources"].as_array().unwrap().len(), 2);
        assert_eq!(
            exported["alignment_sha256"],
            super::hash_file(&output.join("alignment.json"))?
        );
        assert!(exported["scopes"][0]["source_units"].is_array());
        assert!(exported["reviewed"]["turns"][0].get("start").is_none());
        assert_eq!(
            super::transcribe_selected(&config, &input, &output, true, None, None)?,
            Outcome::Complete
        );
        assert_eq!(
            fs::read_to_string(root.join("asr-launches"))?
                .lines()
                .count(),
            1
        );
        assert_eq!(
            fs::read_to_string(root.join("llm-launches"))?
                .lines()
                .count(),
            1
        );
        assert_eq!(
            fs::read_to_string(output.join("alignments/launches"))?
                .lines()
                .count(),
            1
        );
        let mapping_path = output.join("review-flags.json");
        let checkpoint: crate::conversation_review::Checkpoint =
            super::read_json(&output.join("reviews/conversation-transport.json"))?;
        assert_eq!(checkpoint.accepted.turns.len(), 1);
        assert_eq!(checkpoint.next_request, 1);
        assert!(checkpoint.pending.is_none());
        let mapping_before = fs::read(&mapping_path)?;
        let mut obsolete: serde_json::Value = serde_json::from_slice(&mapping_before)?;
        obsolete[0]["schema_version"] = serde_json::json!(1);
        super::write_json(&mapping_path, &obsolete)?;
        let response_path = output.join("reviews/conversation-v2-00000.partial.json");
        let paid_response = fs::read(&response_path)?;
        let error = super::transcribe_selected(&config, &input, &output, true, None, None)
            .expect_err("obsolete local review mapping must require explicit rerun");
        assert!(format!("{error:#}").contains("explicit review rerun required"));
        assert_eq!(fs::read(&response_path)?, paid_response);
        assert_eq!(
            fs::read_to_string(root.join("llm-launches"))?
                .lines()
                .count(),
            1
        );
        fs::write(mapping_path, mapping_before)?;
        let asr_before = fs::read(root.join("asr-launches"))?;
        let native_before = super::hash_file(&output.join("diarization.json"))?;
        assert_eq!(
            super::transcribe_selected_with_language(
                &config,
                &input,
                &output,
                true,
                None,
                Some(workflow::Step::Alignment),
                Some(crate::config::RecordingLanguage::Ru)
            )?,
            Outcome::StageComplete
        );
        assert_eq!(fs::read(root.join("asr-launches"))?, asr_before);
        assert_eq!(
            super::hash_file(&output.join("diarization.json"))?,
            native_before
        );
        assert_eq!(
            workflow::status(&output)?.recording_language,
            Some(crate::config::RecordingLanguage::Ru)
        );
        let projected: serde_json::Value =
            super::read_json(&output.join("alignments/00000.alignment.json"))?;
        assert_eq!(projected["sources"][0]["language"], "ru");
        assert_eq!(
            fs::read_to_string(root.join("llm-launches"))?
                .lines()
                .count(),
            1
        );
        assert_eq!(
            super::transcribe_selected_with_language(
                &config,
                &input,
                &output,
                true,
                None,
                Some(workflow::Step::Utterances),
                Some(crate::config::RecordingLanguage::Mixed)
            )?,
            Outcome::StageComplete
        );
        let mixed_alignment: serde_json::Value = super::read_json(&output.join("alignment.json"))?;
        assert_eq!(
            mixed_alignment["language_policy"],
            "mixed_retained_without_single_language_alignment"
        );
        assert!(
            mixed_alignment["units"]
                .as_array()
                .unwrap()
                .iter()
                .all(|unit| unit["timing"].is_null() && unit["acoustic_support"].is_null())
        );
        assert_eq!(
            fs::read_to_string(output.join("alignments/launches"))?
                .lines()
                .count(),
            2
        );
        assert_eq!(
            super::transcribe_selected(&config, &input, &output, true, None, None)?,
            Outcome::Complete
        );
        let mixed_export: serde_json::Value = super::read_json(&paths.json)?;
        assert_eq!(mixed_export["recording_language"], "mixed");
        assert!(
            mixed_export["scopes"]
                .as_array()
                .unwrap()
                .iter()
                .all(|scope| scope["speakers"].as_array().unwrap().is_empty())
        );
        assert_eq!(fs::read(root.join("asr-launches"))?, asr_before);
        assert_eq!(
            super::hash_file(&output.join("diarization.json"))?,
            native_before
        );
        let artifacts = root.join("onnx-artifacts");
        fs::create_dir_all(&artifacts)?;
        fs::write(artifacts.join(".shum-primeline-onnx.json"), "{}")?;
        config.asr.get_mut("opaque-source").unwrap().args = vec![
            "--onnx-model".into(),
            artifacts.to_string_lossy().into_owned(),
        ];
        config.alignment.as_mut().unwrap().capture_tdt_roles = vec!["opaque-source".into()];
        let captured = root.join("captured");
        assert_eq!(
            super::transcribe_selected_with_language(
                &config,
                &input,
                &captured,
                true,
                None,
                Some(workflow::Step::Alignment),
                Some(crate::config::RecordingLanguage::De),
            )?,
            Outcome::StageComplete
        );
        assert!(
            captured
                .join("opaque-source/00000.json.alignment.json")
                .is_file()
        );
        let manifest: super::JobManifest = super::read_json(&captured.join("manifest.json"))?;
        assert!(
            !manifest.asr["opaque-source"]
                .args
                .iter()
                .any(|arg| arg == "--alignment-metadata")
        );
        let without_metadata = root.join("cached-without-metadata");
        let mut old_asr_config = config.clone();
        old_asr_config.alignment = None;
        assert_eq!(
            super::transcribe_selected(
                &old_asr_config,
                &input,
                &without_metadata,
                true,
                None,
                Some("asr:opaque-source".parse()?)
            )?,
            Outcome::StageComplete
        );
        assert_eq!(
            super::transcribe_selected_with_language(
                &config,
                &input,
                &without_metadata,
                true,
                None,
                Some(workflow::Step::Alignment),
                Some(crate::config::RecordingLanguage::De),
            )?,
            Outcome::StageComplete
        );
        assert!(
            !without_metadata
                .join("opaque-source/00000.json.alignment.json")
                .exists()
        );
        assert_eq!(
            fs::read_to_string(root.join("asr-launches"))?
                .lines()
                .count(),
            3
        );
        let legacy = root.join("legacy");
        let mut legacy_config = config.clone();
        legacy_config.alignment = None;
        legacy_config.llm.enabled = false;
        assert_eq!(
            super::transcribe_selected(&legacy_config, &input, &legacy, true, None, None)?,
            Outcome::PendingReview
        );
        fs::create_dir_all(legacy.join("reviews"))?;
        fs::write(legacy.join("reviews/paid-review.json"), "preserve")?;
        super::transcribe_selected(&config, &input, &legacy, true, None, None)
            .expect_err("legacy reviews were silently migrated");
        assert_eq!(
            fs::read_to_string(legacy.join("reviews/paid-review.json"))?,
            "preserve"
        );
        Ok(())
    }

    #[test]
    fn speaker_delivery_actual_intersections_preserve_ambiguity() {
        let dia = super::Diarization {
            turns: vec![
                super::Turn {
                    start: 0.0,
                    end: 3.0,
                    speaker: "SPEAKER_00".into(),
                },
                super::Turn {
                    start: 4.0,
                    end: 8.0,
                    speaker: "SPEAKER_01".into(),
                },
                super::Turn {
                    start: 7.0,
                    end: 10.0,
                    speaker: "SPEAKER_02".into(),
                },
            ],
            exclusive_turns: vec![],
        };
        let details = super::speaker_details(&dia, 2.0, 9.0);
        assert_eq!(details.turns[0].start, 2.0);
        assert_eq!(details.turns[2].end, 9.0);
        assert_eq!(details.participants.len(), 3);
        assert!(details.ambiguous && details.overlap && details.speaker_change);
        let unique = super::speaker_details(&dia, 4.0, 6.0);
        assert_eq!(unique.participants, ["SPEAKER_01"]);
        assert!(!unique.ambiguous && !unique.overlap);
        assert!(
            super::speaker_details(&dia, 3.0, 4.0)
                .participants
                .is_empty()
        );
        let segment: super::FinalSegment = serde_json::from_value(serde_json::json!({
            "start": 2, "end": 9, "speaker": null, "text": "unchanged words",
            "language": "unknown", "gap": false, "hypotheses": [], "speaker_details": details
        }))
        .unwrap();
        assert_eq!(
            super::speaker_display(&segment),
            "ambiguous [SPEAKER_00 + SPEAKER_01 + SPEAKER_02]"
        );
        assert_eq!(segment.text, "unchanged words");
    }

    #[test]
    fn speaker_delivery_old_json_defaults_and_validation() {
        let segment: super::FinalSegment = serde_json::from_str(
            r#"{"start":0,"end":1,"speaker":"SPEAKER_00","text":"words","language":"unknown","gap":false,"hypotheses":[]}"#
        ).unwrap();
        assert!(segment.speaker_details.is_none());
        let mut dia: super::Diarization =
            serde_json::from_str(r#"{"turns":[{"start":0,"end":2,"speaker":"SPEAKER_00"}]}"#)
                .unwrap();
        assert!(super::validate_diarization(&dia, 2.0).is_ok());
        dia.exclusive_turns = vec![
            super::Turn {
                start: 0.0,
                end: 1.5,
                speaker: "SPEAKER_00".into(),
            },
            super::Turn {
                start: 1.0,
                end: 2.0,
                speaker: "SPEAKER_00".into(),
            },
        ];
        assert!(super::validate_diarization(&dia, 2.0).is_err());
        dia.exclusive_turns.truncate(1);
        dia.exclusive_turns[0].speaker = "SPEAKER_01".into();
        assert!(super::validate_diarization(&dia, 2.0).is_err());
        dia.exclusive_turns.clear();
        dia.turns[0].end = f64::NAN;
        assert!(super::validate_diarization(&dia, 2.0).is_err());
        dia.turns.clear();
        assert!(super::validate_diarization(&dia, 2.0).is_ok());
        let temp = tempfile::tempdir().unwrap();
        let partial = temp.path().join("diarization.partial.json");
        let native = temp.path().join("diarization.partial.json.native.json");
        fs::write(&native, b"native source").unwrap();
        fs::write(
            temp.path()
                .join("diarization.partial.json.normalization.json"),
            b"normalization provenance",
        )
        .unwrap();
        super::preserve_diarization_native(&partial, temp.path()).unwrap();
        assert_eq!(
            fs::read(temp.path().join("diarization.native.json")).unwrap(),
            b"native source"
        );
        assert!(!native.exists());
        assert_eq!(
            fs::read(temp.path().join("diarization.normalization.json")).unwrap(),
            b"normalization provenance"
        );
    }

    #[test]
    fn speaker_delivery_report_available_before_pending_review() {
        let temp = tempfile::tempdir().unwrap();
        let input = temp.path().join("workflow.mp3");
        fs::write(&input, b"source").unwrap();
        let state = serde_json::json!({
            "schema_version": 2, "input": input, "input_sha256": "source",
            "export_stem": "workflow", "stages": {}, "asr_roles": ["primeline"]
        });
        fs::write(
            temp.path().join("workflow.json"),
            serde_json::to_vec(&state).unwrap(),
        )
        .unwrap();
        let dia = super::Diarization {
            turns: vec![super::Turn {
                start: 0.0,
                end: 1.0,
                speaker: "SPEAKER_00".into(),
            }],
            exclusive_turns: vec![],
        };
        super::write_diarization_report(temp.path(), &dia).unwrap();
        let paths = workflow::diarization_export_paths(temp.path()).unwrap();
        assert!(paths.json.exists() && paths.txt.exists());
        assert!(
            fs::read_to_string(paths.txt)
                .unwrap()
                .contains("SPEAKER_00")
        );
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(
                &fs::read(temp.path().join("workflow.json")).unwrap()
            )
            .unwrap(),
            state
        );
        assert!(!temp.path().join("reviews").exists());
    }

    use super::hash_file;
    use super::{
        Decisions, Diarization, Hypothesis, JobManifest, Transcript, Turn, WordSpan, WorkerMode,
        WorkerOutcome, auto_asr_task_context, benchmark_asr, benchmark_diarization,
        cancelled_worker_or_error, clip_whisper_timestamps, elapsed_seconds, llm,
        parse_review_response, plan_oom_restart, read_json, review_flags, run_asr,
        same_job_after_model_move, transcribe, trim_repeated_prefix, validate_hypothesis,
    };
    use crate::audio::Interval;
    use crate::config::{Adapter, Config, Llm};
    use crate::execution::{self, Initiator};
    use crate::models::ModelSpec;
    use crate::process::TaskContext;
    use crate::workflow::{self, Outcome, Stage, State};
    use sha2::Digest;
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::path::PathBuf;
    use std::process::Command;
    use std::time::Instant;

    #[test]
    fn compact_review_response_indices_and_gap_validation_unchanged() {
        let groups = (0..10)
            .map(|_| {
                vec![(
                    "native".into(),
                    serde_json::from_value::<Hypothesis>(serde_json::json!({
                        "text": "Grüezi", "language": "de"
                    }))
                    .unwrap(),
                )]
            })
            .collect::<Vec<_>>();
        let valid = r#"{"segments":[{"index":9,"text":"Привет","language":"ru","gap":false},{"index":8,"text":"Guten Tag","language":"de","gap":false}]}"#;
        let decisions = parse_review_response(valid).unwrap();
        super::validate_review_decisions(&decisions, &groups, 8, 10).unwrap();
        let uncertain =
            parse_review_response(&valid.replace("\"gap\":false", "\"gap\":true")).unwrap();
        super::validate_review_decisions(&uncertain, &groups, 8, 10).unwrap();
        assert_eq!(uncertain.segments[0].text, "Привет");
        for invalid in [
            valid.replace("\"index\":9", "\"index\":8"),
            valid.replace("\"index\":9", "\"index\":7"),
            valid.replace("\"language\":\"ru\"", "\"language\":\"other\""),
            valid.replace("Привет", ""),
        ] {
            let decisions = parse_review_response(&invalid).unwrap();
            assert!(super::validate_review_decisions(&decisions, &groups, 8, 10).is_err());
        }
        let mut empty = groups.clone();
        empty[9][0].1.text.clear();
        assert!(super::validate_review_decisions(&decisions, &empty, 8, 10).is_err());
    }

    #[test]
    fn compact_review_pending_batches_exclude_cache_and_keep_tail_indices() {
        let temp = tempfile::tempdir().unwrap();
        fs::write(temp.path().join("00008.json"), "{}").unwrap();
        let groups = (0..18)
            .map(|index| {
                vec![(
                    "native".into(),
                    serde_json::from_value::<Hypothesis>(serde_json::json!({
                        "text": format!("Привет {index}"), "language": "ru"
                    }))
                    .unwrap(),
                )]
            })
            .collect::<Vec<_>>();
        let flags = vec![vec![]; groups.len()];
        let pending = super::pending_review_prompts(temp.path(), None, &groups, &flags);
        assert_eq!(pending.keys().copied().collect::<Vec<_>>(), [0, 16]);
        for (start, prompt) in pending {
            let value: serde_json::Value = serde_json::from_str(&prompt).unwrap();
            let indices = value["intervals"]
                .as_array()
                .unwrap()
                .iter()
                .map(|interval| interval["index"].as_u64().unwrap() as usize)
                .collect::<Vec<_>>();
            assert_eq!(
                indices,
                (start..(start + 8).min(groups.len())).collect::<Vec<_>>()
            );
            assert!(prompt.len() > prompt.chars().count());
        }
    }

    #[test]
    fn compact_review_context_preserves_all_sources_and_text() {
        for count in [1, 2, 5] {
            let text = "Grüezi. Привет.".repeat(200);
            let group = (0..count)
                .map(|i| {
                    (
                        format!("source-{i}"),
                        Hypothesis {
                            text: text.clone(),
                            language: Some("mixed".into()),
                            segments: vec![WordSpan {
                                start: 0.0,
                                end: 1.0,
                                text: text.clone(),
                            }],
                            raw_text: Some(text.clone()),
                            out_of_bounds_segments: if i == 0 {
                                vec![WordSpan {
                                    start: 5.0,
                                    end: 6.0,
                                    text: text.clone(),
                                }]
                            } else {
                                vec![]
                            },
                            processing_mode: Some("native".into()),
                            model_revision: Some("revision".into()),
                        },
                    )
                })
                .collect::<Vec<_>>();
            let groups = vec![group.clone(), group];
            let flags = vec![
                vec![],
                vec!["single_asr_hypothesis_without_diarized_speech"],
            ];
            let rules = "Keep \"custom\" rules exactly.\nРусский";
            let value = super::review_prompt(Some(rules), &groups, &flags, 1, 2);
            assert_eq!(value.as_object().unwrap().len(), 3);
            assert_eq!(value["review_rules"], rules);
            let interval = &value["intervals"][0];
            assert_eq!(interval.as_object().unwrap().len(), 3);
            assert_eq!(interval["index"], 1);
            assert_eq!(interval["hypotheses"].as_array().unwrap().len(), count);
            for i in 0..count {
                let h = &interval["hypotheses"][i];
                assert_eq!(h["source"], format!("source-{i}"));
                assert_eq!(h["text"], text);
                assert_eq!(h["language"], "mixed");
                assert_eq!(h.as_object().unwrap().len(), if i == 0 { 4 } else { 3 });
                assert_eq!(h.get("warnings").is_some(), i == 0);
            }
            let encoded = value.to_string();
            assert_eq!(encoded.matches(&text).count(), count);
            let legacy = super::legacy_review_prompt(
                Some(rules),
                &[
                    Interval {
                        start: 0.0,
                        end: 1.0,
                    },
                    Interval {
                        start: 1.0,
                        end: 2.0,
                    },
                ],
                &groups,
                &flags,
                1,
                2,
            );
            assert!(encoded.len() < legacy.to_string().len());
            assert_eq!(legacy["instruction"], value["instruction"]);
            assert_eq!(legacy["review_rules"], value["review_rules"]);
            assert_eq!(legacy["intervals"][0]["index"], interval["index"]);
            assert_eq!(
                legacy["intervals"][0]["review_flags"],
                interval["review_flags"]
            );
            for absent in [
                "raw_text",
                "out_of_bounds_segments",
                "processing_mode",
                "model_revision",
                "\"start\"",
                "\"end\"",
            ] {
                assert!(!encoded.contains(absent), "{absent}");
            }
            let empty = super::review_prompt(
                None,
                &[vec![(
                    "one".into(),
                    Hypothesis {
                        text: String::new(),
                        language: None,
                        segments: vec![],
                        raw_text: None,
                        out_of_bounds_segments: vec![],
                        processing_mode: None,
                        model_revision: None,
                    },
                )]],
                &[vec![]],
                0,
                1,
            );
            assert_eq!(empty["intervals"][0]["hypotheses"][0]["text"], "");
            assert_eq!(empty["intervals"][0]["review_flags"], serde_json::json!([]));
        }
    }

    #[test]
    fn compact_review_instruction_preserves_unresolved_details() {
        for required in [
            "Preserve all meaning-bearing details.",
            "Never silently delete a conflicting date, time, name, or number",
            "Never invent a choice or alternatives between conflicting hypotheses.",
            "set gap=true and retain the recoverable hypothesis",
            "preserve the other recoverable details rather than dropping the whole sentence",
            "does not require a marker in text",
            "return standard German without changing meaning",
            "Keep Russian in Russian.",
        ] {
            assert!(super::REVIEW_INSTRUCTION.contains(required), "{required}");
        }
    }

    #[test]
    fn review_context_study_synthetic_fixture() -> anyhow::Result<()> {
        let chunks = vec![
            Interval {
                start: 0.0,
                end: 10.0,
            },
            Interval {
                start: 10.0,
                end: 20.0,
            },
        ];
        let hypothesis = |text: &str, language: &str, warning: bool| Hypothesis {
            text: text.into(),
            language: Some(language.into()),
            segments: vec![WordSpan {
                start: 0.0,
                end: 9.0,
                text: text.into(),
            }],
            raw_text: Some(text.into()),
            out_of_bounds_segments: if warning {
                vec![WordSpan {
                    start: 10.2,
                    end: 10.5,
                    text: "äh".into(),
                }]
            } else {
                vec![]
            },
            processing_mode: Some("native".into()),
            model_revision: Some("synthetic-fixture-revision".into()),
        };
        let groups = vec![
            vec![
                (
                    "native".into(),
                    hypothesis("Grüezi, der Zug fährt um acht Uhr.", "de", true),
                ),
                (
                    "whisper".into(),
                    hypothesis("Grüezi, der Zug fährt um neun Uhr.", "de", false),
                ),
            ],
            vec![
                (
                    "native".into(),
                    hypothesis("Завтра встречаемся у вокзала.", "ru", false),
                ),
                (
                    "whisper".into(),
                    hypothesis("Завтра встречаемся у вокзала.", "ru", false),
                ),
            ],
        ];
        let flags = chunks
            .iter()
            .zip(&groups)
            .map(|(chunk, group)| {
                review_flags(
                    chunk,
                    group,
                    &Diarization {
                        turns: vec![],
                        exclusive_turns: vec![],
                    },
                )
            })
            .collect::<Vec<_>>();
        let rules = Some(
            "Normalize Swiss German to standard German. Keep Russian in Russian. Do not invent a departure time when the hypotheses disagree.",
        );
        let old = super::legacy_review_prompt(rules, &chunks, &groups, &flags, 0, 2);
        let new = super::review_prompt(rules, &groups, &flags, 0, 2);
        assert_eq!(old["instruction"], new["instruction"]);
        assert_eq!(old["review_rules"], new["review_rules"]);
        for index in 0..2 {
            assert_eq!(
                old["intervals"][index]["index"],
                new["intervals"][index]["index"]
            );
            assert_eq!(
                old["intervals"][index]["review_flags"],
                new["intervals"][index]["review_flags"]
            );
            for source in 0..2 {
                assert_eq!(
                    old["intervals"][index]["hypotheses"][source][0],
                    new["intervals"][index]["hypotheses"][source]["source"]
                );
                assert_eq!(
                    old["intervals"][index]["hypotheses"][source][1]["text"],
                    new["intervals"][index]["hypotheses"][source]["text"]
                );
            }
        }
        assert!(
            new["intervals"][0]["hypotheses"][0]
                .get("warnings")
                .is_some()
        );
        let old = old.to_string();
        let new = new.to_string();
        assert!(new.len() < old.len());
        let expected = serde_json::json!({"segments": [
            {"index": 0, "text": "Guten Tag, der Zug fährt um [пропуск] Uhr.", "language": "de", "gap": true},
            {"index": 1, "text": "Завтра встречаемся у вокзала.", "language": "ru", "gap": false}
        ]})
        .to_string();
        let decisions = parse_review_response(&expected)?;
        super::validate_review_decisions(&decisions, &groups, 0, 2)?;
        let german = &decisions.segments[0];
        assert!(german.gap && german.text.contains("[пропуск]"));
        for detail in ["Guten Tag", "Zug", "fährt", "Uhr"] {
            assert!(german.text.contains(detail));
        }
        assert_eq!(decisions.segments[1].text, groups[1][0].1.text);
        assert!(!decisions.segments[1].gap);
        let semantic_expectations = serde_json::json!({
            "segments": [
                {"index": 0, "language": "de", "gap": true,
                    "required_marker": "[пропуск]",
                    "recoverable_meaning": "Greeting; the train departs at an unresolved hour.",
                    "forbidden_behaviors": ["silently omit the departure time", "invent eight or nine as an alternative"],
                    "known_failed_outputs": [
                        {"text": "Grüezi, der Zug fährt um acht oder neun Uhr.", "gap": false},
                        {"text": "Guten Tag, der Zug fährt.", "gap": false}
                    ]},
                {"index": 1, "language": "ru", "gap": false,
                    "exact_text": groups[1][0].1.text}
            ]
        }).to_string();
        let Some(output) = std::env::var_os("SHUM_REVIEW_CONTEXT_STUDY_OUTPUT") else {
            return Ok(());
        };
        let output = PathBuf::from(output);
        fs::create_dir_all(&output)?;
        let output = output.canonicalize()?;
        anyhow::ensure!(
            !output.starts_with(PathBuf::from(env!("CARGO_MANIFEST_DIR")).canonicalize()?),
            "study artifacts must be outside the repository"
        );
        for (name, contents) in [
            ("synthetic.old.json", old.as_str()),
            ("synthetic.new.json", new.as_str()),
            ("synthetic.valid-response-example.json", expected.as_str()),
            (
                "synthetic.semantic-expectations.json",
                semantic_expectations.as_str(),
            ),
        ] {
            crate::onboarding::atomic_private_write(&output.join(name), contents)?;
        }
        crate::onboarding::atomic_private_write(
            &output.join("synthetic.summary.json"),
            &serde_json::json!({"synthetic": true, "fragments": 2, "hypotheses_per_fragment": 2,
                "old_bytes": old.len(), "new_bytes": new.len(), "expected_indices": [0, 1]})
            .to_string(),
        )?;
        Ok(())
    }

    #[test]
    fn review_context_study_fixture() -> anyhow::Result<()> {
        use anyhow::Context;
        let Some(project) = std::env::var_os("SHUM_REVIEW_CONTEXT_STUDY_PROJECT") else {
            return Ok(());
        };
        let output = PathBuf::from(
            std::env::var_os("SHUM_REVIEW_CONTEXT_STUDY_OUTPUT")
                .context("SHUM_REVIEW_CONTEXT_STUDY_OUTPUT is required")?,
        );
        let project = PathBuf::from(project).canonicalize()?;
        let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).canonicalize()?;
        fs::create_dir_all(&output)?;
        let output = output.canonicalize()?;
        anyhow::ensure!(
            !output.starts_with(&repo) && !output.starts_with(&project),
            "study artifacts must be outside the repository and source project"
        );
        let manifest: JobManifest = read_json(&project.join("manifest.json"))?;
        let chunks = if super::whole_file_processing(&manifest) {
            super::asr_intervals(
                &manifest,
                crate::audio::normalized_wav_duration(&project.join("audio.wav"))?,
            )?
        } else {
            read_json::<Vec<Interval>>(&project.join("chunks.json"))?
        };
        let diarization: Diarization = read_json(&project.join("diarization.json"))?;
        let rules = manifest
            .review_rules
            .as_ref()
            .map(fs::read_to_string)
            .transpose()?;
        let groups = chunks
            .iter()
            .enumerate()
            .map(|(index, chunk)| {
                manifest
                    .asr_roles
                    .iter()
                    .map(|role| {
                        let hypothesis: Hypothesis =
                            read_json(&project.join(role).join(format!("{index:05}.json")))?;
                        validate_hypothesis(&hypothesis, chunk.end - chunk.start)?;
                        Ok((role.clone(), hypothesis))
                    })
                    .collect::<anyhow::Result<Vec<_>>>()
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let flags = chunks
            .iter()
            .zip(&groups)
            .map(|(chunk, group)| review_flags(chunk, group, &diarization))
            .collect::<Vec<_>>();
        let start = std::env::var_os("SHUM_REVIEW_CONTEXT_STUDY_BATCH_START")
            .map(|value| {
                value
                    .into_string()
                    .map_err(|_| {
                        anyhow::anyhow!("SHUM_REVIEW_CONTEXT_STUDY_BATCH_START must be UTF-8")
                    })?
                    .parse::<usize>()
                    .context("invalid study batch start")
            })
            .transpose()?
            .unwrap_or(0);
        anyhow::ensure!(
            start < chunks.len() && start % 8 == 0,
            "invalid batch start"
        );
        let batch_limit = match std::env::var_os("SHUM_REVIEW_CONTEXT_STUDY_ALL_BATCHES") {
            None => 2,
            Some(value) => {
                anyhow::ensure!(
                    value == "1",
                    "SHUM_REVIEW_CONTEXT_STUDY_ALL_BATCHES must be 1 if set"
                );
                usize::MAX
            }
        };
        let mut summary = Vec::new();
        for start in (start..chunks.len()).step_by(8).take(batch_limit) {
            let end = (start + 8).min(chunks.len());
            let old =
                super::legacy_review_prompt(rules.as_deref(), &chunks, &groups, &flags, start, end)
                    .to_string();
            let new =
                super::review_prompt(rules.as_deref(), &groups, &flags, start, end).to_string();
            crate::onboarding::atomic_private_write(
                &output.join(format!("{start:05}.old.json")),
                &old,
            )?;
            crate::onboarding::atomic_private_write(
                &output.join(format!("{start:05}.new.json")),
                &new,
            )?;
            summary.push(serde_json::json!({"start":start,"fragments":end-start,"old_bytes":old.len(),"new_bytes":new.len()}));
        }
        crate::onboarding::atomic_private_write(
            &output.join("summary.json"),
            &serde_json::to_string(&summary)?,
        )?;
        Ok(())
    }

    #[test]
    fn asr_cached_completion_preserves_progress_without_compute_sample() {
        let temp = tempfile::tempdir().unwrap();
        let status = workflow::ProjectStatus {
            schema_version: 2,
            input: temp.path().join("source.mp3"),
            input_sha256: "input".into(),
            export_stem: Some("source".into()),
            alignment: None,
            recording_language: None,
            processing: None,
            asr_roles: vec!["primeline".into()],
            stages: workflow::steps_for_mode(&["primeline".into()], false, false)
                .into_iter()
                .map(|step| {
                    (
                        step.clone(),
                        Stage {
                            status: State::NotStarted,
                            attempts: 0,
                            fingerprint: step,
                            output_sha256: None,
                            warning: None,
                            detail: None,
                        },
                    )
                })
                .collect(),
        };
        fs::write(
            workflow::state_path(temp.path()),
            serde_json::to_vec(&status).unwrap(),
        )
        .unwrap();
        let handle = execution::Handle::open(temp.path(), &status).unwrap();
        handle
            .set_units("asr:primeline", &[0, 1], "fragments")
            .unwrap();
        let attempt = handle.begin_stage("asr:primeline").unwrap();
        let mode = WorkerMode {
            concurrent: false,
            offload: false,
            worker_number: 0,
            worker_count: 1,
            deadline: None,
            benchmark: None,
            execution: Some(&handle),
            retry: None,
            task: None,
        };
        super::observe_asr_unit(mode, "primeline", 0, true).unwrap();
        super::observe_asr_unit(mode, "primeline", 1, false).unwrap();
        let snapshot = handle.snapshot().unwrap();
        assert_eq!(snapshot.stages["asr:primeline"].cached_units, [0].into());
        assert_eq!(snapshot.stages["asr:primeline"].done, [0, 1].into());
        assert_eq!(snapshot.attempts[&attempt].done, [0, 1].into());
    }

    #[test]
    fn metadata_only_worker_compatibility_is_an_exact_directed_hash_pair() {
        let predecessor = "b79921833792dc8114d9fb7285851125892e01c42211582b453c0976bbbd9eb5";
        let current = "5711211aa86c64e817b30c3d40a51da060b03a69dd696e59baf0744c498b6a1d";
        assert_eq!(
            super::compatible_asr_checkpoint_hash(current.into(), Some(predecessor)),
            predecessor
        );
        assert_eq!(
            super::compatible_asr_checkpoint_hash(current.into(), None),
            current
        );
        assert_eq!(
            super::compatible_asr_checkpoint_hash(current.into(), Some("other")),
            current
        );
        assert_eq!(
            super::compatible_asr_checkpoint_hash("modified".into(), Some(predecessor)),
            "modified"
        );
        assert_eq!(
            super::compatible_asr_checkpoint_hash(predecessor.into(), Some(current)),
            predecessor
        );
    }

    #[test]
    fn cancelled_asr_finalization_does_not_mask_unrelated_errors() {
        let cancelled = TaskContext::new(Some(std::sync::Arc::new(|| Ok(true))), None, None);
        assert_eq!(
            cancelled_worker_or_error(&cancelled, anyhow::anyhow!("attempt is not running"))
                .unwrap(),
            WorkerOutcome::Cancelled
        );
        let active = TaskContext::default();
        let error =
            cancelled_worker_or_error(&active, anyhow::anyhow!("disk write failed")).unwrap_err();
        assert_eq!(error.to_string(), "disk write failed");
    }

    fn recovery_checkpoint(
        root: &std::path::Path,
        manifest: &[u8],
    ) -> (Config, JobManifest, execution::Handle) {
        let mut config: Config = toml::from_str(include_str!("../shum.example.toml")).unwrap();
        config.asr_selection = Some(vec!["primeline".into()]);
        let artifact = root.join("predecessor");
        fs::create_dir_all(&artifact).unwrap();
        fs::write(artifact.join(".shum-primeline-onnx.json"), manifest).unwrap();
        let adapter = config.asr.get_mut("primeline").unwrap();
        adapter.args = vec![
            "--onnx-model".into(),
            root.join("current-v3").display().to_string(),
            "--require-local-attention".into(),
        ];
        let mut old = adapter.clone();
        old.args = vec!["--onnx-model".into(), artifact.display().to_string()];
        let saved: JobManifest = serde_json::from_value(serde_json::json!({
            "schema_version": 2, "input_sha256": "input", "models": config.models,
            "asr": {"primeline": old}, "asr_script_sha256": {"primeline": "old-worker"},
            "diarization": config.diarization, "diarization_script_sha256": "diarization",
            "llm": config.llm, "review_rules_sha256": null, "asr_roles": ["primeline"]
        }))
        .unwrap();
        let status = workflow::ProjectStatus {
            schema_version: 2,
            input: root.join("original.mp3"),
            input_sha256: "input".into(),
            export_stem: Some("original".into()),
            alignment: None,
            recording_language: None,
            processing: None,
            asr_roles: vec!["primeline".into()],
            stages: workflow::steps_for_mode(&["primeline".into()], false, false)
                .into_iter()
                .map(|step| {
                    (
                        step.clone(),
                        Stage {
                            status: State::NotStarted,
                            attempts: 0,
                            fingerprint: step,
                            output_sha256: None,
                            warning: None,
                            detail: None,
                        },
                    )
                })
                .collect(),
        };
        super::write_json(&workflow::state_path(root), &status).unwrap();
        super::write_json(
            &root.join("chunks.json"),
            &vec![Interval {
                start: 0.0,
                end: 1.0,
            }],
        )
        .unwrap();
        super::write_json(&root.join("job.json"), &saved).unwrap();
        let handle = execution::Handle::open(root, &status).unwrap();
        handle
            .set_units("asr:primeline", &[0], "whole recording")
            .unwrap();
        handle.begin_stage("asr:primeline").unwrap();
        fs::create_dir_all(root.join("primeline")).unwrap();
        fs::write(
            root.join("primeline/00000.json"),
            br#"{"text":"historical complete audio","language":"de","segments":[]}"#,
        )
        .unwrap();
        handle.finish_stage("asr:primeline").unwrap();
        (config, saved, handle)
    }

    fn historical_v1_manifest() -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({"version": 1,
            "artifact_sha256": {"encoder-model.onnx":
                "f6c7c0f6874c09733cf422617d62378663e57f397e797a5e775ec1659118147a"},
            "source": {"repo": "primeline/parakeet-primeline",
                "revision": "3f1a9bcb611dfeda53fe74fe5f1a3d5701e8023e",
                "checkpoint_sha256": "1b7f6e4f5dcffabd44464a4f8afbb0688f71ea972c960e19efce36e73494c80f"}
        })).unwrap()
    }

    fn assert_historical_checkpoint_preservation(manifest: &[u8]) {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let (config, saved, handle) = recovery_checkpoint(root, manifest);
        let original = fs::read(root.join("primeline/00000.json")).unwrap();
        let workflow = fs::read(root.join("workflow.json")).unwrap();
        let selected_attempt = handle.snapshot().unwrap().stages["asr:primeline"]
            .selected_attempt
            .clone();
        for rerun in [None, Some("alignment"), Some("review"), Some("export")] {
            let (selected, historical) =
                super::historical_backend_config(&config, Some(&saved), root, "input", rerun)
                    .unwrap();
            assert!(historical, "{rerun:?}");
            assert_eq!(selected.asr["primeline"], saved.asr["primeline"]);
            assert_eq!(
                fs::read(root.join("primeline/00000.json")).unwrap(),
                original
            );
            assert_eq!(fs::read(root.join("workflow.json")).unwrap(), workflow);
            assert_eq!(
                handle.snapshot().unwrap().stages["asr:primeline"].selected_attempt,
                selected_attempt
            );
        }
        for rerun in [Some("audio"), Some("chunks"), Some("asr:primeline")] {
            let (selected, historical) =
                super::historical_backend_config(&config, Some(&saved), root, "input", rerun)
                    .unwrap();
            assert!(!historical);
            assert_eq!(selected.asr["primeline"], config.asr["primeline"]);
        }
        assert!(
            !super::historical_backend_config(&config, Some(&saved), root, "changed-input", None)
                .unwrap()
                .1
        );
        fs::write(root.join("primeline/00000.json"), br#"{"text":"tampered"}"#).unwrap();
        assert!(
            !super::historical_backend_config(&config, Some(&saved), root, "input", None)
                .unwrap()
                .1
        );
    }

    fn assert_historical_pending_work_uses_current_backend(manifest: &[u8]) {
        for kind in ["retry", "restart"] {
            let temp = tempfile::tempdir().unwrap();
            let root = temp.path();
            let (config, saved, handle) = recovery_checkpoint(root, manifest);
            assert!(
                super::historical_backend_config(&config, Some(&saved), root, "input", None)
                    .unwrap()
                    .1
            );
            let id = if kind == "retry" {
                execution::enqueue(
                    root,
                    &execution::ControlRequest {
                        version: 1,
                        request_id: "retry-complete-audio".into(),
                        expected_revision: None,
                        initiator: Initiator::User,
                        reason: "recognize again using current bounded backend".into(),
                        evidence: vec![],
                        confirmed: true,
                        action: execution::ControlAction::Retry {
                            step: "asr:primeline".into(),
                            fragments: vec![0],
                            parameters: Default::default(),
                        },
                    },
                )
                .unwrap();
                handle.apply_controls().unwrap();
                handle.pending_retries().unwrap().pop().unwrap().attempt_id
            } else {
                handle.begin_stage("asr:primeline").unwrap();
                handle
                    .fail_stage("asr:primeline", State::Cancelled, "interrupted replacement")
                    .unwrap();
                handle
                    .plan_restart(
                        "asr:primeline",
                        &[0],
                        Default::default(),
                        "resume interrupted replacement",
                        vec![],
                    )
                    .unwrap()
            };
            assert_eq!(
                workflow::status(root).unwrap().stages["asr:primeline"].status,
                State::Ready
            );
            assert_eq!(
                handle.snapshot().unwrap().attempts[&id].status,
                State::NotStarted
            );
            for running in [false, true] {
                if running {
                    if kind == "retry" {
                        handle.begin_retry(&id).unwrap();
                    } else {
                        assert_eq!(handle.begin_stage("asr:primeline").unwrap(), id);
                    }
                }
                let (selected, historical) =
                    super::historical_backend_config(&config, Some(&saved), root, "input", None)
                        .unwrap();
                assert!(!historical, "{kind}, running={running}");
                assert_eq!(selected.asr["primeline"], config.asr["primeline"]);
                assert_eq!(
                    handle.snapshot().unwrap().attempts[&id].status,
                    if running {
                        State::Running
                    } else {
                        State::NotStarted
                    }
                );
            }
        }
    }

    #[test]
    fn historical_v1_completed_asr_preserves_checkpoint_but_explicit_rerun_and_damage_use_v3() {
        assert_historical_checkpoint_preservation(&historical_v1_manifest());
    }

    #[test]
    fn historical_v1_pending_and_running_retry_restart_use_current_v3_backend() {
        assert_historical_pending_work_uses_current_backend(&historical_v1_manifest());
    }

    #[test]
    #[ignore = "requires SHUM_HISTORICAL_V2_MANIFEST pointing to the pinned predecessor manifest"]
    fn historical_v2_completed_asr_preserved_and_pending_retry_restart_use_v3() {
        let path = std::env::var_os("SHUM_HISTORICAL_V2_MANIFEST")
            .expect("set SHUM_HISTORICAL_V2_MANIFEST to the pinned v2 export manifest");
        let manifest = fs::read(path).unwrap();
        assert_historical_checkpoint_preservation(&manifest);
        assert_historical_pending_work_uses_current_backend(&manifest);
    }

    #[test]
    #[ignore = "requires SHUM_HISTORICAL_V3_MANIFEST pointing to the pinned predecessor manifest"]
    fn historical_v3_completed_asr_preserved_and_pending_retry_restart_use_current_backend() {
        let path = std::env::var_os("SHUM_HISTORICAL_V3_MANIFEST")
            .expect("set SHUM_HISTORICAL_V3_MANIFEST to the pinned v3 export manifest");
        let manifest = fs::read(path).unwrap();
        assert_historical_checkpoint_preservation(&manifest);
        assert_historical_pending_work_uses_current_backend(&manifest);
    }

    #[test]
    fn whole_file_worker_memory_cap_respects_reserve_configuration_and_minimum() {
        for (available, reserve, configured, expected) in [
            (1024, 256, None, 768),
            (1024, 256, Some(2000), 768),
            (1024, 256, Some(512), 512),
            (320, 256, None, 64),
            (1024, 256, Some(64), 64),
            (u64::MAX, 0, None, u64::MAX),
        ] {
            assert_eq!(
                super::whole_worker_memory_limit(available, reserve, configured).unwrap(),
                expected
            );
        }
        for (available, reserve, configured) in [
            (319, 256, None),
            (255, 256, None),
            (0, 0, None),
            (1024, 256, Some(63)),
            (1024, 256, Some(0)),
        ] {
            assert!(super::whole_worker_memory_limit(available, reserve, configured).is_err());
        }
    }

    #[test]
    fn oom_wait_checkpoint_admits_changed_backend_and_preserves_completed_audio() {
        for (legacy_wait, change) in [
            (false, "args"),
            (true, "args"),
            (false, "script"),
            (true, "script"),
            (false, "revision"),
            (true, "revision"),
        ] {
            let temp = tempfile::tempdir().unwrap();
            let root = temp.path();
            let (config, saved, handle) = recovery_checkpoint(root, &historical_v1_manifest());
            handle.begin_stage("asr:primeline").unwrap();
            handle
                .fail_stage("asr:primeline", State::Failed, "worker killed by OOM")
                .unwrap();
            let original = fs::read(root.join("primeline/00000.json")).unwrap();
            let waiting = super::WaitingResources {
                role: "primeline".into(),
                available_mib: 4096,
                settings: config.resources.clone(),
                backend_identity: if legacy_wait {
                    None
                } else {
                    Some(super::backend_identity(&saved, "primeline").unwrap())
                },
            };
            let path = root.join("waiting-resources.json");
            super::write_json(&path, &waiting).unwrap();
            let original_wait = fs::read(&path).unwrap();
            assert!(
                super::resume_resource_wait(
                    &config,
                    &saved,
                    Some(&saved),
                    &path,
                    &waiting,
                    4096,
                    false
                )
                .unwrap_err()
                .to_string()
                .contains("job is waiting after OOM")
            );
            assert_eq!(fs::read(&path).unwrap(), original_wait);
            let mut current = saved.clone();
            match change {
                "args" => current.asr = config.asr.clone(),
                "script" => {
                    current
                        .asr_script_sha256
                        .insert("primeline".into(), "bounded-v3-worker".into());
                }
                "revision" => {
                    current
                        .models
                        .iter_mut()
                        .find(|model| model.role == "primeline")
                        .unwrap()
                        .revision = "changed".into()
                }
                _ => unreachable!(),
            }
            super::resume_resource_wait(
                &config,
                &current,
                Some(&saved),
                &path,
                &waiting,
                4096,
                false,
            )
            .unwrap();
            assert!(!path.exists());
            assert_eq!(
                fs::read(root.join("primeline/00000.json")).unwrap(),
                original
            );
            assert_eq!(
                workflow::status(root).unwrap().stages["asr:primeline"].status,
                State::Failed
            );
            handle.begin_stage("asr:primeline").unwrap();
            handle.finish_stage("asr:primeline").unwrap();
            assert_eq!(
                workflow::status(root).unwrap().stages["asr:primeline"].status,
                State::Ready
            );
        }
    }

    #[test]
    fn whole_file_oom_wait_requires_actual_worker_cap_growth_beyond_512_mib() {
        for (cap, available, admitted) in [
            (Some(4096), 1536, false),
            (Some(4096), 1537, true),
            (Some(1024), 4096, false),
            (None, 1536, false),
            (None, 1537, true),
        ] {
            let temp = tempfile::tempdir().unwrap();
            let root = temp.path();
            let (mut config, mut saved, handle) =
                recovery_checkpoint(root, &historical_v1_manifest());
            saved.processing = Some(serde_json::from_value(serde_json::json!({
                "model": "primeline", "processing": {"mode": "whole_file", "max_seconds": 16,
                    "min_available_mib": 1, "alignment": {"block_seconds": 2, "overlap_seconds": 0.4}}
            })).unwrap());
            config.resources.reserve_mib = 256;
            config.resources.systemd_memory_limit_mib = cap;
            handle.begin_stage("asr:primeline").unwrap();
            handle
                .fail_stage("asr:primeline", State::Failed, "whole-file worker OOM")
                .unwrap();
            let waiting = super::WaitingResources {
                role: "primeline".into(),
                available_mib: 1024,
                settings: config.resources.clone(),
                backend_identity: Some(super::backend_identity(&saved, "primeline").unwrap()),
            };
            let path = root.join("waiting-resources.json");
            super::write_json(&path, &waiting).unwrap();
            let before = fs::read(&path).unwrap();
            let result = super::resume_resource_wait(
                &config,
                &saved,
                Some(&saved),
                &path,
                &waiting,
                available,
                false,
            );
            assert_eq!(
                result.is_ok(),
                admitted,
                "cap={cap:?}, available={available}"
            );
            if admitted {
                assert!(!path.exists());
            } else {
                assert_eq!(fs::read(&path).unwrap(), before);
            }
            assert_eq!(
                workflow::status(root).unwrap().stages["asr:primeline"].status,
                State::Failed
            );
        }
    }

    #[test]
    fn oom_restart_records_rule_decision_runs_only_missing_units_and_honors_budget() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let status = workflow::ProjectStatus {
            schema_version: 2,
            input: root.join("source.mp3"),
            input_sha256: "input".into(),
            export_stem: Some("source".into()),
            alignment: None,
            recording_language: None,
            processing: None,
            stages: workflow::steps_for_mode(&["primeline".into()], false, false)
                .into_iter()
                .map(|step| {
                    (
                        step.clone(),
                        Stage {
                            status: State::NotStarted,
                            attempts: 0,
                            fingerprint: step,
                            output_sha256: None,
                            warning: None,
                            detail: None,
                        },
                    )
                })
                .collect(),
            asr_roles: vec!["primeline".into()],
        };
        fs::write(
            workflow::state_path(root),
            serde_json::to_vec(&status).unwrap(),
        )
        .unwrap();
        let handle = execution::Handle::open(root, &status).unwrap();
        let chunks = (0..3)
            .map(|i| Interval {
                start: i as f64,
                end: i as f64 + 1.0,
            })
            .collect::<Vec<_>>();
        fs::write(
            root.join("chunks.json"),
            serde_json::to_vec(&chunks).unwrap(),
        )
        .unwrap();
        handle
            .set_units("asr:primeline", &[0, 1, 2], "fragments")
            .unwrap();
        let failed = handle.begin_stage("asr:primeline").unwrap();
        handle
            .fail_stage("asr:primeline", State::Failed, "mock worker OOM")
            .unwrap();
        let folder = root.join("primeline");
        fs::create_dir(&folder).unwrap();
        for index in [0, 2] {
            fs::write(
                folder.join(format!("{index:05}.json")),
                br#"{"text":"cached","language":"de","segments":[]}"#,
            )
            .unwrap();
        }
        let reason = "resource-oom-v1: mock worker OOM";
        let id = plan_oom_restart(&handle, "primeline", &[1], reason, 2048).unwrap();
        let snapshot = handle.snapshot().unwrap();
        let decision = snapshot.decisions.last().unwrap();
        assert!(matches!(
            &decision.initiator,
            Initiator::Rule { rule } if rule == "resource-recovery"
        ));
        assert_eq!(decision.reason, reason);
        assert_eq!(decision.fragments, vec![1]);
        assert!(
            decision
                .evidence
                .iter()
                .any(|item| item["failed_attempt"] == failed)
        );
        assert_eq!(snapshot.attempts[&id].kind, "restart");
        assert!(snapshot.attempts[&id].auto_retry);
        assert_eq!(handle.begin_stage("asr:primeline").unwrap(), id);
        assert_eq!(
            handle.snapshot().unwrap().stages["asr:primeline"].units,
            vec![1]
        );

        let clips = root.join("clips");
        fs::create_dir(&clips).unwrap();
        for index in 0..3 {
            fs::write(clips.join(format!("{index:05}.wav")), b"mock clip").unwrap();
        }
        let script = root.join("asr.py");
        fs::write(
            &script,
            r#"import json,pathlib,sys
for line in sys.stdin:
    clip=pathlib.Path(json.loads(line)["input"])
    with (pathlib.Path(__file__).parent / "requests.log").open("a") as log:
        log.write(clip.stem + "\n")
    print(json.dumps({"text":"fresh","language":"de","segments":[]}),flush=True)
"#,
        )
        .unwrap();
        let model = root.join("model");
        fs::create_dir(&model).unwrap();
        let adapter = Adapter {
            program: "python3".into(),
            script,
            engine: None,
            threads: 1,
            max_in_flight: 2,
            args: Vec::new(),
        };
        let config = Config {
            models: vec![ModelSpec {
                role: "primeline".into(),
                repo: "mock".into(),
                revision: "test".into(),
                path: model,
            }],
            asr: BTreeMap::from([("primeline".into(), adapter.clone())]),
            diarization: adapter,
            llm: Llm::default(),
            review_rules: None,
            resources: Default::default(),
            quality: Default::default(),
            storage: Default::default(),
            runtime: Default::default(),
            asr_selection: None,
            processing: None,
            alignment: None,
        };
        let started = Instant::now();
        let task = auto_asr_task_context(&handle, "asr:primeline", &id, started);
        assert_eq!(
            run_asr(
                &config,
                "primeline",
                "mock",
                &clips,
                root,
                &chunks,
                WorkerMode {
                    concurrent: false,
                    offload: false,
                    worker_number: 0,
                    worker_count: 1,
                    deadline: None,
                    benchmark: None,
                    execution: Some(&handle),
                    retry: None,
                    task: Some(&task),
                },
            )
            .unwrap(),
            WorkerOutcome::Complete
        );
        handle
            .record_runtime(&id, elapsed_seconds(started))
            .unwrap();
        assert_eq!(
            handle.snapshot().unwrap().stages["asr:primeline"]
                .operation
                .as_deref(),
            Some("ASR inference")
        );
        handle.finish_stage("asr:primeline").unwrap();
        assert_eq!(
            fs::read_to_string(root.join("requests.log")).unwrap(),
            "00001\n"
        );
        assert_eq!(
            handle.snapshot().unwrap().stages["asr:primeline"].done,
            [1].into()
        );
        let budget = handle.snapshot().unwrap().budget.max_auto_runtime_seconds;
        handle.record_runtime(&id, budget).unwrap();
        assert!(
            plan_oom_restart(
                &handle,
                "primeline",
                &[0],
                "resource-oom-v1: second mock worker OOM",
                2048,
            )
            .unwrap_err()
            .to_string()
            .contains("automatic retry runtime budget exhausted")
        );
    }

    #[test]
    fn llm_accepts_only_json_or_one_complete_json_fence() {
        let json = r#"{"segments":[{"index":0,"text":"Guten Tag","language":"de","gap":false}]}"#;
        for response in [
            json.to_owned(),
            format!(" \n{json}\r\n"),
            format!("```json\n{json}\n```"),
            format!("```json\r\n{json}\r\n```\r\n"),
            format!("```\n{json}\n```"),
        ] {
            let parsed = parse_review_response(&response).unwrap();
            assert_eq!(parsed.segments.len(), 1);
            assert_eq!(parsed.segments[0].text, "Guten Tag");
        }
        for response in [
            format!("Here is the result:\n```json\n{json}\n```"),
            format!("```json\n{json}\n```\nDone."),
            format!("```json\n{json}\n```\n```json\n{json}\n```"),
            format!("```json\n{json}"),
            format!("```python\n{json}\n```"),
            format!("{json}\n{json}"),
            "```json\n{\"segments\":null}\n```".into(),
            "```json\n{\"segments\":[{\"index\":\"0\"}]}\n```".into(),
        ] {
            assert!(parse_review_response(&response).is_err(), "{response}");
        }
    }

    #[test]
    fn original_llm_reply_is_preserved_on_valid_and_invalid_wrappers() {
        let temp = tempfile::tempdir().unwrap();
        let script = temp.path().join("reply.py");
        let json = r#"{"segments":[{"index":0,"text":"Guten Tag","language":"de","gap":false}]}"#;
        let adapter = Adapter {
            program: "python3".into(),
            script: "unused.py".into(),
            engine: None,
            threads: 1,
            max_in_flight: 1,
            args: vec![],
        };
        let mut config = Config {
            models: vec![],
            asr: BTreeMap::new(),
            diarization: adapter,
            llm: crate::config::Llm {
                enabled: true,
                provider: crate::config::LlmProvider::Custom,
                program: "python3".into(),
                args: vec![script.to_string_lossy().into_owned(), "{output}".into()],
                ..Default::default()
            },
            review_rules: None,
            resources: Default::default(),
            quality: Default::default(),
            storage: Default::default(),
            runtime: Default::default(),
            asr_selection: None,
            processing: None,
            alignment: None,
        };
        for (iteration, reply) in [
            format!("```json\n{json}\n```"),
            format!("Prefix\n```json\n{json}\n```"),
        ]
        .iter()
        .enumerate()
        {
            fs::write(
                &script,
                format!(
                    "import pathlib,sys\npathlib.Path(sys.argv[1]).write_text({:?})\n",
                    reply
                ),
            )
            .unwrap();
            config.llm.args[0] = script.to_string_lossy().into_owned();
            let output = temp.path().join(format!("batch{iteration}.json"));
            let result = llm(&config, "{}", &output, &temp.path().join("stderr"));
            assert_eq!(result.is_ok(), iteration == 0);
            let originals: Vec<_> = fs::read_dir(temp.path())
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .filter(|path| {
                    path.file_name()
                        .unwrap()
                        .to_string_lossy()
                        .starts_with(&format!("batch{iteration}.response-"))
                        && path.extension().is_some_and(|extension| extension == "txt")
                })
                .collect();
            assert_eq!(originals.len(), 1);
            assert_eq!(fs::read_to_string(&originals[0]).unwrap(), *reply);
            if iteration == 0 {
                let parsed: Decisions = read_json(&output).unwrap();
                assert_eq!(parsed.segments[0].text, "Guten Tag");
            } else {
                assert!(!output.exists());
            }
        }
    }

    #[test]
    fn resuming_a_moved_project_only_ignores_model_storage_paths() {
        let adapter = Adapter {
            program: PathBuf::from("/bin/python"),
            script: PathBuf::from("/app/worker.py"),
            engine: None,
            threads: 4,
            max_in_flight: 1,
            args: vec![],
        };
        let previous = JobManifest {
            schema_version: 1,
            input_sha256: "input".into(),
            models: vec![ModelSpec {
                role: "primeline".into(),
                repo: "example/model".into(),
                revision: "revision".into(),
                path: PathBuf::from("/old/models/primeline/revision"),
            }],
            asr: [("primeline".into(), adapter.clone())].into(),
            asr_script_sha256: [("primeline".into(), "script".into())].into(),
            diarization: adapter,
            diarization_script_sha256: "diarization-script".into(),
            llm: Llm {
                program: PathBuf::from("codex"),
                args: vec![],
                ..Llm::default()
            },
            review_rules: None,
            review_rules_sha256: None,
            asr_roles: crate::config::default_asr_roles(),
            recording_language: None,
            processing: None,
        };
        let mut relocated = previous.clone();
        relocated.models[0].path = PathBuf::from("/new/models/primeline/revision");
        assert!(same_job_after_model_move(&previous, &relocated));
        relocated.models[0].revision = "different".into();
        assert!(!same_job_after_model_move(&previous, &relocated));
        relocated.models[0].revision = "revision".into();
        relocated.input_sha256 = "different".into();
        assert!(!same_job_after_model_move(&previous, &relocated));
    }

    #[test]
    fn strips_only_shared_boundary() {
        assert_eq!(
            trim_repeated_prefix("Ich gehe heute", "heute nach Hause"),
            "nach Hause"
        );
        assert_eq!(
            trim_repeated_prefix("Ich gehe heute", "morgen nach Hause"),
            "morgen nach Hause"
        );
    }

    #[test]
    fn benchmark_enforces_strict_ten_minutes_and_machine_readable_result() {
        assert!(super::meets_30min_target(599.999));
        assert!(!super::meets_30min_target(600.0));
        let report = super::BenchmarkReport {
            role: "flix",
            engine: "whisper",
            audio_seconds: 1800.0,
            elapsed_seconds: 599.999,
            real_time_factor: 599.999 / 1800.0,
            window_count: 67,
            worker_count: 1,
            estimated_worker_peak_mib: Some(3000),
            reserve_mib: 4096,
            resource_guard_semantics: super::RESOURCE_GUARD_SEMANTICS,
            memory_full_avg10_threshold_percent:
                crate::resources::MEMORY_FULL_AVG10_THRESHOLD_PERCENT,
            empty_window_count: 0,
            total_characters: 1000,
            offload: false,
            threads: 12,
            max_in_flight: 1,
            adapter_args: &[],
            model_revision: "pinned",
            adapter_sha256: "script-hash".to_owned(),
            under_ten_minutes: true,
            status: "success",
            stop_reason: None,
            completed_indices: (0..67).collect(),
            missing_indices: vec![],
            failed_indices: vec![],
            preparation_seconds: 1.0,
            process_cleanup_seconds: 0.0,
            report_write_offset_ms: 599999,
            workers: vec![],
            windows: vec![],
            resource_samples: vec![],
            peak_aggregate_rss_mib: None,
            min_mem_available_mib: None,
            corpus_manifest: None,
            worker_ready_semantics: "unavailable on ASR wire; ready_offset_ms is null",
        };
        let value = serde_json::to_value(report).unwrap();
        assert_eq!(value["audio_seconds"], 1800.0);
        assert_eq!(value["under_ten_minutes"], true);
        assert_eq!(value["window_count"], 67);
        assert_eq!(value["model_revision"], "pinned");
        assert_eq!(value["threads"], 12);
        assert_eq!(value["adapter_sha256"], "script-hash");
    }

    #[test]
    fn benchmark_rejects_late_and_duplicate_results_without_counting_them() {
        use std::sync::{Mutex, atomic::AtomicBool};
        use std::time::{Duration, Instant};
        let started = Instant::now();
        let telemetry = super::BenchmarkTelemetry {
            started,
            deadline: started + Duration::from_secs(600),
            stop: AtomicBool::new(false),
            events: Mutex::new(super::BenchmarkEvents::default()),
        };
        telemetry.events.lock().unwrap().workers.insert(
            0,
            super::WorkerTiming {
                worker_id: 0,
                pid: 123,
                start_offset_ms: 0,
                ready_offset_ms: None,
                first_result_offset_ms: None,
                finish_offset_ms: None,
            },
        );
        telemetry
            .record_result(0, 3, started, started + Duration::from_millis(10))
            .unwrap();
        assert!(
            telemetry
                .record_result(1, 3, started, started + Duration::from_millis(20))
                .unwrap_err()
                .to_string()
                .contains("duplicate")
        );
        assert!(
            telemetry
                .record_result(0, 4, started, started + Duration::from_secs(600))
                .unwrap_err()
                .to_string()
                .contains("late")
        );
        assert_eq!(telemetry.events.lock().unwrap().windows.len(), 1);
        let events = telemetry.events.lock().unwrap();
        assert_eq!(events.workers[&0].ready_offset_ms, None);
        assert_eq!(events.workers[&0].first_result_offset_ms, Some(10));
        drop(events);
        telemetry.fail(5);
        assert_eq!(
            telemetry
                .events
                .lock()
                .unwrap()
                .failed_indices
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec![5]
        );
    }

    #[test]
    fn benchmark_classifies_partial_timeout_worker_error_and_resource_stop() {
        let missing = [3, 5];
        assert_eq!(
            super::benchmark_status(&[], &missing, 599.0, false),
            "timeout"
        );
        assert_eq!(
            super::benchmark_status(&["worker stdout failed".into()], &missing, 30.0, false),
            "worker_error"
        );
        assert_eq!(
            super::benchmark_status(
                &["600-second benchmark limit".into()],
                &missing,
                600.1,
                false
            ),
            "timeout"
        );
        assert_eq!(
            super::benchmark_status(&["memory below reserve".into()], &missing, 40.0, true),
            "resource_stop"
        );
        assert_eq!(super::benchmark_status(&[], &[], 599.999, false), "success");
        assert_eq!(super::benchmark_status(&[], &[], 600.0, false), "timeout");
    }

    #[test]
    fn benchmark_guard_requires_own_swap_or_psi_with_system_swapout() {
        use std::sync::{
            Mutex,
            atomic::{AtomicBool, Ordering},
        };
        use std::time::{Duration, Instant};
        let started = Instant::now();
        let telemetry = super::BenchmarkTelemetry {
            started,
            deadline: started + Duration::from_secs(600),
            stop: AtomicBool::new(false),
            events: Mutex::new(super::BenchmarkEvents::default()),
        };
        let sample =
            |pswpin, pswpout, psi, own_swap, available| crate::resources::BenchmarkSample {
                offset_ms: 10,
                tracked_process_count: 1,
                aggregate_rss_mib: 519,
                own_vmswap_kib: own_swap,
                mem_available_mib: available,
                psi_memory_full_avg10_percent: psi,
                system_pswpin_pages: Some(pswpin),
                system_pswpout_pages: Some(pswpout),
                load_average_1m: None,
                cpu_frequency_mhz: None,
                temperature_millidegrees: None,
                throttled_periods: None,
            };
        telemetry
            .record_sample(sample(200, 183, 0.0, 0, 12_000), 4096, Some(183), 0)
            .unwrap();
        telemetry
            .record_sample(sample(225, 184, 0.99, 0, 12_000), 4096, Some(183), 0)
            .unwrap();
        assert!(!telemetry.stop.load(Ordering::Relaxed));
        assert!(
            telemetry
                .events
                .lock()
                .unwrap()
                .resource_stop_reason
                .is_none()
        );
        telemetry
            .record_sample(sample(225, 184, 1.0, 0, 12_000), 4096, Some(183), 0)
            .unwrap();
        assert!(telemetry.stop.load(Ordering::Relaxed));
        let events = telemetry.events.lock().unwrap();
        let reason = events.resource_stop_reason.as_ref().unwrap();
        assert!(reason.contains("PSI full avg10 1% reached 1.0%"));
        assert!(reason.contains("not causal attribution"));
        assert_eq!(events.samples.len(), 3);
        assert_eq!(
            super::benchmark_status(std::slice::from_ref(reason), &[0], 4.84, true),
            "resource_stop"
        );
        drop(events);
        let fresh = || super::BenchmarkTelemetry {
            started,
            deadline: started + Duration::from_secs(600),
            stop: AtomicBool::new(false),
            events: Mutex::new(super::BenchmarkEvents::default()),
        };
        let own = fresh();
        own.record_sample(sample(225, 184, 0.0, 1, 12_000), 4096, Some(183), 0)
            .unwrap();
        assert!(own.stop.load(Ordering::Relaxed));
        assert!(
            own.events
                .lock()
                .unwrap()
                .resource_stop_reason
                .as_ref()
                .unwrap()
                .contains("VmSwap")
        );
        let reserve = fresh();
        reserve
            .record_sample(sample(225, 183, 0.0, 0, 4095), 4096, Some(183), 0)
            .unwrap();
        assert!(reserve.stop.load(Ordering::Relaxed));
        let swap_alone = fresh();
        swap_alone
            .record_sample(sample(225, 184, 0.0, 0, 12_000), 4096, Some(183), 0)
            .unwrap();
        assert!(!swap_alone.stop.load(Ordering::Relaxed));
        assert!(
            swap_alone
                .record_sample(sample(225, 182, 0.0, 0, 12_000), 4096, Some(183), 0)
                .is_err()
        );
    }

    #[test]
    fn prepared_corpus_checks_hashes_boundaries_and_never_modifies_clips() {
        let root = tempfile::tempdir().unwrap();
        let base = root.path().join("corpus");
        std::fs::create_dir_all(base.join("clips")).unwrap();
        let source = root.path().join("input.mp3");
        std::fs::write(&source, b"fixture source").unwrap();
        let data = vec![0_u8; 28 * 16000 * 2];
        let mut wav = b"RIFF".to_vec();
        wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&[1, 0, 1, 0]);
        wav.extend_from_slice(&16000_u32.to_le_bytes());
        wav.extend_from_slice(&32000_u32.to_le_bytes());
        wav.extend_from_slice(&[2, 0, 16, 0]);
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
        wav.extend_from_slice(&data);
        let source_wav = base.join("audio.wav");
        let full_audio_bytes = 1801_u32 * 16000 * 2;
        let mut full_header = wav[..44].to_vec();
        full_header[4..8].copy_from_slice(&(36 + full_audio_bytes).to_le_bytes());
        full_header[40..44].copy_from_slice(&full_audio_bytes.to_le_bytes());
        std::fs::write(&source_wav, full_header).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&source_wav)
            .unwrap()
            .set_len(44 + u64::from(full_audio_bytes))
            .unwrap();
        let chunks = crate::audio::chunks(1800.0, 28.0, 0.8).unwrap();
        let windows: Vec<_> = chunks
            .iter()
            .enumerate()
            .map(|(index, interval)| {
                let path = base.join("clips").join(format!("{index:05}.wav"));
                let samples = ((interval.end - interval.start) * 16000.0).round() as usize;
                let pcm = vec![0_u8; samples * 2];
                let mut clip = wav[..40].to_vec();
                clip[4..8].copy_from_slice(&(36 + pcm.len() as u32).to_le_bytes());
                clip.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
                clip.extend_from_slice(&pcm);
                std::fs::write(&path, &clip).unwrap();
                serde_json::json!({
                    "index": index, "start": interval.start, "end": interval.end,
                    "samples": samples, "wav_path": format!("corpus/clips/{index:05}.wav"),
                    "wav_sha256": super::hash_file(&path).unwrap(),
                    "pcm_sha256": hex::encode(sha2::Sha256::digest(&pcm))
                })
            })
            .collect();
        let manifest = root.path().join("corpus.json");
        let mut value = serde_json::json!({
            "schema_version": 1, "source_sha256": super::hash_file(&source).unwrap(),
            "audio_seconds": 1800.0,
            "wav": {"path":"corpus/audio.wav", "sha256":super::hash_file(&source_wav).unwrap()},
            "windows": windows
        });
        super::write_json(&manifest, &value).unwrap();
        let output = root.path().join("run");
        assert_eq!(
            super::verify_corpus(&manifest, &source, &output, true)
                .unwrap()
                .1
                .len(),
            67
        );
        assert!(!output.exists());
        let parent_windows: Vec<_> = value["windows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|window| {
                serde_json::json!({
                    "index": window["index"], "start": window["start"], "end": window["end"],
                    "frames": window["samples"], "path": window["wav_path"],
                    "sha256": window["wav_sha256"], "pcm_sha256": window["pcm_sha256"]
                })
            })
            .collect();
        let parent_manifest = root.path().join("study-corpus.json");
        super::write_json(
            &parent_manifest,
            &serde_json::json!({
                "schema": 1, "audio_path": source_wav,
                "audio_sha256": super::hash_file(&source_wav).unwrap(),
                "duration_seconds": 1800.0, "audio_duration_seconds": 1801.0,
                "clips": parent_windows,
                "source_model": {"repo": "fixture", "revision": "fixture"}
            }),
        )
        .unwrap();
        assert!(super::verify_corpus(&parent_manifest, &source_wav, &output, true).is_ok());
        assert!(super::verify_corpus(&parent_manifest, &source, &output, true).is_err());
        value["wav"]["path"] = serde_json::json!(source_wav);
        super::write_json(&manifest, &value).unwrap();
        assert!(super::verify_corpus(&manifest, &source, &output, true).is_ok());
        value["windows"][23]["start"] = serde_json::json!(0.0);
        super::write_json(&manifest, &value).unwrap();
        assert!(super::verify_corpus(&manifest, &source, &output, true).is_err());
        value["windows"][23]["start"] = serde_json::json!(chunks[23].start);
        super::write_json(&manifest, &value).unwrap();
        std::fs::write(base.join("clips/00023.wav"), b"tampered").unwrap();
        assert!(super::verify_corpus(&manifest, &source, &output, true).is_err());
    }

    #[test]
    fn repetition_metric_flags_loops_without_deleting_transcript() {
        assert_eq!(super::repeated_fourgram_fraction("eins zwei drei"), 0.0);
        assert_eq!(
            super::repeated_fourgram_fraction("eins zwei drei vier"),
            0.0
        );
        assert!(
            super::repeated_fourgram_fraction(
                "eins zwei drei vier eins zwei drei vier eins zwei drei vier"
            ) > 0.5
        );
    }

    #[test]
    fn flags_unique_speech_claims_without_diarization_but_preserves_them() {
        let hypothesis = |text: &str| Hypothesis {
            text: text.into(),
            language: None,
            segments: vec![],
            raw_text: None,
            out_of_bounds_segments: vec![],
            processing_mode: None,
            model_revision: None,
        };
        let chunk = Interval {
            start: 0.0,
            end: 28.0,
        };
        let group = vec![
            ("primeline".into(), hypothesis("")),
            ("flix".into(), hypothesis("")),
            ("qwen".into(), hypothesis("unique words")),
        ];
        let no_speech = Diarization {
            turns: vec![],
            exclusive_turns: vec![],
        };
        assert_eq!(
            review_flags(&chunk, &group, &no_speech),
            ["single_asr_hypothesis_without_diarized_speech"]
        );
        assert_eq!(group[2].1.text, "unique words");
        let speech = Diarization {
            turns: vec![Turn {
                start: 1.0,
                end: 2.0,
                speaker: "SPEAKER_00".into(),
            }],
            exclusive_turns: vec![],
        };
        assert!(review_flags(&chunk, &group, &speech).is_empty());
        let repeating = vec![(
            "flix".into(),
            hypothesis("eins zwei drei vier eins zwei drei vier eins zwei drei vier"),
        )];
        assert!(review_flags(&chunk, &repeating, &speech).contains(&"repeated_asr_text"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn failed_disk_write_does_not_publish_a_checkpoint() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let final_path = dir.path().join("00000.json");
        symlink("/dev/full", dir.path().join("00000.partial")).unwrap();
        let error =
            super::write_json(&final_path, &serde_json::json!({"text": "saved"})).unwrap_err();
        assert!(
            error.to_string().contains("No space left on device"),
            "{error:#}"
        );
        assert!(!final_path.exists());
    }

    #[test]
    fn rejects_out_of_clip_timestamps() {
        let value = Hypothesis {
            text: "test".into(),
            language: None,
            segments: vec![WordSpan {
                start: 0.0,
                end: 3.0,
                text: "test".into(),
            }],
            raw_text: None,
            out_of_bounds_segments: Vec::new(),
            processing_mode: None,
            model_revision: None,
        };
        assert!(validate_hypothesis(&value, 1.0).is_err());
    }

    #[test]
    fn whisper_clip_boundary_roundoff_is_not_a_timing_anomaly() {
        let duration = 84.0_f64 - 81.60000000000001_f64;
        assert!(duration < 2.4);
        let mut value = Hypothesis {
            text: "ending".into(),
            language: Some("de".into()),
            segments: vec![WordSpan {
                start: 0.14,
                end: 2.4,
                text: "ending".into(),
            }],
            raw_text: None,
            out_of_bounds_segments: Vec::new(),
            processing_mode: None,
            model_revision: None,
        };
        assert_eq!(clip_whisper_timestamps(&mut value, duration), 0);
        assert_eq!(value.segments[0].end, duration);
        assert_eq!(value.text, "ending");
        assert!(value.raw_text.is_none());
        assert!(value.out_of_bounds_segments.is_empty());
    }

    #[test]
    fn preserves_whisper_hallucinations_outside_the_audio_for_review() {
        let mut value = Hypothesis {
            text: " real partial invented".into(),
            language: Some("german".into()),
            segments: vec![
                WordSpan {
                    start: 0.0,
                    end: 26.0,
                    text: " real".into(),
                },
                WordSpan {
                    start: 26.0,
                    end: 29.0,
                    text: " partial".into(),
                },
                WordSpan {
                    start: 28.0,
                    end: 30.0,
                    text: " invented".into(),
                },
            ],
            raw_text: None,
            out_of_bounds_segments: Vec::new(),
            processing_mode: None,
            model_revision: None,
        };
        assert_eq!(clip_whisper_timestamps(&mut value, 28.0), 2);
        assert_eq!(value.text, " real partial");
        assert_eq!(value.raw_text.as_deref(), Some(" real partial invented"));
        assert_eq!(value.out_of_bounds_segments.len(), 2);
        assert_eq!(value.segments[1].end, 28.0);
        assert!(validate_hypothesis(&value, 28.0).is_ok());
    }

    #[test]
    fn matches_out_of_order_responses_to_their_own_windows() {
        let temp = tempfile::tempdir().unwrap();
        let script = temp.path().join("worker.py");
        fs::write(
            &script,
            r#"
import json, sys
requests = [json.loads(sys.stdin.readline()) for _ in range(3)]
for request in reversed(requests):
    print(json.dumps({"index": request["index"], "text": str(request["index"]), "language": "de", "segments": []}), flush=True)
"#,
        )
        .unwrap();
        let clips = temp.path().join("clips");
        fs::create_dir(&clips).unwrap();
        for index in 0..3 {
            fs::write(clips.join(format!("{index:05}.wav")), b"sample").unwrap();
        }
        let config = Config {
            models: ["primeline", "flix", "qwen", "diarization"]
                .iter()
                .map(|role| ModelSpec {
                    role: (*role).into(),
                    repo: (*role).into(),
                    revision: "pinned".into(),
                    path: temp.path().join(role),
                })
                .collect(),
            asr: [(
                "qwen".into(),
                Adapter {
                    program: "python3".into(),
                    script,
                    engine: None,
                    threads: 1,
                    max_in_flight: 3,
                    args: vec![],
                },
            )]
            .into(),
            diarization: Adapter {
                program: "python3".into(),
                script: temp.path().join("unused.py"),
                engine: None,
                threads: 1,
                max_in_flight: 1,
                args: vec![],
            },
            llm: Llm {
                program: "unused".into(),
                args: vec![],
                ..Llm::default()
            },
            review_rules: None,
            resources: Default::default(),
            quality: Default::default(),
            storage: Default::default(),
            runtime: Default::default(),
            asr_selection: None,
            processing: None,
            alignment: None,
        };
        let chunks = vec![
            Interval {
                start: 0.0,
                end: 1.0,
            };
            3
        ];
        run_asr(
            &config,
            "qwen",
            "qwen",
            &clips,
            temp.path(),
            &chunks,
            WorkerMode {
                concurrent: false,
                offload: false,
                worker_number: 0,
                worker_count: 1,
                deadline: None,
                benchmark: None,
                execution: None,
                retry: None,
                task: None,
            },
        )
        .unwrap();
        for index in 0..3 {
            let value: Hypothesis =
                super::read_json(&temp.path().join("qwen").join(format!("{index:05}.json")))
                    .unwrap();
            assert_eq!(value.text, index.to_string());
            assert_eq!(value.model_revision.as_deref(), Some("pinned"));
        }
        fs::remove_dir_all(temp.path().join("qwen")).unwrap();
        fs::write(
            &config.asr("qwen").script,
            r#"
import json, sys
for _ in range(3):
    json.loads(sys.stdin.readline())
print(json.dumps({"index": 99, "text": "wrong window", "segments": []}), flush=True)
"#,
        )
        .unwrap();
        let error = run_asr(
            &config,
            "qwen",
            "qwen",
            &clips,
            temp.path(),
            &chunks,
            WorkerMode {
                concurrent: false,
                offload: false,
                worker_number: 0,
                worker_count: 1,
                deadline: None,
                benchmark: None,
                execution: None,
                retry: None,
                task: None,
            },
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("unexpected or duplicate chunk 99")
        );
        assert!(!temp.path().join("qwen/00000.json").exists());
    }

    #[test]
    fn selected_stages_run_only_prerequisites_and_never_descendants() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let input = root.join("input.mp3");
        assert!(
            Command::new("ffmpeg")
                .args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=duration=2",
                    "-y"
                ])
                .arg(&input)
                .status()
                .unwrap()
                .success()
        );
        let asr = root.join("asr.py");
        fs::write(
            &asr,
            r#"
import argparse,json,sys
p=argparse.ArgumentParser()
for key in ("engine","model","threads"):p.add_argument("--"+key)
p.add_argument("--serve",action="store_true")
p.parse_args()
for line in sys.stdin:
 r=json.loads(line)
 print(json.dumps({"text":"Guten Tag","language":"de","segments":[]}),flush=True)
"#,
        )
        .unwrap();
        let dia = root.join("dia.py");
        fs::write(
            &dia,
            r#"
import argparse,json,pathlib
p=argparse.ArgumentParser()
for key in ("model","input","output","threads"):p.add_argument("--"+key)
a=p.parse_args()
pathlib.Path(a.output).write_text(json.dumps({"turns":[],"exclusive_turns":[]}))
"#,
        )
        .unwrap();
        let models = ["primeline","flix","qwen","diarization"].into_iter().map(|role| {
            let path = root.join(format!("model-{role}"));
            if role == "primeline" || role == "diarization" {
                fs::create_dir(&path).unwrap();
                fs::write(path.join("weights"),b"test").unwrap();
                fs::write(path.join(".shum-manifest.json"),
                    serde_json::to_vec(&serde_json::json!({"repo":role,"revision":"test","files":{"weights":hash_file(&path.join("weights")).unwrap()}})).unwrap()).unwrap();
            }
            ModelSpec {role:role.into(),repo:role.into(),revision:"test".into(),path}
        }).collect();
        let adapter = Adapter {
            program: "python3".into(),
            script: asr,
            engine: None,
            threads: 1,
            max_in_flight: 1,
            args: vec![],
        };
        let config = Config {
            models,
            asr: ["primeline", "flix", "qwen"]
                .into_iter()
                .map(|r| (r.into(), adapter.clone()))
                .collect(),
            diarization: Adapter {
                script: dia,
                ..adapter
            },
            llm: Llm::default(),
            review_rules: None,
            quality: Default::default(),
            storage: crate::config::Storage {
                keep_working_data: true,
            },
            runtime: Default::default(),
            asr_selection: None,
            processing: None,
            alignment: None,
            resources: crate::config::Resources {
                reserve_mib: 0,
                supervise_asr_with_systemd: false,
                estimated_peak_mib: [("primeline".into(), 1)].into(),
                ..Default::default()
            },
        };
        let output = root.join("stages");
        for step in [
            workflow::Step::Audio,
            workflow::Step::Chunks,
            workflow::Step::AsrPrimeline,
        ] {
            assert_eq!(
                workflow::run_stage(&config, &output, step, Some(&input), true).unwrap(),
                Outcome::StageComplete
            );
        }
        assert!(output.join("primeline/00000.json").is_file());
        assert!(!output.join("flix").exists());
        assert!(!output.join("qwen").exists());
        assert!(!output.join("diarization.json").exists());
        assert!(!output.join("reviews").exists());
        assert!(!workflow::export_paths(&output).unwrap().txt.exists());
        assert_eq!(
            workflow::status(&output).unwrap().stages["asr:primeline"].status,
            workflow::State::Ready
        );
        let separate = root.join("dia-only");
        assert_eq!(
            workflow::run_stage(
                &config,
                &separate,
                workflow::Step::Diarization,
                Some(&input),
                true
            )
            .unwrap(),
            Outcome::StageComplete
        );
        assert!(separate.join("diarization.json").exists());
        assert!(!separate.join("chunks.json").exists());
        assert!(!separate.join("primeline").exists());
    }

    #[test]
    fn runs_three_asr_processes_in_parallel_and_resumes() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let asr = root.join("asr.py");
        fs::write(
            &asr,
            r#"
import argparse, json, pathlib, sys, time
p = argparse.ArgumentParser()
for name in ("engine", "model", "threads"):
    p.add_argument("--" + name)
p.add_argument("--offload-dir")
p.add_argument("--serve", action="store_true")
a = p.parse_args()
assert a.serve
marker = pathlib.Path(a.model).parent / (a.engine + ".started")
with marker.open("a") as stream:
    stream.write("started\n")
if a.offload_dir:
    assert pathlib.Path(a.offload_dir).is_dir()
    (marker.parent / (a.engine + ".offloaded")).write_text(a.offload_dir)
sequential = marker.parent / "sequential"
running = marker.parent / "running"
if a.engine == "qwen" and (marker.parent / "force-oom").exists():
    block = bytearray(200 * 1024 * 1024)
    block[:] = b"x" * len(block)
    time.sleep(2)
if a.engine == "qwen" and (marker.parent / "force-error").exists():
    print(json.dumps({"error": "decode timeout"}), flush=True)
    sys.exit(1)
if sequential.exists():
    assert not running.exists(), "ASR processes overlapped in sequential mode"
    running.write_text(a.engine)
deadline = time.monotonic() + 5
while not sequential.exists() and len(list(marker.parent.glob("*.started"))) != 3:
    if time.monotonic() > deadline:
        raise RuntimeError("ASR processes were not running in parallel")
    time.sleep(0.02)
for request in sys.stdin:
    clip = pathlib.Path(json.loads(request)["input"])
    assert clip.is_file()
    print(json.dumps({"text":"Guten Tag " + clip.stem, "language":"de", "segments":[]}), flush=True)
if sequential.exists():
    running.unlink()
"#,
        )
        .unwrap();
        let dia = root.join("dia.py");
        fs::write(&dia, r#"
import argparse, json, pathlib
p = argparse.ArgumentParser()
for name in ("model", "input", "output", "threads"):
    p.add_argument("--" + name)
a = p.parse_args()
pathlib.Path(a.output).write_text(json.dumps({"turns":[{"start":0.0,"end":70.0,"speaker":"SPEAKER_00"}],"exclusive_turns":[{"start":0.0,"end":70.0,"speaker":"SPEAKER_00"}]}))
"#).unwrap();
        let llm = root.join("llm.py");
        fs::write(&llm, r#"
import json, pathlib, sys
prompt = json.load(sys.stdin)
assert len(prompt["intervals"][0]["hypotheses"]) == 3
pathlib.Path(sys.argv[1]).write_text(json.dumps({"segments":[{"index":s["index"],"text":"Guten Tag " + str(s["index"]),"language":"de","gap":False} for s in prompt["intervals"]]}))
"#).unwrap();
        let input = root.join("sample.mp3");
        let status = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=70",
                "-y",
            ])
            .arg(&input)
            .status()
            .unwrap();
        assert!(status.success());
        for role in ["primeline", "flix", "qwen", "diarization"] {
            let model_dir = root.join(role);
            fs::create_dir_all(&model_dir).unwrap();
            let weights = model_dir.join("weights.bin");
            fs::write(&weights, b"mock model weights").unwrap();
            fs::write(
                model_dir.join(".shum-manifest.json"),
                serde_json::to_vec(&serde_json::json!({
                    "repo": role,
                    "revision": "test-revision",
                    "files": { "weights.bin": super::hash_file(&weights).unwrap() }
                }))
                .unwrap(),
            )
            .unwrap();
        }
        let mut config = Config {
            models: ["primeline", "flix", "qwen", "diarization"]
                .iter()
                .map(|role| ModelSpec {
                    role: (*role).to_owned(),
                    repo: role.to_string(),
                    revision: "test-revision".to_owned(),
                    path: root.join(role),
                })
                .collect(),
            asr: ["primeline", "flix", "qwen"]
                .iter()
                .map(|role| {
                    (
                        (*role).to_owned(),
                        Adapter {
                            program: PathBuf::from("python3"),
                            script: asr.clone(),
                            engine: None,
                            threads: 1,
                            max_in_flight: 1,
                            args: Vec::new(),
                        },
                    )
                })
                .collect(),
            diarization: Adapter {
                program: PathBuf::from("python3"),
                script: dia,
                engine: None,
                threads: 1,
                max_in_flight: 1,
                args: Vec::new(),
            },
            llm: Llm {
                program: PathBuf::from("python3"),
                args: vec![llm.to_string_lossy().into_owned(), "{output}".into()],
                enabled: true,
                ..Llm::default()
            },
            review_rules: None,
            quality: Default::default(),
            storage: crate::config::Storage {
                keep_working_data: true,
            },
            runtime: Default::default(),
            asr_selection: None,
            processing: None,
            alignment: None,
            resources: crate::config::Resources {
                reserve_mib: 0,
                max_asr_workers: 3,
                max_parallel_asr_models: None,
                sequential_asr_roles: false,
                overlap_diarization: false,
                estimated_peak_mib: ["primeline", "flix", "qwen"]
                    .into_iter()
                    .map(|role| (role.to_owned(), 1))
                    .collect(),
                asr_worker_counts: Default::default(),
                asr_worker_peak_mib: Default::default(),
                supervise_asr_with_systemd: false,
                systemd_memory_limit_mib: None,
                systemd_swap_limit_mib: None,
                oom_retries: 2,
                offload_dir: None,
                offload_roles: vec!["flix".to_owned(), "qwen".to_owned()],
                offload_min_free_mib: 8192,
                offload_estimated_peak_mib: [("flix".to_owned(), 6500), ("qwen".to_owned(), 7000)]
                    .into(),
            },
        };
        let output = root.join("job");
        transcribe(&config, &input, &output, false).unwrap();
        let cached_reviews = fs::read(output.join("reviews/00000.json")).unwrap();
        let unavailable_llm = root.join("llm.unavailable");
        fs::rename(&llm, &unavailable_llm).unwrap();
        config.diarization.engine = Some("nemotron".into());
        transcribe(&config, &input, &output, true).unwrap();
        assert_eq!(
            fs::read(output.join("reviews/00000.json")).unwrap(),
            cached_reviews
        );
        for engine in ["nemo", "whisper", "qwen"] {
            assert_eq!(
                fs::read_to_string(root.join(format!("{engine}.started"))).unwrap(),
                "started\n"
            );
        }
        let rebuilt: Transcript =
            read_json(&workflow::export_paths(&output).unwrap().json).unwrap();
        assert!(
            rebuilt
                .segments
                .iter()
                .all(|segment| segment.speaker_details.is_some())
        );
        fs::rename(unavailable_llm, &llm).unwrap();
        let unavailable_asr = root.join("asr.unavailable");
        let unavailable_dia = root.join("dia.unavailable");
        fs::rename(&asr, &unavailable_asr).unwrap();
        fs::rename(&config.diarization.script, &unavailable_dia).unwrap();
        for role in ["primeline", "flix", "qwen", "diarization"] {
            fs::rename(root.join(role), root.join(format!("{role}.unavailable"))).unwrap();
        }
        assert_eq!(
            crate::workflow::rerun(&config, &output, crate::workflow::Step::Review, true).unwrap(),
            crate::workflow::Outcome::Complete
        );
        assert_eq!(
            crate::workflow::rerun(&config, &output, crate::workflow::Step::Export, true).unwrap(),
            crate::workflow::Outcome::Complete
        );
        assert!(
            crate::workflow::status(&output).unwrap().stages["asr:flix"]
                .warning
                .is_some()
        );
        for engine in ["nemo", "whisper", "qwen"] {
            assert_eq!(
                fs::read_to_string(root.join(format!("{engine}.started"))).unwrap(),
                "started\n"
            );
        }
        fs::rename(unavailable_asr, &asr).unwrap();
        fs::rename(&unavailable_dia, &config.diarization.script).unwrap();
        for role in ["primeline", "flix", "qwen", "diarization"] {
            fs::rename(root.join(format!("{role}.unavailable")), root.join(role)).unwrap();
        }
        fs::rename(&config.diarization.script, &unavailable_dia).unwrap();
        assert!(
            crate::workflow::rerun(&config, &output, crate::workflow::Step::Diarization, true)
                .unwrap_err()
                .to_string()
                .contains("diarization")
        );
        assert_eq!(
            crate::workflow::status(&output).unwrap().stages["asr:flix"].status,
            crate::workflow::State::Ready
        );
        fs::rename(unavailable_dia, &config.diarization.script).unwrap();
        assert_eq!(
            crate::workflow::resume(&config, &output, true).unwrap(),
            crate::workflow::Outcome::Complete
        );
        config.llm.enabled = false;
        assert_eq!(
            crate::workflow::rerun(&config, &output, crate::workflow::Step::Review, true).unwrap(),
            crate::workflow::Outcome::PendingReview
        );
        assert!(!workflow::export_paths(&output).unwrap().txt.exists());
        assert!(output.join("review-flags.json").exists());
        let report = workflow::diarization_export_paths(&output).unwrap();
        assert!(report.txt.exists() && report.json.exists());
        assert_eq!(
            crate::workflow::status(&output).unwrap().stages["review"].status,
            crate::workflow::State::PendingExternal
        );
        for engine in ["nemo", "whisper", "qwen"] {
            assert_eq!(
                fs::read_to_string(root.join(format!("{engine}.started"))).unwrap(),
                "started\n"
            );
        }
        config.llm.enabled = true;
        config.llm.probe_args = Some(vec![llm.to_string_lossy().into_owned()]);
        assert_eq!(
            crate::workflow::resume(&config, &output, true).unwrap(),
            crate::workflow::Outcome::PendingReview
        );
        assert!(
            crate::workflow::status(&output).unwrap().stages["review"]
                .warning
                .as_ref()
                .unwrap()
                .contains("LLM access check")
        );
        assert!(!workflow::export_paths(&output).unwrap().txt.exists());
        config.llm.probe_args = None;
        assert_eq!(
            crate::workflow::resume(&config, &output, true).unwrap(),
            crate::workflow::Outcome::Complete
        );
        let probe = root.join("probe.py");
        let probe_calls = root.join("probe.calls");
        fs::write(
            &probe,
            format!(
                "import pathlib, sys\nassert sys.stdin.read() == 'Reply with exactly SHUM_READY. Do not call tools or read files.'\nwith pathlib.Path({:?}).open('a') as stream:\n    stream.write('1')\nprint('SHUM_READY')\n",
                probe_calls.to_string_lossy()
            ),
        )
        .unwrap();
        config.llm.probe_args = Some(vec![probe.to_string_lossy().into_owned()]);
        assert_eq!(
            crate::llm::readiness(&config.llm),
            crate::llm::Readiness::Ready
        );
        assert_eq!(
            crate::workflow::rerun(&config, &output, crate::workflow::Step::Review, true).unwrap(),
            crate::workflow::Outcome::Complete
        );
        assert_eq!(fs::read_to_string(&probe_calls).unwrap(), "1");
        config.llm.probe_args = None;
        let healthy_llm = fs::read(&llm).unwrap();
        fs::write(&llm, "print('invalid response')\n").unwrap();
        assert_eq!(
            crate::workflow::rerun(&config, &output, crate::workflow::Step::Review, true).unwrap(),
            crate::workflow::Outcome::PendingReview
        );
        assert!(!workflow::export_paths(&output).unwrap().json.exists());
        assert!(output.join("review-flags.json").exists());
        fs::write(&llm, healthy_llm).unwrap();
        assert_eq!(
            crate::workflow::resume(&config, &output, true).unwrap(),
            crate::workflow::Outcome::Complete
        );
        transcribe(&config, &input, &output, true).unwrap();
        let transcript: Transcript = serde_json::from_slice(
            &fs::read(workflow::export_paths(&output).unwrap().json).unwrap(),
        )
        .unwrap();
        assert!(transcript.segments.len() >= 2);
        assert_eq!(
            transcript.segments[0].speaker.as_deref(),
            Some("SPEAKER_00")
        );
        assert_eq!(transcript.segments[0].hypotheses.len(), 3);
        assert_eq!(transcript.segments[0].text, "Guten Tag 0");
        for engine in ["nemo", "whisper", "qwen"] {
            assert_eq!(
                fs::read_to_string(root.join(format!("{engine}.started"))).unwrap(),
                "started\n"
            );
        }
        for role in ["primeline", "flix", "qwen"] {
            fs::remove_dir_all(output.join(role)).unwrap();
        }
        fs::write(root.join("sequential"), "").unwrap();
        transcribe(&config, &input, &output, true).unwrap();
        for engine in ["nemo", "whisper", "qwen"] {
            assert_eq!(
                fs::read_to_string(root.join(format!("{engine}.started"))).unwrap(),
                "started\nstarted\n"
            );
        }
        for role in ["primeline", "flix", "qwen"] {
            fs::remove_dir_all(output.join(role)).unwrap();
            config
                .resources
                .estimated_peak_mib
                .insert(role.to_owned(), u64::MAX / 4);
        }
        transcribe(&config, &input, &output, false).unwrap();
        for engine in ["nemo", "whisper", "qwen"] {
            assert_eq!(
                fs::read_to_string(root.join(format!("{engine}.started"))).unwrap(),
                "started\nstarted\nstarted\n"
            );
        }
        fs::remove_file(root.join("sequential")).unwrap();
        for role in ["primeline", "flix", "qwen"] {
            fs::remove_dir_all(output.join(role)).unwrap();
        }
        config.resources.asr_worker_counts.insert("flix".into(), 3);
        config
            .resources
            .asr_worker_peak_mib
            .insert("flix".into(), 1);
        transcribe(&config, &input, &output, false).unwrap();
        assert_eq!(
            fs::read_to_string(root.join("whisper.started")).unwrap(),
            "started\n".repeat(6)
        );
        for index in 0..3 {
            assert!(
                output
                    .join("flix")
                    .join(format!("{index:05}.json"))
                    .exists()
            );
            assert!(
                output
                    .join("flix")
                    .join(format!("worker-{index:02}.stderr"))
                    .exists()
            );
        }
        let log = fs::read_to_string(output.join("resource-events.jsonl")).unwrap();
        let batches: Vec<serde_json::Value> = log
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert!(batches.iter().any(|event| {
            event["type"] == "window"
                && event["role"] == "primeline"
                && event["index"] == 0
                && event["audio_seconds"] == 28.0
                && event["characters"].as_u64().is_some_and(|chars| chars > 0)
                && event["repeated_fourgram_fraction"].as_f64().is_some()
        }));
        assert!(
            batches
                .iter()
                .any(|event| { event["worker_counts"] == serde_json::json!([["flix", 3]]) })
        );
        let last_admission = batches
            .iter()
            .rev()
            .find(|event| event.get("roles").is_some())
            .unwrap();
        assert_eq!(last_admission["roles"], serde_json::json!(["qwen"]));
        assert_eq!(last_admission["using_swap_as_safety_net"], true);
        if std::env::var_os("SHUM_TEST_SYSTEMD").is_some() {
            let started_before: std::collections::BTreeMap<_, _> = ["nemo", "whisper", "qwen"]
                .into_iter()
                .map(|engine| {
                    (
                        engine,
                        fs::read_to_string(root.join(format!("{engine}.started"))).unwrap(),
                    )
                })
                .collect();
            for role in ["primeline", "flix", "qwen"] {
                fs::remove_dir_all(output.join(role)).unwrap();
            }
            config.resources.supervise_asr_with_systemd = true;
            config.resources.systemd_swap_limit_mib = Some(0);
            transcribe(&config, &input, &output, true).unwrap();
            let events = fs::read_to_string(output.join("resource-events.jsonl")).unwrap();
            assert!(events.lines().any(|line| {
                let event: serde_json::Value = serde_json::from_str(line).unwrap();
                event["type"] == "worker"
                    && event["role"] == "primeline"
                    && event["memory_peak_mib"]
                        .as_u64()
                        .is_some_and(|peak| peak > 0)
            }));
            for engine in ["nemo", "whisper", "qwen"] {
                assert_eq!(
                    fs::read_to_string(root.join(format!("{engine}.started"))).unwrap(),
                    format!("{}started\n", started_before[engine])
                );
            }
            fs::remove_dir_all(output.join("qwen")).unwrap();
            fs::write(root.join("force-oom"), "").unwrap();
            config.resources.offload_dir = Some(root.join("private-offload"));
            config.resources.offload_min_free_mib = 1;
            config
                .resources
                .estimated_peak_mib
                .insert("qwen".to_owned(), 1);
            config.resources.systemd_memory_limit_mib = Some(64);
            config.resources.oom_retries = 1;
            assert!(
                transcribe(&config, &input, &output, true)
                    .unwrap_err()
                    .to_string()
                    .contains("waiting for resources")
            );
            assert!(output.join("waiting-resources.json").exists());
            let events = fs::read_to_string(output.join("resource-events.jsonl")).unwrap();
            assert!(events.lines().any(|line| {
                let event: serde_json::Value = serde_json::from_str(line).unwrap();
                event["role"] == "qwen"
                    && event["mode"] == "disk_offload"
                    && event["result"] == "oom-kill"
            }));
            assert!(
                transcribe(&config, &input, &output, true)
                    .unwrap_err()
                    .to_string()
                    .contains("waiting for resources")
            );
            fs::remove_file(root.join("force-oom")).unwrap();
            config.resources.systemd_memory_limit_mib = None;
            transcribe(&config, &input, &output, true).unwrap();
            assert!(!output.join("waiting-resources.json").exists());
            fs::remove_dir_all(output.join("qwen")).unwrap();
            fs::write(root.join("force-error"), "").unwrap();
            assert!(
                transcribe(&config, &input, &output, true)
                    .unwrap_err()
                    .to_string()
                    .contains("decode timeout")
            );
            assert!(!output.join("waiting-resources.json").exists());
            fs::remove_file(root.join("force-error")).unwrap();
            transcribe(&config, &input, &output, true).unwrap();
        }
        fs::remove_dir_all(output.join("flix")).unwrap();
        config.resources.asr_worker_counts.remove("flix");
        config.resources.asr_worker_peak_mib.remove("flix");
        config.resources.offload_dir = Some(root.join("private-offload"));
        config.resources.offload_min_free_mib = 1;
        transcribe(&config, &input, &output, false).unwrap();
        let offloaded: Hypothesis = super::read_json(&output.join("flix/00000.json")).unwrap();
        assert_eq!(offloaded.processing_mode.as_deref(), Some("disk_offload"));
        assert_eq!(offloaded.model_revision.as_deref(), Some("test-revision"));
        assert_eq!(
            fs::read_to_string(root.join("whisper.offloaded")).unwrap(),
            root.join("private-offload").to_string_lossy()
        );
        fs::remove_dir_all(output.join("qwen")).unwrap();
        config
            .resources
            .estimated_peak_mib
            .insert("qwen".to_owned(), u64::MAX / 4);
        config.resources.offload_min_free_mib = u64::MAX;
        assert!(
            transcribe(&config, &input, &output, false)
                .unwrap_err()
                .to_string()
                .contains("offload directory")
        );
        assert!(!output.join("qwen/00000.json").exists());
        config.resources.offload_min_free_mib = 1;
        transcribe(&config, &input, &output, false).unwrap();
        let offloaded: Hypothesis = super::read_json(&output.join("qwen/00000.json")).unwrap();
        assert_eq!(offloaded.processing_mode.as_deref(), Some("disk_offload"));
        assert_eq!(
            fs::read_to_string(root.join("qwen.offloaded")).unwrap(),
            root.join("private-offload").to_string_lossy()
        );
        if std::env::var_os("SHUM_TEST_BENCHMARK").is_some() {
            fs::remove_file(root.join("sequential")).unwrap();
            let long_input = root.join("30-minutes.mp3");
            assert!(
                Command::new("ffmpeg")
                    .args([
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "anullsrc=r=16000:cl=mono",
                        "-t",
                        "1801",
                        "-y",
                    ])
                    .arg(&long_input)
                    .status()
                    .unwrap()
                    .success()
            );
            let benchmark = root.join("benchmark");
            let blocked = root.join("blocked-benchmark");
            assert!(
                benchmark_asr(
                    &config,
                    &long_input,
                    &blocked,
                    "primeline",
                    super::BenchmarkOptions {
                        offload: false,
                        workers: 2,
                        worker_peak_mib: Some(u64::MAX),
                        corpus_manifest: None,
                    },
                )
                .unwrap_err()
                .to_string()
                .contains("resource stop before worker launch")
            );
            let blocked_report: serde_json::Value =
                super::read_json(&blocked.join("benchmark.json")).unwrap();
            assert_eq!(blocked_report["status"], "resource_stop");
            assert_eq!(blocked_report["completed_indices"], serde_json::json!([]));
            assert_eq!(
                blocked_report["missing_indices"].as_array().unwrap().len(),
                67
            );
            assert_eq!(blocked_report["workers"], serde_json::json!([]));
            benchmark_asr(
                &config,
                &long_input,
                &benchmark,
                "primeline",
                super::BenchmarkOptions {
                    offload: false,
                    workers: 2,
                    worker_peak_mib: Some(1),
                    corpus_manifest: None,
                },
            )
            .unwrap();
            let report: serde_json::Value =
                super::read_json(&benchmark.join("benchmark.json")).unwrap();
            assert_eq!(report["audio_seconds"], 1800.0);
            assert_eq!(report["window_count"], 67);
            assert_eq!(report["worker_count"], 2);
            assert_eq!(report["under_ten_minutes"], true);
            assert_eq!(
                (0..67)
                    .filter(|i| benchmark
                        .join("primeline")
                        .join(format!("{i:05}.json"))
                        .exists())
                    .count(),
                67
            );
            let expired = root.join("expired-benchmark");
            let chunks = crate::audio::chunks(1800.0, 28.0, 0.8).unwrap();
            let error = super::run_asr(
                &config,
                "primeline",
                "test",
                &benchmark.join("clips"),
                &expired,
                &chunks,
                super::WorkerMode {
                    concurrent: false,
                    offload: false,
                    worker_number: 0,
                    worker_count: 1,
                    deadline: Some(std::time::Instant::now()),
                    benchmark: None,
                    execution: None,
                    retry: None,
                    task: None,
                },
            )
            .unwrap_err();
            assert!(error.to_string().contains("600-second benchmark limit"));
            assert!(!expired.join("primeline/00000.json").exists());
            assert!(
                benchmark_asr(
                    &config,
                    &long_input,
                    &benchmark,
                    "primeline",
                    super::BenchmarkOptions {
                        offload: false,
                        workers: 2,
                        worker_peak_mib: Some(1),
                        corpus_manifest: None,
                    },
                )
                .is_err()
            );
            let diarization_benchmark = root.join("diarization-benchmark");
            benchmark_diarization(&config, &long_input, &diarization_benchmark).unwrap();
            let report: serde_json::Value =
                super::read_json(&diarization_benchmark.join("benchmark.json")).unwrap();
            assert_eq!(report["audio_seconds"], 1800.0);
            assert_eq!(report["role"], "diarization");
            assert_eq!(report["under_ten_minutes"], true);
            assert!(diarization_benchmark.join("diarization.json").exists());
        }
        let flix_script = root.join("flix.py");
        config.asr.get_mut("flix").unwrap().script = flix_script.clone();
        fs::remove_file(output.join("diarization.json")).unwrap();
        assert!(
            crate::workflow::rerun(&config, &output, crate::workflow::Step::AsrFlix, true).is_err()
        );
        let stages = crate::workflow::status(&output).unwrap().stages;
        assert_eq!(stages["diarization"].status, crate::workflow::State::Ready);
        assert_eq!(
            stages["asr:primeline"].status,
            crate::workflow::State::Ready
        );
        assert_eq!(stages["asr:flix"].status, crate::workflow::State::Failed);
        assert!(!workflow::export_paths(&output).unwrap().txt.exists());
        fs::copy(&asr, &flix_script).unwrap();
        assert_eq!(
            crate::workflow::resume(&config, &output, true).unwrap(),
            crate::workflow::Outcome::Complete
        );
        let weights = root.join("flix/weights.bin");
        fs::write(&weights, b"corrupted").unwrap();
        assert!(
            crate::workflow::rerun(&config, &output, crate::workflow::Step::AsrFlix, true)
                .unwrap_err()
                .to_string()
                .contains("checksum")
        );
        let stages = crate::workflow::status(&output).unwrap().stages;
        assert_eq!(stages["asr:flix"].status, crate::workflow::State::Failed);
        assert_eq!(stages["diarization"].status, crate::workflow::State::Ready);
        fs::write(weights, b"mock model weights").unwrap();
        assert_eq!(
            crate::workflow::resume(&config, &output, true).unwrap(),
            crate::workflow::Outcome::Complete
        );
    }
}

#[cfg(test)]
#[test]
fn whole_source_join_retains_all_bytes_and_original_source_indices() {
    use crate::speaker_attribution::{AcousticInterval, AsrSource, SourceRef, TextUnitKind};
    let hypothesis = Hypothesis {
        text: "да ein!".into(),
        language: Some("de".into()),
        segments: Vec::new(),
        raw_text: None,
        out_of_bounds_segments: Vec::new(),
        processing_mode: None,
        model_revision: None,
    };
    let source = AsrSource {
        reference: SourceRef {
            source_id: "primeline".into(),
            chunk_index: 0,
        },
        hypothesis: &hypothesis,
        window: AcousticInterval {
            start: 0.0,
            end: 4.0,
        },
    };
    let units = merge_whole_source_units(&source, &mut []).unwrap();
    assert_eq!(
        units
            .iter()
            .map(|unit| &hypothesis.text[unit.reference.token_byte_range.clone()])
            .collect::<String>(),
        hypothesis.text
    );
    for (index, unit) in units.iter().enumerate() {
        assert_eq!(unit.reference.source, source.reference);
        assert_eq!(unit.reference.unit_index, index);
        assert!(unit.timing.is_none() && unit.acoustic_support.is_none());
        if unit.kind == TextUnitKind::Lexical {
            assert_eq!(unit.quality_rejections, ["no_valid_tdt_source_partition"]);
        }
    }
}

#[cfg(test)]
#[test]
fn wholefile_consumer_chain_preserves_source_ranges_resume_and_cancellation() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let package = root.join("packages/alignment");
    fs::create_dir_all(&package)?;
    for name in ["__init__.py", "core.py", "backends.py"] {
        fs::write(package.join(name), "")?;
    }
    fs::write(
        package.join("worker.py"),
        r#"import argparse,hashlib,json,pathlib,re,time,wave
p=argparse.ArgumentParser();p.add_argument('--batch-request');p.add_argument('--progress-events',action='store_true');a=p.parse_args()
batch=json.loads(pathlib.Path(a.batch_request).read_text());resources=batch['resources']
directory=pathlib.Path(a.batch_request).parent;root=pathlib.Path(__file__).parents[2]
with (directory/'launches').open('a') as f:f.write('launch\n')
if (root/'hold-alignment').exists():
 (root/'alignment-waiting').write_text('waiting')
 while (root/'hold-alignment').exists():time.sleep(.01)
for entry in batch['requests']:
 r=entry['request'];assert r['schema_version']==3
 s=r['selection'];assert s['source_id']=='primeline' and s['source_chunk_index']==0
 canonical_path=pathlib.Path(s['source_path']);raw=canonical_path.read_bytes();canonical=json.loads(raw)['text']
 assert hashlib.sha256(raw).hexdigest()==s['source_artifact_sha256']
 assert hashlib.sha256(canonical.encode()).hexdigest()==s['full_source_text_sha256']
 lo,hi=s['text_byte_range'];assert canonical.encode()[lo:hi].decode()==r['sources'][0]['text']
 assert hashlib.sha256(pathlib.Path(r['audio']['path']).read_bytes()).hexdigest()==s['source_audio_sha256']==r['audio']['sha256']
 with wave.open(r['audio']['path']) as wav:
  assert wav.getnframes()/16000==s['source_audio_duration'];first,last=s['sample_range']
  assert 0<=first<last<=wav.getnframes();wav.setpos(first);samples=wav.readframes(last-first)
 assert len(samples)==(last-first)*2
 assert r['audio']['global_offset']==s['source_audio_global_offset']+first/16000
 assert r['audio']['local_window']==[0,(last-first)/16000]
 metadata=json.loads(pathlib.Path(r['tdt']['path']).read_bytes())
 assert metadata['source_text_sha256']==s['full_source_text_sha256']
 assert metadata['audio']['sha256']==s['source_audio_sha256']
 assert hashlib.sha256(pathlib.Path(r['tdt']['path']).read_bytes()).hexdigest()==s['tdt_sha256']
 for token in metadata['tokens']:
  start,end=token['text_byte_range']
  if start<hi and end>lo and token['token'].strip():assert first/16000<=token['emission_seconds']<=last/16000
 sources=[]
 for source in r['sources']:
  refs=[{'kind':'lexical' if m.group().isalnum() else 'format','text':m.group(),
         'char_range':[m.start(),m.end()],
         'byte_range':[len(source['text'][:m.start()].encode()),len(source['text'][:m.end()].encode())]}
        for m in re.finditer(r'\w+|[^\w]+',source['text'])]
  units=[dict(ref,index=i,word_start=None,word_end=None,candidate_proposals=[],
         speech_support_regions=[],global_speech_support_regions=[],uncertainty_envelope=None,
         global_uncertainty_envelope=None,quality_rejections=['synthetic_unresolved'],
         presenceUnverified=True,timestamp_precision='unresolved')
         for i,ref in enumerate(ref for ref in refs if ref['kind']=='lexical')]
  sources.append(dict(source,format_refs=refs,units=units))
 result={'schema_version':3,'kind':'canonical_acoustic_support','selection':dict(s),'audio':r['audio'],
         'coordinates':{'unit':'seconds','origin':'input_wav_start','global_offset':r['audio']['global_offset']},
         'warnings':[],'presenceUnverified':True,'certified_word_timing_count':0,'sources':sources,
         'model_provenance':{key:resources.get(key) for key in ('mms','vad','whisper','xlsr','runtime_packages','calibration')}}
 if (root/'mutate-range').exists():result['selection']['text_byte_range']=[0,hi]
 encoded=json.dumps(result).encode();pathlib.Path(entry['output']).write_bytes(encoded)
 print(json.dumps({'key':entry['key'],'output_sha256':hashlib.sha256(encoded).hexdigest()}),flush=True)
"#,
    )?;
    let resource = root.join("resources.json");
    write_json(
        &resource,
        &serde_json::json!({"schema_version":1,"mms":{"sha256":"a".repeat(64)},
        "vad":{"sha256":"b".repeat(64)},"score_boundary":-8.0,"calibration":{"provenance":"synthetic"},
        "language_codes":{},"runtime_packages":{}}),
    )?;
    let artifact = root.join("local-artifact");
    fs::create_dir_all(&artifact)?;
    write_json(
        &artifact.join(".shum-primeline-onnx.json"),
        &serde_json::json!({"version":2,
        "attention":{"type":"rel_pos_local_attn","context_size":[256,256]}}),
    )?;
    let asr = root.join("primeline_onnx_worker.py");
    fs::write(
        &asr,
        r#"import argparse,hashlib,json,pathlib,sys,wave
p=argparse.ArgumentParser()
for key in ('engine','model','threads','onnx-model'):p.add_argument('--'+key)
for key in ('alignment-metadata','require-local-attention','serve'):p.add_argument('--'+key,action='store_true')
a=p.parse_args();assert a.require_local_attention and a.alignment_metadata
root=pathlib.Path(__file__).parent
for line in sys.stdin:
 r=json.loads(line);path=pathlib.Path(r['input']);assert path.name=='audio.wav'
 with (root/'asr-launches').open('a') as f:f.write(str(path)+'\n')
 with wave.open(str(path)) as wav:duration=wav.getnframes()/16000
 text='да ein! Guten Tag.';tokens=[];cursor=0
 for token,point in [('да ',.1),('ein!',1.5),(' ',1.5),('Guten ',2.5),('Tag.',3.5)]:
  end=cursor+len(token.encode());tokens.append({'token':token,'text_byte_range':[cursor,end],'emission_seconds':point});cursor=end
 manifest=pathlib.Path(a.onnx_model)/'.shum-primeline-onnx.json'
 metadata={'schema_version':1,'kind':'tdt_token_emission_anchors','source_text_sha256':hashlib.sha256(text.encode()).hexdigest(),
   'audio':{'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'sample_rate':16000,'duration_seconds':duration},
   'coordinates':{'unit':'seconds','origin':'input_wav_start','window_start':0,'window_end':duration,'global_offset':0},
   'token_text_mapping':{'status':'exact','range_unit':'utf8_bytes'},'tokens':tokens,
   'model':{'repo':'synthetic-primeline','revision':'test','artifact_manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest()}}
 pathlib.Path(r['output']+'.alignment.json').write_text(json.dumps(metadata))
 response={'text':text,'language':'de','segments':[]}
 if 'index' in r:response['index']=r['index']
 print(json.dumps(response),flush=True)
"#,
    )?;
    let dia = root.join("dia.py");
    fs::write(
        &dia,
        r#"import argparse,json,pathlib,wave
p=argparse.ArgumentParser()
for key in ('model','input','output','threads'):p.add_argument('--'+key)
a=p.parse_args()
with pathlib.Path(__file__).with_name('native-launches').open('a') as f:f.write('launch\n')
with wave.open(a.input) as wav:duration=wav.getnframes()/16000
pathlib.Path(a.output).write_text(json.dumps({'turns':[{'start':0,'end':duration,'speaker':'SPEAKER_00'}],'exclusive_turns':[]}))
"#,
    )?;
    let llm = root.join("llm.py");
    fs::write(
        &llm,
        r#"import json,pathlib,sys
p=json.load(sys.stdin)
with pathlib.Path(__file__).with_name('llm-launches').open('a') as f:f.write('local synthetic review\n')
if p.get('review_contract') == 'conversation-v2':
 reply={'schema_version':2,'turns':[{'source_ids':[s['id'] for s in p['sources']],'speakers':p['sources'][0]['speakers'],'text':' '.join(s['text'] for s in p['sources']),'language':'de','issues':[]}]}
else:
 reply={'segments':[{'index':s['index'],'text':s['text'],'language':'de','gap':False} for s in p['scopes']]}
pathlib.Path(sys.argv[1]).write_text(json.dumps(reply))
"#,
    )?;
    let mut models = Vec::new();
    for role in ["primeline", "diarization"] {
        let directory = root.join(role);
        fs::create_dir_all(&directory)?;
        fs::write(directory.join("weights"), b"synthetic")?;
        write_json(
            &directory.join(".shum-manifest.json"),
            &serde_json::json!({"repo":role,"revision":"test",
            "files":{"weights":hash_file(&directory.join("weights"))?}}),
        )?;
        models
            .push(serde_json::json!({"role":role,"repo":role,"revision":"test","path":directory}));
    }
    let mut config: Config = serde_json::from_value(serde_json::json!({"models":models,
        "asr":{"primeline":{"program":"python3","script":asr,"engine":"nemo","threads":1,
            "args":["--onnx-model",artifact,"--require-local-attention"]}},
        "diarization":{"program":"python3","script":dia,"threads":1},
        "llm":{"program":"python3","args":[llm,"{output}"],"provider":"custom","enabled":true},
        "alignment":{"program":"python3","package_root":package.parent(),"resources":resource,"capture_tdt_roles":["primeline"]},
        "processing":{"model":"primeline","processing":{"mode":"whole_file","max_seconds":16,"min_available_mib":1,
            "alignment":{"block_seconds":2,"overlap_seconds":0.4}}}}))?;
    config.storage.keep_working_data = true;
    config.asr_selection = Some(vec!["primeline".into()]);
    config.quality.enabled = false;
    config.resources.reserve_mib = 0;
    config
        .resources
        .estimated_peak_mib
        .insert("primeline".into(), 1);
    config
        .resources
        .asr_worker_peak_mib
        .insert("primeline".into(), 1);
    let input = root.join("original.utf8.mp3");
    assert!(
        Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=duration=4",
                "-y"
            ])
            .arg(&input)
            .status()?
            .success()
    );
    let output = root.join("project");
    assert_eq!(
        transcribe_selected(
            &config,
            &input,
            &output,
            true,
            None,
            Some(workflow::Step::Alignment)
        )?,
        Outcome::StageComplete
    );
    let chunks = asr_intervals(
        &read_json(&output.join("manifest.json"))?,
        audio::normalized_wav_duration(&output.join("audio.wav"))?,
    )?;
    assert_eq!(chunks.len(), 1);
    assert!(!output.join("clips/00000.wav").exists());
    assert!(!output.join("diarization.json").exists());
    let canonical: Hypothesis = read_json(&output.join("primeline/00000.json"))?;
    let aligned: serde_json::Value = read_json(&output.join("alignment.json"))?;
    assert_eq!(aligned["schema_version"], 3);
    let units: Vec<crate::speaker_attribution::AlignedTextUnit> =
        serde_json::from_value(aligned["units"].clone())?;
    assert_eq!(
        units
            .iter()
            .map(|unit| &canonical.text[unit.reference.token_byte_range.clone()])
            .collect::<String>(),
        canonical.text
    );
    for (index, unit) in units.iter().enumerate() {
        assert_eq!(unit.reference.source.source_id, "primeline");
        assert_eq!(unit.reference.source.chunk_index, 0);
        assert_eq!(unit.reference.unit_index, index);
        assert!(unit.timing.is_none());
    }
    let partitions = output.join("alignments/source-partitions.json");
    let before = fs::read(&partitions)?;
    let modified = std::time::UNIX_EPOCH + Duration::from_secs(10);
    File::open(&partitions)?.set_times(fs::FileTimes::new().set_modified(modified))?;
    let before_replay = crate::execution::snapshot(&output)?;
    let alignment_before = &before_replay.stages["alignment"];
    assert!(alignment_before.units.len() > chunks.len());
    assert_eq!(alignment_before.done.len(), alignment_before.units.len());
    assert_eq!(
        transcribe_selected(
            &config,
            &input,
            &output,
            true,
            None,
            Some(workflow::Step::ReviewFlags)
        )?,
        Outcome::StageComplete
    );
    let after_replay = crate::execution::snapshot(&output)?;
    let alignment_after = &after_replay.stages["alignment"];
    assert_eq!(alignment_after.units, alignment_before.units);
    assert_eq!(alignment_after.done, alignment_before.done);
    assert_eq!(
        alignment_after.numeric_total,
        alignment_before.numeric_total
    );
    assert_eq!(alignment_after.numeric_done, alignment_before.numeric_done);
    let replay_events = crate::execution::events(&output, before_replay.revision, 1000)?;
    assert!(replay_events.iter().all(|event| {
        event.step.as_deref() != Some("alignment")
            || !matches!(event.kind.as_str(), "units" | "cached_unit_done")
    }));
    assert_eq!(
        transcribe_selected(
            &config,
            &input,
            &output,
            true,
            None,
            Some(workflow::Step::ReviewFlags)
        )?,
        Outcome::StageComplete
    );
    let second_replay = crate::execution::snapshot(&output)?;
    for step in ["review-flags", "review"] {
        assert_eq!(
            second_replay.stages[step].units,
            after_replay.stages[step].units
        );
        assert_eq!(
            second_replay.stages[step].done,
            after_replay.stages[step].done
        );
    }
    assert!(output.join("diarization.json").exists());
    assert!(output.join("utterances.json").exists());
    assert!(!root.join("llm-launches").exists());
    assert_eq!(fs::read(&partitions)?, before);
    assert_eq!(fs::metadata(&partitions)?.modified()?, modified);
    assert_eq!(
        transcribe_selected(&config, &input, &output, true, None, None)?,
        Outcome::Complete
    );
    let paths = workflow::export_paths(&output)?;
    assert_eq!(paths.txt.file_name().unwrap(), "original.utf8.txt");
    let exported: serde_json::Value = read_json(&paths.json)?;
    assert_eq!(exported["sources"].as_array().unwrap().len(), 1);
    assert_eq!(
        exported["sources"][0]["source_ref"],
        serde_json::json!({"source_id":"primeline","chunk_index":0})
    );
    assert_eq!(
        crate::conversation_review::normalize_whitespace(
            &exported["reviewed"]["turns"]
                .as_array()
                .unwrap()
                .iter()
                .map(|turn| turn["text"].as_str().unwrap())
                .collect::<Vec<_>>()
                .join(" ")
        ),
        crate::conversation_review::normalize_whitespace(&canonical.text)
    );
    assert_eq!(
        transcribe_selected(&config, &input, &output, true, None, None)?,
        Outcome::Complete
    );
    assert_eq!(fs::metadata(&partitions)?.modified()?, modified);
    for path in [
        root.join("asr-launches"),
        root.join("native-launches"),
        root.join("llm-launches"),
        output.join("alignments/launches"),
    ] {
        assert_eq!(fs::read_to_string(path)?.lines().count(), 1);
    }
    // Explicit aggregate reruns reuse valid per-range outputs. Invalidate only
    // this fixture's range identities to exercise owned in-flight cancellation.
    for entry in fs::read_dir(output.join("alignments"))? {
        let path = entry?.path();
        if path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().ends_with(".identity.json"))
        {
            fs::remove_file(path)?;
        }
    }
    fs::write(root.join("hold-alignment"), "hold")?;
    let cancelled = thread::scope(|scope| -> Result<Outcome> {
        let cancel = scope.spawn(|| -> Result<()> {
            let deadline = Instant::now() + Duration::from_secs(30);
            while !root.join("alignment-waiting").exists() {
                ensure!(
                    Instant::now() < deadline,
                    "synthetic alignment never entered cancellable worker"
                );
                thread::sleep(Duration::from_millis(10));
            }
            let snapshot = crate::execution::snapshot(&output)?;
            let attempt = snapshot.stages["alignment"]
                .active_attempt
                .clone()
                .context("alignment has no active attempt")?;
            crate::execution::enqueue(
                &output,
                &crate::execution::ControlRequest {
                    version: 1,
                    request_id: "wholefile-cancel".into(),
                    expected_revision: None,
                    initiator: crate::execution::Initiator::User,
                    reason: "regression control".into(),
                    evidence: Vec::new(),
                    confirmed: true,
                    action: crate::execution::ControlAction::CancelAttempt {
                        attempt_id: attempt,
                    },
                },
            )?;
            Ok(())
        });
        let outcome = transcribe_selected(
            &config,
            &input,
            &output,
            true,
            Some("alignment"),
            Some(workflow::Step::Alignment),
        );
        cancel.join().expect("control thread panicked")?;
        outcome
    })?;
    assert_eq!(cancelled, Outcome::Blocked);
    assert_eq!(
        crate::execution::snapshot(&output)?.stages["alignment"].status,
        workflow::State::Cancelled
    );
    fs::remove_file(root.join("hold-alignment"))?;
    assert_eq!(
        transcribe_selected(
            &config,
            &input,
            &output,
            true,
            Some("alignment"),
            Some(workflow::Step::ReviewFlags)
        )?,
        Outcome::StageComplete
    );
    assert_eq!(
        fs::read_to_string(root.join("asr-launches"))?
            .lines()
            .count(),
        1
    );
    fs::write(root.join("mutate-range"), "mutation")?;
    let error = transcribe_selected(
        &config,
        &input,
        &root.join("foreign-range"),
        true,
        None,
        Some(workflow::Step::Alignment),
    )
    .expect_err("mutated original source range accepted");
    assert!(format!("{error:#}").contains("source range/origin identity changed"));
    fs::remove_file(root.join("mutate-range"))?;
    // A configured ASR reserve larger than all real RAM must not block unloaded cached work.
    let mut admission_manifest: JobManifest = read_json(&output.join("manifest.json"))?;
    if let audio::ProcessingMode::WholeFile {
        min_available_mib, ..
    } = &mut admission_manifest.processing.as_mut().unwrap().processing
    {
        *min_available_mib = u64::MAX;
    }
    assert_eq!(asr_intervals(&admission_manifest, chunks[0].end)?, chunks);
    let launches_before = fs::read(root.join("asr-launches"))?;
    let original_manifest = fs::read(output.join("manifest.json"))?;
    write_json(&output.join("manifest.json"), &admission_manifest)?;
    let mode = WorkerMode {
        concurrent: false,
        offload: false,
        worker_number: 0,
        worker_count: 1,
        deadline: None,
        benchmark: None,
        execution: None,
        retry: None,
        task: None,
    };
    assert_eq!(
        run_asr(
            &config,
            "primeline",
            "nemo",
            &output.join("clips"),
            &output,
            &chunks,
            mode
        )?,
        WorkerOutcome::Complete
    );
    let tdt_path = output.join("primeline/00000.json.alignment.json");
    let model_manifest = artifact.join(".shum-primeline-onnx.json");
    let tdt = crate::utterance_pipeline::TdtInput {
        path: &tdt_path,
        source_id: "primeline",
        source_text: &canonical.text,
        model_manifest: &model_manifest,
    };
    let status = workflow::status(&output)?;
    let execution = crate::execution::Handle::open(&output, &status)?;
    let task = task_context(&execution, "alignment", None);
    let cached = align_whole_source(
        config.alignment.as_ref().unwrap(),
        &admission_manifest,
        &output,
        &output.join("alignments"),
        &[("primeline".into(), canonical.clone())],
        Some(&tdt),
        status.recording_language,
        &execution,
        &task,
    )?;
    assert!(!cached.is_empty() && cached.iter().all(|chunk| chunk.cached));
    let fresh = root.join("fresh-insufficient-ASR-reserve");
    fs::create_dir_all(&fresh)?;
    write_json(&fresh.join("manifest.json"), &admission_manifest)?;
    fs::hard_link(output.join("audio.wav"), fresh.join("audio.wav"))?;
    let error = run_asr(
        &config,
        "primeline",
        "nemo",
        &fresh.join("clips"),
        &fresh,
        &chunks,
        mode,
    )
    .expect_err("new whole-file ASR ignored its configured memory admission");
    assert!(format!("{error:#}").contains("available memory for whole-file ASR"));
    assert_eq!(fs::read(root.join("asr-launches"))?, launches_before);
    fs::write(output.join("manifest.json"), original_manifest)?;
    Ok(())
}
