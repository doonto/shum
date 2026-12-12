use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, IsTerminal, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow};
use crossterm::{
    cursor::{Hide, MoveTo, Show},
    event::{self, Event as InputEvent, KeyCode, KeyEvent, KeyEventKind, KeyModifiers},
    execute, queue,
    style::{Color, ResetColor, SetForegroundColor},
    terminal::{self, Clear, ClearType, EnterAlternateScreen, LeaveAlternateScreen},
};
use unicode_width::UnicodeWidthChar;

use crate::{
    execution::{self, ControlAction, ControlRequest, Handle, Initiator, Snapshot},
    workflow::{self, State},
};

const POLL: Duration = Duration::from_millis(250);

fn colors_enabled(tty: bool, no_color: bool, term: &str) -> bool {
    tty && !no_color && term != "dumb"
}

pub struct Guard {
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<Result<()>>>,
    interactive: bool,
    handle: Handle,
    context: Arc<DisplayContext>,
}

struct DisplayContext {
    initial: Snapshot,
    project: String,
    source: String,
    started: Instant,
}

pub struct Terminal;

impl Terminal {
    pub fn start(handle: Handle, started: Instant) -> Result<Guard> {
        let interactive = io::stdin().is_terminal()
            && io::stderr().is_terminal()
            && std::env::var("TERM").is_ok_and(|term| term != "dumb");
        let context = Arc::new(DisplayContext {
            initial: handle.snapshot()?,
            project: handle.project().display().to_string(),
            source: workflow::status(handle.project())?
                .input
                .display()
                .to_string(),
            started,
        });
        if interactive {
            terminal::enable_raw_mode().context("could not enable terminal input")?;
            if let Err(error) = execute!(io::stderr(), EnterAlternateScreen, Hide) {
                if let Err(restore_error) = execute!(io::stderr(), Show, LeaveAlternateScreen) {
                    eprintln!("could not restore terminal screen: {restore_error}");
                }
                terminal::disable_raw_mode().context("could not restore terminal input")?;
                return Err(error).context("could not initialize terminal view");
            }
        }
        let stop = Arc::new(AtomicBool::new(false));
        let stopping = Arc::clone(&stop);
        let worker_handle = handle.clone();
        let worker_context = Arc::clone(&context);
        let worker =
            thread::spawn(move || run(worker_handle, interactive, &stopping, &worker_context));
        Ok(Guard {
            stop,
            worker: Some(worker),
            interactive,
            handle,
            context,
        })
    }
}

pub fn start(handle: Handle, started: Instant) -> Result<Guard> {
    Terminal::start(handle, started)
}

impl Guard {
    pub fn finish(mut self, outcome: Option<workflow::Outcome>) -> Result<()> {
        self.stop.store(true, Ordering::Release);
        let result = self.worker.take().expect("terminal worker exists").join();
        let restore = if self.interactive {
            let screen = execute!(io::stderr(), Show, LeaveAlternateScreen);
            let input = terminal::disable_raw_mode();
            screen.context("could not restore terminal screen")?;
            input.context("could not restore terminal input")
        } else {
            Ok(())
        };
        restore?;
        result.map_err(|panic| anyhow!("terminal worker panicked: {panic:?}"))??;
        let snapshot = self.handle.snapshot()?;
        for line in summary_lines(&snapshot, &self.context, outcome) {
            eprintln!("{line}");
        }
        if snapshot
            .stages
            .get("diarization")
            .is_some_and(|stage| stage.status == State::Ready)
        {
            let paths = workflow::diarization_export_paths(self.handle.project())?;
            if paths.txt.is_file() && paths.json.is_file() {
                eprintln!("Diarization TXT: {}", paths.txt.display());
                eprintln!("Diarization JSON: {}", paths.json.display());
            } else {
                eprintln!(
                    "Warning: standalone diarization reports are unavailable; inspect {}",
                    self.handle.project().display()
                );
            }
        }
        match crate::quality::saved_summary(self.handle.project()) {
            Ok(Some(quality)) => {
                let findings = [
                    "asr_finding_count",
                    "audio_finding_count",
                    "resource_finding_count",
                ]
                .iter()
                .filter_map(|key| quality[*key].as_u64())
                .sum::<u64>();
                if findings > 0 {
                    eprintln!(
                        "Quality findings: {findings} · {}",
                        crate::quality::report_path(self.handle.project()).display()
                    );
                }
                if quality["execution_status"] == "failed" {
                    eprintln!(
                        "Warning: quality diagnostics failed · {}",
                        crate::quality::report_path(self.handle.project()).display()
                    );
                }
                if let Some(error) = quality["error"].as_str() {
                    eprintln!("Warning: {}", clipped(error, usize::MAX));
                }
                if let Some(errors) = quality["errors"].as_array() {
                    for error in errors {
                        eprintln!("Warning: {}", clipped(&error.to_string(), usize::MAX));
                    }
                }
            }
            Ok(None) => {}
            Err(error) => eprintln!("Warning: could not read quality summary: {error:#}"),
        }
        if outcome == Some(workflow::Outcome::Complete) {
            eprintln!(
                "JSON: {}",
                workflow::export_paths(self.handle.project())?
                    .json
                    .display()
            );
        }
        Ok(())
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        if self.worker.is_some() {
            self.stop.store(true, Ordering::Release);
            if let Some(worker) = self.worker.take() {
                match worker.join() {
                    Ok(Err(error)) => eprintln!("terminal view failed: {error:#}"),
                    Err(error) => eprintln!("terminal worker panicked: {error:?}"),
                    Ok(Ok(())) => {}
                }
            }
            if self.interactive {
                if let Err(error) = execute!(io::stderr(), Show, LeaveAlternateScreen) {
                    eprintln!("could not restore terminal screen: {error}");
                }
                if let Err(error) = terminal::disable_raw_mode() {
                    eprintln!("could not restore terminal input: {error}");
                }
            }
        }
    }
}

#[derive(Default)]
struct Throughput {
    context: Option<(Option<String>, Option<String>, String)>,
    last_total: Option<u64>,
    last_done: u64,
    last_time: Option<Instant>,
    samples: Vec<f64>,
    sample_units: Vec<u64>,
}

impl Throughput {
    fn observe_stage(
        &mut self,
        stage: &execution::StageView,
        done: u64,
        total: Option<u64>,
        now: Instant,
    ) {
        let context = (
            stage.active_attempt.clone(),
            stage.operation.clone(),
            stage.unit.clone(),
        );
        if self.context.as_ref() != Some(&context) {
            *self = Self {
                context: Some(context),
                ..Self::default()
            };
        }
        self.observe(done, total.unwrap_or(0), now);
    }

    fn observe(&mut self, done: u64, total: u64, now: Instant) {
        if self.last_total != Some(total) || done < self.last_done {
            self.samples.clear();
            self.sample_units.clear();
            self.last_time = None;
        }
        if done > self.last_done {
            if let Some(last) = self.last_time {
                let elapsed = now.duration_since(last).as_secs_f64();
                if elapsed > 0.0 {
                    self.samples.push(elapsed / (done - self.last_done) as f64);
                    self.sample_units.push(done - self.last_done);
                    if self.samples.len() > 8 {
                        self.samples.remove(0);
                        self.sample_units.remove(0);
                    }
                }
            }
            self.last_time = Some(now);
        }
        self.last_done = done;
        self.last_total = Some(total);
    }

    fn label(&self) -> Option<String> {
        let total = self.last_total?;
        let remaining = total.saturating_sub(self.last_done);
        if total == 0
            || self.samples.len() < 2
            || remaining == 0
            || self
                .last_time
                .is_some_and(|last| last.elapsed() > Duration::from_secs(60))
        {
            return None;
        }
        let mut samples = self.samples.clone();
        samples.sort_by(f64::total_cmp);
        let low = samples[samples.len() / 4];
        let high = samples[samples.len() * 3 / 4];
        if high / low.max(0.001) > 4.0 {
            return None;
        }
        let (seconds, units) =
            self.samples
                .iter()
                .enumerate()
                .fold((0.0, 0u64), |(seconds, units), (i, interval)| {
                    let weight = self.sample_units.get(i).copied().unwrap_or(1);
                    (seconds + interval * weight as f64, units + weight)
                });
        let average = seconds / units.max(1) as f64;
        let elapsed = self
            .last_time
            .map(|last| last.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        Some(format!(
            "Approx. ETA {} (variable work intervals)",
            duration_label((remaining as f64 * average - elapsed).max(0.0).ceil() as u64),
        ))
    }
}

fn duration_label(seconds: u64) -> String {
    if seconds == 0 {
        "<1s".into()
    } else if seconds < 60 {
        format!("{seconds}s")
    } else if seconds < 3600 {
        format!("{}m {}s", seconds / 60, seconds % 60)
    } else {
        format!("{}h {}m", seconds / 3600, (seconds % 3600) / 60)
    }
}

fn clipped(text: &str, width: usize) -> String {
    let mut result = String::new();
    let mut used = 0;
    for ch in text
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
    {
        let len = UnicodeWidthChar::width(ch).unwrap_or(0);
        if used + len > width {
            if width > 1 {
                while used >= width && !result.is_empty() {
                    let removed = result.pop().unwrap();
                    used -= UnicodeWidthChar::width(removed).unwrap_or(0);
                }
                result.push('…');
            }
            return result;
        }
        result.push(ch);
        used += len;
    }
    result
}

fn status_label(state: State) -> &'static str {
    match state {
        State::Ready => "Done",
        State::Running => "Running",
        State::Stale => "Will run again",
        State::Skipped => "Skipped by user",
        State::Cancelled => "Cancelled",
        State::Blocked => "Blocked",
        State::Failed => "Failed",
        State::PendingExternal => "Waiting for LLM review",
        State::NotStarted => "Waiting",
    }
}

fn selected_steps(snapshot: &Snapshot, initial: &Snapshot) -> Vec<String> {
    let mut roles = snapshot.metadata["asr_roles"]
        .as_array()
        .map(|roles| {
            roles
                .iter()
                .filter_map(|role| role.as_str().map(str::to_owned))
                .collect::<Vec<_>>()
        })
        .unwrap_or_else(|| {
            snapshot
                .mode_steps
                .iter()
                .filter_map(|step| step.strip_prefix("asr:").map(str::to_owned))
                .collect()
        });
    roles.retain(|role| snapshot.mode_steps.contains(&format!("asr:{role}")));
    let mut steps = workflow::steps_for_mode(
        &roles,
        snapshot.mode_steps.contains("alignment"),
        snapshot.whole_file(),
    );
    steps.retain(|step| snapshot.mode_steps.contains(step) && snapshot.stages.contains_key(step));
    for step in &snapshot.mode_steps {
        if steps.contains(step) {
            continue;
        }
        if let Some(role) = step.strip_prefix("check:asr-")
            && !roles.iter().any(|selected| selected == role)
        {
            continue;
        }
        let relevant = snapshot.attempts.values().any(|attempt| {
            attempt.step == *step
                && (attempt.status == State::Running || !initial.attempts.contains_key(&attempt.id))
        });
        if relevant {
            let source = step
                .strip_prefix("check:asr-")
                .map(|role| format!("asr:{role}"))
                .or_else(|| (step == "check:review-flags").then(|| "review-flags".into()));
            if let Some(index) =
                source.and_then(|source| steps.iter().position(|step| *step == source))
            {
                steps.insert(index + 1, step.clone());
            } else {
                steps.push(step.clone());
            }
        }
    }
    steps
}

fn stage_label(snapshot: &Snapshot, step: &str) -> String {
    match step {
        "audio" => "Audio preparation".into(),
        "chunks" => "Audio chunks".into(),
        "diarization" => "Diarization".into(),
        "alignment" => "Text alignment".into(),
        "utterances" => "Speaker utterances".into(),
        "review-flags" => "Review preparation".into(),
        "review"
            if snapshot
                .metadata
                .get("external_review")
                .is_some_and(|v| v.is_null()) =>
        {
            "Text assembly (LLM disabled)".into()
        }
        "review" => "LLM review".into(),
        "export" => "Export".into(),
        _ if step.starts_with("asr:") => format!("ASR ({})", &step[4..]),
        _ if step.starts_with("check:asr-") => format!("ASR quality check ({})", &step[10..]),
        "check:review-flags" => "Review quality check".into(),
        _ if step.starts_with("check:") => "Additional quality check".into(),
        _ => step.into(),
    }
}

fn cached(snapshot: &Snapshot, initial: &Snapshot, step: &str) -> bool {
    initial.stages.get(step).is_some_and(|before| {
        before.status == State::Ready
            && snapshot.stages.get(step).is_some_and(|now| {
                now.status == State::Ready && now.selected_attempt == before.selected_attempt
            })
    })
}

fn compute_progress(snapshot: &Snapshot, stage: &execution::StageView) -> (u64, Option<u64>) {
    let (done, total) = work_progress(snapshot, stage);
    let cached = stage.cached_units.len() as u64;
    (
        done.saturating_sub(cached),
        total.map(|total| total.saturating_sub(cached)),
    )
}

fn work_progress(snapshot: &Snapshot, stage: &execution::StageView) -> (u64, Option<u64>) {
    if stage.status == State::Running
        && let Some(attempt) = stage
            .active_attempt
            .as_ref()
            .and_then(|id| snapshot.attempts.get(id))
        && !attempt.fragments.is_empty()
    {
        return (
            attempt
                .fragments
                .iter()
                .filter(|id| attempt.done.contains(id))
                .count() as u64,
            Some(attempt.fragments.len() as u64),
        );
    }
    if stage.units.is_empty() {
        (stage.numeric_done, stage.numeric_total)
    } else {
        (stage.done.len() as u64, Some(stage.units.len() as u64))
    }
}

fn stage_seconds(snapshot: &Snapshot, initial: &Snapshot, step: &str) -> Option<u64> {
    let attempts = snapshot
        .attempts
        .values()
        .filter(|attempt| {
            attempt.step == step
                && !initial.attempts.contains_key(&attempt.id)
                && attempt.started_at_seconds.is_some()
        })
        .collect::<Vec<_>>();
    let started = attempts
        .iter()
        .filter_map(|attempt| attempt.started_at_seconds)
        .min()?;
    let mut finished = started;
    for attempt in attempts {
        let end = if attempt.status == State::Running {
            SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs()
        } else {
            attempt
                .started_at_seconds?
                .saturating_add(attempt.runtime_seconds?)
        };
        finished = finished.max(end);
    }
    Some(finished.saturating_sub(started))
}

fn stage_line(snapshot: &Snapshot, initial: &Snapshot, step: &str, eta: Option<&str>) -> String {
    let stage = &snapshot.stages[step];
    let reused = cached(snapshot, initial, step);
    let mut line = format!(
        "{}: {}",
        stage_label(snapshot, step),
        if reused {
            "Cached"
        } else {
            status_label(stage.status)
        }
    );
    if step != "review" && matches!(stage.status, State::Running | State::Ready) {
        let (done, total) = work_progress(snapshot, stage);
        if let Some(total) = total.filter(|total| *total > 0)
            && (stage.status == State::Running || done > 0)
        {
            line.push_str(&format!(" · {done}/{total} {}", stage.unit));
        }
    }
    if !reused && let Some(seconds) = stage_seconds(snapshot, initial, step) {
        line.push_str(&format!(" · {}", duration_label(seconds)));
    }
    if stage.status == State::Running
        || (stage.active_attempt.is_some() && stage.operation.is_some())
    {
        if let Some(operation) = &stage.operation {
            line.push_str(&format!(" · {operation}"));
        }
        if let Some(eta) = eta {
            line.push_str(&format!(" · {eta}"));
        }
    }
    if let Some(detail) = &stage.detail {
        line.push_str(&format!(" · {detail}"));
    }
    clipped(&line, usize::MAX)
}

fn review_lines(snapshot: &Snapshot) -> Vec<String> {
    let Some(stage) = snapshot.stages.get("review") else {
        return Vec::new();
    };
    if !matches!(
        stage.status,
        State::Running | State::Ready | State::Failed | State::Cancelled
    ) {
        return Vec::new();
    }
    let telemetry = stage.review.as_ref();
    let setting = |field: &str| snapshot.metadata["llm"][field].as_str();
    let identity = |reported: Option<&str>, requested: Option<&str>| match (reported, requested) {
        (Some(value), Some(requested)) if value != requested => {
            format!("{value} (reported; requested {requested})")
        }
        (Some(value), _) => value.to_owned(),
        (_, Some(value)) => format!("{value} (requested)"),
        _ => "CLI default (not reported)".into(),
    };
    let model = identity(
        telemetry.and_then(|t| t.model.as_deref()),
        telemetry
            .and_then(|t| t.requested_model.as_deref())
            .or_else(|| setting("model")),
    );
    let effort = identity(
        telemetry.and_then(|t| t.reasoning_effort.as_deref()),
        telemetry
            .and_then(|t| t.requested_reasoning_effort.as_deref())
            .or_else(|| setting("reasoning_effort")),
    );
    let mut input = 0u128;
    let mut output = 0u128;
    let mut cached = 0u128;
    let mut cache_known = 0usize;
    let mut known = 0usize;
    for request in snapshot.review_requests.values() {
        if let Some(usage) = &request.usage {
            input += u128::from(usage.input_tokens);
            output += u128::from(usage.output_tokens);
            if let Some(count) = usage.cached_input_tokens {
                cached += u128::from(count);
                cache_known += 1;
            }
            known += 1;
        }
    }
    let count = snapshot.review_requests.len();
    let tokens = if known == 0 {
        "LLM tokens: unknown (provider has not reported usage)".into()
    } else {
        let coverage = if known == count {
            ""
        } else {
            " · partial usage"
        };
        let cache = if cache_known == known {
            cached.to_string()
        } else if cache_known == 0 {
            "unknown".into()
        } else {
            format!("{cached}, partial")
        };
        format!(
            "LLM tokens: {} · input {input} (cached {cache}) · output {output} · {known}/{count} recorded requests{coverage}",
            input + output,
        )
    };
    let mut lines = vec![
        format!("LLM model: {model}"),
        format!("LLM thinking effort: {effort}"),
        tokens,
    ];
    if let Some(timing) = &stage.review_timing {
        let completed: Vec<_> = timing
            .requests
            .iter()
            .filter(|r| r.succeeded == Some(true))
            .collect();
        let fragments: usize = timing.requests.iter().map(|r| r.plan.fragments.len()).sum();
        let done_fragments: usize = completed.iter().map(|r| r.plan.fragments.len()).sum();
        let unit = if snapshot.mode_steps.contains("utterances") {
            "scopes"
        } else {
            "fragments"
        };
        let progress = format!(
            "LLM review: {}/{} requests completed · {done_fragments}/{fragments} {unit}",
            completed.len(),
            timing.requests.len()
        );
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let active = timing
            .requests
            .iter()
            .find(|r| r.started_at_millis.is_some() && r.succeeded.is_none());
        let elapsed = active
            .and_then(|r| {
                r.elapsed_seconds.or_else(|| {
                    r.started_at_millis
                        .map(|start| now.saturating_sub(u128::from(start)) as f64 / 1000.0)
                })
            })
            .unwrap_or(0.0);
        let mut metrics = vec![progress];
        if stage.status == State::Running {
            let forecast = timing.forecast(elapsed);
            if active.is_some() {
                let mut current = format!("Current request: {}", duration_label(elapsed as u64));
                if let Some(typical) =
                    active.and_then(|request| timing.typical_request(&request.plan))
                {
                    current.push_str(&format!(
                        " · typical request: {}",
                        duration_label(typical.ceil() as u64)
                    ));
                }
                metrics.push(current);
            }
            if let Some((remaining, _)) = forecast {
                metrics.push(format!(
                    "LLM approx. ETA: {} (variable latency)",
                    duration_label(remaining.ceil() as u64)
                ));
            } else {
                metrics.push("LLM ETA unavailable".into());
            }
        }
        lines.splice(0..0, metrics);
    }
    lines
        .into_iter()
        .map(|line| clipped(&line, usize::MAX))
        .collect()
}

fn audio_line(snapshot: &Snapshot, source: &str) -> String {
    let mut line = format!("Audio: {source}");
    if let Some(duration) = snapshot.duration {
        line.push_str(&format!(" ({})", duration_label(duration.ceil() as u64)));
    }
    line
}

fn scheduling_line(snapshot: &Snapshot) -> Option<String> {
    let count = snapshot
        .mode_steps
        .iter()
        .filter(|step| step.starts_with("asr:"))
        .count() as u64;
    if count < 2 {
        return None;
    }
    let sequential = snapshot.metadata["sequential_asr"].as_bool()?;
    if sequential {
        Some("ASR scheduling: Sequential".into())
    } else {
        let workers = snapshot.metadata["max_asr_workers"].as_u64()?;
        let cap = snapshot.metadata["max_parallel_asr_models"]
            .as_u64()
            .unwrap_or(count);
        let cap = count.min(workers).min(cap);
        Some(if cap == 1 {
            "ASR scheduling: At most 1 model at a time".into()
        } else {
            format!("ASR scheduling: Concurrent · at most {cap} models")
        })
    }
}

fn rejected_controls<'a>(
    snapshot: &'a Snapshot,
    initial: &Snapshot,
) -> Vec<&'a execution::Receipt> {
    snapshot
        .queued
        .iter()
        .filter(|receipt| {
            receipt.state == "rejected"
                && !initial
                    .queued
                    .iter()
                    .any(|old| old.request_id == receipt.request_id && old.state == "rejected")
        })
        .collect()
}

fn control_error(receipt: &execution::Receipt) -> String {
    let mut line = "Control rejected".to_owned();
    if let Some(error) = &receipt.error {
        line.push_str(&format!(": {error}"));
    }
    clipped(&line, usize::MAX)
}

#[cfg(test)]
fn lines(
    snapshot: &Snapshot,
    context: &DisplayContext,
    width: usize,
    throughputs: &BTreeMap<String, Throughput>,
) -> Vec<String> {
    lines_with_details(snapshot, context, width, throughputs, false)
}

fn lines_with_details(
    snapshot: &Snapshot,
    context: &DisplayContext,
    width: usize,
    throughputs: &BTreeMap<String, Throughput>,
    expanded: bool,
) -> Vec<String> {
    let mut display = vec![
        "SHUM".into(),
        audio_line(snapshot, &context.source),
        format!(
            "Elapsed: {}",
            duration_label(context.started.elapsed().as_secs())
        ),
    ];
    if let Some(scheduling) = scheduling_line(snapshot) {
        display.push(scheduling);
    }
    for step in selected_steps(snapshot, &context.initial) {
        let throughput = (step != "review").then(|| throughputs.get(&step)).flatten();
        let eta = throughput.and_then(Throughput::label).map(|label| {
            if step == "diarization" {
                format!("Phase {label}")
            } else {
                label
            }
        });
        display.push(stage_line(
            snapshot,
            &context.initial,
            &step,
            eta.as_deref(),
        ));
        if expanded {
            display.extend(operation_lines(&snapshot.stages[&step], width));
        }
        if step == "diarization" {
            display.extend(diarization_lines(snapshot));
        }
        if step == "review" {
            display.extend(review_lines(snapshot));
        }
    }
    let pending = snapshot
        .queued
        .iter()
        .filter(|receipt| receipt.state == "queued")
        .count();
    if pending > 0 {
        display.push(format!("Pending controls: {pending}"));
    }
    display.extend(
        rejected_controls(snapshot, &context.initial)
            .into_iter()
            .map(control_error),
    );
    display.push(controls_line(width, false));
    display
        .into_iter()
        .map(|line| clipped(&line, width))
        .collect()
}

fn controls_line(width: usize, paused: bool) -> String {
    let text = if width >= 100 {
        if paused {
            "Display paused · p resume · Ctrl+C interrupt · a all stage details · ↑↓ scroll · s select attempt"
        } else {
            "p pause updates · Ctrl+C interrupt project · a all stage details · ↑↓ scroll · s select active attempt"
        }
    } else if width >= 32 {
        if paused {
            "Display paused · p resume · ^C a"
        } else {
            "p pause updates · ^C · a details"
        }
    } else {
        if paused {
            "Display paused · p · ^C · a"
        } else {
            "p pause · ^C · a details"
        }
    };
    clipped(text, width)
}

fn diarization_lines(snapshot: &Snapshot) -> Vec<String> {
    let settings = &snapshot.metadata["diarization"];
    let Some(engine) = settings["engine"].as_str() else {
        return Vec::new();
    };
    let mut lines = Vec::new();
    if engine == "nemotron"
        && snapshot
            .stages
            .get("diarization")
            .is_some_and(|stage| stage.status == State::Running && stage.numeric_total.is_none())
    {
        lines.push("No ETA for native inference".into());
    }
    lines
}

fn summary_lines(
    snapshot: &Snapshot,
    context: &DisplayContext,
    outcome: Option<workflow::Outcome>,
) -> Vec<String> {
    let title = match outcome {
        Some(workflow::Outcome::Complete) => "Completed successfully",
        Some(workflow::Outcome::StageComplete) => "Selected stage completed successfully",
        Some(workflow::Outcome::PendingReview) => "Waiting for LLM review",
        Some(workflow::Outcome::Blocked) => "Project blocked",
        Some(workflow::Outcome::Interrupted) => "Project interrupted",
        None => "Project failed",
    };
    let mut display = vec![title.into(), audio_line(snapshot, &context.source)];
    for step in selected_steps(snapshot, &context.initial) {
        display.push(stage_line(snapshot, &context.initial, &step, None));
        if step == "diarization" {
            display.extend(diarization_lines(snapshot));
        }
        if step == "review" {
            display.extend(review_lines(snapshot));
        }
    }
    display.extend(
        rejected_controls(snapshot, &context.initial)
            .into_iter()
            .map(control_error),
    );
    display.push(format!(
        "Elapsed: {}",
        duration_label(context.started.elapsed().as_secs())
    ));
    let failed_attempts = snapshot
        .attempts
        .values()
        .filter(|attempt| {
            attempt.status == State::Failed
                && context
                    .initial
                    .attempts
                    .get(&attempt.id)
                    .is_none_or(|before| before.status != State::Failed)
        })
        .count();
    if matches!(
        outcome,
        Some(workflow::Outcome::Complete | workflow::Outcome::StageComplete)
    ) && failed_attempts > 0
    {
        display.push(format!(
            "Warning: failed attempts during this run: {failed_attempts}; inspect project events"
        ));
    }
    display.push(format!("Project: {}", context.project));
    display
        .into_iter()
        .map(|line| clipped(&line, usize::MAX))
        .collect()
}

struct Viewport {
    width: usize,
    color: bool,
    scroll: usize,
    paused: bool,
    expanded: bool,
}

fn visible_rows(
    mut display: Vec<String>,
    height: usize,
    scroll: usize,
    paused: bool,
) -> Vec<String> {
    let controls = display.pop().unwrap_or_default();
    let content_height = height.saturating_sub(1);
    let offset = scroll.min(display.len().saturating_sub(content_height));
    let mut rows = display
        .into_iter()
        .skip(offset)
        .take(content_height)
        .collect::<Vec<_>>();
    rows.push(if paused {
        "Display paused · p resume updates · Ctrl+C interrupt project".into()
    } else {
        controls
    });
    rows
}

fn operation_lines(stage: &execution::StageView, width: usize) -> Vec<String> {
    operation_rows(stage, width)
        .into_iter()
        .map(|(line, _)| line)
        .collect()
}

fn operation_rows(stage: &execution::StageView, width: usize) -> Vec<(String, State)> {
    let mut lines = Vec::new();
    if stage.status == State::Running
        || (stage.active_attempt.is_some() && stage.operation.is_some())
    {
        lines.push((
            match stage.operation.as_deref().filter(|name| !name.is_empty()) {
                Some(operation) => format!("  Current call: Running · {operation}"),
                None => "  Stage activity: Running · internal operations not reported".into(),
            },
            State::Running,
        ));
    } else if stage.operations.is_empty() {
        lines.push((
            format!(
                "  Operations: {} · internal operations not reported",
                status_label(stage.status)
            ),
            stage.status,
        ));
    }
    if let Some(window) = stage.operations.get("window") {
        lines.push((
            format!(
                "  Audio windows: {} done / {} attempted · {:.1}s completed audio",
                window.calls - window.failed_calls,
                window.calls,
                window.audio_seconds
            ),
            State::Ready,
        ));
    }
    for (name, row) in &stage.operations {
        let label = match name.as_str() {
            "lcs" => "Deterministic LCS validation",
            "mms_gate" => "Deterministic MMS evidence validation",
            "xlsr_gate" => "Deterministic XLSR evidence validation",
            "mms_encoder" => "MMS acoustic encoding",
            "xlsr_encoder" => "German XLSR acoustic encoding",
            "window" => "Audio window processing",
            "model_load" => "Model loading",
            "ctc" | "ctc_alignment" => "CTC text alignment",
            "decode" => "Speech decoding",
            "backend_initialize" => "Alignment backend preparation",
            "mms_load" => "MMS model loading",
            "xlsr_load" => "German XLSR model loading",
            "audio_read" => "Audio block reading",
            "tdt_read" => "ASR anchor reading",
            "text_units" => "Alignment text preparation",
            "vad" => "Voice activity detection",
            "mms_decode" => "MMS forced text alignment",
            "xlsr_decode" => "German XLSR decoding",
            "whisper_dtw" => "Whisper timestamp alignment",
            _ => name,
        };
        if matches!(
            name.as_str(),
            "lcs"
                | "mms_gate"
                | "xlsr_gate"
                | "hash"
                | "artifact_validation"
                | "audio_pcm_conversion"
                | "tdt_mapping"
                | "json_read"
                | "json_write_fsync"
                | "cross_unit_gate"
                | "worker"
                | "encode"
                | "xlsr"
                | "mms_forced_path"
                | "uroman_load"
        ) {
            continue;
        }
        let completed = row.calls.saturating_sub(row.failed_calls);
        if completed > 0 {
            lines.push((
                format!(
                    "  {label}: Done calls {completed} · wall {:.2}s · CPU {:.2}s",
                    row.inclusive_wall_seconds, row.inclusive_cpu_seconds
                ),
                State::Ready,
            ));
        }
        if row.failed_calls > 0 {
            lines.push((
                format!("  {label}: Failed calls {}", row.failed_calls),
                State::Failed,
            ));
        }
    }
    lines
        .into_iter()
        .map(|(line, state)| (clipped(&line, width), state))
        .collect()
}

fn render(
    snapshot: &Snapshot,
    context: &DisplayContext,
    viewport: Viewport,
    throughputs: &BTreeMap<String, Throughput>,
) -> Result<()> {
    let Viewport {
        width,
        color,
        scroll,
        paused,
        expanded,
    } = viewport;
    let height = terminal::size()
        .map(|(_, h)| h as usize)
        .unwrap_or(24)
        .max(1);
    let mut display = visible_rows(
        lines_with_details(snapshot, context, usize::MAX, throughputs, expanded),
        height,
        scroll,
        paused,
    );
    if let Some(controls) = display.last_mut() {
        *controls = controls_line(width, paused);
    }
    let mut stderr = io::stderr().lock();
    let mut states = BTreeMap::new();
    for step in selected_steps(snapshot, &context.initial) {
        let stage = &snapshot.stages[&step];
        let eta = throughputs
            .get(&step)
            .and_then(Throughput::label)
            .map(|label| {
                if step == "diarization" {
                    format!("Phase {label}")
                } else {
                    label
                }
            });
        states.insert(
            stage_line(snapshot, &context.initial, &step, eta.as_deref()),
            stage.status,
        );
        for (line, state) in operation_rows(stage, usize::MAX) {
            states.insert(line, state);
        }
    }
    write_typed_frame(
        &mut stderr,
        &display
            .iter()
            .map(|line| (clipped(line, width), states.get(line).copied()))
            .collect::<Vec<_>>(),
        color,
    )?;
    stderr.flush()?;
    Ok(())
}

#[cfg(test)]
fn write_frame(output: &mut impl Write, display: &[String], color: bool) -> Result<()> {
    write_state_frame(output, display, color, &BTreeMap::new())
}

#[cfg(test)]
fn write_state_frame(
    output: &mut impl Write,
    display: &[String],
    color: bool,
    states: &BTreeMap<String, State>,
) -> Result<()> {
    write_typed_frame(
        output,
        &display
            .iter()
            .map(|line| (line.clone(), states.get(line).copied()))
            .collect::<Vec<_>>(),
        color,
    )
}

fn write_typed_frame(
    output: &mut impl Write,
    display: &[(String, Option<State>)],
    color: bool,
) -> Result<()> {
    queue!(output, MoveTo(0, 0), Clear(ClearType::All))?;
    for (row, (line, state)) in display.iter().enumerate() {
        let row = u16::try_from(row)?;
        queue!(output, MoveTo(0, row))?;
        if color && let Some(state) = state {
            let color = match state {
                State::Running => Color::Blue,
                State::Ready => Color::Green,
                State::Failed | State::Blocked | State::Cancelled => Color::Red,
                _ => Color::Yellow,
            };
            queue!(output, SetForegroundColor(color))?;
        } else if color && line.starts_with("SHUM") {
            queue!(output, SetForegroundColor(Color::Cyan))?;
        } else if color && (line.contains(": Done") || line.contains(": Cached")) {
            queue!(output, SetForegroundColor(Color::Green))?;
        } else if color && line.contains(": Running") {
            queue!(output, SetForegroundColor(Color::Blue))?;
        } else if color && (line.contains(": Failed") || line.contains(": Blocked")) {
            queue!(output, SetForegroundColor(Color::Red))?;
        } else if color && line.contains(": Waiting") {
            queue!(output, SetForegroundColor(Color::Yellow))?;
        }
        write!(output, "{line}")?;
        if color {
            queue!(output, ResetColor)?;
        }
    }
    Ok(())
}

fn write_prompt(output: &mut impl Write, message: &str, answer: &str) -> Result<()> {
    queue!(output, MoveTo(0, 0), Clear(ClearType::All))?;
    for line in message.lines() {
        write!(output, "{line}\r\n")?;
    }
    write!(output, "{answer}")?;
    Ok(())
}

fn read_key(stop: &AtomicBool) -> Result<Option<KeyEvent>> {
    loop {
        if stop.load(Ordering::Acquire) {
            return Ok(None);
        }
        if !event::poll(POLL)? {
            continue;
        }
        if let InputEvent::Key(key) = event::read()?
            && key.kind == KeyEventKind::Press
        {
            return Ok(Some(key));
        }
    }
}

fn prompt(message: &str, stop: &AtomicBool) -> Result<String> {
    let mut stderr = io::stderr().lock();
    write_prompt(&mut stderr, message, "")?;
    stderr.flush()?;
    drop(stderr);
    let mut answer = String::new();
    loop {
        match read_key(stop)? {
            None => return Ok(String::new()),
            Some(key)
                if key.code == KeyCode::Char('c')
                    && key.modifiers.contains(KeyModifiers::CONTROL) =>
            {
                crate::process::interrupt_project();
                return Ok(String::new());
            }
            Some(KeyEvent {
                code: KeyCode::Esc, ..
            }) => return Ok(String::new()),
            Some(KeyEvent {
                code: KeyCode::Enter,
                ..
            }) => return Ok(answer),
            Some(KeyEvent {
                code: KeyCode::Backspace,
                ..
            }) => {
                answer.pop();
            }
            Some(KeyEvent {
                code: KeyCode::Char(ch),
                modifiers,
                ..
            }) if !ch.is_control() && !modifiers.contains(KeyModifiers::CONTROL) => answer.push(ch),
            _ => {}
        }
        let mut stderr = io::stderr().lock();
        write_prompt(&mut stderr, message, &answer)?;
        stderr.flush()?;
    }
}

fn confirmed_request(mut request: ControlRequest, answer: &str) -> Option<ControlRequest> {
    if answer != "y" {
        return None;
    }
    request.confirmed = true;
    Some(request)
}

fn select_attempt(handle: &Handle, snapshot: &Snapshot, stop: &AtomicBool) -> Result<()> {
    let active: Vec<_> = snapshot
        .attempts
        .values()
        .filter(|attempt| attempt.status == State::Running)
        .collect();
    if active.is_empty() {
        return Ok(());
    }
    let mut message = String::from("Choose an active attempt (number, Enter; Esc cancels):\n");
    for (index, attempt) in active.iter().enumerate() {
        message.push_str(&format!(
            "{}. {} · {} · {} fragments\n",
            index + 1,
            attempt.id,
            attempt.step,
            attempt.fragments.len()
        ));
    }
    let choice = prompt(&message, stop)?;
    let Ok(index) = choice.parse::<usize>() else {
        return Ok(());
    };
    let Some(attempt) = index.checked_sub(1).and_then(|index| active.get(index)) else {
        return Ok(());
    };
    let choice = prompt(
        &format!(
            "{} · {}. Type c to cancel this attempt, or s to skip the logical stage; Enter; Esc aborts.",
            attempt.id, attempt.step
        ),
        stop,
    )?;
    let action = match choice.as_str() {
        "c" => ControlAction::CancelAttempt {
            attempt_id: attempt.id.clone(),
        },
        "s" => ControlAction::Skip {
            step: attempt.step.clone(),
        },
        _ => return Ok(()),
    };
    let request = ControlRequest {
        version: 1,
        request_id: format!(
            "terminal-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
        ),
        expected_revision: Some(handle.snapshot()?.revision),
        initiator: Initiator::User,
        reason: format!("Interactive control for {}", attempt.id),
        evidence: Vec::new(),
        confirmed: false,
        action,
    };
    let mut preview_request = request.clone();
    preview_request.confirmed = true;
    let preview = execution::preview(handle.project(), &preview_request)?;
    let affected = preview
        .affected_steps
        .iter()
        .filter_map(|step| snapshot.stages.get(step).map(|stage| (step, stage)));
    let selected_outputs = affected
        .filter_map(|(step, stage)| {
            stage
                .selected_attempt
                .as_ref()
                .map(|id| format!("{step}: {id}"))
        })
        .collect::<Vec<_>>();
    let consequences = match &request.action {
        ControlAction::CancelAttempt { .. } => format!(
            "Current attempt {} stops; {} completed units remain in its history.\nSelected output on {}: {}.\nDependent stages: none newly invalidated by this action.",
            attempt.id,
            attempt.done.len(),
            attempt.step,
            snapshot.stages[&attempt.step]
                .selected_attempt
                .as_deref()
                .unwrap_or("none"),
        ),
        ControlAction::Skip { .. } => format!(
            "Stage {} is skipped; dependent stages {:?} are affected.\nExisting selected outputs: {:?}. Dependent selections may become stale; saved files are not deleted.\nDependencies of current attempt: {:?}.",
            attempt.step, preview.affected_steps, selected_outputs, attempt.dependencies,
        ),
        _ => unreachable!(),
    };
    let consequences = format!(
        "Action: {:?}\nAffected stages: {:?}; fragments: {:?}\n{consequences}\nType y then Enter to confirm; anything else cancels.",
        request.action, preview.affected_steps, preview.fragments,
    );
    if let Some(mut request) = confirmed_request(request, &prompt(&consequences, stop)?)
        && !stop.load(Ordering::Acquire)
        && !crate::process::interrupted()
    {
        request.expected_revision = Some(handle.snapshot()?.revision);
        execution::enqueue(handle.project(), &request)?;
    }
    Ok(())
}

fn run(
    handle: Handle,
    interactive: bool,
    stop: &AtomicBool,
    context: &DisplayContext,
) -> Result<()> {
    let mut redraw_requested = true;
    let mut paused = false;
    let mut expanded = false;
    let mut throughputs: BTreeMap<String, Throughput> = BTreeMap::new();
    let color = colors_enabled(
        interactive,
        std::env::var_os("NO_COLOR").is_some(),
        &std::env::var("TERM").unwrap_or_default(),
    );
    let mut plain_states = BTreeMap::new();
    let mut plain_review = Vec::new();
    let mut plain_rejections = BTreeSet::new();
    let mut last_draw = Instant::now();
    let mut scroll = 0;
    let mut first_frame = true;
    let mut displayed_snapshot = context.initial.clone();
    if !interactive {
        eprintln!(
            "{}",
            clipped(&audio_line(&context.initial, &context.source), usize::MAX)
        );
    }
    loop {
        if stop.load(Ordering::Acquire) || crate::process::interrupted() {
            return Ok(());
        }
        let snapshot = if first_frame {
            first_frame = false;
            context.initial.clone()
        } else {
            handle.snapshot()?
        };
        if snapshot.interrupted {
            return Ok(());
        }
        if interactive {
            if !paused {
                displayed_snapshot = snapshot.clone();
            }
            for (step, stage) in &displayed_snapshot.stages {
                if stage.status == State::Running {
                    if paused {
                        continue;
                    }
                    let (done, total) = compute_progress(&displayed_snapshot, stage);
                    throughputs.entry(step.clone()).or_default().observe_stage(
                        stage,
                        done,
                        total,
                        Instant::now(),
                    );
                } else {
                    throughputs.remove(step);
                }
            }
            if redraw_requested || (!paused && last_draw.elapsed() >= Duration::from_secs(1)) {
                let width = terminal::size()
                    .map(|(w, _)| w as usize)
                    .unwrap_or(80)
                    .max(1);
                render(
                    &displayed_snapshot,
                    context,
                    Viewport {
                        width,
                        color,
                        scroll,
                        paused,
                        expanded,
                    },
                    &throughputs,
                )?;
                redraw_requested = false;
                last_draw = Instant::now();
            }
            if event::poll(POLL)? {
                match event::read()? {
                    InputEvent::Key(key) if key.kind == KeyEventKind::Press => match key.code {
                        KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                            crate::process::interrupt_project();
                            return Ok(());
                        }
                        KeyCode::Char('s') => {
                            if let Err(error) = select_attempt(&handle, &handle.snapshot()?, stop) {
                                prompt(
                                    &format!("Control failed: {error:#}\nPress Enter to continue."),
                                    stop,
                                )?;
                            }
                            redraw_requested = true;
                        }
                        KeyCode::Char('p') => {
                            paused = !paused;
                            redraw_requested = true;
                        }
                        KeyCode::Char('a') => {
                            expanded = !expanded;
                            redraw_requested = true;
                        }
                        KeyCode::Up => {
                            scroll = scroll.saturating_sub(1);
                            redraw_requested = true;
                        }
                        KeyCode::Down => {
                            scroll = scroll.saturating_add(1);
                            redraw_requested = true;
                        }
                        KeyCode::PageUp => {
                            scroll = scroll.saturating_sub(10);
                            redraw_requested = true;
                        }
                        KeyCode::PageDown => {
                            scroll = scroll.saturating_add(10);
                            redraw_requested = true;
                        }
                        KeyCode::Home => {
                            scroll = 0;
                            redraw_requested = true;
                        }
                        _ => {}
                    },
                    InputEvent::Resize(_, _) => redraw_requested = true,
                    _ => {}
                }
            }
        } else {
            for step in selected_steps(&snapshot, &context.initial) {
                let stage = &snapshot.stages[&step];
                let operation = stage
                    .operation
                    .as_ref()
                    .filter(|operation| {
                        let lower = operation.to_ascii_lowercase();
                        lower.contains("wait") || lower.contains("load")
                    })
                    .cloned();
                let state = (stage.status, stage.detail.clone(), operation);
                if plain_states.get(&step) != Some(&state) {
                    eprintln!("{}", stage_line(&snapshot, &context.initial, &step, None));
                    plain_states.insert(step.clone(), state);
                }
                if step == "review" {
                    let review = review_lines(&snapshot);
                    if review != plain_review {
                        for line in &review {
                            eprintln!("{}", clipped(line, usize::MAX));
                        }
                        plain_review = review;
                    }
                }
            }
            for receipt in rejected_controls(&snapshot, &context.initial) {
                if plain_rejections.insert(receipt.request_id.clone()) {
                    eprintln!("{}", control_error(receipt));
                }
            }
            thread::sleep(POLL);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot() -> Snapshot {
        Snapshot {
            schema_version: 1,
            revision: 0,
            duration: None,
            interrupted: false,
            metadata: serde_json::Value::Null,
            project_root: None,
            review_requests: Default::default(),
            auto_runtime_seconds: 0,
            stages: Default::default(),
            attempts: Default::default(),
            decisions: Vec::new(),
            skipped: Default::default(),
            mode_steps: Default::default(),
            budget: Default::default(),
            queued: Vec::new(),
        }
    }

    fn context(initial: Snapshot) -> DisplayContext {
        DisplayContext {
            initial,
            project: "/projects/example".into(),
            source: "recording.mp3".into(),
            started: Instant::now(),
        }
    }

    fn stage(state: State) -> execution::StageView {
        serde_json::from_value(serde_json::json!({
            "status": state, "selected_attempt": null, "active_attempt": null,
            "units": [], "done": [], "unit": "", "numeric_done": 0,
            "numeric_total": null, "operation": null,
        }))
        .unwrap()
    }

    #[test]
    fn narrow_footer_keeps_pause_cancel_and_expansion_discoverable() {
        for width in [32, 80, 120] {
            let controls = controls_line(width, false);
            assert!(controls.contains("p pause updates"));
            assert!(controls.contains("a ") || controls.ends_with('a'));
            assert!(controls.contains("^C") || controls.contains("Ctrl+C"));
            let paused = controls_line(width, true);
            assert!(paused.contains("Display paused"));
            assert!(paused.contains("p resume"));
            assert!(paused.contains("^C") || paused.contains("Ctrl+C"));
            assert!(unicode_width::UnicodeWidthStr::width(controls.as_str()) <= width);
            assert!(unicode_width::UnicodeWidthStr::width(paused.as_str()) <= width);
        }
    }

    #[test]
    fn viewport_scroll_pause_and_one_row_keep_controls_visible() {
        let display = vec![
            "first".into(),
            "second".into(),
            "third".into(),
            "controls".into(),
        ];
        assert_eq!(
            visible_rows(display.clone(), 3, 0, false),
            ["first", "second", "controls"]
        );
        assert_eq!(
            visible_rows(display.clone(), 3, usize::MAX, false),
            ["second", "third", "controls"]
        );
        let paused = visible_rows(display.clone(), 2, 1, true);
        assert_eq!(paused[0], "second");
        assert!(paused[1].contains("Ctrl+C interrupt project"));
        assert_eq!(visible_rows(display, 1, usize::MAX, false), ["controls"]);
    }

    #[test]
    fn all_details_are_row_local_and_typed_even_after_clipping() {
        let mut snapshot = snapshot();
        let roles = vec!["primeline".to_owned()];
        snapshot.metadata = serde_json::json!({"asr_roles": roles});
        for step in workflow::steps_for_mode(&roles, true, false) {
            snapshot.mode_steps.insert(step.clone());
            let mut view = stage(State::Running);
            view.operation = Some(format!("observed {step}"));
            view.operations.insert(
                "decode".into(),
                execution::OperationMetrics {
                    calls: 3,
                    failed_calls: 1,
                    ..Default::default()
                },
            );
            snapshot.stages.insert(step, view);
        }
        let context = context(snapshot.clone());
        let display = lines_with_details(&snapshot, &context, 120, &BTreeMap::new(), true);
        for step in selected_steps(&snapshot, &context.initial) {
            let index = display
                .iter()
                .position(|line| *line == stage_line(&snapshot, &context.initial, &step, None))
                .unwrap();
            assert!(display[index + 1].contains(&format!("observed {step}")));
            let rows = operation_rows(&snapshot.stages[&step], 12);
            assert_eq!(rows[0].1, State::Running);
            assert_eq!(rows[1].1, State::Ready);
            assert_eq!(rows[2].1, State::Failed);
            let states = rows.iter().cloned().collect();
            let text = rows.into_iter().map(|(line, _)| line).collect::<Vec<_>>();
            let mut plain = Vec::new();
            write_state_frame(&mut plain, &text, false, &states).unwrap();
            assert!(!String::from_utf8(plain).unwrap().contains("38;"));
        }
        let collapsed = lines(&snapshot, &context, 120, &BTreeMap::new()).join("\n");
        assert!(!collapsed.contains("Done calls"));
    }

    #[test]
    fn alignment_details_are_conditional_actual_and_narrow_safe() {
        let mut stage = stage(State::Running);
        assert!(
            operation_lines(&stage, 80)
                .join("\n")
                .contains("internal operations not reported")
        );
        stage.operations.insert(
            "window".into(),
            execution::OperationMetrics {
                calls: 3,
                failed_calls: 1,
                audio_seconds: 56.0,
                ..Default::default()
            },
        );
        stage.operations.insert(
            "lcs".into(),
            execution::OperationMetrics {
                calls: 2,
                ..Default::default()
            },
        );
        let rows = operation_lines(&stage, 160).join("\n");
        assert!(rows.contains("2 done / 3 attempted"));
        assert!(rows.contains("56.0s completed audio"));
        assert!(!rows.contains("Deterministic LCS validation"));
        assert!(rows.contains("Done calls 2"));
        assert!(rows.contains("Failed calls 1"));
        assert!(!rows.contains("XLSR fallback"));
        assert!(!rows.contains('%'));
        for row in operation_lines(&stage, 20) {
            assert!(unicode_width::UnicodeWidthStr::width(row.as_str()) <= 20);
        }
    }

    fn attempt(id: &str, step: &str, started: u64, runtime: u64) -> execution::Attempt {
        serde_json::from_value(serde_json::json!({
            "id": id, "step": step, "kind": "stage", "dependencies": [],
            "fragments": [2], "parameters": execution::RetryParameters::default(),
            "status": "ready", "artifact": null, "done": [2],
            "auto_retry": false, "started_at_seconds": started, "runtime_seconds": runtime,
        }))
        .unwrap()
    }

    #[test]
    fn color_is_opt_in_and_plain_lines_have_no_internal_diagnostics() {
        let snapshot = snapshot();
        let context = context(snapshot.clone());
        let plain = lines(&snapshot, &context, 80, &BTreeMap::new()).join("\n");
        assert!(!plain.contains('\x1b'));
        for hidden in [
            "Revision",
            "unverified",
            "insufficient",
            "budget",
            "null",
            "depends on",
            "selected attempt",
            "active none",
        ] {
            assert!(!plain.contains(hidden), "{plain}");
        }
        assert!(plain.contains("Elapsed:"));
        assert!(
            plain
                .lines()
                .all(|line| !line.is_empty() && !line.starts_with(' '))
        );
        assert!(!colors_enabled(true, true, "xterm"));
        assert!(!colors_enabled(true, false, "dumb"));
        assert!(!colors_enabled(false, false, "xterm"));
        assert!(colors_enabled(true, false, "xterm"));
    }

    #[test]
    fn cached_units_remain_visible_but_are_excluded_from_compute_eta() {
        let snapshot = snapshot();
        let mut view = stage(State::Running);
        view.numeric_done = 8;
        view.numeric_total = Some(10);
        view.cached_units = (0..6).collect();
        assert_eq!(work_progress(&snapshot, &view), (8, Some(10)));
        assert_eq!(compute_progress(&snapshot, &view), (2, Some(4)));
    }

    #[test]
    fn weighted_work_intervals_do_not_overweight_quick_save_bursts() {
        let samples = Throughput {
            last_total: Some(30),
            last_done: 20,
            samples: vec![2.0, 0.1, 2.0, 2.0],
            sample_units: vec![8, 1, 8, 3],
            ..Default::default()
        };
        assert_eq!(
            samples.label().as_deref(),
            Some("Approx. ETA 20s (variable work intervals)")
        );
    }

    #[test]
    fn review_metrics_use_separate_lines_and_fit_narrow_terminals() {
        let mut state = snapshot();
        let mut review = stage(State::Running);
        review.review_timing = Some(execution::ReviewTiming {
            attempt: "a1".into(),
            context: "model:low".into(),
            requests: (0..5)
                .map(|i| execution::ReviewRequestTiming {
                    plan: execution::ReviewRequestPlan {
                        id: format!("r{i}"),
                        fragments: vec![i * 2, i * 2 + 1],
                        input_bytes: 100,
                    },
                    started_at_millis: (i == 3).then_some(1),
                    elapsed_seconds: if i < 3 {
                        Some(22.0)
                    } else if i == 3 {
                        Some(18.0)
                    } else {
                        None
                    },
                    succeeded: (i < 3).then_some(true),
                })
                .collect(),
        });
        state.stages.insert("review".into(), review);
        state.mode_steps.insert("review".into());
        for width in [48, 80, 160] {
            let display = lines(&state, &context(state.clone()), width, &BTreeMap::new());
            assert!(
                display
                    .iter()
                    .any(|line| line == "Current request: 18s · typical request: 22s"),
                "{display:?}"
            );
            assert!(
                display
                    .iter()
                    .any(|line| line.starts_with("LLM approx. ETA: 22s")),
                "{display:?}"
            );
            assert!(
                display
                    .iter()
                    .any(|line| line.starts_with("LLM review: 3/5 requests completed")),
                "{display:?}"
            );
        }
        state
            .stages
            .get_mut("review")
            .unwrap()
            .review_timing
            .as_mut()
            .unwrap()
            .requests[4]
            .plan
            .input_bytes = 10;
        let unavailable = review_lines(&state);
        assert!(
            unavailable
                .iter()
                .any(|line| line == "Current request: 18s · typical request: 22s")
        );
        assert!(unavailable.iter().any(|line| line == "LLM ETA unavailable"));
        state.stages.get_mut("review").unwrap().status = State::Ready;
        let summary = review_lines(&state);
        assert!(
            summary
                .iter()
                .any(|line| line.contains("3/5 requests completed"))
        );
        assert!(
            !summary
                .iter()
                .any(|line| line.contains("Current request:") || line.contains("ETA"))
        );
    }

    #[test]
    fn request_ui_uses_current_plan_not_usage_history_or_collapsed_saves() {
        let mut state = snapshot();
        let mut review = stage(State::Running);
        review.unit = "validated replies".into();
        review.numeric_done = 122;
        review.numeric_total = Some(122);
        review.review_timing = Some(execution::ReviewTiming {
            attempt: "a1".into(),
            context: "model:low".into(),
            requests: (0..4)
                .map(|i| execution::ReviewRequestTiming {
                    plan: execution::ReviewRequestPlan {
                        id: format!("r{i}"),
                        fragments: vec![i * 2, i * 2 + 1],
                        input_bytes: 100,
                    },
                    started_at_millis: None,
                    elapsed_seconds: (i < 3).then_some(22.0),
                    succeeded: (i < 3).then_some(true),
                })
                .collect(),
        });
        state.stages.insert("review".into(), review);
        state.mode_steps.insert("review".into());
        let text = lines(&state, &context(state.clone()), 200, &BTreeMap::new()).join("\n");
        assert!(text.contains("LLM review: 3/4 requests completed · 6/8 fragments"));
        assert!(text.contains("LLM approx. ETA: 22s"));
        state.mode_steps.insert("utterances".into());
        let scoped = lines(&state, &context(state.clone()), 200, &BTreeMap::new()).join("\n");
        assert!(scoped.contains("3/4 requests completed · 6/8 scopes"));
        for hidden in ["validated replies", "/s", "advancement", "proof of a hang"] {
            assert!(!text.contains(hidden), "{text}");
        }
    }

    #[test]
    fn native_backend_without_counters_does_not_invent_progress() {
        let mut state = snapshot();
        let mut view = stage(State::Running);
        view.numeric_total = None;
        state.stages.insert("diarization".into(), view);
        state.metadata = serde_json::json!({
            "diarization": {"engine": "nemotron", "threads": 4,
                "model": {"repo": "nvidia/Nemotron-3-Diarization"}}
        });
        let output = diarization_lines(&state).join("\n");
        assert_eq!(output, "No ETA for native inference");
        assert!(!output.contains('%'));
        state.stages.get_mut("diarization").unwrap().status = State::Ready;
        assert!(diarization_lines(&state).is_empty());
    }

    #[test]
    fn eta_requires_observed_samples_and_resets_on_plan_extension() {
        let mut samples = Throughput {
            last_total: Some(10),
            last_done: 3,
            ..Default::default()
        };
        assert!(samples.label().is_none());
        samples.samples = vec![1.0, 2.0];
        assert_eq!(
            samples.label().as_deref(),
            Some("Approx. ETA 11s (variable work intervals)")
        );
        samples.observe(3, 12, Instant::now());
        assert!(samples.label().is_none());
    }

    #[test]
    fn diarization_eta_and_activity_follow_real_phase_counters() {
        let now = Instant::now();
        let mut view = stage(State::Running);
        view.operation = Some("embeddings".into());
        view.unit = "batches".into();
        view.active_attempt = Some("diarization-1".into());
        let mut throughput = Throughput::default();
        throughput.observe_stage(&view, 0, Some(10), now);
        assert!(throughput.label().is_none());
        throughput.observe_stage(&view, 1, Some(10), now);
        throughput.observe_stage(&view, 2, Some(10), now + Duration::from_secs(2));
        throughput.observe_stage(&view, 3, Some(10), now + Duration::from_secs(4));
        assert_eq!(
            throughput.label().as_deref(),
            Some("Approx. ETA 14s (variable work intervals)")
        );

        let mut state = snapshot();
        state.mode_steps.insert("diarization".into());
        state.stages.insert("diarization".into(), view.clone());
        let display = lines(
            &state,
            &context(state.clone()),
            200,
            &[("diarization".into(), throughput)].into(),
        );
        assert!(
            display
                .iter()
                .any(|line| line.contains("Phase Approx. ETA"))
        );
        assert!(
            !display
                .iter()
                .any(|line| line.contains("advancement") || line.contains("/s"))
        );
    }

    #[test]
    fn equal_sized_phases_and_new_attempts_do_not_reuse_eta() {
        let now = Instant::now();
        let mut view = stage(State::Running);
        view.operation = Some("segmentation".into());
        view.unit = "batches".into();
        view.active_attempt = Some("diarization-1".into());
        let mut throughput = Throughput::default();
        for done in 1..=3 {
            throughput.observe_stage(&view, done, Some(10), now + Duration::from_secs(done));
        }
        assert!(throughput.label().is_some());
        view.operation = Some("embeddings".into());
        throughput.observe_stage(&view, 3, Some(10), now + Duration::from_secs(4));
        assert!(throughput.label().is_none());
        for done in 4..=5 {
            throughput.observe_stage(&view, done, Some(10), now + Duration::from_secs(done + 1));
        }
        assert!(throughput.label().is_some());
        view.active_attempt = Some("diarization-2".into());
        throughput.observe_stage(&view, 5, Some(10), now + Duration::from_secs(7));
        assert!(throughput.label().is_none());
    }

    #[test]
    fn no_advancement_is_not_reported_as_process_liveness_or_failure() {
        let now = Instant::now();
        let mut view = stage(State::Running);
        view.unit = "fragments".into();
        let mut throughput = Throughput::default();
        throughput.observe_stage(&view, 0, Some(10), now);
        throughput.observe_stage(&view, 10, Some(10), now + Duration::from_secs(70));
        assert!(throughput.label().is_none());
    }

    #[test]
    fn stalled_counters_hide_stale_eta_and_rate_without_declaring_failure() {
        let now = Instant::now();
        let mut view = stage(State::Running);
        view.unit = "batches".into();
        let mut throughput = Throughput::default();
        for done in 1..=3 {
            throughput.observe_stage(&view, done, Some(10), now - Duration::from_secs(70 - done));
        }
        throughput.observe_stage(&view, 3, Some(10), now);
        assert!(throughput.label().is_none());
        assert_eq!(view.status, State::Running);
    }

    #[test]
    fn review_identity_and_usage_are_truthful_and_do_not_double_count_cache() {
        let mut snapshot = snapshot();
        snapshot
            .stages
            .insert("review".into(), stage(State::Running));
        snapshot.metadata = serde_json::json!({
            "llm": {"model": "requested-model", "reasoning_effort": "medium"}
        });
        let unknown = review_lines(&snapshot).join("\n");
        assert!(unknown.contains("requested-model (requested)"));
        assert!(unknown.contains("medium (requested)"));
        assert!(unknown.contains("tokens: unknown"));
        let report = crate::llm::ReviewTelemetry {
            requested_model: Some("requested-model".into()),
            requested_reasoning_effort: Some("medium".into()),
            model: Some("reported-model".into()),
            reasoning_effort: Some("high".into()),
            usage: Some(crate::llm::TokenUsage {
                input_tokens: 100,
                output_tokens: 25,
                cached_input_tokens: Some(40),
                cache_write_input_tokens: None,
                reasoning_output_tokens: None,
            }),
        };
        snapshot.stages.get_mut("review").unwrap().review = Some(report.clone());
        snapshot
            .review_requests
            .insert("request-1".into(), report.clone());
        let known = review_lines(&snapshot).join("\n");
        assert!(
            known.contains("LLM model: reported-model (reported; requested requested-model)\n")
        );
        assert!(known.contains("LLM thinking effort: high (reported; requested medium)\n"));
        assert!(known.contains("tokens: 125"));
        assert!(known.contains("input 100 (cached 40)"));
        let mut unknown_report = report;
        unknown_report.usage = None;
        snapshot
            .review_requests
            .insert("request-2".into(), unknown_report);
        let partial = review_lines(&snapshot).join("\n");
        assert!(partial.contains("tokens: 125"));
        assert!(partial.contains("1/2 recorded requests · partial usage"));
    }

    #[test]
    fn narrow_width_truncates_unicode_without_splitting_characters() {
        assert!(
            unicode_width::UnicodeWidthStr::width(clipped("очень длинное имя", 9).as_str()) <= 9
        );
    }

    #[test]
    fn raw_frame_positions_every_row_without_newlines_or_bottom_row_scroll() {
        let display = vec!["12345".into(), "界界x".into(), "last".into()];
        let mut output = Vec::new();
        write_frame(&mut output, &display, false).unwrap();
        assert_eq!(
            String::from_utf8(output).unwrap(),
            "\x1b[1;1H\x1b[2J\x1b[1;1H12345\x1b[2;1H界界x\x1b[3;1Hlast"
        );
    }

    #[test]
    fn raw_prompt_returns_to_column_zero_and_has_no_extra_blank_line() {
        for message in ["Choose:\n1. attempt\n", "Choose:\r\n1. attempt\r\n"] {
            let mut output = Vec::new();
            write_prompt(&mut output, message, "1").unwrap();
            assert_eq!(
                String::from_utf8(output).unwrap(),
                "\x1b[1;1H\x1b[2JChoose:\r\n1. attempt\r\n1"
            );
        }
    }

    #[test]
    fn control_requires_explicit_y_after_preview() {
        let request = ControlRequest {
            version: 1,
            request_id: "terminal-test".into(),
            expected_revision: Some(3),
            initiator: Initiator::User,
            reason: "test".into(),
            evidence: Vec::new(),
            confirmed: false,
            action: ControlAction::Skip {
                step: "review".into(),
            },
        };
        assert!(confirmed_request(request.clone(), "").is_none());
        assert!(confirmed_request(request.clone(), "yes").is_none());
        assert!(confirmed_request(request.clone(), "Y").is_none());
        let confirmed = confirmed_request(request, "y").unwrap();
        assert!(confirmed.confirmed);
        assert_eq!(confirmed.expected_revision, Some(3));
    }

    #[test]
    fn stages_follow_workflow_order_and_hide_historical_roles() {
        for roles in [
            vec!["meeting"],
            vec!["meeting", "interview"],
            vec!["one", "two", "three", "four", "five"],
        ] {
            let mut snapshot = snapshot();
            let roles = roles
                .iter()
                .map(|role| (*role).to_owned())
                .collect::<Vec<_>>();
            snapshot.metadata = serde_json::json!({"asr_roles": roles});
            let expected = workflow::steps_for_mode(&roles, false, false);
            for step in &expected {
                snapshot.mode_steps.insert(step.clone());
                snapshot.stages.insert(step.clone(), stage(State::Ready));
            }

            snapshot
                .stages
                .insert("asr:qwen".into(), stage(State::Skipped));
            let context = context(snapshot.clone());
            assert_eq!(selected_steps(&snapshot, &context.initial), expected);
            let plain = lines(&snapshot, &context, 120, &BTreeMap::new()).join("\n");
            assert!(!plain.contains("qwen") && !plain.contains("0/"));
            assert!(plain.find("Audio chunks").unwrap() < plain.find("ASR (").unwrap());
            assert!(plain.find("Diarization").unwrap() > plain.find("ASR (").unwrap());
        }
    }

    #[test]
    fn alignment_stages_precede_review_in_progress_and_summary() {
        let mut snapshot = snapshot();
        let roles = vec!["primeline".to_owned()];
        snapshot.metadata = serde_json::json!({"asr_roles": roles});
        let expected = workflow::steps_for_mode(&roles, true, false);
        for step in &expected {
            snapshot.mode_steps.insert(step.clone());
            snapshot.stages.insert(step.clone(), stage(State::Ready));
        }
        let context = context(snapshot.clone());
        assert_eq!(selected_steps(&snapshot, &context.initial), expected);
        for output in [
            lines(&snapshot, &context, 120, &BTreeMap::new()).join("\n"),
            summary_lines(&snapshot, &context, None).join("\n"),
        ] {
            assert!(
                output.find("Text alignment").unwrap() < output.find("Speaker utterances").unwrap()
            );
            assert!(
                output.find("Speaker utterances").unwrap()
                    < output.find("Review preparation").unwrap()
            );
        }
    }

    #[test]
    fn cached_results_have_no_fabricated_time_and_stale_reason_is_visible() {
        let mut snapshot = snapshot();
        snapshot
            .mode_steps
            .extend(["audio".into(), "review".into()]);
        snapshot.stages.insert("audio".into(), stage(State::Ready));
        let mut review = stage(State::Stale);
        review.detail = Some("LLM review settings changed".into());
        snapshot.stages.insert("review".into(), review);
        let context = context(snapshot.clone());
        assert_eq!(
            stage_line(&snapshot, &context.initial, "audio", None),
            "Audio preparation: Cached"
        );
        assert!(
            stage_line(&snapshot, &context.initial, "review", None)
                .contains("Will run again · LLM review settings changed")
        );
        snapshot.stages.get_mut("review").unwrap().status = State::Ready;
        snapshot.stages.get_mut("review").unwrap().detail = None;
        let summary =
            summary_lines(&snapshot, &context, Some(workflow::Outcome::Complete)).join("\n");
        assert!(summary.starts_with("Completed successfully"));
        assert!(summary.contains("LLM review: Done"));
        assert!(!summary.contains("Will run again") && !summary.contains("settings changed"));
    }

    #[test]
    fn summary_distinguishes_all_outcomes() {
        let snapshot = snapshot();
        let context = context(snapshot.clone());
        for (outcome, title) in [
            (Some(workflow::Outcome::Complete), "Completed successfully"),
            (
                Some(workflow::Outcome::StageComplete),
                "Selected stage completed successfully",
            ),
            (
                Some(workflow::Outcome::PendingReview),
                "Waiting for LLM review",
            ),
            (Some(workflow::Outcome::Blocked), "Project blocked"),
            (Some(workflow::Outcome::Interrupted), "Project interrupted"),
            (None, "Project failed"),
        ] {
            assert_eq!(summary_lines(&snapshot, &context, outcome)[0], title);
        }
    }

    #[test]
    fn concurrency_uses_effective_sequential_policy_and_never_prints_null() {
        let mut snapshot = snapshot();
        snapshot
            .mode_steps
            .extend(["asr:one".into(), "asr:two".into(), "asr:three".into()]);
        snapshot.metadata = serde_json::json!({
            "sequential_asr": false, "max_parallel_asr_models": null, "max_asr_workers": 2
        });
        assert_eq!(
            scheduling_line(&snapshot).as_deref(),
            Some("ASR scheduling: Concurrent · at most 2 models")
        );
        snapshot.metadata["max_parallel_asr_models"] = serde_json::json!(1);
        assert_eq!(
            scheduling_line(&snapshot).as_deref(),
            Some("ASR scheduling: At most 1 model at a time")
        );
        snapshot.metadata["sequential_asr"] = serde_json::json!(true);
        assert_eq!(
            scheduling_line(&snapshot).as_deref(),
            Some("ASR scheduling: Sequential")
        );
    }

    #[test]
    fn retry_progress_uses_active_work_and_duration_spans_attempts_without_summing() {
        let mut initial = snapshot();
        initial.mode_steps.insert("asr:meeting".into());
        initial
            .stages
            .insert("asr:meeting".into(), stage(State::Ready));
        let mut snapshot = initial.clone();
        snapshot
            .attempts
            .insert("retry-1".into(), attempt("retry-1", "asr:meeting", 20, 4));
        snapshot
            .attempts
            .insert("retry-2".into(), attempt("retry-2", "asr:meeting", 22, 3));
        assert_eq!(stage_seconds(&snapshot, &initial, "asr:meeting"), Some(5));
        let mut active = stage(State::Running);
        active.active_attempt = Some("retry-2".into());
        active.units = vec![0, 1, 2];
        active.done = [0, 1, 2].into();
        snapshot.attempts.get_mut("retry-2").unwrap().done.clear();
        assert_eq!(work_progress(&snapshot, &active), (0, Some(1)));
    }

    #[test]
    fn disabled_asr_checks_are_hidden_and_current_checks_follow_their_source() {
        let mut initial = snapshot();
        initial.metadata = serde_json::json!({"asr_roles": ["meeting"]});
        for step in [
            "audio",
            "chunks",
            "asr:meeting",
            "diarization",
            "review-flags",
        ] {
            initial.mode_steps.insert(step.into());
            initial.stages.insert(step.into(), stage(State::Ready));
        }
        let mut snapshot = initial.clone();
        for (id, step) in [
            ("check-1", "check:asr-meeting"),
            ("check-2", "check:asr-qwen"),
        ] {
            snapshot.mode_steps.insert(step.into());
            snapshot.stages.insert(step.into(), stage(State::Ready));
            snapshot
                .attempts
                .insert(id.into(), attempt(id, step, 20, 1));
        }
        let steps = selected_steps(&snapshot, &initial);
        assert!(!steps.contains(&"check:asr-qwen".into()));
        let source = steps.iter().position(|step| step == "asr:meeting").unwrap();
        assert_eq!(steps[source + 1], "check:asr-meeting");
    }

    #[test]
    fn queued_controls_count_only_pending_requests_and_new_rejections_stay_visible() {
        let mut initial = snapshot();
        initial.queued.push(execution::Receipt {
            request_id: "old-error".into(),
            revision: 1,
            state: "rejected".into(),
            error: Some("old rejection".into()),
        });
        let context = context(initial.clone());
        let mut snapshot = initial;
        for (id, state, error) in [
            ("waiting", "queued", None),
            ("success", "applied", None),
            ("error", "rejected", Some("selected output changed")),
        ] {
            snapshot.queued.push(execution::Receipt {
                request_id: id.into(),
                revision: 1,
                state: state.into(),
                error: error.map(str::to_owned),
            });
        }
        let plain = lines(&snapshot, &context, 120, &BTreeMap::new()).join("\n");
        assert!(plain.contains("Pending controls: 1"));
        assert!(plain.contains("Control rejected: selected output changed"));
        assert!(!plain.contains("old rejection"));
        let summary =
            summary_lines(&snapshot, &context, Some(workflow::Outcome::Complete)).join("\n");
        assert!(summary.contains("Control rejected: selected output changed"));
    }

    #[test]
    fn successful_summary_preserves_current_failures_without_repeating_historical_failures() {
        let mut initial = snapshot();
        let mut old = attempt("old", "asr:meeting", 1, 1);
        old.status = State::Failed;
        initial.attempts.insert("old".into(), old);
        let context = context(initial.clone());
        let mut snapshot = initial;
        let mut failed = attempt("current", "asr:meeting", 20, 1);
        failed.status = State::Failed;
        snapshot.attempts.insert("current".into(), failed);
        let summary =
            summary_lines(&snapshot, &context, Some(workflow::Outcome::Complete)).join("\n");
        assert!(summary.contains("Warning: failed attempts during this run: 1"));
    }
}
