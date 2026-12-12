use std::fs::{self, File};
use std::io::{IsTerminal, Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Mutex, OnceLock};
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use wait_timeout::ChildExt;

use crate::config::{Llm, LlmProvider};
use crate::process::{self, OwnedProcess, TaskContext};

const PROBE_PROMPT: &str = "Reply with exactly SHUM_READY. Do not call tools or read files.";
const PROBE_TIMEOUT: Duration = Duration::from_secs(30);
static READINESS_CACHE: OnceLock<Mutex<std::collections::HashMap<Vec<u8>, Readiness>>> =
    OnceLock::new();

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_input_tokens: Option<u64>,
    pub cache_write_input_tokens: Option<u64>,
    pub reasoning_output_tokens: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewTelemetry {
    pub requested_model: Option<String>,
    pub requested_reasoning_effort: Option<String>,
    pub model: Option<String>,
    pub reasoning_effort: Option<String>,
    pub usage: Option<TokenUsage>,
}

type UsageObserver<'a> = &'a dyn Fn(&ReviewTelemetry) -> Result<()>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Readiness {
    Ready,
    Disabled,
    Unavailable,
    NeedsLogin,
    Network,
    Quota,
    UnsupportedModel,
    InvalidResponse,
    Unverified,
    TimedOut,
    Failed,
}

impl Readiness {
    pub fn help(self, provider: LlmProvider) -> &'static str {
        match self {
            Self::Ready => "LLM is ready.",
            Self::Disabled => "LLM is disabled; review can be resumed after setup.",
            Self::Unavailable => "LLM CLI was not found. Install it or choose another provider.",
            Self::NeedsLogin => match provider {
                LlmProvider::Codex => "Sign in using `codex login` in a terminal, then retry.",
                LlmProvider::Copilot => "Sign in using `copilot login` in a terminal, then retry.",
                _ => "Sign in using the selected provider CLI in a terminal, then retry.",
            },
            Self::Network | Self::TimedOut => "Check network connectivity and retry.",
            Self::Quota => "Provider quota is exhausted; retry later or change provider.",
            Self::UnsupportedModel => "Selected model is not available; choose another model.",
            Self::InvalidResponse => "The CLI did not return a compatible response.",
            Self::Unverified => {
                "Custom CLI has no availability probe; access is unverified. Configure probe_args to check it."
            }
            Self::Failed => "The provider failed; inspect its own CLI diagnostics.",
        }
    }
}

fn provider(config: &Llm) -> LlmProvider {
    match config.provider {
        LlmProvider::Auto => LlmProvider::Custom,
        explicit => explicit,
    }
}

fn cache_key(config: &Llm) -> Option<Vec<u8>> {
    serde_json::to_vec(config).ok()
}

fn readiness_cache() -> &'static Mutex<std::collections::HashMap<Vec<u8>, Readiness>> {
    READINESS_CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

fn program_available(program: &Path) -> bool {
    fn executable(path: &Path) -> bool {
        let Ok(metadata) = path.metadata() else {
            return false;
        };
        if !metadata.is_file() {
            return false;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            metadata.permissions().mode() & 0o111 != 0
        }
        #[cfg(not(unix))]
        {
            true
        }
    }
    if program.components().count() != 1 || program.is_absolute() {
        return executable(program);
    }
    std::env::var_os("PATH").is_some_and(|paths| {
        std::env::split_paths(&paths).any(|entry| executable(&entry.join(program)))
    })
}

fn build_command(config: &Llm, output: Option<&Path>, cwd: Option<&Path>) -> Command {
    let mut cmd = Command::new(&config.program);
    if let Some(cwd) = cwd {
        cmd.current_dir(cwd);
    }
    match provider(config) {
        LlmProvider::Codex => {
            cmd.args([
                "exec",
                "--json",
                "--sandbox",
                "read-only",
                "--ephemeral",
                "--skip-git-repo-check",
                "--ignore-user-config",
                "--ignore-rules",
                "--disable",
                "shell_tool",
                "--disable",
                "unified_exec",
                "--disable",
                "code_mode_host",
                "--disable",
                "browser_use",
                "--disable",
                "computer_use",
            ]);
            if let Some(model) = &config.model {
                cmd.arg("--model").arg(model);
            }
            if let Some(effort) = &config.reasoning_effort {
                cmd.arg("-c")
                    .arg(format!("model_reasoning_effort=\"{effort}\""));
            }
            cmd.arg("-");
        }
        LlmProvider::Copilot => {
            cmd.args([
                "--silent",
                "--disable-builtin-mcps",
                "--no-custom-instructions",
                "--disallow-temp-dir",
                "--available-tools=none",
                "--deny-tool=shell",
                "--deny-tool=write",
                "--deny-tool=url",
            ]);
            if let Some(model) = &config.model {
                cmd.arg("--model").arg(model);
            }
            if let Some(effort) = &config.reasoning_effort {
                cmd.arg("--reasoning-effort").arg(effort);
            }
            if let Some(output) = output {
                cmd.arg("--usage-output-file")
                    .arg(output.with_extension("provider-usage.json"));
            }
            // Noninteractive piped input avoids Linux's per-argument size limit
            // for a whole-recording prompt; no prompt file or extra model call.
        }
        LlmProvider::Auto | LlmProvider::Custom => {
            for arg in &config.args {
                let value = match output {
                    Some(path) => arg.replace("{output}", &path.to_string_lossy()),
                    None => arg.clone(),
                };
                let value = match &config.reasoning_effort {
                    Some(effort) => value.replace("{reasoning_effort}", effort),
                    None => value,
                };
                cmd.arg(match &config.model {
                    Some(model) => value.replace("{model}", model),
                    None => value,
                });
            }
        }
    }
    cmd
}

fn codex_message(stdout: &[u8]) -> Option<String> {
    stdout
        .split(|byte| *byte == b'\n')
        .filter_map(|line| serde_json::from_slice::<Value>(line).ok())
        .filter_map(|event| {
            if event.get("type")?.as_str()? != "item.completed" {
                return None;
            }
            let item = event.get("item")?;
            (item.get("type")?.as_str()? == "agent_message")
                .then(|| item.get("text")?.as_str().map(str::to_owned))
                .flatten()
        })
        .next_back()
}

fn initial_telemetry(config: &Llm) -> ReviewTelemetry {
    ReviewTelemetry {
        requested_model: config.model.clone(),
        requested_reasoning_effort: config.reasoning_effort.clone(),
        model: None,
        reasoning_effort: None,
        usage: None,
    }
}

fn validate_usage(usage: &TokenUsage) -> Result<()> {
    ensure!(
        usage
            .cached_input_tokens
            .is_none_or(|cached| cached <= usage.input_tokens),
        "LLM cached input exceeds total input tokens"
    );
    Ok(())
}

fn merge_usage(total: &mut Option<TokenUsage>, usage: TokenUsage) -> Result<()> {
    validate_usage(&usage)?;
    if let Some(total) = total {
        total.input_tokens = total
            .input_tokens
            .checked_add(usage.input_tokens)
            .context("LLM input token count overflow")?;
        total.output_tokens = total
            .output_tokens
            .checked_add(usage.output_tokens)
            .context("LLM output token count overflow")?;
        total.cached_input_tokens =
            add_optional_tokens(total.cached_input_tokens, usage.cached_input_tokens)?;
        total.cache_write_input_tokens = add_optional_tokens(
            total.cache_write_input_tokens,
            usage.cache_write_input_tokens,
        )?;
        total.reasoning_output_tokens =
            add_optional_tokens(total.reasoning_output_tokens, usage.reasoning_output_tokens)?;
    } else {
        *total = Some(usage);
    }
    Ok(())
}

fn codex_telemetry(config: &Llm, stdout: &[u8]) -> Result<ReviewTelemetry> {
    let mut telemetry = initial_telemetry(config);
    for line in stdout
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
    {
        let event: Value = serde_json::from_slice(line).context("invalid Codex JSON event")?;
        if event["type"] == "turn.completed"
            && let Some(value) = event.get("usage").filter(|value| !value.is_null())
        {
            let usage: TokenUsage =
                serde_json::from_value(value.clone()).context("invalid Codex token usage")?;
            merge_usage(&mut telemetry.usage, usage)?;
        }
        if let Some(model) = event.get("model").and_then(Value::as_str) {
            telemetry.model = Some(model.into());
        }
        if let Some(effort) = event.get("reasoning_effort").and_then(Value::as_str) {
            telemetry.reasoning_effort = Some(effort.into());
        }
    }
    Ok(telemetry)
}

fn add_optional_tokens(previous: Option<u64>, next: Option<u64>) -> Result<Option<u64>> {
    match (previous, next) {
        (Some(previous), Some(next)) => Ok(Some(
            previous
                .checked_add(next)
                .context("LLM token count overflow")?,
        )),
        _ => Ok(None),
    }
}

fn copilot_telemetry(config: &Llm, bytes: &[u8]) -> Result<ReviewTelemetry> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Export {
        current_model: Option<String>,
        model_metrics: std::collections::BTreeMap<String, Metrics>,
    }
    #[derive(Deserialize)]
    struct Metrics {
        usage: Usage,
    }
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Usage {
        input_tokens: u64,
        output_tokens: u64,
        cache_read_tokens: Option<u64>,
        cache_write_tokens: Option<u64>,
        reasoning_tokens: Option<u64>,
    }
    let export: Export = serde_json::from_slice(bytes).context("invalid Copilot usage export")?;
    let mut telemetry = initial_telemetry(config);
    telemetry.model = export.current_model.or_else(|| {
        (export.model_metrics.len() == 1)
            .then(|| export.model_metrics.keys().next().cloned())
            .flatten()
    });
    for metrics in export.model_metrics.values() {
        let usage = TokenUsage {
            input_tokens: metrics.usage.input_tokens,
            output_tokens: metrics.usage.output_tokens,
            cached_input_tokens: metrics.usage.cache_read_tokens,
            cache_write_input_tokens: metrics.usage.cache_write_tokens,
            reasoning_output_tokens: metrics.usage.reasoning_tokens,
        };
        merge_usage(&mut telemetry.usage, usage)?;
    }
    Ok(telemetry)
}

fn classify_error(stderr: &[u8], stdout: &[u8]) -> Readiness {
    let text = String::from_utf8_lossy(stderr).to_ascii_lowercase()
        + &String::from_utf8_lossy(stdout).to_ascii_lowercase();
    if [
        "not logged in",
        "not authenticated",
        "authentication required",
        "please log in",
        "please login",
        "sign in",
        "unauthorized",
        "invalid api key",
        "401",
    ]
    .iter()
    .any(|s| text.contains(s))
    {
        Readiness::NeedsLogin
    } else if [
        "quota",
        "rate limit",
        "too many requests",
        "429",
        "credit balance",
    ]
    .iter()
    .any(|s| text.contains(s))
    {
        Readiness::Quota
    } else if [
        "unsupported model",
        "model not found",
        "model is not available",
        "invalid model",
        "model does not exist",
        "model access",
        "model_not_found",
        "from --model flag is not available",
    ]
    .iter()
    .any(|s| text.contains(s))
    {
        Readiness::UnsupportedModel
    } else if [
        "connection",
        "dns",
        "network",
        "timed out",
        "timeout",
        "tls",
        "offline",
        "503",
        "502",
    ]
    .iter()
    .any(|s| text.contains(s))
    {
        Readiness::Network
    } else if [
        "unknown option",
        "unrecognized option",
        "unexpected argument",
        "unknown flag",
    ]
    .iter()
    .any(|s| text.contains(s))
    {
        Readiness::InvalidResponse
    } else {
        Readiness::Failed
    }
}

fn capture(pipe: impl Read + Send + 'static) -> Receiver<std::io::Result<Vec<u8>>> {
    let (sender, receiver) = mpsc::sync_channel(1);
    thread::spawn(move || {
        let result = (|| {
            let mut result = Vec::new();
            let mut pipe = pipe;
            let mut buffer = [0_u8; 8192];
            loop {
                let count = pipe.read(&mut buffer)?;
                if count == 0 {
                    break;
                }
                let allowed = 65536usize.saturating_sub(result.len()).min(count);
                result.extend_from_slice(&buffer[..allowed]);
            }
            Ok(result)
        })();
        let _ = sender.send(result);
    });
    receiver
}

pub fn cached_readiness(config: &Llm) -> Option<Readiness> {
    let key = cache_key(config)?;
    readiness_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&key)
        .copied()
}

/// Performs one bounded, real inference using only a fixed technical prompt.
/// The caller should explain that this may consume provider quota before invoking it.
pub fn readiness(config: &Llm) -> Readiness {
    let state = readiness_with_timeout(config, PROBE_TIMEOUT);
    if let Some(key) = cache_key(config) {
        readiness_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, state);
    }
    state
}

fn readiness_with_timeout(config: &Llm, timeout: Duration) -> Readiness {
    if !config.enabled {
        return Readiness::Disabled;
    }
    if config.program.as_os_str().is_empty() {
        return Readiness::Unavailable;
    }
    if provider(config) == LlmProvider::Custom && config.probe_args.is_none() {
        return if program_available(&config.program) {
            Readiness::Unverified
        } else {
            Readiness::Unavailable
        };
    }
    if config
        .probe_args
        .as_ref()
        .is_some_and(|args| args.iter().any(|arg| arg.contains("{output}")))
    {
        return Readiness::InvalidResponse;
    }
    let mut probe = config.clone();
    if let Some(args) = &config.probe_args {
        probe.args = args.clone();
    }
    let mut command = build_command(&probe, None, None);
    #[cfg(unix)]
    command.current_dir("/");
    if provider(config) == LlmProvider::Copilot {
        command.arg("--prompt").arg(PROBE_PROMPT);
    }
    let mut child = match command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Readiness::Unavailable;
        }
        Err(_) => return Readiness::Failed,
    };
    let stdout = capture(child.stdout.take().expect("piped stdout"));
    let stderr = capture(child.stderr.take().expect("piped stderr"));
    let mut stdin = child.stdin.take().expect("piped stdin");
    let send_stdin = provider(config) != LlmProvider::Copilot;
    // A separate writer ensures a CLI that never reads stdin cannot block the timeout.
    let (send, written) = mpsc::sync_channel(1);
    thread::spawn(move || {
        let result = if send_stdin {
            stdin.write_all(PROBE_PROMPT.as_bytes())
        } else {
            Ok(())
        };
        let _ = send.send(result);
    });
    let status = match child.wait_timeout(timeout) {
        Ok(Some(status)) => status,
        Ok(None) => {
            let _ = child.kill();
            let _ = child.wait();
            return Readiness::TimedOut;
        }
        Err(_) => {
            let _ = child.kill();
            let _ = child.wait();
            return Readiness::Failed;
        }
    };
    let stdout = match stdout.recv_timeout(Duration::from_secs(2)) {
        Ok(Ok(stdout)) => stdout,
        Ok(Err(_)) => return Readiness::Failed,
        Err(_) => return Readiness::TimedOut,
    };
    let stderr = match stderr.recv_timeout(Duration::from_secs(2)) {
        Ok(Ok(stderr)) => stderr,
        Ok(Err(_)) => return Readiness::Failed,
        Err(_) => return Readiness::TimedOut,
    };
    if !status.success() {
        return classify_error(&stderr, &stdout);
    }
    if !matches!(written.recv_timeout(Duration::from_secs(2)), Ok(Ok(()))) {
        return Readiness::Failed;
    }
    let response = if provider(config) == LlmProvider::Codex {
        codex_message(&stdout)
    } else {
        String::from_utf8(stdout).ok()
    };
    match response {
        Some(text) if text.trim() == "SHUM_READY" => Readiness::Ready,
        _ => Readiness::InvalidResponse,
    }
}

/// Start the provider's own interactive login, only with explicit consent.
/// Shum never accepts, reads, or stores credentials.
pub fn login(config: &Llm, consent: bool) -> Result<()> {
    ensure!(consent, "provider login requires explicit user consent");
    ensure!(
        std::io::stdin().is_terminal() && std::io::stdout().is_terminal(),
        "provider login requires an interactive terminal"
    );
    ensure!(
        !config.program.as_os_str().is_empty(),
        "LLM CLI is not configured"
    );
    let action = match provider(config) {
        LlmProvider::Codex | LlmProvider::Copilot => "login",
        _ => bail!("custom CLI login must be performed through the provider's own instructions"),
    };
    let status = Command::new(&config.program)
        .arg(action)
        .status()
        .with_context(|| format!("cannot start LLM CLI {}", config.program.display()))?;
    ensure!(status.success(), "provider login did not complete");
    Ok(())
}

/// Writes the raw model response to `output`. The caller validates its
/// Decisions schema before publishing or checkpointing it.
#[cfg(test)]
pub fn review(config: &Llm, prompt: &str, output: &Path, stderr: &Path) -> Result<()> {
    review_observed(config, prompt, output, stderr, None, None).map(|_| ())
}

fn private_file(path: &Path) -> Result<File> {
    let file = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)?;
    file.set_permissions(fs::Permissions::from_mode(0o600))?;
    Ok(file)
}

pub fn review_observed(
    config: &Llm,
    prompt: &str,
    output: &Path,
    stderr: &Path,
    context: Option<&TaskContext>,
    on_usage: Option<UsageObserver<'_>>,
) -> Result<ReviewTelemetry> {
    review_observed_timed(config, prompt, output, stderr, context, on_usage, None)
}

pub fn review_observed_timed(
    config: &Llm,
    prompt: &str,
    output: &Path,
    stderr: &Path,
    context: Option<&TaskContext>,
    on_usage: Option<UsageObserver<'_>>,
    on_request_elapsed: Option<&dyn Fn(Duration) -> Result<()>>,
) -> Result<ReviewTelemetry> {
    ensure!(config.enabled, "LLM review is disabled");
    ensure!(
        !config.program.as_os_str().is_empty(),
        "LLM CLI is not configured"
    );
    if let Some(key) = cache_key(config)
        && let Some(state) = readiness_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .copied()
    {
        ensure!(
            matches!(state, Readiness::Ready | Readiness::Unverified),
            "LLM review unavailable: {}",
            state.help(config.provider)
        );
    }
    if let Some(context) = context {
        context.check_cancelled()?;
        context.report_operation("review transcript")?;
    }
    let cwd = output
        .parent()
        .context("review path has no parent")?
        .canonicalize()?;
    let output = if output.is_absolute() {
        output.to_path_buf()
    } else {
        cwd.join(output.file_name().context("review path has no filename")?)
    };
    let stdout_path = output.with_extension("stdout");
    if output.exists() {
        fs::remove_file(&output)?;
    }
    let usage_path = output.with_extension("provider-usage.json");
    if usage_path.exists() {
        fs::remove_file(&usage_path)?;
    }
    let mut command = build_command(config, Some(&output), Some(&cwd));
    process::configure_owned_command(&mut command);
    // SAFETY: umask changes only the child before exec, keeping provider-created replies private.
    unsafe {
        command.pre_exec(|| {
            libc::umask(0o077);
            Ok(())
        });
    }
    command
        .stdin(Stdio::piped())
        .stdout(private_file(&stdout_path)?)
        .stderr(private_file(stderr)?);
    let started = std::time::Instant::now();
    let spawned = command.spawn();
    let child = match spawned {
        Ok(child) => child,
        Err(error) => {
            let _ = fs::remove_file(&stdout_path);
            return Err(error)
                .with_context(|| format!("cannot start LLM CLI {}", config.program.display()));
        }
    };
    let mut owned = OwnedProcess::new(child, None);
    let mut stdin = owned
        .child_mut()
        .stdin
        .take()
        .context("LLM stdin missing")?;
    let prompt = prompt.to_owned();
    let (send, written) = mpsc::sync_channel(1);
    thread::spawn(move || {
        let result = stdin.write_all(prompt.as_bytes());
        let _ = send.send(result);
    });
    let status = (|| -> Result<_> {
        loop {
            if let Some(context) = context {
                context.check_cancelled()?;
            }
            if owned.try_exited()? {
                owned.stop()?;
                let status = owned.child_mut().wait()?;
                break Ok(status);
            }
            thread::sleep(Duration::from_millis(40));
        }
    })();
    let elapsed = started.elapsed();
    let timing_result = on_request_elapsed
        .map(|observer| observer(elapsed))
        .transpose();
    let status = match status {
        Ok(status) => status,
        Err(error) => {
            let _ = fs::remove_file(&stdout_path);
            timing_result?;
            return Err(error);
        }
    };
    let telemetry = match provider(config) {
        LlmProvider::Codex => codex_telemetry(config, &fs::read(&stdout_path)?)?,
        LlmProvider::Copilot => {
            let path = output.with_extension("provider-usage.json");
            if path.exists() {
                copilot_telemetry(config, &fs::read(&path)?)?
            } else {
                initial_telemetry(config)
            }
        }
        _ => initial_telemetry(config),
    };
    if let Some(on_usage) = on_usage {
        on_usage(&telemetry)?;
    }
    timing_result?;
    if !matches!(written.recv_timeout(Duration::from_secs(2)), Ok(Ok(()))) {
        let _ = fs::remove_file(&stdout_path);
        bail!("LLM did not consume the prompt; see {}", stderr.display());
    }
    if !status.success() {
        let _ = fs::remove_file(&stdout_path);
        bail!("LLM exited with {status}; see {}", stderr.display());
    }
    if provider(config) == LlmProvider::Codex {
        let result = (|| {
            let events = fs::read(&stdout_path)?;
            let response = codex_message(&events).context("Codex returned no final message")?;
            private_file(&output)?.write_all(response.as_bytes())?;
            Ok::<(), anyhow::Error>(())
        })();
        let _ = fs::remove_file(&stdout_path);
        result?;
    } else if output.exists() {
        fs::remove_file(&stdout_path)?;
    } else {
        fs::rename(&stdout_path, &output).context("LLM did not produce a response")?;
    }
    Ok(telemetry)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn copilot_usage_uses_model_metrics_once_not_nested_cumulative_totals() {
        let config = Llm::preset(LlmProvider::Copilot);
        let report = copilot_telemetry(
            &config,
            br#"{
            "currentModel":"model-b",
            "lastCallInputTokens":99999,
            "tokenDetails":{"input":{"tokenCount":99999}},
            "modelMetrics":{
                "model-a":{"usage":{"inputTokens":100,"outputTokens":25,
                    "cacheReadTokens":40,"cacheWriteTokens":10,"reasoningTokens":5}},
                "model-b":{"usage":{"inputTokens":200,"outputTokens":60,
                    "cacheReadTokens":30,"cacheWriteTokens":50,"reasoningTokens":10}}
            },
            "agentMetrics":{"main":{"modelMetrics":{
                "model-a":{"usage":{"inputTokens":100,"outputTokens":25}}
            }}}
        }"#,
        )
        .unwrap();
        assert_eq!(report.model.as_deref(), Some("model-b"));
        let usage = report.usage.unwrap();
        assert_eq!((usage.input_tokens, usage.output_tokens), (300, 85));
        assert_eq!(usage.cached_input_tokens, Some(70));
        assert_eq!(usage.cache_write_input_tokens, Some(60));
        assert_eq!(usage.reasoning_output_tokens, Some(15));
        assert!(report.reasoning_effort.is_none());
    }

    #[test]
    fn provider_usage_never_turns_unknown_or_invalid_counters_into_zero() {
        let config = Llm::preset(LlmProvider::Copilot);
        assert!(copilot_telemetry(&config, b"{}").is_err());
        assert!(
            copilot_telemetry(
                &config,
                br#"{"modelMetrics":{
            "model":{"usage":{"inputTokens":-1,"outputTokens":1}}
        }}"#
            )
            .is_err()
        );
        let report = copilot_telemetry(
            &config,
            br#"{"modelMetrics":{
            "model":{"usage":{"inputTokens":10,"outputTokens":2}}
        }}"#,
        )
        .unwrap();
        assert_eq!(report.usage.unwrap().cached_input_tokens, None);
        let empty = copilot_telemetry(&config, br#"{"modelMetrics":{}}"#).unwrap();
        assert!(empty.usage.is_none());
        assert!(empty.model.is_none());
    }

    #[test]
    fn codex_usage_sums_completed_turns_not_intermediate_snapshots() {
        let mut config = Llm::preset(LlmProvider::Codex);
        config.reasoning_effort = Some("low".into());
        let report = codex_telemetry(
            &config,
            br#"{"type":"turn.started","usage":{"input_tokens":900,"output_tokens":900}}
{"type":"turn.completed","usage":{"input_tokens":100,"cached_input_tokens":40,"output_tokens":25}}
{"type":"item.completed","item":{"type":"agent_message","text":"final"}}
{"type":"turn.completed","usage":{"input_tokens":200,"cached_input_tokens":50,"output_tokens":60}}
"#,
        )
        .unwrap();
        let usage = report.usage.unwrap();
        assert_eq!((usage.input_tokens, usage.output_tokens), (300, 85));
        assert_eq!(usage.cached_input_tokens, Some(90));
        assert_eq!(usage.reasoning_output_tokens, None);
        assert_eq!(report.requested_reasoning_effort.as_deref(), Some("low"));
        assert!(report.reasoning_effort.is_none());
        assert!(codex_telemetry(&config, b"{bad json").is_err());
        assert!(codex_telemetry(&config, br#"{"type":"turn.completed","usage":{"input_tokens":10,"cached_input_tokens":11,"output_tokens":2}}"#).is_err());
    }

    #[test]
    fn effort_and_usage_flags_are_sent_to_the_selected_provider() {
        let mut config = Llm::preset(LlmProvider::Copilot);
        config.reasoning_effort = Some("high".into());
        let command = build_command(&config, Some(Path::new("/tmp/reply.txt")), None);
        let args = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        assert!(
            args.windows(2)
                .any(|args| args == ["--reasoning-effort", "high"])
        );
        assert!(
            args.windows(2)
                .any(|args| args == ["--usage-output-file", "/tmp/reply.provider-usage.json"])
        );
        config.provider = LlmProvider::Codex;
        let command = build_command(&config, None, None);
        assert!(
            command
                .get_args()
                .any(|arg| arg == "model_reasoning_effort=\"high\"")
        );
        config.provider = LlmProvider::Custom;
        config.args = vec!["--effort".into(), "{reasoning_effort}".into()];
        let command = build_command(&config, None, None);
        assert_eq!(command.get_args().collect::<Vec<_>>(), ["--effort", "high"]);
    }

    #[test]
    fn probe_capture_reports_stream_read_errors() {
        struct BrokenPipe;
        impl Read for BrokenPipe {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("read failed"))
            }
        }
        assert!(
            capture(BrokenPipe)
                .recv_timeout(Duration::from_secs(2))
                .unwrap()
                .is_err()
        );
    }

    fn cli(script: &str) -> (tempfile::TempDir, Llm) {
        let dir = tempfile::Builder::new()
            .prefix("shum-llm-test-")
            .tempdir_in(".")
            .unwrap();
        let path = dir.path().canonicalize().unwrap().join("mock-cli");
        fs::write(&path, format!("#!/bin/sh\n{script}\n")).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
        thread::sleep(Duration::from_millis(10));
        let mut config = Llm::preset(LlmProvider::Custom);
        config.program = path;
        config.probe_args = Some(vec![]);
        (dir, config)
    }

    #[test]
    fn disabled_or_missing_cli_never_probes() {
        let (_dir, mut config) = cli("exit 99");
        config.enabled = false;
        assert_eq!(readiness(&config), Readiness::Disabled);
        config.enabled = true;
        config.program = "a-cli-that-does-not-exist".into();
        assert_eq!(readiness(&config), Readiness::Unavailable);
        config.probe_args = None;
        assert_eq!(readiness(&config), Readiness::Unavailable);
        config.program = _dir.path().canonicalize().unwrap().join("mock-cli");
        assert_eq!(readiness(&config), Readiness::Unverified);
        assert!(login(&config, false).is_err());
    }

    #[test]
    fn readiness_sends_only_technical_probe_and_classifies_failures() {
        let (dir, mut config) = cli("cat > \"$1\"; printf SHUM_READY");
        let recorded = dir.path().canonicalize().unwrap().join("probe");
        config.probe_args = Some(vec![recorded.to_string_lossy().to_string()]);
        assert_eq!(readiness(&config), Readiness::Ready);
        assert_eq!(fs::read_to_string(&recorded).unwrap(), PROBE_PROMPT);
        for (diagnostic, expected) in [
            ("authentication required", Readiness::NeedsLogin),
            ("connection refused", Readiness::Network),
            ("rate limit exceeded", Readiness::Quota),
            ("unsupported model", Readiness::UnsupportedModel),
            (
                "Model \"gpt-6.1-luna\" from --model flag is not available.",
                Readiness::UnsupportedModel,
            ),
            ("unknown option", Readiness::InvalidResponse),
            ("unknown failure", Readiness::Failed),
        ] {
            let (_dir, config) = cli(&format!("echo '{diagnostic}' >&2; exit 1"));
            assert_eq!(readiness(&config), expected, "{diagnostic}");
        }
    }

    #[test]
    fn timeout_and_invalid_response() {
        let (_dir, config) = cli("sleep 1");
        assert_eq!(
            readiness_with_timeout(&config, Duration::from_millis(40)),
            Readiness::TimedOut
        );
        let (_dir, config) = cli("cat >/dev/null; printf 'not the expected response'");
        assert_eq!(readiness(&config), Readiness::InvalidResponse);
    }

    #[test]
    fn request_duration_excludes_slow_usage_persistence_even_on_provider_failure() {
        for script in ["cat >/dev/null; printf '{}'", "cat >/dev/null; exit 1"] {
            let (dir, mut config) = cli(script);
            config.probe_args = None;
            let elapsed = std::cell::Cell::new(None);
            let usage_seen = std::cell::Cell::new(false);
            let delay = Duration::from_millis(200);
            let on_elapsed = |duration| {
                elapsed.set(Some(duration));
                Ok(())
            };
            let on_usage = |_: &ReviewTelemetry| {
                assert!(elapsed.get().is_some());
                thread::sleep(delay);
                usage_seen.set(true);
                Ok(())
            };
            let started = std::time::Instant::now();
            let result = review_observed_timed(
                &config,
                "synthetic fixture",
                &dir.path().join("review.json"),
                &dir.path().join("stderr"),
                None,
                Some(&on_usage),
                Some(&on_elapsed),
            );
            assert_eq!(result.is_err(), script.ends_with("exit 1"));
            assert!(usage_seen.get());
            assert!(started.elapsed() >= elapsed.get().unwrap() + delay);
        }
    }

    #[test]
    fn custom_review_preserves_output_substitution_and_stdout_fallback() {
        let (dir, mut config) = cli("cat >/dev/null; printf '{\"ok\":true}' > \"$1\"");
        config.args = vec!["{output}".into()];
        let output = dir.path().join("review.partial.json");
        let stderr = dir.path().join("review.stderr");
        review(&config, "project prompt", &output, &stderr).unwrap();
        assert_eq!(fs::read_to_string(&output).unwrap(), "{\"ok\":true}");

        let (_fallback_dir, mut config) = cli("cat >/dev/null; printf '{\"ok\":true}'");
        config.args.clear();
        review(&config, "project prompt", &output, &stderr).unwrap();
        assert_eq!(fs::read_to_string(&output).unwrap(), "{\"ok\":true}");
        config.enabled = false;
        assert!(review(&config, "prompt", &output, &stderr).is_err());
    }

    #[test]
    fn cancelled_review_does_not_publish_partial_response() {
        let (dir, mut config) = cli("cat >/dev/null; sleep 30");
        config.probe_args = None;
        let output = dir.path().join("review.json");
        let stderr = dir.path().join("review.stderr");
        let counter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = counter.clone();
        let context = TaskContext::new(
            Some(std::sync::Arc::new(move || {
                Ok(seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst) > 2)
            })),
            None,
            None,
        );
        let error =
            review_observed(&config, "prompt", &output, &stderr, Some(&context), None).unwrap_err();
        assert!(error.is::<process::TaskCancelled>(), "{error:#}");
        assert!(!output.exists());
        assert!(!output.with_extension("stdout").exists());
    }

    #[test]
    fn preset_commands_avoid_tool_permissions_and_extract_final_message() {
        let (dir, mut config) = cli(
            "cat >/dev/null; printf '%s\\n' '{\"type\":\"item.completed\",\"item\":{\"type\":\"agent_message\",\"text\":\"SHUM_READY\"}}'",
        );
        config.provider = LlmProvider::Codex;
        assert_eq!(readiness(&config), Readiness::Ready);
        let output = dir.path().join("review.json");
        review(&config, "review this", &output, &dir.path().join("stderr")).unwrap();
        assert_eq!(fs::read_to_string(&output).unwrap(), "SHUM_READY");
        let (_copilot_dir, mut config) = cli("printf SHUM_READY");
        config.provider = LlmProvider::Copilot;
        assert_eq!(readiness(&config), Readiness::Ready);
    }

    #[test]
    fn custom_probe_uses_selected_model_without_review_arguments() {
        let (_dir, mut config) = cli(
            "[ \"$1\" = selected-model ] || exit 8; [ \"$2\" = probe ] || exit 9; cat >/dev/null; printf SHUM_READY",
        );
        config.args = vec!["review-only-argument".into()];
        config.probe_args = Some(vec!["{model}".into(), "probe".into()]);
        config.model = Some("selected-model".into());
        assert_eq!(readiness(&config), Readiness::Ready);
    }

    #[test]
    fn failed_probe_blocks_review_until_a_successful_refresh() {
        let (dir, mut config) = cli(
            "echo \"$1\" >> \"$2\"\nif [ \"$1\" = probe ]; then\n  if [ ! -f \"$3\" ]; then echo 'connection refused' >&2; exit 1; fi\n  cat >/dev/null; printf SHUM_READY\nelse\n  cat >/dev/null; printf '{\"ok\":true}'\nfi",
        );
        let marker = dir.path().canonicalize().unwrap().join("calls");
        let ready = dir.path().canonicalize().unwrap().join("ready");
        config.probe_args = Some(vec![
            "probe".into(),
            marker.to_string_lossy().into_owned(),
            ready.to_string_lossy().into_owned(),
        ]);
        config.args = vec!["review".into(), marker.to_string_lossy().into_owned()];
        let output = dir.path().join("review.json");
        let stderr = dir.path().join("review.stderr");
        assert_eq!(readiness(&config), Readiness::Network);
        assert!(review(&config, "private project prompt", &output, &stderr).is_err());
        assert_eq!(fs::read_to_string(&marker).unwrap(), "probe\n");
        assert!(!output.exists());

        fs::write(&ready, "").unwrap();
        assert_eq!(readiness(&config), Readiness::Ready);
        review(&config, "private project prompt", &output, &stderr).unwrap();
        assert_eq!(
            fs::read_to_string(&marker).unwrap(),
            "probe\nprobe\nreview\n"
        );
        assert_eq!(fs::read_to_string(&output).unwrap(), "{\"ok\":true}");
    }

    #[test]
    fn unverified_custom_cli_can_run_real_review() {
        let (dir, mut config) = cli("cat >/dev/null; printf '{\"segments\":[]}'");
        config.probe_args = None;
        assert_eq!(readiness(&config), Readiness::Unverified);
        let output = dir.path().join("response.json");
        review(
            &config,
            "review prompt",
            &output,
            &dir.path().join("stderr"),
        )
        .unwrap();
        assert_eq!(fs::read_to_string(output).unwrap(), "{\"segments\":[]}");
    }
}
