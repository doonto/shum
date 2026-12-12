use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::process::{self, TaskContext};

pub(crate) struct Pcm {
    pub(crate) sample_rate: u32,
    pub(crate) channel_count: u16,
    pub(crate) data_start: u64,
    pub(crate) data_bytes: u64,
    pub(crate) file_bytes: u64,
}

pub(crate) fn read_pcm(reader: &mut BufReader<File>) -> Result<Pcm> {
    let file_len = reader.get_ref().metadata()?.len();
    ensure!(file_len >= 12, "truncated RIFF header");
    let mut header = [0_u8; 12];
    reader.read_exact(&mut header)?;
    ensure!(
        &header[..4] == b"RIFF" && &header[8..] == b"WAVE",
        "expected RIFF WAVE"
    );
    let riff_end = u32::from_le_bytes(header[4..8].try_into()?) as u64 + 8;
    ensure!(
        riff_end == file_len,
        "RIFF length does not match file length"
    );

    let mut offset = 12_u64;
    let mut format = None;
    let mut data = None;
    while offset < riff_end {
        ensure!(riff_end - offset >= 8, "truncated WAV chunk header");
        reader.seek(SeekFrom::Start(offset))?;
        let mut chunk = [0_u8; 8];
        reader.read_exact(&mut chunk)?;
        let size = u32::from_le_bytes(chunk[4..8].try_into()?) as u64;
        let start = offset + 8;
        let end = start + size;
        ensure!(end <= riff_end, "truncated WAV chunk");
        match &chunk[..4] {
            b"fmt " => {
                ensure!(format.is_none(), "duplicate WAV fmt chunk");
                ensure!(size >= 16, "truncated WAV fmt chunk");
                let mut fmt = [0_u8; 16];
                reader.read_exact(&mut fmt)?;
                let encoding = u16::from_le_bytes(fmt[0..2].try_into()?);
                let channels = u16::from_le_bytes(fmt[2..4].try_into()?);
                let rate = u32::from_le_bytes(fmt[4..8].try_into()?);
                let byte_rate = u32::from_le_bytes(fmt[8..12].try_into()?);
                let block_align = u16::from_le_bytes(fmt[12..14].try_into()?);
                let bits = u16::from_le_bytes(fmt[14..16].try_into()?);
                ensure!(encoding == 1 && bits == 16, "only PCM16 WAV is supported");
                ensure!(
                    (1..=8).contains(&channels),
                    "WAV channel count must be in [1, 8]"
                );
                ensure!(rate > 0 && rate <= 384_000, "invalid WAV sample rate");
                ensure!(
                    block_align == channels * 2 && byte_rate == rate * u32::from(block_align),
                    "invalid WAV block alignment or byte rate"
                );
                format = Some((rate, channels, u64::from(block_align)));
            }
            b"data" => {
                ensure!(data.is_none(), "duplicate WAV data chunk");
                data = Some((start, size));
            }
            _ => {}
        }
        offset = end + (size & 1);
        ensure!(offset <= riff_end, "missing WAV chunk padding");
        if size & 1 != 0 {
            reader.seek(SeekFrom::Start(end))?;
            let mut padding = [0];
            reader.read_exact(&mut padding)?;
            ensure!(padding[0] == 0, "invalid WAV chunk padding");
        }
    }
    let (sample_rate, channel_count, block_align) = format.context("missing WAV fmt chunk")?;
    let (data_start, data_bytes) = data.context("missing WAV data chunk")?;
    ensure!(data_bytes % block_align == 0, "partial PCM sample frame");
    Ok(Pcm {
        sample_rate,
        channel_count,
        data_start,
        data_bytes,
        file_bytes: file_len,
    })
}
/// Read exact sample geometry without decoding or allocating an audio buffer.
pub(crate) fn normalized_wav_duration(wav: &Path) -> Result<f64> {
    let file = File::open(wav).with_context(|| format!("cannot open WAV {}", wav.display()))?;
    let mut reader = BufReader::with_capacity(0, file);
    let pcm = read_pcm(&mut reader)?;
    ensure!(
        pcm.sample_rate == 16000 && pcm.channel_count == 1,
        "normalized WAV must be mono PCM16 at 16000 Hz"
    );
    ensure!(pcm.data_bytes > 0, "WAV has no PCM samples");
    Ok((pcm.data_bytes / 2) as f64 / 16000.0)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Interval {
    pub start: f64,
    pub end: f64,
}

/// A processing window, including context and the non-overlapping span it owns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProcessingInterval {
    pub context: Interval,
    pub core: Interval,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProcessingLayout {
    pub asr: Vec<ProcessingInterval>,
    pub alignment: Vec<ProcessingInterval>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "BlockSettingsWire")]
pub struct BlockSettings {
    pub block_seconds: f64,
    pub overlap_seconds: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BlockSettingsWire {
    block_seconds: f64,
    overlap_seconds: f64,
}

impl TryFrom<BlockSettingsWire> for BlockSettings {
    type Error = anyhow::Error;

    fn try_from(value: BlockSettingsWire) -> Result<Self> {
        Self::new(value.block_seconds, value.overlap_seconds)
    }
}

impl BlockSettings {
    pub fn new(block_seconds: f64, overlap_seconds: f64) -> Result<Self> {
        let settings = Self {
            block_seconds,
            overlap_seconds,
        };
        settings.validate()?;
        Ok(settings)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.block_seconds.is_finite()
                && self.block_seconds > 0.0
                && self.overlap_seconds.is_finite()
                && self.overlap_seconds >= 0.0
                && self.overlap_seconds < self.block_seconds,
            "invalid processing block settings"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProcessingMode {
    Legacy,
    Bounded {
        asr: BlockSettings,
        alignment: BlockSettings,
    },
    WholeFile {
        max_seconds: f64,
        min_available_mib: u64,
        alignment: BlockSettings,
    },
}

/// An explicit plan for one model; no duration-dependent mode selection occurs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ProcessingPlanWire")]
pub struct ProcessingPlan {
    pub model: String,
    pub processing: ProcessingMode,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProcessingPlanWire {
    model: String,
    processing: ProcessingMode,
}

impl TryFrom<ProcessingPlanWire> for ProcessingPlan {
    type Error = anyhow::Error;

    fn try_from(value: ProcessingPlanWire) -> Result<Self> {
        Self::new(value.model, value.processing)
    }
}

impl ProcessingPlan {
    pub fn is_whole_file(&self) -> bool {
        matches!(self.processing, ProcessingMode::WholeFile { .. })
    }

    pub fn new(model: impl Into<String>, processing: ProcessingMode) -> Result<Self> {
        let plan = Self {
            model: model.into(),
            processing,
        };
        plan.validate()?;
        Ok(plan)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.model.trim().is_empty(),
            "processing plan requires a model"
        );
        match &self.processing {
            ProcessingMode::Legacy => {}
            ProcessingMode::Bounded { asr, alignment } => {
                asr.validate()?;
                alignment.validate()?;
                ensure!(asr.block_seconds <= 120.0, "ASR block exceeds 120 seconds");
                ensure!(
                    alignment.block_seconds <= asr.block_seconds,
                    "alignment block exceeds ASR block"
                );
            }
            ProcessingMode::WholeFile {
                max_seconds,
                min_available_mib,
                alignment,
            } => {
                ensure!(
                    max_seconds.is_finite() && *max_seconds > 0.0,
                    "whole-file maximum must be positive and finite"
                );
                ensure!(
                    *min_available_mib > 0,
                    "whole-file memory guard must be positive"
                );
                alignment.validate()?;
                ensure!(
                    alignment.block_seconds <= *max_seconds,
                    "alignment block exceeds whole-file maximum"
                );
            }
        }
        Ok(())
    }

    /// Pure persisted geometry: cached processing never admits an unloaded ASR model.
    pub fn layout_geometry(&self, duration: f64) -> Result<ProcessingLayout> {
        self.validate()?;
        ensure!(
            duration.is_finite() && duration > 0.0,
            "invalid processing duration"
        );
        let legacy = BlockSettings::new(28.0, 0.8)?;
        let (asr, alignment) = match &self.processing {
            ProcessingMode::Legacy => (
                plan_intervals(duration, legacy)?,
                plan_intervals(duration, legacy)?,
            ),
            ProcessingMode::Bounded { asr, alignment } => (
                plan_intervals(duration, *asr)?,
                plan_intervals(duration, *alignment)?,
            ),
            ProcessingMode::WholeFile {
                max_seconds,
                min_available_mib: _,
                alignment,
            } => {
                ensure!(duration <= *max_seconds, "audio exceeds whole-file maximum");
                let interval = Interval {
                    start: 0.0,
                    end: duration,
                };
                (
                    vec![ProcessingInterval {
                        context: interval.clone(),
                        core: interval,
                    }],
                    plan_intervals(duration, *alignment)?,
                )
            }
        };
        Ok(ProcessingLayout { asr, alignment })
    }

    /// Check the configured whole-file reserve only when a new ASR worker will launch.
    pub fn admit_asr(&self, available_mib: Option<u64>) -> Result<()> {
        self.validate()?;
        if let ProcessingMode::WholeFile {
            min_available_mib, ..
        } = &self.processing
        {
            ensure!(
                available_mib.is_some_and(|available| available >= *min_available_mib),
                "insufficient or unknown available memory for whole-file ASR"
            );
        }
        Ok(())
    }
}

/// Context windows overlap; midpoint seams partition the entire duration into cores.
pub fn plan_intervals(duration: f64, settings: BlockSettings) -> Result<Vec<ProcessingInterval>> {
    settings.validate()?;
    ensure!(
        duration.is_finite() && duration > 0.0,
        "invalid processing duration"
    );
    let mut contexts = Vec::new();
    let mut start = 0.0;
    loop {
        let end = (start + settings.block_seconds).min(duration);
        ensure!(end > start, "processing interval cannot advance");
        contexts.push(Interval { start, end });
        ensure!(
            contexts.len() <= 100_000,
            "processing layout exceeds the 100000-block resource guard"
        );
        if end == duration {
            break;
        }
        let next = end - settings.overlap_seconds;
        ensure!(
            next > start,
            "processing overlap prevents monotonic progress"
        );
        start = next;
    }
    let mut result = Vec::with_capacity(contexts.len());
    let mut core_start = 0.0;
    for (index, context) in contexts.iter().enumerate() {
        let core_end = contexts.get(index + 1).map_or(duration, |next| {
            next.start + (context.end - next.start) / 2.0
        });
        ensure!(
            core_end > core_start && core_start >= context.start && core_end <= context.end,
            "invalid processing core progress"
        );
        result.push(ProcessingInterval {
            context: context.clone(),
            core: Interval {
                start: core_start,
                end: core_end,
            },
        });
        core_start = core_end;
    }
    Ok(result)
}

pub fn duration(path: &Path) -> Result<f64> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nw=1:nk=1",
        ])
        .arg(path)
        .output()
        .context("ffprobe is unavailable")?;
    ensure!(
        output.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let value: f64 = String::from_utf8(output.stdout)?
        .trim()
        .parse()
        .context("invalid audio duration")?;
    ensure!(
        value.is_finite() && value > 0.0,
        "invalid audio duration {value}"
    );
    Ok(value)
}

pub fn normalize(input: &Path, output: &Path) -> Result<()> {
    normalize_observed(input, output, None)
}

fn progress_ms(line: &str) -> Result<Option<u64>> {
    let Some(value) = line.strip_prefix("out_time_us=") else {
        return Ok(None);
    };
    let micros: u64 = value.parse().context("invalid ffmpeg out_time_us")?;
    Ok(Some(micros / 1000))
}

pub fn normalize_observed(
    input: &Path,
    output: &Path,
    context: Option<&TaskContext>,
) -> Result<()> {
    if let Some(context) = context {
        context.report_operation("normalize audio")?;
    }
    let mut command = Command::new("ffmpeg");
    command
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-progress",
            "pipe:1",
            "-i",
        ])
        .arg(input)
        .args(["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"])
        .arg(output);
    process::run_observed_lines(
        &mut command,
        &output.with_extension("ffmpeg.stderr"),
        Duration::from_secs(24 * 60 * 60),
        context,
        |line| {
            if let Some(ms) = progress_ms(line)?
                && let Some(context) = context
            {
                context.report_progress_ms(ms)?;
            }
            Ok(())
        },
    )
    .with_context(|| format!("ffmpeg failed to decode {}", input.display()))
}

pub fn chunks(duration: f64, max_duration: f64, overlap: f64) -> Result<Vec<Interval>> {
    ensure!(
        duration.is_finite()
            && duration > 0.0
            && max_duration.is_finite()
            && overlap.is_finite()
            && max_duration > overlap
            && overlap >= 0.0,
        "invalid chunk settings"
    );
    let mut result = Vec::new();
    let mut start = 0.0;
    while start < duration {
        let end = (start + max_duration).min(duration);
        result.push(Interval { start, end });
        if end >= duration {
            break;
        }
        start = end - overlap;
    }
    Ok(result)
}

// Match FFmpeg's decimal-microsecond argument parsing before PCM tick rounding.
fn pcm_frame(seconds: f64) -> Result<u64> {
    ensure!(
        seconds.is_finite() && seconds >= 0.0,
        "invalid PCM extraction time"
    );
    if seconds == 0.0 {
        return Ok(0);
    }
    #[derive(Default)]
    struct Microseconds {
        whole: u64,
        fraction: u64,
        places: u32,
        decimal: bool,
    }
    impl std::fmt::Write for Microseconds {
        fn write_str(&mut self, text: &str) -> std::fmt::Result {
            for byte in text.bytes() {
                match byte {
                    b'.' if !self.decimal => self.decimal = true,
                    b'0'..=b'9' if self.decimal => {
                        if self.places < 6 {
                            self.fraction = self.fraction * 10 + u64::from(byte - b'0');
                            self.places += 1;
                        }
                    }
                    b'0'..=b'9' => {
                        self.whole = self
                            .whole
                            .checked_mul(10)
                            .and_then(|whole| whole.checked_add(u64::from(byte - b'0')))
                            .ok_or(std::fmt::Error)?;
                    }
                    _ => return Err(std::fmt::Error),
                }
            }
            Ok(())
        }
    }
    let mut parsed = Microseconds::default();
    std::fmt::write(&mut parsed, format_args!("{seconds}"))
        .map_err(|_| anyhow::anyhow!("PCM extraction time overflows microseconds"))?;
    let micros = parsed
        .whole
        .checked_mul(1_000_000)
        .and_then(|whole| whole.checked_add(parsed.fraction * 10_u64.pow(6 - parsed.places)))
        .context("PCM extraction time overflows microseconds")?;
    ensure!(
        micros <= i64::MAX as u64,
        "PCM extraction time exceeds signed time base"
    );
    Ok(((u128::from(micros) * 16000 + 500_000) / 1_000_000) as u64)
}

pub fn extract(wav: &Path, interval: &Interval, directory: &Path, index: usize) -> Result<PathBuf> {
    extract_observed(wav, interval, directory, index, None)
}

pub fn extract_observed(
    wav: &Path,
    interval: &Interval,
    directory: &Path,
    index: usize,
    context: Option<&TaskContext>,
) -> Result<PathBuf> {
    if interval.end <= interval.start {
        bail!("empty audio chunk");
    }
    if let Some(context) = context {
        context.check_cancelled()?;
        context.report_operation("extract audio chunk")?;
    }
    let path = directory.join(format!("{index:05}.wav"));
    let partial = directory.join(format!("{index:05}.partial.wav"));
    ensure!(
        wav != partial,
        "audio source and temporary clip output must differ"
    );
    let mut input = BufReader::with_capacity(0, File::open(wav)?);
    let pcm = read_pcm(&mut input)?;
    ensure!(
        pcm.sample_rate == 16000 && pcm.channel_count == 1,
        "PCM extraction requires normalized mono PCM16 at 16000 Hz"
    );
    ensure!(
        pcm.data_start + pcm.data_bytes == pcm.file_bytes,
        "normalized WAV must end with its PCM data chunk"
    );
    let total = pcm.data_bytes / 2;
    let first = pcm_frame(interval.start)?.min(total);
    let count = pcm_frame(interval.end - interval.start)?.min(total - first);
    let bytes = count * 2;
    let source_metadata = input.get_ref().metadata()?;
    let mut output = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&partial)?;
    let output_metadata = output.metadata()?;
    ensure!(
        source_metadata.dev() != output_metadata.dev()
            || source_metadata.ino() != output_metadata.ino(),
        "temporary clip output aliases the audio source"
    );
    output.set_len(0)?;
    let written = (|| -> Result<()> {
        input.seek(SeekFrom::Start(0))?;
        ensure!(
            std::io::copy(&mut input.by_ref().take(pcm.data_start), &mut output)? == pcm.data_start,
            "truncated WAV header during extraction"
        );
        output.seek(SeekFrom::Start(4))?;
        output.write_all(&u32::try_from(pcm.data_start + bytes - 8)?.to_le_bytes())?;
        output.seek(SeekFrom::Start(pcm.data_start - 4))?;
        output.write_all(&u32::try_from(bytes)?.to_le_bytes())?;
        output.seek(SeekFrom::Start(pcm.data_start))?;
        input.seek(SeekFrom::Start(pcm.data_start + first * 2))?;
        ensure!(
            std::io::copy(&mut input.by_ref().take(bytes), &mut output)? == bytes,
            "truncated PCM data during extraction"
        );
        if let Some(context) = context {
            context.check_cancelled()?;
        }
        Ok(())
    })();
    drop(output);
    if written.is_err() {
        let _ = std::fs::remove_file(&partial);
    }
    written?;
    std::fs::rename(&partial, &path)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn sparse_pcm(path: &Path, frames: u32, channels: u16, rate: u32, junk: bool) {
        let mut header = [0_u8; 56];
        let format = if junk { 24 } else { 12 };
        let header_len = format + 32;
        let bytes = frames * u32::from(channels) * 2;
        header[..4].copy_from_slice(b"RIFF");
        header[4..8].copy_from_slice(&(header_len as u32 + bytes - 8).to_le_bytes());
        header[8..12].copy_from_slice(b"WAVE");
        if junk {
            header[12..16].copy_from_slice(b"JUNK");
            header[16..20].copy_from_slice(&3_u32.to_le_bytes());
            header[20..23].copy_from_slice(b"abc");
        }
        header[format..format + 4].copy_from_slice(b"fmt ");
        header[format + 4..format + 8].copy_from_slice(&16_u32.to_le_bytes());
        header[format + 8..format + 10].copy_from_slice(&1_u16.to_le_bytes());
        header[format + 10..format + 12].copy_from_slice(&channels.to_le_bytes());
        header[format + 12..format + 16].copy_from_slice(&rate.to_le_bytes());
        header[format + 16..format + 20]
            .copy_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
        header[format + 20..format + 22].copy_from_slice(&(channels * 2).to_le_bytes());
        header[format + 22..format + 24].copy_from_slice(&16_u16.to_le_bytes());
        header[format + 24..format + 28].copy_from_slice(b"data");
        header[format + 28..format + 32].copy_from_slice(&bytes.to_le_bytes());
        let mut file = File::create(path).unwrap();
        file.write_all(&header[..header_len]).unwrap();
        file.set_len(header_len as u64 + u64::from(bytes)).unwrap();
    }

    #[test]
    fn extraction_preserves_ffmpeg_bytes_at_fractional_sample_boundaries() {
        if Command::new("ffmpeg").arg("-version").output().is_err() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let raw = dir.path().join("ramp.wav");
        let source = dir.path().join("normalized.wav");
        sparse_pcm(&raw, 16000, 1, 16000, true);
        let mut samples = [0_u8; 32000];
        for (index, sample) in samples.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            sample.copy_from_slice(&(index as i16).to_le_bytes());
        }
        let mut file = OpenOptions::new().write(true).open(&raw).unwrap();
        file.seek(SeekFrom::Start(56)).unwrap();
        file.write_all(&samples).unwrap();
        drop(file);
        normalize(&raw, &source).unwrap();
        for (index, (start, seconds, first, count)) in [
            (0.00003125, 0.0000625, 0, 1),
            (0.000032, 0.000125, 1, 2),
            (0.123456789, 0.00101, 1975, 16),
            (0.5, 0.025, 8000, 400),
            (0.99996875, 0.1, 15999, 1),
            (1.1, 0.1, 16000, 0),
        ]
        .into_iter()
        .enumerate()
        {
            let interval = Interval {
                start,
                end: start + seconds,
            };
            let reference = dir.path().join(format!("ffmpeg-{index}.wav"));
            assert!(
                Command::new("ffmpeg")
                    .args([
                        "-nostdin",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-ss"
                    ])
                    .arg(start.to_string())
                    .arg("-t")
                    .arg((interval.end - start).to_string())
                    .arg("-i")
                    .arg(&source)
                    .args(["-c:a", "pcm_s16le"])
                    .arg(&reference)
                    .status()
                    .unwrap()
                    .success()
            );
            let output = extract(&source, &interval, dir.path(), index).unwrap();
            assert_eq!(
                std::fs::read(&output).unwrap(),
                std::fs::read(reference).unwrap()
            );
            let mut reader = BufReader::with_capacity(0, File::open(output).unwrap());
            let pcm = read_pcm(&mut reader).unwrap();
            assert_eq!(pcm.data_bytes, count * 2);
            reader.seek(SeekFrom::Start(pcm.data_start)).unwrap();
            let mut actual = [0_u8; 800];
            reader
                .read_exact(&mut actual[..count as usize * 2])
                .unwrap();
            assert_eq!(
                &actual[..count as usize * 2],
                &samples[first as usize * 2..(first + count) as usize * 2]
            );
        }
    }

    #[test]
    fn extraction_never_truncates_input_through_partial_aliases() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("audio.wav");
        sparse_pcm(&source, 16000, 1, 16000, false);
        let original = std::fs::read(&source).unwrap();
        let partial = dir.path().join("00000.partial.wav");
        std::fs::hard_link(&source, &partial).unwrap();
        let interval = Interval {
            start: 0.0,
            end: 0.5,
        };
        assert!(extract(&source, &interval, dir.path(), 0).is_err());
        assert_eq!(std::fs::read(&source).unwrap(), original);
        std::fs::remove_file(&partial).unwrap();
        std::os::unix::fs::symlink(&source, &partial).unwrap();
        assert!(extract(&source, &interval, dir.path(), 0).is_err());
        assert_eq!(std::fs::read(&source).unwrap(), original);
    }

    #[test]
    fn cancelled_extraction_retains_published_clip_and_removes_owned_partial() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("audio.wav");
        sparse_pcm(&source, 16000, 1, 16000, false);
        let published = dir.path().join("00000.wav");
        std::fs::write(&published, b"previous selected clip").unwrap();
        let calls = std::sync::Arc::new(AtomicUsize::new(0));
        let context = TaskContext::new(
            Some(std::sync::Arc::new(move || {
                Ok(calls.fetch_add(1, Ordering::Relaxed) > 0)
            })),
            None,
            None,
        );
        let error = extract_observed(
            &source,
            &Interval {
                start: 0.0,
                end: 0.5,
            },
            dir.path(),
            0,
            Some(&context),
        )
        .unwrap_err();
        assert!(error.is::<process::TaskCancelled>());
        assert_eq!(std::fs::read(published).unwrap(), b"previous selected clip");
        assert!(!dir.path().join("00000.partial.wav").exists());
    }

    #[test]
    fn exact_pcm_duration_preserves_sample_and_json_boundaries() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("audio.wav");
        for (frames, expected) in [
            (400, 0.025),
            (447999, 27.9999375),
            (448000, 28.0),
            (53329502, 3333.093875),
        ] {
            for junk in [false, true] {
                sparse_pcm(&path, frames, 1, 16000, junk);
                let duration = normalized_wav_duration(&path).unwrap();
                assert_eq!(duration, expected);
                let decoded: f64 =
                    serde_json::from_str(&serde_json::to_string(&duration).unwrap()).unwrap();
                assert_eq!(decoded, expected);
            }
        }
    }

    #[test]
    fn exact_pcm_duration_rejects_empty_non_normalized_and_truncated_audio() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("audio.wav");
        for (frames, channels, rate) in [(0, 1, 16000), (400, 2, 16000), (400, 1, 8000)] {
            sparse_pcm(&path, frames, channels, rate, false);
            assert!(normalized_wav_duration(&path).is_err());
        }
        sparse_pcm(&path, 400, 1, 16000, true);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(855)
            .unwrap();
        assert!(normalized_wav_duration(&path).is_err());
    }

    #[test]
    fn processing_layout_conserves_arbitrary_durations() {
        for settings in [
            BlockSettings::new(28.0, 0.8).unwrap(),
            BlockSettings::new(120.0, 4.0).unwrap(),
            BlockSettings::new(7.3, 0.0).unwrap(),
            BlockSettings::new(1.0, 0.99).unwrap(),
        ] {
            for index in 1..=250 {
                let duration = index as f64 * 0.731;
                let layout = plan_intervals(duration, settings).unwrap();
                assert_eq!(layout.first().unwrap().core.start, 0.0);
                assert_eq!(layout.last().unwrap().core.end, duration);
                let total: f64 = layout
                    .iter()
                    .map(|item| {
                        assert!(item.context.start <= item.core.start);
                        assert!(item.core.start < item.core.end);
                        assert!(item.core.end <= item.context.end);
                        assert!(
                            item.context.end - item.context.start <= settings.block_seconds + 1e-10
                        );
                        item.core.end - item.core.start
                    })
                    .sum();
                assert!((total - duration).abs() < 1e-8);
                for pair in layout.windows(2) {
                    assert_eq!(pair[0].core.end, pair[1].core.start);
                    assert!(pair[1].context.start > pair[0].context.start);
                    assert!(
                        (pair[0].context.end - pair[1].context.start - settings.overlap_seconds)
                            .abs()
                            < 1e-10
                    );
                }
            }
        }
    }

    #[test]
    fn processing_modes_are_explicit_and_alignment_is_independent() {
        let legacy = ProcessingPlan::new("model-a", ProcessingMode::Legacy).unwrap();
        let layout = legacy.layout_geometry(70.0).unwrap();
        let old = chunks(70.0, 28.0, 0.8).unwrap();
        assert_eq!(
            layout
                .asr
                .iter()
                .map(|span| span.context.clone())
                .collect::<Vec<_>>(),
            old
        );
        let bounded = ProcessingPlan::new(
            "model-b",
            ProcessingMode::Bounded {
                asr: BlockSettings::new(120.0, 2.0).unwrap(),
                alignment: BlockSettings::new(30.0, 1.0).unwrap(),
            },
        )
        .unwrap();
        let layout = bounded.layout_geometry(3600.0).unwrap();
        assert!(layout.alignment.len() > layout.asr.len());
        assert!(layout.asr.len() > 1);
        let json = serde_json::to_string(&bounded).unwrap();
        assert_eq!(
            serde_json::from_str::<ProcessingPlan>(&json).unwrap(),
            bounded
        );
    }

    #[test]
    fn processing_plan_rejects_invalid_settings_and_guards_wholefile() {
        for value in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert!(BlockSettings::new(value, 0.0).is_err());
            assert!(plan_intervals(value, BlockSettings::new(28.0, 0.8).unwrap()).is_err());
        }
        for overlap in [-1.0, 28.0, f64::INFINITY, f64::NAN] {
            assert!(BlockSettings::new(28.0, overlap).is_err());
        }
        for (asr, alignment) in [(121.0, 30.0), (30.0, 31.0)] {
            assert!(
                ProcessingPlan::new(
                    "model",
                    ProcessingMode::Bounded {
                        asr: BlockSettings::new(asr, 0.0).unwrap(),
                        alignment: BlockSettings::new(alignment, 0.0).unwrap(),
                    }
                )
                .is_err()
            );
        }
        let whole = |max_seconds, min_available_mib| {
            ProcessingPlan::new(
                "model",
                ProcessingMode::WholeFile {
                    max_seconds,
                    min_available_mib,
                    alignment: BlockSettings::new(28.0, 0.8).unwrap(),
                },
            )
        };
        assert!(whole(3600.0, 1).is_ok());
        assert!(whole(f64::NAN, 1).is_err());
        assert!(whole(300.0, 0).is_err());
        let plan = whole(300.0, 512).unwrap();
        assert!(plan.layout_geometry(300.0).is_ok());
        assert!(plan.layout_geometry(300.1).is_err());
        assert!(plan.layout_geometry(3600.0).is_err());
        assert!(plan.layout_geometry(20.0).is_ok());
        assert!(plan.admit_asr(Some(512)).is_ok());
        assert!(plan.admit_asr(Some(511)).is_err());
        assert!(plan.admit_asr(None).is_err());
        assert!(ProcessingPlan::new(" ", ProcessingMode::Legacy).is_err());
        assert!(serde_json::from_str::<ProcessingPlan>(
            r#"{"model":"model","processing":{"mode":"bounded","asr":{"block_seconds":121,"overlap_seconds":0},"alignment":{"block_seconds":28,"overlap_seconds":0.8}}}"#
        ).is_err());
        assert!(
            serde_json::from_str::<BlockSettings>(r#"{"block_seconds":28,"overlap_seconds":28}"#)
                .is_err()
        );
        assert!(plan_intervals(1e20, BlockSettings::new(1e20, 1e20 - 16384.0).unwrap()).is_ok());
    }

    #[test]
    fn chunk_overlap_keeps_edges() {
        let intervals = chunks(70.0, 28.0, 0.8).unwrap();
        assert_eq!(intervals.first().unwrap().start, 0.0);
        assert_eq!(intervals.last().unwrap().end, 70.0);
        for pair in intervals.windows(2) {
            assert!((pair[0].end - pair[1].start - 0.8).abs() < 1e-6);
        }
    }

    #[test]
    fn quiet_intervals_are_not_discarded() {
        let intervals = chunks(65.0, 28.0, 0.8).unwrap();
        assert!(
            intervals
                .windows(2)
                .all(|pair| pair[0].end >= pair[1].start)
        );
        assert_eq!(intervals.last().unwrap().end, 65.0);
    }

    #[test]
    fn ffmpeg_progress_is_measured_in_milliseconds() {
        assert_eq!(progress_ms("out_time_us=1234567").unwrap(), Some(1234));
        assert_eq!(progress_ms("out_time_us=0").unwrap(), Some(0));
        assert_eq!(progress_ms("progress=continue").unwrap(), None);
        assert!(progress_ms("out_time_us=not-a-number").is_err());
    }

    #[test]
    fn normalization_reports_real_progress_without_stdout_noise() {
        if Command::new("ffmpeg").arg("-version").output().is_err() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("source.wav");
        let output = dir.path().join("normalized.wav");
        let status = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=8000",
                "-t",
                "1",
            ])
            .arg(&input)
            .status()
            .unwrap();
        assert!(status.success());
        let values = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let measured = values.clone();
        let context = TaskContext::new(
            None,
            Some(std::sync::Arc::new(move |ms| {
                measured.lock().unwrap().push(ms);
                Ok(())
            })),
            None,
        );
        normalize_observed(&input, &output, Some(&context)).unwrap();
        assert!(duration(&output).unwrap() >= 0.9);
        assert!(values.lock().unwrap().iter().any(|ms| *ms >= 900));
        assert!(!output.with_extension("stdout").exists());
    }
}
