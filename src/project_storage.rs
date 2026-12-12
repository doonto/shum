use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, ensure};
use flate2::{Compression, read::GzDecoder, write::GzEncoder};
use fs2::FileExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{core, execution, workflow};

const MARKER: &str = ".storage-archive/manifest.json";
const DIAGNOSTICS: &str = "diagnostics.tar.gz";
const PACKAGES: &str = ".storage-archive";
const AUDIO_DIRECTORY: &str = "retained-audio";
const OWNER: &[u8] = b"shum-storage-v1\n";

#[derive(Debug, Serialize)]
pub struct CompactReport {
    pub before_bytes: u64,
    pub after_bytes: u64,
    pub reclaimed_bytes: u64,
    pub already_compacted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredFile {
    path: PathBuf,
    bytes: u64,
    sha256: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct RetainedAudio {
    file: StoredFile,
    original_input: PathBuf,
    input_sha256: String,
    format: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pcm: Option<PcmIdentity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    original_wav_sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PcmIdentity {
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
    bytes: u64,
    sha256: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct ArchiveContents {
    before_bytes: u64,
    audio: RetainedAudio,
    retained: Vec<StoredFile>,
    diagnostics: StoredFile,
    members: Vec<StoredFile>,
    remove_files: Vec<StoredFile>,
    remove_directories: Vec<PathBuf>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ArchiveMarker {
    schema_version: u32,
    contents: ArchiveContents,
    contents_sha256: String,
}

struct Lock(File);

impl Drop for Lock {
    fn drop(&mut self) {
        let _ = FileExt::unlock(&self.0);
    }
}

/// Finalize a completed project without ever removing its workflow lock inode.
pub fn compact(project: &Path) -> Result<CompactReport> {
    ensure!(project.is_dir(), "project directory is unavailable");
    no_symlinks(project, Path::new(".workflow.lock"))?;
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .custom_flags(libc::O_NOFOLLOW)
        .open(project.join(".workflow.lock"))?;
    lock.try_lock_exclusive()
        .context("project is already in use")?;
    let _lock = Lock(lock);
    compact_locked(project)
}

/// The caller must hold the same exclusive `.workflow.lock` used by Project.
pub(crate) fn compact_locked(project: &Path) -> Result<CompactReport> {
    let state = workflow::status(project)?;
    let exports = state.export_paths(project)?;
    if let Some(coverage) = crate::conversation_review::saved_coverage(project, &exports.json)? {
        ensure!(
            coverage.complete(),
            "{}; working data was retained",
            coverage.warning()
        );
    }
    let before_bytes = project_bytes(project)?;
    let existing = read_marker(project)?;
    let already_compacted = existing.is_some();
    let marker = match existing {
        Some(marker) => marker,
        None => prepare_archive(project, before_bytes)?,
    };
    finish_removal(project, &marker)?;
    let after_bytes = project_bytes(project)?;
    Ok(CompactReport {
        before_bytes,
        after_bytes,
        reclaimed_bytes: before_bytes.saturating_sub(after_bytes),
        already_compacted,
    })
}

// Narrow decompaction for review recovery: model outputs and paid replies are
// restored verbatim, while only disposable PCM preparation is reconstructed.
pub(crate) fn restore_for_review(project: &Path) -> Result<()> {
    no_symlinks(project, Path::new(".workflow.lock"))?;
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(project.join(".workflow.lock"))?;
    lock.try_lock_exclusive()
        .context("project is already running")?;
    let _lock = Lock(lock);
    let Some(marker) = read_marker(project)? else {
        return Ok(());
    };
    ensure!(
        marker.contents.audio.format == "original",
        "archived review recovery requires the retained original MP3; this legacy archive contains only normalized FLAC, so original input identity cannot be restored without rerunning source inference"
    );
    validate_retained(project, &marker)?;
    let mut state: workflow::ProjectStatus =
        serde_json::from_reader(File::open(workflow::state_path(project))?)?;
    let input = if state.input.is_file() && core::hash_file(&state.input)? == state.input_sha256 {
        state.input.clone()
    } else {
        project.join(&marker.contents.audio.file.path)
    };
    ensure!(
        input
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("mp3"))
            && core::hash_file(&input)? == state.input_sha256,
        "archived review recovery requires byte-identical original MP3 input"
    );
    // Refuse all collisions before writing the first archived member.
    for member in &marker.contents.members {
        if member.path == Path::new("index.json") {
            continue;
        }
        no_symlinks(project, &member.path)?;
        if project.join(&member.path).exists() {
            validate_file(project, member)?;
        }
    }
    let expected: BTreeMap<_, _> = marker
        .contents
        .members
        .iter()
        .map(|member| (member.path.clone(), member))
        .collect();
    let decoder = GzDecoder::new(BufReader::new(File::open(
        project.join(&marker.contents.diagnostics.path),
    )?));
    let mut archive = tar::Archive::new(decoder);
    for entry in archive.entries()? {
        let mut entry = entry?;
        let relative = entry.path()?.into_owned();
        safe_relative(&relative)?;
        if relative == Path::new("index.json") || project.join(&relative).exists() {
            continue;
        }
        let member = expected
            .get(&relative)
            .context("unexpected archived recovery member")?;
        ensure!(
            entry.header().entry_type().is_file() && entry.link_name()?.is_none(),
            "unsafe archived recovery member"
        );
        let destination = project.join(&relative);
        fs::create_dir_all(
            destination
                .parent()
                .context("archived member has no parent")?,
        )?;
        let mut output = new_file(&destination)?;
        std::io::copy(&mut entry, &mut output)?;
        validate_file(project, member)?;
        sync_restored_file(project, &destination)?;
    }
    no_symlinks(project, Path::new("audio.wav"))?;
    if !project.join("audio.wav").exists() {
        let partial = project
            .join(PACKAGES)
            .join(format!("recovery-audio-{}.wav", nonce()));
        let result = crate::audio::normalize(&input, &partial);
        let stderr = partial.with_extension("ffmpeg.stderr");
        if stderr.exists() {
            fs::remove_file(stderr)?;
        }
        if let Err(error) = result {
            if partial.exists() {
                fs::remove_file(partial)?;
            }
            return Err(error)
                .context("could not reconstruct normalized PCM for archived review recovery");
        }
        fs::rename(partial, project.join("audio.wav"))?;
        sync_restored_file(project, &project.join("audio.wav"))?;
    }
    if !state.whole_file() && state.stages.contains_key("chunks") {
        no_symlinks(project, Path::new("clips"))?;
        fs::create_dir_all(project.join("clips"))?;
        let chunks: Vec<crate::audio::Interval> =
            serde_json::from_slice(&fs::read(project.join("chunks.json"))?)?;
        for (index, interval) in chunks.iter().enumerate() {
            let relative = PathBuf::from("clips").join(format!("{index:05}.wav"));
            no_symlinks(project, &relative)?;
            if !project.join(&relative).exists() {
                crate::audio::extract(
                    &project.join("audio.wav"),
                    interval,
                    &project.join("clips"),
                    index,
                )?;
                sync_restored_file(project, &project.join(&relative))?;
            }
        }
    }
    // Never let a decoder-version or source checkpoint mismatch trigger ASR.
    for step in workflow::steps_for_mode(
        &state.asr_roles,
        state.alignment.is_some(),
        state.whole_file(),
    ) {
        if matches!(step.as_str(), "review" | "export")
            || state.stages[&step].status != workflow::State::Ready
        {
            continue;
        }
        let actual = workflow::stage_output_hash(project, &state, &step)
            .with_context(|| format!("archived review recovery requires the original {step} checkpoint, which was not retained; no source inference was rerun"))?;
        ensure!(
            state.stages[&step].output_sha256.as_ref() == Some(&actual),
            "archived review recovery cannot reproduce {step} checkpoint bytes; original archive retained and no ASR was rerun"
        );
    }
    let stamp = nonce();
    let preserved_relative = PathBuf::from(PACKAGES).join(format!("restored-{stamp}"));
    owned_directory(
        project,
        preserved_relative
            .to_str()
            .context("invalid recovery directory")?,
    )?;
    let preserved = project.join(&preserved_relative);
    for retained in &marker.contents.retained {
        let destination = preserved.join(&retained.path);
        fs::create_dir_all(
            destination
                .parent()
                .context("retained snapshot has no parent")?,
        )?;
        fs::copy(project.join(&retained.path), &destination)?;
        File::open(destination)?.sync_all()?;
    }
    for file in [&marker.contents.diagnostics, &marker.contents.audio.file] {
        let destination = preserved.join(&file.path);
        fs::create_dir_all(
            destination
                .parent()
                .context("archive snapshot has no parent")?,
        )?;
        fs::hard_link(project.join(&file.path), destination)?;
    }
    let preserved_marker = preserved.join(MARKER);
    fs::create_dir_all(
        preserved_marker
            .parent()
            .context("archive marker snapshot has no parent")?,
    )?;
    for name in [".owner", "diagnostics.sha256"] {
        let source = project.join(PACKAGES).join(name);
        if source.is_file() {
            fs::copy(source, preserved.join(PACKAGES).join(name))?;
        }
    }
    sync_restored_directories(&preserved)?;
    fs::rename(project.join(MARKER), &preserved_marker)
        .context("could not commit archived review restoration")?;
    sync_directory(
        preserved_marker
            .parent()
            .context("archive marker snapshot has no parent")?,
    )?;
    sync_directory(&project.join(PACKAGES))?;
    sync_directory(project)?;
    if state.input != input {
        state.input = input;
        core::write_json(&workflow::state_path(project), &state)?;
    }
    Ok(())
}

fn sync_restored_file(project: &Path, file: &Path) -> Result<()> {
    File::open(file)?.sync_all()?;
    let mut parent = file.parent();
    while let Some(directory) = parent {
        ensure!(
            directory.starts_with(project),
            "restored file left the project directory"
        );
        sync_directory(directory)?;
        if directory == project {
            break;
        }
        parent = directory.parent();
    }
    Ok(())
}

fn sync_restored_directories(directory: &Path) -> Result<()> {
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        ensure!(
            !kind.is_symlink(),
            "restored archive snapshot contains a symlink"
        );
        if kind.is_dir() {
            sync_restored_directories(&entry.path())?;
        } else {
            File::open(entry.path())?.sync_all()?;
        }
    }
    sync_directory(directory)
}

/// Lifecycle guard. Full retained-content verification happens in `compact`.
pub fn is_compacted(project: &Path) -> Result<bool> {
    Ok(read_marker(project)?.is_some())
}

fn read_marker(project: &Path) -> Result<Option<ArchiveMarker>> {
    no_symlinks(project, Path::new(MARKER))?;
    let path = project.join(MARKER);
    match fs::symlink_metadata(&path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
        Ok(metadata) => ensure!(
            metadata.is_file() && !metadata.file_type().is_symlink(),
            "archive marker must be a regular file"
        ),
    }
    let marker: ArchiveMarker = serde_json::from_reader(BufReader::new(File::open(path)?))
        .context("invalid storage archive marker; no working data was removed")?;
    ensure!(
        marker.schema_version == 1,
        "unsupported storage archive schema"
    );
    ensure!(
        digest(&serde_json::to_vec(&marker.contents)?) == marker.contents_sha256,
        "storage archive marker was changed"
    );
    Ok(Some(marker))
}

fn complete_status(project: &Path) -> Result<workflow::ProjectStatus> {
    let state = workflow::status(project)?;
    ensure!(
        state
            .stages
            .get("export")
            .is_some_and(|stage| stage.status == workflow::State::Ready),
        "project export is not complete"
    );
    for step in workflow::steps_for_mode(
        &state.asr_roles,
        state.alignment.is_some(),
        state.whole_file(),
    ) {
        let stage = state
            .stages
            .get(&step)
            .with_context(|| format!("project has no required stage {step}"))?;
        ensure!(
            matches!(
                stage.status,
                workflow::State::Ready | workflow::State::Skipped
            ),
            "project stage {step} is incomplete"
        );
    }
    if project.join(".execution/state.json").exists() {
        let snapshot = execution::snapshot(project)?;
        ensure!(
            snapshot
                .queued
                .iter()
                .all(|receipt| receipt.state != "queued"),
            "project has queued controls"
        );
        ensure!(
            snapshot
                .attempts
                .values()
                .all(|attempt| match attempt.status {
                    workflow::State::Running | workflow::State::NotStarted => false,
                    workflow::State::PendingExternal => {
                        // A resumed stage keeps its earlier wait as historical evidence.
                        attempt.kind == "stage"
                            && snapshot.stages.get(&attempt.step).is_some_and(|stage| {
                                stage.status == workflow::State::Ready
                                    && stage
                                        .selected_attempt
                                        .as_ref()
                                        .is_some_and(|selected| selected != &attempt.id)
                            })
                    }
                    _ => true,
                }),
            "project has running or pending attempts"
        );
        ensure!(
            snapshot
                .stages
                .values()
                .all(|stage| stage.active_attempt.is_none()
                    && !matches!(
                        stage.status,
                        workflow::State::Running | workflow::State::PendingExternal
                    )),
            "project has active work"
        );
    }
    Ok(state)
}

fn validate_stage_outputs(project: &Path, state: &workflow::ProjectStatus) -> Result<()> {
    let exports = state.export_paths(project)?;
    for step in workflow::steps_for_mode(
        &state.asr_roles,
        state.alignment.is_some(),
        state.whole_file(),
    ) {
        let stage = &state.stages[&step];
        if stage.status != workflow::State::Ready {
            continue;
        }
        for path in workflow::output_paths(project, &step, &exports) {
            reject_tree_symlinks(project, path.strip_prefix(project)?)?;
        }
        let expected = stage
            .output_sha256
            .as_ref()
            .with_context(|| format!("completed stage {step} has no output hash"))?;
        let (actual, _) = workflow::completed_stage_artifact(project, &step)?;
        ensure!(
            &actual == expected,
            "completed stage {step} output changed; working data was retained"
        );
    }
    Ok(())
}

fn prepare_archive(project: &Path, before_bytes: u64) -> Result<ArchiveMarker> {
    let state = complete_status(project)?;
    validate_stage_outputs(project, &state)?;
    // Scan before writing packages so symlinks and unknown files cannot become
    // destructive inventory through a broad directory removal.
    let mut inventory = Inventory::default();
    inventory.scan(project, &state)?;
    check_package_collision(project)?;
    let audio = retain_audio(project, &state)?;
    owned_directory(project, PACKAGES)?;
    for directory in [PACKAGES, AUDIO_DIRECTORY] {
        for entry in fs::read_dir(project.join(directory))? {
            let relative = PathBuf::from(directory).join(entry?.file_name());
            if generated_package_file(&relative) {
                no_symlinks(project, &relative)?;
                inventory.remove.insert(relative);
            }
        }
    }
    if !project.join(".execution/state.json").exists() {
        execution::Handle::open(project, &state)?;
    }
    no_symlinks(project, Path::new(".execution/lock"))?;
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(project.join(".execution/lock"))?;
    lock.lock_exclusive()?;
    let _execution_lock = Lock(lock);
    complete_status(project)?;
    let backup = PathBuf::from(PACKAGES).join(format!("execution.before.{}.json", nonce()));
    fs::hard_link(project.join(".execution/state.json"), project.join(&backup))?;
    sync_directory(&project.join(PACKAGES))?;
    let mut committed = false;
    let result = (|| {
        execution::compact_history_locked(project)?;
        complete_status(project)?;
        // Legacy journal creation can freeze additional ASR versions. Include
        // those newly generated files, not just the original primary folders.
        inventory.scan(project, &state)?;
        // Use the compact snapshot as diagnosis, never the enormous duplicated
        // legacy event payloads. Raw provider replies are archived unchanged.
        for relative in ["workflow.json", "manifest.json", ".execution/state.json"] {
            inventory.archive.insert(PathBuf::from(relative));
        }
        let exports = state.export_paths(project)?;
        let mut retained_paths = BTreeSet::from([
            PathBuf::from("workflow.json"),
            PathBuf::from("manifest.json"),
            PathBuf::from(".execution/state.json"),
            exports.txt.strip_prefix(project)?.to_path_buf(),
            exports.json.strip_prefix(project)?.to_path_buf(),
        ]);
        for relative in [".quality/report.json", ".quality/.owner"] {
            if project.join(relative).exists() {
                retained_paths.insert(PathBuf::from(relative));
            }
        }
        let diarization = workflow::diarization_export_paths(project)?;
        for path in [diarization.txt, diarization.json] {
            if path.exists() {
                retained_paths.insert(path.strip_prefix(project)?.to_path_buf());
            }
        }
        let retained = retained_paths
            .iter()
            .map(|path| stored_file(project, path))
            .collect::<Result<Vec<_>>>()?;
        let mut members = inventory
            .archive
            .iter()
            .map(|path| stored_file(project, path))
            .collect::<Result<Vec<_>>>()?;
        let diagnostics = build_diagnostics(project, &mut members)?;
        inventory.remove.insert(backup.clone());
        let archived = members
            .iter()
            .map(|member| (member.path.as_path(), member))
            .collect::<BTreeMap<_, _>>();
        let remove_files = inventory
            .remove
            .iter()
            .map(|path| {
                // Deletion must match the bytes actually verified in the archive,
                // not a newer source file observed after the archive was written.
                match archived.get(path.as_path()) {
                    Some(member) => Ok((**member).clone()),
                    None => stored_file(project, path),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        drop(archived);
        let contents = ArchiveContents {
            before_bytes,
            audio,
            retained,
            diagnostics,
            members,
            remove_files,
            remove_directories: inventory.directories.into_iter().collect(),
        };
        let marker = ArchiveMarker {
            schema_version: 1,
            contents_sha256: digest(&serde_json::to_vec(&contents)?),
            contents,
        };
        validate_retained(project, &marker)?;
        // Last control/attempt check is serialized with enqueue's execution lock.
        complete_status(project)?;
        commit_marker(project, &marker, &mut committed)?;
        Ok(marker)
    })();
    if result.is_err() && !committed {
        fs::rename(project.join(&backup), project.join(".execution/state.json"))
            .context("could not restore execution checkpoint after archive preparation failed")?;
        sync_directory(&project.join(".execution"))?;
        sync_directory(&project.join(PACKAGES))?;
    }
    result
}

fn commit_marker(project: &Path, marker: &ArchiveMarker, committed: &mut bool) -> Result<()> {
    let partial = PathBuf::from(PACKAGES).join(format!("marker.{}.partial", nonce()));
    let mut file = new_file(&project.join(&partial))?;
    serde_json::to_writer_pretty(&mut file, marker)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    // Linking rather than rename prevents overwriting a user's colliding marker.
    fs::hard_link(project.join(&partial), project.join(MARKER))
        .context("storage archive marker collision; working data was retained")?;
    // Never roll back the compact checkpoint after this transaction linked its
    // marker, even if a later fsync or harmless generated cleanup fails.
    *committed = true;
    sync_directory(&project.join(PACKAGES))?;
    fs::remove_file(project.join(&partial))?;
    sync_directory(&project.join(PACKAGES))?;
    Ok(())
}

fn validate_retained(project: &Path, marker: &ArchiveMarker) -> Result<()> {
    for retained in &marker.contents.retained {
        validate_file(project, retained)?;
    }
    validate_file(project, &marker.contents.audio.file)?;
    if let Some(pcm) = &marker.contents.audio.pcm {
        ensure!(
            decoded_flac_identity(&project.join(&marker.contents.audio.file.path))? == *pcm,
            "retained FLAC PCM changed"
        );
    } else {
        ensure!(
            marker.contents.audio.file.sha256 == marker.contents.audio.input_sha256,
            "retained original audio hash does not match project input"
        );
    }
    validate_file(project, &marker.contents.diagnostics)?;
    verify_diagnostics(
        &project.join(&marker.contents.diagnostics.path),
        &marker.contents.members,
    )?;
    let state = workflow::status(project)?;
    let hash = workflow::stage_output_hash(project, &state, "export")?;
    ensure!(
        state.stages["export"].output_sha256.as_ref() == Some(&hash),
        "retained final exports changed"
    );
    Ok(())
}

fn finish_removal(project: &Path, marker: &ArchiveMarker) -> Result<()> {
    validate_retained(project, marker)?;
    let state = workflow::status(project)?;
    // Validate the *entire* remaining inventory before unlinking the first file.
    // A failed or interrupted cleanup can safely be repeated with missing files.
    for file in &marker.contents.remove_files {
        ensure!(
            generated_package_file(&file.path)
                || matches!(
                    classify(&file.path, &state),
                    Disposition::ArchiveRemove | Disposition::Discard
                ),
            "archive deletion inventory contains an unknown user file"
        );
        ensure!(
            !marker
                .contents
                .retained
                .iter()
                .any(|retained| retained.path == file.path)
                && file.path != marker.contents.audio.file.path
                && file.path != marker.contents.diagnostics.path,
            "archive deletion inventory overlaps retained files"
        );
        no_symlinks(project, &file.path)?;
        match fs::symlink_metadata(project.join(&file.path)) {
            Ok(_) => validate_file(project, file)?,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    for directory in &marker.contents.remove_directories {
        no_symlinks(project, directory)?;
        ensure!(
            selected_root(
                directory
                    .components()
                    .next()
                    .and_then(|part| part.as_os_str().to_str())
                    .unwrap_or(""),
                &state
            ),
            "unknown archive cleanup directory"
        );
        ensure!(
            !matches!(directory.to_str(), Some(".execution" | ".quality")),
            "retained sidecar directory cannot be removed"
        );
    }
    for file in &marker.contents.remove_files {
        match fs::remove_file(project.join(&file.path)) {
            Ok(()) => sync_directory(
                project
                    .join(&file.path)
                    .parent()
                    .context("working file has no parent")?,
            )?,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    let mut directories = marker
        .contents
        .remove_directories
        .iter()
        .collect::<Vec<_>>();
    directories.sort_by_key(|directory| std::cmp::Reverse(directory.components().count()));
    for directory in directories {
        let path = project.join(directory);
        match fs::remove_dir(&path) {
            Ok(()) => sync_directory(path.parent().context("working directory has no parent")?)?,
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::NotFound | std::io::ErrorKind::DirectoryNotEmpty
                ) => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

fn retain_audio(project: &Path, state: &workflow::ProjectStatus) -> Result<RetainedAudio> {
    match fs::symlink_metadata(&state.input) {
        Ok(metadata) => {
            ensure!(
                metadata.is_file() && !metadata.file_type().is_symlink(),
                "original audio must be a regular file"
            );
            ensure!(
                core::hash_file(&state.input)? == state.input_sha256,
                "original audio differs from input_sha256"
            );
            let extension = state
                .input
                .extension()
                .and_then(|name| name.to_str())
                .unwrap_or("mp3");
            let stem = state
                .export_stem
                .as_deref()
                .or_else(|| state.input.file_stem().and_then(|name| name.to_str()))
                .context("original audio has no filename")?;
            let filename = format!("{stem}.{extension}");
            safe_relative(Path::new(&filename))?;
            ensure!(
                Path::new(&filename).components().count() == 1,
                "invalid original audio filename"
            );
            owned_directory(project, AUDIO_DIRECTORY)?;
            let relative = PathBuf::from(AUDIO_DIRECTORY).join(filename);
            let destination = project.join(&relative);
            if destination.exists() {
                no_symlinks(project, &relative)?;
                ensure!(
                    core::hash_file(&destination)? == state.input_sha256,
                    "retained audio filename collision"
                );
            } else {
                match fs::hard_link(&state.input, &destination) {
                    Ok(()) => {}
                    Err(error) if error.raw_os_error() == Some(libc::EXDEV) => {
                        let partial = project
                            .join(AUDIO_DIRECTORY)
                            .join(format!("copy.{}.partial", nonce()));
                        let mut source = File::open(&state.input)?;
                        let mut target = new_file(&partial)?;
                        std::io::copy(&mut source, &mut target)?;
                        target.sync_all()?;
                        ensure!(
                            core::hash_file(&partial)? == state.input_sha256,
                            "cross-filesystem audio copy failed verification"
                        );
                        fs::hard_link(&partial, &destination)
                            .context("retained audio filename collision")?;
                        sync_directory(&project.join(AUDIO_DIRECTORY))?;
                        fs::remove_file(partial)?;
                    }
                    Err(error) => {
                        return Err(error).context(
                            "cannot retain original audio without overwriting a collision",
                        );
                    }
                }
            }
            let file = stored_file(project, &relative)?;
            ensure!(
                file.sha256 == state.input_sha256,
                "retained original audio failed verification"
            );
            File::open(destination)?.sync_all()?;
            sync_directory(&project.join(AUDIO_DIRECTORY))?;
            Ok(RetainedAudio {
                file,
                original_input: state.input.clone(),
                input_sha256: state.input_sha256.clone(),
                format: "original".into(),
                pcm: None,
                original_wav_sha256: None,
            })
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            // A previous interrupted preparation (or a user-preserved project
            // copy) can still hold the exact original MP3 after its source moved.
            if let Some(stem) = state
                .export_stem
                .as_deref()
                .or_else(|| state.input.file_stem().and_then(|name| name.to_str()))
            {
                let extension = state
                    .input
                    .extension()
                    .and_then(|name| name.to_str())
                    .unwrap_or("mp3");
                let filename = format!("{stem}.{extension}");
                let relative = PathBuf::from(AUDIO_DIRECTORY).join(&filename);
                no_symlinks(project, &relative)?;
                if project.join(&relative).exists() {
                    owned_directory(project, AUDIO_DIRECTORY)?;
                    let file = stored_file(project, &relative)?;
                    ensure!(
                        file.sha256 == state.input_sha256,
                        "retained original audio changed"
                    );
                    File::open(project.join(&relative))?.sync_all()?;
                    sync_directory(&project.join(AUDIO_DIRECTORY))?;
                    return Ok(RetainedAudio {
                        file,
                        original_input: state.input.clone(),
                        input_sha256: state.input_sha256.clone(),
                        format: "original".into(),
                        pcm: None,
                        original_wav_sha256: None,
                    });
                }
                let root_copy = project.join(&filename);
                if fs::symlink_metadata(&root_copy)
                    .is_ok_and(|metadata| metadata.is_file() && !metadata.file_type().is_symlink())
                    && core::hash_file(&root_copy)? == state.input_sha256
                {
                    owned_directory(project, AUDIO_DIRECTORY)?;
                    fs::hard_link(root_copy, project.join(&relative))?;
                    File::open(project.join(&relative))?.sync_all()?;
                    sync_directory(&project.join(AUDIO_DIRECTORY))?;
                    return Ok(RetainedAudio {
                        file: stored_file(project, &relative)?,
                        original_input: state.input.clone(),
                        input_sha256: state.input_sha256.clone(),
                        format: "original".into(),
                        pcm: None,
                        original_wav_sha256: None,
                    });
                }
            }
            let wav = project.join("audio.wav");
            no_symlinks(project, Path::new("audio.wav"))?;
            ensure!(
                wav.is_file(),
                "original audio and legacy audio.wav are both unavailable"
            );
            // The project's normalized WAV format is checked before ffmpeg is
            // allowed to encode it; an unsupported sample format is never cast.
            let pcm = wav_identity(&wav)?;
            let original_wav_sha256 = core::hash_file(&wav)?;
            owned_directory(project, AUDIO_DIRECTORY)?;
            let relative = PathBuf::from(AUDIO_DIRECTORY).join("audio.flac");
            let destination = project.join(&relative);
            if destination.exists() {
                no_symlinks(project, &relative)?;
                ensure!(
                    decoded_flac_identity(&destination)? == pcm,
                    "retained FLAC filename collision"
                );
            } else {
                let partial = project
                    .join(AUDIO_DIRECTORY)
                    .join(format!("audio.{}.partial.flac", nonce()));
                let status = Command::new("ffmpeg")
                    .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-n", "-i"])
                    .arg(&wav)
                    .args([
                        "-map",
                        "0:a:0",
                        "-map_metadata",
                        "-1",
                        "-c:a",
                        "flac",
                        "-sample_fmt",
                        "s16",
                        "-f",
                        "flac",
                    ])
                    .arg(&partial)
                    .stdin(Stdio::null())
                    .status()
                    .context("cannot encode legacy WAV as lossless FLAC")?;
                ensure!(status.success(), "legacy WAV FLAC encoding failed");
                ensure!(
                    decoded_flac_identity(&partial)? == pcm,
                    "FLAC did not preserve the original WAV PCM"
                );
                File::open(&partial)?.sync_all()?;
                fs::hard_link(&partial, &destination)
                    .context("retained FLAC filename collision")?;
                sync_directory(&project.join(AUDIO_DIRECTORY))?;
                fs::remove_file(partial)?;
            }
            Ok(RetainedAudio {
                file: stored_file(project, &relative)?,
                original_input: state.input.clone(),
                input_sha256: state.input_sha256.clone(),
                format: "flac".into(),
                pcm: Some(pcm),
                original_wav_sha256: Some(original_wav_sha256),
            })
        }
        Err(error) => Err(error).context("cannot inspect original project audio"),
    }
}

fn wav_identity(path: &Path) -> Result<PcmIdentity> {
    let mut reader = BufReader::new(File::open(path)?);
    let pcm = crate::audio::read_pcm(&mut reader)?;
    ensure!(pcm.data_bytes > 0, "legacy WAV has no PCM samples");
    reader.seek(SeekFrom::Start(pcm.data_start))?;
    let (sha256, bytes) = hash_reader(&mut reader.take(pcm.data_bytes))?;
    ensure!(bytes == pcm.data_bytes, "legacy WAV PCM is truncated");
    Ok(PcmIdentity {
        sample_rate: pcm.sample_rate,
        channels: pcm.channel_count,
        bits_per_sample: 16,
        bytes,
        sha256,
    })
}

fn decoded_flac_identity(path: &Path) -> Result<PcmIdentity> {
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,sample_rate,channels,bits_per_raw_sample",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .context("cannot inspect retained FLAC sample format")?;
    ensure!(
        probe.status.success(),
        "cannot read retained FLAC sample format"
    );
    let value: serde_json::Value = serde_json::from_slice(&probe.stdout)?;
    let streams = value["streams"]
        .as_array()
        .context("FLAC has no audio streams")?;
    ensure!(
        streams.len() == 1,
        "retained FLAC must contain one audio stream"
    );
    let stream = &streams[0];
    ensure!(
        stream["codec_name"] == "flac" && stream["bits_per_raw_sample"] == "16",
        "retained FLAC sample format is not lossless PCM16"
    );
    let sample_rate = stream["sample_rate"]
        .as_str()
        .context("missing FLAC sample rate")?
        .parse::<u32>()?;
    let channels = u16::try_from(
        stream["channels"]
            .as_u64()
            .context("missing FLAC channel count")?,
    )?;
    let mut child = Command::new("ffmpeg")
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args([
            "-map",
            "0:a:0",
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .context("cannot verify decoded FLAC PCM")?;
    let hashed = hash_reader(&mut child.stdout.take().context("FLAC decoder has no output")?);
    if hashed.is_err() {
        let _ = child.kill();
    }
    let status = child.wait()?;
    let (sha256, bytes) = hashed?;
    ensure!(status.success(), "FLAC PCM decoding failed");
    Ok(PcmIdentity {
        sample_rate,
        channels,
        bits_per_sample: 16,
        bytes,
        sha256,
    })
}

#[derive(Default)]
struct Inventory {
    archive: BTreeSet<PathBuf>,
    remove: BTreeSet<PathBuf>,
    directories: BTreeSet<PathBuf>,
}

#[derive(Clone, Copy)]
enum Disposition {
    Keep,
    ArchiveKeep,
    ArchiveRemove,
    Discard,
}

impl Inventory {
    fn scan(&mut self, project: &Path, state: &workflow::ProjectStatus) -> Result<()> {
        for entry in fs::read_dir(project)? {
            let entry = entry?;
            let relative = PathBuf::from(entry.file_name());
            let Some(name) = relative.to_str() else {
                continue;
            };
            if selected_root(name, state)
                || !matches!(classify(&relative, state), Disposition::Keep)
            {
                self.visit(project, &relative, state)?;
            }
        }
        Ok(())
    }

    fn visit(
        &mut self,
        project: &Path,
        relative: &Path,
        state: &workflow::ProjectStatus,
    ) -> Result<()> {
        no_symlinks(project, relative)?;
        let metadata = fs::symlink_metadata(project.join(relative))?;
        if metadata.is_dir() {
            for entry in fs::read_dir(project.join(relative))? {
                self.visit(project, &relative.join(entry?.file_name()), state)?;
            }
            if !matches!(relative.to_str(), Some(".execution" | ".quality"))
                && self.remove.iter().any(|path| path.starts_with(relative))
            {
                self.directories.insert(relative.to_path_buf());
            }
            return Ok(());
        }
        ensure!(
            metadata.is_file(),
            "working artifact is not a regular file: {}",
            relative.display()
        );
        let disposition = classify(relative, state);
        if matches!(
            disposition,
            Disposition::ArchiveKeep | Disposition::ArchiveRemove
        ) {
            self.archive.insert(relative.to_path_buf());
        }
        if matches!(
            disposition,
            Disposition::ArchiveRemove | Disposition::Discard
        ) {
            self.remove.insert(relative.to_path_buf());
        }
        Ok(())
    }
}

fn selected_root(name: &str, state: &workflow::ProjectStatus) -> bool {
    matches!(
        name,
        "clips" | "reviews" | "alignments" | "attempts" | ".execution" | ".quality" | "runtime"
    ) || state
        .stages
        .keys()
        .any(|step| step.strip_prefix("asr:") == Some(name))
        || state.asr_roles.iter().any(|role| role == name)
}

fn digits(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit())
}

fn attempt_component(value: &str) -> bool {
    value.strip_prefix('a').is_some_and(|rest| {
        rest.split_once('-').map_or_else(
            || digits(rest),
            |(number, timestamp)| digits(number) && digits(timestamp),
        )
    })
}

fn asr_file(name: &str) -> Disposition {
    if name == ".asr-version.json" {
        return Disposition::ArchiveRemove;
    }
    if let Some((index, suffix)) = name.split_once('.')
        && digits(index)
    {
        return match suffix {
            "json" | "partial.json" => Disposition::ArchiveRemove,
            "json.alignment.json" | "partial.json.alignment.json" => Disposition::Discard,
            _ => Disposition::Keep,
        };
    }
    if matches!(name, "stderr" | "stdout" | "worker.stderr")
        || (name.starts_with("worker-") && name.ends_with(".stderr"))
    {
        return Disposition::ArchiveRemove;
    }
    Disposition::Keep
}

fn review_file(name: &str) -> Disposition {
    if matches!(
        name,
        "scopes.json" | "turn-transport.json" | "conversation-transport.json"
    ) {
        return Disposition::ArchiveRemove;
    }
    let numeric = name.split_once('.').is_some_and(|(index, _)| digits(index));
    let versioned = ["turn-v1-", "conversation-v2-"].iter().any(|prefix| {
        name.strip_prefix(prefix)
            .and_then(|rest| rest.split_once('.'))
            .is_some_and(|(index, _)| digits(index))
    });
    if (numeric || versioned)
        && (name.ends_with(".json")
            || name.ends_with(".stdout")
            || name.ends_with(".stderr")
            || (name.contains(".response-") && name.ends_with(".txt")))
    {
        return Disposition::ArchiveRemove;
    }
    // Arbitrary raw/legacy paid replies are archived too, but files not known to
    // the worker naming convention remain in place rather than being unlinked.
    Disposition::ArchiveKeep
}

fn classify(relative: &Path, state: &workflow::ProjectStatus) -> Disposition {
    if let Ok(exports) = state.export_paths(Path::new(""))
        && (relative == exports.txt || relative == exports.json)
    {
        return Disposition::Keep;
    }
    let parts = relative
        .components()
        .map(|part| part.as_os_str().to_str())
        .collect::<Option<Vec<_>>>();
    let Some(parts) = parts else {
        return Disposition::Keep;
    };
    let Some(&first) = parts.first() else {
        return Disposition::Keep;
    };
    if parts.len() == 1 {
        return match first {
            "workflow.json" | "manifest.json" => Disposition::ArchiveKeep,
            "audio.wav" | "audio.partial.wav" | "alignment.json" | "utterances.json" => {
                Disposition::Discard
            }
            "chunks.json"
            | "processing-layout.json"
            | "review-flags.json"
            | "diarization.json"
            | "diarization.native.json"
            | "diarization.normalization.json"
            | "diarization.partial.json"
            | "diarization.partial.json.native.json"
            | "diarization.partial.json.normalization.json"
            | "diarization.stdout"
            | "diarization.stderr"
            | "audio.partial.ffmpeg.stderr"
            | "resource-events.jsonl"
            | "waiting-resources.json" => Disposition::ArchiveRemove,
            name if name.ends_with(".toml")
                || matches!(name, "config.json" | "settings.json" | "provenance.json") =>
            {
                Disposition::ArchiveKeep
            }
            _ => Disposition::Keep,
        };
    }
    match first {
        "reviews" if parts.len() == 2 => review_file(parts[1]),
        "reviews" => Disposition::ArchiveKeep,
        "clips" if parts.len() == 2 => {
            if parts[1].split_once('.').is_some_and(|(index, suffix)| {
                digits(index) && matches!(suffix, "wav" | "partial.wav")
            }) {
                Disposition::Discard
            } else {
                Disposition::Keep
            }
        }
        "alignments" if parts.len() == 2 => {
            let name = parts[1];
            let numbered = name.split_once('.').is_some_and(|(index, _)| digits(index));
            if matches!(name, "source-partitions.json" | "batch.request.json")
                || (numbered
                    && (name.ends_with(".alignment.json") || name.ends_with(".request.json")))
            {
                Disposition::Discard
            } else if (numbered && name.ends_with(".identity.json")) || name == "batch.stderr.log" {
                Disposition::ArchiveRemove
            } else {
                Disposition::Keep
            }
        }
        ".quality" => Disposition::ArchiveKeep,
        "runtime" if parts.len() == 2 && parts[1] == "processing-review-required.json" => {
            Disposition::ArchiveRemove
        }
        ".execution" => match parts.get(1).copied() {
            Some("state.json") if parts.len() == 2 => Disposition::ArchiveKeep,
            Some("events.jsonl") if parts.len() == 2 => Disposition::ArchiveKeep,
            Some("quality")
                if parts.len() == 4
                    && parts[2].len() == 64
                    && parts[2].bytes().all(|byte| byte.is_ascii_hexdigit())
                    && parts[3] == "report.json" =>
            {
                Disposition::ArchiveRemove
            }
            Some("retries") if parts.len() == 4 && attempt_component(parts[2]) => {
                asr_file(parts[3])
            }
            Some("artifacts")
                if parts.len() >= 4 && parts.len() <= 5 && attempt_component(parts[2]) =>
            {
                asr_file(parts.last().unwrap())
            }
            Some("check-inputs")
                if parts.len() == 6
                    && attempt_component(parts[2])
                    && parts[3].len() == 64
                    && state.asr_roles.iter().any(|role| role == parts[4]) =>
            {
                asr_file(parts[5])
            }
            _ => Disposition::Keep,
        },
        "attempts" if parts.len() >= 4 && digits(parts[2]) => {
            let stage = parts[1];
            let rest = parts[3..].join("/");
            let known_stage = matches!(
                stage,
                "audio"
                    | "chunks"
                    | "diarization"
                    | "review-flags"
                    | "alignment"
                    | "utterances"
                    | "review"
                    | "export"
            ) || state
                .stages
                .keys()
                .any(|step| step.replace(':', "-") == stage);
            if !known_stage {
                return Disposition::Keep;
            }
            if parts.len() == 4 && parts[3] == ".stage.json" {
                return Disposition::ArchiveRemove;
            }
            if stage.starts_with("asr-") && parts.len() == 4 {
                return asr_file(parts[3]);
            }
            if stage.starts_with("asr-")
                && parts.len() == 5
                && stage.strip_prefix("asr-") == Some(parts[3])
            {
                return asr_file(parts[4]);
            }
            if stage == "review" && parts.len() >= 5 && parts[3] == "reviews" {
                return if parts.len() == 5 {
                    review_file(parts[4])
                } else {
                    Disposition::ArchiveKeep
                };
            }
            if stage == "diarization" && parts.len() == 5 && parts[3] == "exports" {
                let stem = state.export_stem.as_deref().unwrap_or("transcript");
                if parts[4] == format!("{stem}.diarization.txt")
                    || parts[4] == format!("{stem}.diarization.json")
                {
                    return Disposition::Discard;
                }
            }
            if stage == "export" && parts.len() == 4 {
                let current = state
                    .export_stem
                    .as_ref()
                    .map(|stem| [format!("{stem}.txt"), format!("{stem}.json")]);
                if matches!(parts[3], "transcript.txt" | "transcript.json")
                    || current
                        .as_ref()
                        .is_some_and(|names| names.iter().any(|name| name == parts[3]))
                {
                    return Disposition::Discard;
                }
            }
            if matches!(
                stage,
                "audio" | "chunks" | "diarization" | "review-flags" | "alignment" | "utterances"
            ) {
                return classify(Path::new(&rest), state);
            }
            Disposition::Keep
        }
        role if parts.len() == 2
            && state.asr_roles.len() == 1
            && state.asr_roles[0] == role
            && state.alignment.is_none()
            && state.processing.as_ref().is_some_and(|plan| {
                matches!(
                    plan.processing,
                    crate::audio::ProcessingMode::WholeFile { .. }
                )
            })
            && parts[1] == "00000.json.alignment.json" =>
        {
            // This companion is a consumed export input, required for timed recovery.
            Disposition::ArchiveRemove
        }
        role if parts.len() == 2 && selected_root(role, state) => asr_file(parts[1]),
        _ => Disposition::Keep,
    }
}

fn build_diagnostics(project: &Path, members: &mut Vec<StoredFile>) -> Result<StoredFile> {
    let index = serde_json::to_vec_pretty(&serde_json::json!({
        "schema_version": 1,
        "members_sha256": members.iter().map(|file| (file.path.to_string_lossy().into_owned(), file.sha256.clone())).collect::<BTreeMap<_, _>>(),
    }))?;
    let partial = project
        .join(PACKAGES)
        .join(format!("diagnostics.{}.partial", nonce()));
    let file = new_file(&partial)?;
    let encoder = GzEncoder::new(file, Compression::default());
    let mut archive = tar::Builder::new(encoder);
    archive.follow_symlinks(false);
    for member in members.iter() {
        no_symlinks(project, &member.path)?;
        archive.append_path_with_name(project.join(&member.path), &member.path)?;
    }
    let mut header = tar::Header::new_gnu();
    header.set_size(index.len() as u64);
    header.set_mode(0o600);
    header.set_mtime(0);
    header.set_cksum();
    archive.append_data(&mut header, "index.json", index.as_slice())?;
    let encoder = archive.into_inner()?;
    let file = encoder.finish()?;
    file.sync_all()?;
    members.push(StoredFile {
        path: PathBuf::from("index.json"),
        bytes: index.len() as u64,
        sha256: digest(&index),
    });
    verify_diagnostics(&partial, members)?;
    let hash = core::hash_file(&partial)?;
    let receipt = project.join(PACKAGES).join("diagnostics.sha256");
    let receipt_partial = project
        .join(PACKAGES)
        .join(format!("receipt.{}.partial", nonce()));
    let mut receipt_file = new_file(&receipt_partial)?;
    receipt_file.write_all(hash.as_bytes())?;
    receipt_file.sync_all()?;
    // A previous failed preparation may leave only generated packages. The
    // ownership receipt binds those bytes; a user's colliding tar is refused.
    if project.join(DIAGNOSTICS).exists() {
        check_package_collision(project)?;
        fs::remove_file(project.join(DIAGNOSTICS))?;
        sync_directory(project)?;
    }
    fs::rename(receipt_partial, receipt)?;
    sync_directory(&project.join(PACKAGES))?;
    fs::hard_link(&partial, project.join(DIAGNOSTICS))?;
    sync_directory(project)?;
    fs::remove_file(partial)?;
    sync_directory(&project.join(PACKAGES))?;
    stored_file(project, Path::new(DIAGNOSTICS))
}

fn verify_diagnostics(path: &Path, members: &[StoredFile]) -> Result<()> {
    let expected = members
        .iter()
        .map(|member| (member.path.clone(), member))
        .collect::<BTreeMap<_, _>>();
    ensure!(
        expected.len() == members.len(),
        "duplicate diagnostic archive member"
    );
    let decoder = GzDecoder::new(BufReader::new(File::open(path)?));
    let mut archive = tar::Archive::new(decoder);
    let mut seen = BTreeSet::new();
    for entry in archive.entries()? {
        let mut entry = entry?;
        let relative = entry.path()?.into_owned();
        safe_relative(&relative)?;
        ensure!(
            entry.header().entry_type().is_file() && entry.link_name()?.is_none(),
            "diagnostic archive contains a link or non-file member"
        );
        ensure!(
            seen.insert(relative.clone()),
            "duplicate diagnostic archive path"
        );
        let member = expected
            .get(&relative)
            .context("unexpected diagnostic archive member")?;
        let (hash, bytes) = hash_reader(&mut entry)?;
        ensure!(
            hash == member.sha256 && bytes == member.bytes,
            "diagnostic member {} failed hash verification",
            relative.display()
        );
    }
    ensure!(
        seen.len() == expected.len(),
        "diagnostic archive is missing members"
    );
    // Consume the gzip trailer as well, so an archive with a damaged CRC cannot
    // be accepted merely because tar reached its end-of-archive blocks first.
    let mut decoder = archive.into_inner();
    std::io::copy(&mut decoder, &mut std::io::sink())?;
    Ok(())
}

fn check_package_collision(project: &Path) -> Result<()> {
    if !project.join(DIAGNOSTICS).exists() {
        no_symlinks(project, Path::new(DIAGNOSTICS))?;
        return Ok(());
    }
    no_symlinks(project, Path::new(DIAGNOSTICS))?;
    no_symlinks(project, Path::new(PACKAGES))?;
    no_symlinks(project, &PathBuf::from(PACKAGES).join(".owner"))?;
    no_symlinks(project, &PathBuf::from(PACKAGES).join("diagnostics.sha256"))?;
    let owner = fs::read(project.join(PACKAGES).join(".owner"))
        .context("diagnostics.tar.gz filename collision")?;
    ensure!(
        owner == OWNER,
        "diagnostic package directory belongs to another application"
    );
    let receipt = fs::read_to_string(project.join(PACKAGES).join("diagnostics.sha256"))
        .context("diagnostics.tar.gz filename collision")?;
    ensure!(
        core::hash_file(&project.join(DIAGNOSTICS))? == receipt,
        "diagnostics.tar.gz filename collision"
    );
    Ok(())
}

fn owned_directory(project: &Path, name: &str) -> Result<()> {
    let relative = Path::new(name);
    no_symlinks(project, relative)?;
    let path = project.join(name);
    match fs::create_dir(&path) {
        Ok(()) => {
            let mut owner = new_file(&path.join(".owner"))?;
            owner.write_all(OWNER)?;
            owner.sync_all()?;
            sync_directory(&path)?;
            sync_directory(project)?;
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            ensure!(
                path.is_dir(),
                "reserved archive directory filename collision"
            );
            no_symlinks(project, &relative.join(".owner"))?;
            ensure!(
                fs::read(path.join(".owner"))? == OWNER,
                "reserved archive directory belongs to another application"
            );
        }
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

fn safe_relative(path: &Path) -> Result<()> {
    ensure!(
        !path.as_os_str().is_empty()
            && path
                .components()
                .all(|part| matches!(part, Component::Normal(_))),
        "unsafe archive-relative path: {}",
        path.display()
    );
    Ok(())
}

fn no_symlinks(project: &Path, relative: &Path) -> Result<()> {
    safe_relative(relative)?;
    let mut path = project.to_path_buf();
    for component in relative.components() {
        path.push(component);
        match fs::symlink_metadata(&path) {
            Ok(metadata) => ensure!(
                !metadata.file_type().is_symlink(),
                "storage artifact must not be a symlink: {}",
                path.display()
            ),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => break,
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

fn reject_tree_symlinks(project: &Path, relative: &Path) -> Result<()> {
    no_symlinks(project, relative)?;
    let path = project.join(relative);
    if path.is_dir() {
        for entry in fs::read_dir(path)? {
            reject_tree_symlinks(project, &relative.join(entry?.file_name()))?;
        }
    }
    Ok(())
}

fn stored_file(project: &Path, relative: &Path) -> Result<StoredFile> {
    no_symlinks(project, relative)?;
    let metadata = fs::symlink_metadata(project.join(relative))?;
    ensure!(
        metadata.is_file(),
        "storage artifact must be a regular file: {}",
        relative.display()
    );
    Ok(StoredFile {
        path: relative.to_path_buf(),
        bytes: metadata.len(),
        sha256: core::hash_file(&project.join(relative))?,
    })
}

fn validate_file(project: &Path, expected: &StoredFile) -> Result<()> {
    let actual = stored_file(project, &expected.path)?;
    ensure!(
        actual.bytes == expected.bytes && actual.sha256 == expected.sha256,
        "retained or pending-deletion file changed: {}",
        expected.path.display()
    );
    Ok(())
}

fn hash_reader(reader: &mut impl Read) -> Result<(String, u64)> {
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 65536];
    let mut bytes = 0u64;
    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
        bytes += count as u64;
    }
    Ok((hex::encode(hash.finalize()), bytes))
}

fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn project_bytes(project: &Path) -> Result<u64> {
    let mut bytes = 0u64;
    let mut pending = vec![project.to_path_buf()];
    while let Some(path) = pending.pop() {
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let metadata = fs::symlink_metadata(entry.path())?;
            if metadata.is_dir() {
                pending.push(entry.path());
            } else {
                bytes = bytes.saturating_add(metadata.len());
            }
        }
    }
    Ok(bytes)
}

fn new_file(path: &Path) -> Result<File> {
    Ok(OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?)
}

fn sync_directory(path: &Path) -> Result<()> {
    Ok(File::open(path)?.sync_all()?)
}

fn generated_package_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    let parse = |prefix: &str, suffix: &str| {
        name.strip_prefix(prefix)
            .and_then(|rest| rest.strip_suffix(suffix))
            .is_some_and(digits)
    };
    match path.parent().and_then(|parent| parent.to_str()) {
        Some(PACKAGES) => {
            parse("execution.before.", ".json")
                || parse("diagnostics.", ".partial")
                || parse("marker.", ".partial")
                || parse("receipt.", ".partial")
        }
        Some(AUDIO_DIRECTORY) => parse("audio.", ".partial.flac") || parse("copy.", ".partial"),
        _ => false,
    }
}

fn nonce() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock predates epoch")
        .as_nanos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{MetadataExt, symlink};

    fn fixture(stem: &str) -> (tempfile::TempDir, PathBuf, workflow::ProjectStatus) {
        let root = tempfile::tempdir().unwrap();
        let project = root.path().join("project");
        fs::create_dir(&project).unwrap();
        let input = root.path().join(format!("{stem}.mp3"));
        fs::write(&input, b"original compressed audio bytes").unwrap();
        let mut state = workflow::ProjectStatus {
            schema_version: 2,
            input: input.clone(),
            input_sha256: core::hash_file(&input).unwrap(),
            export_stem: Some(stem.into()),
            asr_roles: vec!["primeline".into()],
            alignment: None,
            recording_language: None,
            processing: None,
            stages: workflow::steps_for_mode(&["primeline".into()], false, false)
                .into_iter()
                .map(|step| {
                    (
                        step.clone(),
                        workflow::Stage {
                            status: workflow::State::Ready,
                            attempts: 1,
                            fingerprint: step,
                            output_sha256: None,
                            warning: None,
                            detail: None,
                        },
                    )
                })
                .collect(),
        };
        for directory in ["clips", "primeline", "reviews"] {
            fs::create_dir(project.join(directory)).unwrap();
        }
        let wav = pcm_wav();
        fs::write(project.join("audio.wav"), &wav).unwrap();
        fs::write(project.join("clips/00000.wav"), &wav).unwrap();
        for (path, bytes) in [
            (
                "manifest.json",
                br#"{"schema_version":1,"fixture":true}"#.as_slice(),
            ),
            ("chunks.json", b"[]".as_slice()),
            ("diarization.json", b"[]".as_slice()),
            ("review-flags.json", b"[]".as_slice()),
            (
                "primeline/00000.json",
                br#"{"text":"raw ASR","language":"de","segments":[]}"#.as_slice(),
            ),
            (
                "reviews/00000.json",
                br#"{"segments":[{"index":0,"text":"paid review"}]}"#.as_slice(),
            ),
        ] {
            fs::write(project.join(path), bytes).unwrap();
        }
        let exports = state.export_paths(&project).unwrap();
        fs::create_dir_all(exports.json.parent().unwrap()).unwrap();
        fs::write(exports.json, b"{\"final\":true}\n").unwrap();
        fs::write(exports.txt, b"final paid review\n").unwrap();
        save_state(&project, &state);
        for step in workflow::steps_for_mode(&state.asr_roles, false, false) {
            state.stages.get_mut(&step).unwrap().output_sha256 = Some(
                workflow::completed_stage_artifact(&project, &step)
                    .unwrap()
                    .0,
            );
        }
        save_state(&project, &state);
        (root, project, state)
    }

    fn save_state(project: &Path, state: &workflow::ProjectStatus) {
        fs::write(
            project.join("workflow.json"),
            serde_json::to_vec(state).unwrap(),
        )
        .unwrap();
    }

    fn pcm_wav() -> Vec<u8> {
        let pcm = (0i16..64).flat_map(i16::to_le_bytes).collect::<Vec<_>>();
        let mut bytes = b"RIFF".to_vec();
        bytes.extend_from_slice(&(36 + pcm.len() as u32).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
        bytes.extend_from_slice(&16000u32.to_le_bytes());
        bytes.extend_from_slice(&32000u32.to_le_bytes());
        bytes.extend_from_slice(b"\x02\0\x10\0data");
        bytes.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&pcm);
        bytes
    }

    fn archive_members(project: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
        let mut archive = tar::Archive::new(GzDecoder::new(
            File::open(project.join(DIAGNOSTICS)).unwrap(),
        ));
        archive
            .entries()
            .unwrap()
            .map(|entry| {
                let mut entry = entry.unwrap();
                let path = entry.path().unwrap().into_owned();
                let mut bytes = Vec::new();
                entry.read_to_end(&mut bytes).unwrap();
                (path, bytes)
            })
            .collect()
    }

    #[test]
    fn incomplete_project_is_unchanged() {
        let (_root, project, mut state) = fixture("original");
        state.stages.get_mut("review").unwrap().status = workflow::State::PendingExternal;
        save_state(&project, &state);
        let before = fs::read(project.join("workflow.json")).unwrap();
        assert!(compact(&project).is_err());
        assert_eq!(fs::read(project.join("workflow.json")).unwrap(), before);
        assert!(project.join("audio.wav").exists());
        assert!(project.join("reviews/00000.json").exists());
        assert!(!project.join(MARKER).exists());
        assert!(!project.join(AUDIO_DIRECTORY).exists());
    }

    #[test]
    fn no_audio_refuses_before_deletion() {
        let (_root, project, mut state) = fixture("original");
        fs::remove_file(&state.input).unwrap();
        fs::remove_file(project.join("audio.wav")).unwrap();
        state.stages.get_mut("audio").unwrap().status = workflow::State::Skipped;
        save_state(&project, &state);
        assert!(compact(&project).is_err());
        assert!(project.join("primeline/00000.json").exists());
        assert!(project.join("clips/00000.wav").exists());
        assert!(!project.join(MARKER).exists());
    }

    #[test]
    fn exports_and_unknown_user_files_are_immutable() {
        let (_root, project, state) = fixture("original");
        let exports = state.export_paths(&project).unwrap();
        let txt = fs::read(&exports.txt).unwrap();
        let json = fs::read(&exports.json).unwrap();
        let users = [
            "renamed.txt",
            "original.mp3",
            "clips/notes.txt",
            "primeline/custom.json",
            "reviews/user-notes.txt",
        ];
        for path in users {
            fs::write(project.join(path), b"user-owned").unwrap();
        }
        state_hash_refresh(&project, "chunks");
        state_hash_refresh(&project, "asr:primeline");
        state_hash_refresh(&project, "review");
        let diarization = workflow::diarization_export_paths(&project).unwrap();
        fs::create_dir_all(diarization.txt.parent().unwrap()).unwrap();
        fs::write(&diarization.txt, b"standalone speaker report").unwrap();
        fs::write(&diarization.json, b"{\"speakers\":[]}").unwrap();
        compact(&project).unwrap();
        assert_eq!(fs::read(exports.txt).unwrap(), txt);
        assert_eq!(fs::read(exports.json).unwrap(), json);
        for path in users {
            assert_eq!(fs::read(project.join(path)).unwrap(), b"user-owned");
        }
        assert_eq!(
            fs::read(diarization.txt).unwrap(),
            b"standalone speaker report"
        );
        assert!(diarization.json.exists());
        let audio = project.join("retained-audio/original.mp3");
        assert_eq!(core::hash_file(&audio).unwrap(), state.input_sha256);
        assert_eq!(
            fs::metadata(audio).unwrap().ino(),
            fs::metadata(state.input).unwrap().ino()
        );
        assert!(!project.join("audio.wav").exists());
    }

    fn state_hash_refresh(project: &Path, step: &str) {
        let mut state: workflow::ProjectStatus =
            serde_json::from_slice(&fs::read(project.join("workflow.json")).unwrap()).unwrap();
        state.stages.get_mut(step).unwrap().output_sha256 =
            Some(workflow::completed_stage_artifact(project, step).unwrap().0);
        save_state(project, &state);
    }

    #[test]
    fn archive_keeps_exact_raw_paid_and_all_asr_versions() {
        let (_root, project, _state) = fixture("original");
        let paths = [
            "reviews/00000.partial.json",
            "reviews/paid-legacy.json",
            "attempts/review/1/reviews/00000.json",
            "attempts/asr-primeline/1/primeline/00000.json",
            ".execution/artifacts/a000001/primeline/00000.json",
            ".execution/retries/a000002/00000.json",
        ];
        for path in paths {
            fs::create_dir_all(project.join(path).parent().unwrap()).unwrap();
            fs::write(
                project.join(path),
                format!("unmodified paid/raw bytes at {path}\n"),
            )
            .unwrap();
        }
        let metadata = "primeline/00000.json.alignment.json";
        fs::write(
            project.join(metadata),
            serde_json::to_vec(&serde_json::json!({
                "source_text_sha256": digest(b"raw ASR"),
                "acoustic_array": [0, 1, 2, 3],
            }))
            .unwrap(),
        )
        .unwrap();
        state_hash_refresh(&project, "review");
        state_hash_refresh(&project, "asr:primeline");
        let expected = paths
            .into_iter()
            .chain(["primeline/00000.json", "reviews/00000.json"])
            .map(|path| (PathBuf::from(path), fs::read(project.join(path)).unwrap()))
            .collect::<BTreeMap<_, _>>();
        compact(&project).unwrap();
        let members = archive_members(&project);
        for (path, bytes) in expected {
            assert_eq!(members[&path], bytes);
        }
        assert!(!members.contains_key(Path::new(metadata)));
        let index: serde_json::Value =
            serde_json::from_slice(&members[Path::new("index.json")]).unwrap();
        for path in paths {
            assert_eq!(
                index["members_sha256"][path],
                digest(&members[Path::new(path)])
            );
        }
        assert!(members.contains_key(Path::new(".execution/state.json")));
        assert!(members.contains_key(Path::new(".execution/events.jsonl")));
        assert!(project.join(".execution/state.json").exists());
        assert!(project.join(".execution/events.jsonl").exists());
    }

    #[test]
    fn review_restoration_recovers_interrupted_removal_and_preserves_archive() {
        let (_root, project, state) = fixture("original");
        prepare_archive(&project, project_bytes(&project).unwrap()).unwrap();
        let marker_bytes = fs::read(project.join(MARKER)).unwrap();
        let diagnostics = fs::read(project.join(DIAGNOSTICS)).unwrap();
        let paid = fs::read(project.join("reviews/00000.json")).unwrap();
        let source = fs::read(project.join("primeline/00000.json")).unwrap();
        fs::remove_file(project.join("primeline/00000.json")).unwrap();
        restore_for_review(&project).unwrap();
        assert!(!is_compacted(&project).unwrap());
        assert_eq!(
            fs::read(project.join("primeline/00000.json")).unwrap(),
            source
        );
        assert_eq!(fs::read(project.join("reviews/00000.json")).unwrap(), paid);
        let snapshot = fs::read_dir(project.join(PACKAGES))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| {
                path.is_dir()
                    && path
                        .file_name()
                        .unwrap()
                        .to_string_lossy()
                        .starts_with("restored-")
            })
            .unwrap();
        assert_eq!(fs::read(snapshot.join(MARKER)).unwrap(), marker_bytes);
        assert_eq!(fs::read(snapshot.join(DIAGNOSTICS)).unwrap(), diagnostics);
        let exports = state.export_paths(&project).unwrap();
        assert_eq!(
            fs::read(snapshot.join(exports.json.strip_prefix(&project).unwrap())).unwrap(),
            fs::read(exports.json).unwrap()
        );
        // Simulate cutover succeeding while the old input binding is absent.
        fs::remove_file(&state.input).unwrap();
        let rebound = workflow::status(&project).unwrap();
        assert_eq!(rebound.input, project.join("retained-audio/original.mp3"));
        assert_eq!(rebound.input_sha256, state.input_sha256);
        restore_for_review(&project).unwrap();
        assert_eq!(fs::read(snapshot.join(MARKER)).unwrap(), marker_bytes);
    }

    #[test]
    fn review_restoration_refuses_colliding_paid_artifacts_before_cutover() {
        let (_root, project, _state) = fixture("original");
        prepare_archive(&project, project_bytes(&project).unwrap()).unwrap();
        let marker = fs::read(project.join(MARKER)).unwrap();
        let diagnostics = fs::read(project.join(DIAGNOSTICS)).unwrap();
        fs::write(
            project.join("reviews/00000.json"),
            b"user corrected paid response",
        )
        .unwrap();
        assert!(restore_for_review(&project).is_err());
        assert_eq!(fs::read(project.join(MARKER)).unwrap(), marker);
        assert_eq!(fs::read(project.join(DIAGNOSTICS)).unwrap(), diagnostics);
        assert_eq!(
            fs::read(project.join("reviews/00000.json")).unwrap(),
            b"user corrected paid response"
        );
        assert!(is_compacted(&project).unwrap());
    }

    #[test]
    fn postcommit_interrupted_removal_is_idempotent() {
        let (_root, project, _state) = fixture("original");
        let marker = prepare_archive(&project, project_bytes(&project).unwrap()).unwrap();
        assert!(project.join(MARKER).exists());
        assert!(project.join("audio.wav").exists());
        let first = marker.contents.remove_files.first().unwrap();
        fs::remove_file(project.join(&first.path)).unwrap();
        let report = compact(&project).unwrap();
        assert!(report.already_compacted);
        assert!(is_compacted(&project).unwrap());
        assert!(!project.join("audio.wav").exists());
        assert!(!project.join("reviews/00000.json").exists());
        let again = compact(&project).unwrap();
        assert!(again.already_compacted);
        assert_eq!(again.before_bytes, again.after_bytes);
    }

    #[test]
    fn tampered_retained_or_pending_files_prevent_all_removal() {
        let (_root, project, _state) = fixture("original");
        prepare_archive(&project, project_bytes(&project).unwrap()).unwrap();
        fs::write(project.join("reviews/00000.json"), b"changed after commit").unwrap();
        assert!(compact(&project).is_err());
        assert!(project.join("audio.wav").exists());
        assert!(project.join("clips/00000.wav").exists());
        fs::write(project.join("original.txt"), b"user edited final output").unwrap();
        assert!(is_compacted(&project).unwrap());
        assert!(compact(&project).is_err());
        assert!(project.join("audio.wav").exists());
    }

    #[test]
    fn name_collisions_are_safe_and_original_export_stems_work() {
        for stem in ["workflow", "storage-archive", "alignment", "diagnostics"] {
            let (_root, project, state) = fixture(stem);
            let exports = state.export_paths(&project).unwrap();
            let before = fs::read(&exports.json).unwrap();
            compact(&project).unwrap();
            assert_eq!(fs::read(exports.json).unwrap(), before);
            assert!(
                project
                    .join(AUDIO_DIRECTORY)
                    .join(format!("{stem}.mp3"))
                    .exists()
            );
        }
        let (_root, project, _state) = fixture("original");
        fs::write(project.join(DIAGNOSTICS), b"user archive").unwrap();
        assert!(compact(&project).is_err());
        assert_eq!(
            fs::read(project.join(DIAGNOSTICS)).unwrap(),
            b"user archive"
        );
        assert!(project.join("audio.wav").exists());
        let (_root, project, _state) = fixture("original");
        fs::create_dir(project.join(AUDIO_DIRECTORY)).unwrap();
        fs::write(
            project.join(AUDIO_DIRECTORY).join("original.mp3"),
            b"user audio",
        )
        .unwrap();
        assert!(compact(&project).is_err());
        assert_eq!(
            fs::read(project.join(AUDIO_DIRECTORY).join("original.mp3")).unwrap(),
            b"user audio"
        );
        assert!(project.join("audio.wav").exists());
    }

    #[test]
    fn original_missing_legacy_audio_is_lossless_flac() {
        let (_root, project, state) = fixture("original");
        let expected = wav_identity(&project.join("audio.wav")).unwrap();
        fs::remove_file(state.input).unwrap();
        compact(&project).unwrap();
        assert_eq!(
            decoded_flac_identity(&project.join("retained-audio/audio.flac")).unwrap(),
            expected
        );
        assert!(!project.join("audio.wav").exists());
        assert!(!project.join("retained-audio/original.mp3").exists());
    }

    #[test]
    fn original_mismatch_and_symlinks_are_refused() {
        let (_root, project, state) = fixture("original");
        fs::write(state.input, b"replaced source").unwrap();
        assert!(compact(&project).is_err());
        assert!(project.join("audio.wav").exists());
        let (_root, project, state) = fixture("original");
        symlink(&state.input, project.join("primeline/user-link")).unwrap();
        assert!(compact(&project).is_err());
        assert!(project.join("audio.wav").exists());
        assert!(!project.join(MARKER).exists());
    }

    #[test]
    fn queued_controls_and_pending_attempts_refuse_compaction() {
        let (_root, project, state) = fixture("original");
        execution::Handle::open(&project, &state).unwrap();
        execution::enqueue(
            &project,
            &execution::ControlRequest {
                version: 1,
                request_id: "queued-before-archive".into(),
                expected_revision: None,
                initiator: execution::Initiator::User,
                reason: "skip review".into(),
                evidence: Vec::new(),
                confirmed: true,
                action: execution::ControlAction::Skip {
                    step: "review".into(),
                },
            },
        )
        .unwrap();
        assert!(compact(&project).is_err());
        assert!(project.join("audio.wav").exists());
        assert!(!project.join(MARKER).exists());

        let (_root, project, state) = fixture("original");
        execution::Handle::open(&project, &state).unwrap();
        let path = project.join(".execution/state.json");
        let mut journal: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        let (_, attempt) = journal["snapshot"]["attempts"]
            .as_object_mut()
            .unwrap()
            .iter_mut()
            .next()
            .unwrap();
        attempt["status"] = serde_json::json!("not_started");
        fs::write(path, serde_json::to_vec(&journal).unwrap()).unwrap();
        assert!(compact(&project).is_err());
        assert!(project.join("reviews/00000.json").exists());
        assert!(!project.join(MARKER).exists());
    }

    #[test]
    fn workflow_lock_excludes_compaction_and_is_never_unlinked() {
        let (_root, project, _state) = fixture("original");
        let path = project.join(".workflow.lock");
        let lock = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .unwrap();
        lock.try_lock_exclusive().unwrap();
        let inode = lock.metadata().unwrap().ino();
        assert!(compact(&project).is_err());
        assert!(project.join("audio.wav").exists());
        FileExt::unlock(&lock).unwrap();
        compact(&project).unwrap();
        assert_eq!(fs::metadata(path).unwrap().ino(), inode);
    }

    #[test]
    fn marker_or_diagnostic_tampering_does_not_remove_working_data() {
        let (_root, project, _state) = fixture("original");
        prepare_archive(&project, project_bytes(&project).unwrap()).unwrap();
        fs::write(project.join(DIAGNOSTICS), b"tampered archive").unwrap();
        assert!(compact(&project).is_err());
        assert!(project.join("audio.wav").exists());
        let (_root, project, _state) = fixture("original");
        prepare_archive(&project, project_bytes(&project).unwrap()).unwrap();
        let mut marker: serde_json::Value =
            serde_json::from_slice(&fs::read(project.join(MARKER)).unwrap()).unwrap();
        marker["contents"]["audio"]["input_sha256"] = serde_json::json!("tampered");
        fs::write(project.join(MARKER), serde_json::to_vec(&marker).unwrap()).unwrap();
        assert!(is_compacted(&project).is_err());
        assert!(compact(&project).is_err());
        assert!(project.join("reviews/00000.json").exists());
    }

    #[test]
    fn precommit_failure_restores_the_original_execution_checkpoint() {
        let (_root, project, state) = fixture("original");
        execution::Handle::open(&project, &state).unwrap();
        let path = project.join(".execution/state.json");
        let mut journal: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        // Use the legacy inline-event form as the pre-commit checkpoint.
        let events = fs::read_to_string(project.join(".execution/events.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .collect::<Vec<_>>();
        journal["events"] = serde_json::Value::Array(events);
        journal.as_object_mut().unwrap().remove("journal");
        journal["events"][0]["payload"] =
            serde_json::json!({"stages": journal["snapshot"]["stages"].clone()});
        let before = serde_json::to_vec(&journal).unwrap();
        fs::write(&path, &before).unwrap();
        fs::remove_file(project.join("manifest.json")).unwrap();
        assert!(compact(&project).is_err());
        assert_eq!(fs::read(path).unwrap(), before);
        assert!(project.join("audio.wav").exists());
        assert!(project.join("reviews/00000.json").exists());
        assert!(!project.join(MARKER).exists());
    }
}
