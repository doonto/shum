use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};

use crate::config::Config;

const FILES: &[(&str, &str)] = &[
    (
        "adapters/alignment/__init__.py",
        include_str!("../adapters/alignment/__init__.py"),
    ),
    (
        "adapters/alignment/worker.py",
        include_str!("../adapters/alignment/worker.py"),
    ),
    (
        "adapters/alignment/core.py",
        include_str!("../adapters/alignment/core.py"),
    ),
    (
        "adapters/alignment/backends.py",
        include_str!("../adapters/alignment/backends.py"),
    ),
    (
        "adapters/alignment/README.md",
        include_str!("../adapters/alignment/README.md"),
    ),
    (
        "adapters/alignment/requirements-cpu.txt",
        include_str!("../adapters/alignment/requirements-cpu.txt"),
    ),
    (
        "adapters/diarization/nemotron_worker.py",
        include_str!("../adapters/diarization/nemotron_worker.py"),
    ),
    (
        "scripts/provision-nemotron.py",
        include_str!("../scripts/provision-nemotron.py"),
    ),
    ("README.md", include_str!("../README.md")),
    ("LICENSE", include_str!("../LICENSE")),
    ("NOTICE", include_str!("../NOTICE")),
    ("SECURITY.md", include_str!("../SECURITY.md")),
    ("AGENTS.md", include_str!("../AGENTS.md")),
    (
        "adapters/asr/main.py",
        include_str!("../adapters/asr/main.py"),
    ),
    (
        "scripts/shum_headless.py",
        include_str!("../scripts/shum_headless.py"),
    ),
    (
        "scripts/onboarding-smoke.sh",
        include_str!("../scripts/onboarding-smoke.sh"),
    ),
    ("docs/USAGE.ru.md", include_str!("../docs/USAGE.ru.md")),
    ("docs/API.md", include_str!("../docs/API.md")),
    (
        "docs/ARCHITECTURE.md",
        include_str!("../docs/ARCHITECTURE.md"),
    ),
    ("docs/BENCHMARKS.md", include_str!("../docs/BENCHMARKS.md")),
    ("docs/RESEARCH.md", include_str!("../docs/RESEARCH.md")),
    (
        "docs/document-writing.md",
        include_str!("../docs/document-writing.md"),
    ),
    (
        "adapters/asr/primeline_onnx_worker.py",
        include_str!("../adapters/asr/primeline_onnx_worker.py"),
    ),
    (
        "adapters/asr/primeline_local_features.py",
        include_str!("../adapters/asr/primeline_local_features.py"),
    ),
    (
        "adapters/asr/primeline_onnx_README.md",
        include_str!("../adapters/asr/primeline_onnx_README.md"),
    ),
    (
        "adapters/asr/primeline_onnx_requirements.txt",
        include_str!("../adapters/asr/primeline_onnx_requirements.txt"),
    ),
    (
        "adapters/asr/pyproject.toml",
        include_str!("../adapters/asr/pyproject.toml"),
    ),
    (
        "adapters/asr/uv.lock",
        include_str!("../adapters/asr/uv.lock"),
    ),
    (
        "adapters/asr/README.md",
        include_str!("../adapters/asr/README.md"),
    ),
    (
        "adapters/diarization/main.py",
        include_str!("../adapters/diarization/main.py"),
    ),
    (
        "adapters/diarization/requirements.txt",
        include_str!("../adapters/diarization/requirements.txt"),
    ),
    (
        "adapters/diarization/README.md",
        include_str!("../adapters/diarization/README.md"),
    ),
];

pub fn bundled_file(path: &str) -> Option<&'static str> {
    FILES
        .iter()
        .find(|(name, _)| *name == path)
        .map(|(_, contents)| *contents)
}

/// The alignment package modules whose bytes define the package identity.
pub const ALIGNMENT_MODULES: [&str; 4] = ["__init__.py", "worker.py", "core.py", "backends.py"];

pub const TEMPLATE: &str = include_str!("../shum.example.toml");

pub fn runtime_has_original_contents(destination: &Path) -> Result<bool> {
    if !destination.is_dir() || fs::symlink_metadata(destination)?.file_type().is_symlink() {
        return Ok(false);
    }
    let version = match fs::read_to_string(destination.join(".complete")) {
        Ok(version) => version,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error).context("cannot read runtime completion marker"),
    };
    let root = destination.canonicalize()?;
    let mut digest = Sha256::new();
    // Older bundles may lack files added in this release; their directory hash
    // still identifies the original contents, unlike comparison with today's files.
    for (name, _) in FILES {
        let path = destination.join(name);
        let contents = match fs::read(&path) {
            Ok(contents) => contents,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("cannot verify runtime {}", path.display()));
            }
        };
        if !path.canonicalize()?.starts_with(&root) {
            return Ok(false);
        }
        digest.update(name.as_bytes());
        digest.update(contents);
    }
    let expected = format!("{}-{}", version, &hex::encode(digest.finalize())[..12]);
    Ok(destination.file_name().and_then(|name| name.to_str()) == Some(expected.as_str()))
}

/// Name of the bundle this build publishes, for example `0.1.0-<12 hex>`.
fn build_bundle() -> Result<String> {
    let mut digest = Sha256::new();
    for (name, contents) in FILES {
        digest.update(name.as_bytes());
        digest.update(contents.as_bytes());
    }
    Ok(format!(
        "{}-{}",
        env!("CARGO_PKG_VERSION"),
        &hex::encode(digest.finalize())[..12]
    ))
}

pub fn runtime_dir(root: &Path) -> Result<PathBuf> {
    Ok(root.join("runtime").join(build_bundle()?))
}

/// Split a path inside a published bundle into the bundle name and the file
/// name relative to it. `None` when the path is not `runtime/<bundle>/...`.
fn runtime_member(path: &Path) -> Option<(&str, String)> {
    let mut components = path.components();
    while let Some(component) = components.next() {
        if component.as_os_str().to_str() != Some("runtime") {
            continue;
        }
        let bundle = components.next()?.as_os_str().to_str()?;
        let relative = components
            .map(|part| part.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        return (!relative.is_empty()).then_some((bundle, relative));
    }
    None
}

/// Bytes that define an adapter artifact for cache identity.
///
/// A regular file inside this build's published bundle is served from the bytes
/// compiled into the binary; every other regular file is read from disk.
pub fn artifact_bytes(path: &Path) -> Result<Vec<u8>> {
    let metadata = fs::symlink_metadata(path)?;
    ensure!(
        !metadata.file_type().is_symlink() && metadata.file_type().is_file(),
        "adapter artifact {} is not a regular file",
        path.display()
    );
    let on_disk = fs::read(path)?;
    let Some((bundle, relative)) = runtime_member(path) else {
        return Ok(on_disk);
    };
    if bundle != build_bundle()? {
        // An older or foreign bundle is a frozen record: its bytes are what saved
        // checkpoints captured, so they must not be compared with this build.
        return Ok(on_disk);
    }
    let compiled = bundled_file(&relative)
        .with_context(|| format!("runtime file is not compiled into this build: {relative}"))?
        .as_bytes();
    if compiled != on_disk.as_slice() {
        let root = path
            .ancestors()
            .find(|ancestor| ancestor.file_name().and_then(|name| name.to_str()) == Some("runtime"))
            .and_then(Path::parent)
            .unwrap_or(path);
        bail!(
            "runtime file {} differs from the bytes compiled into this build: installed sha256 {}, \
             compiled sha256 {}; repair the installation with \
             installation::repair_runtime({}, true)",
            path.display(),
            hex::encode(Sha256::digest(&on_disk)),
            hex::encode(Sha256::digest(compiled)),
            root.display()
        );
    }
    Ok(compiled.to_vec())
}

/// SHA-256 of [`artifact_bytes`].
pub fn artifact_sha256(path: &Path) -> Result<String> {
    Ok(hex::encode(Sha256::digest(artifact_bytes(path)?)))
}

/// Digest of the alignment package as compiled into this build.
///
/// Test-only helper: tests derive the expected identity from `FILES` instead of
/// pinning a value that only a rebuild can change.
#[cfg(test)]
pub(crate) fn embedded_alignment_digest() -> Result<String> {
    let mut code = std::collections::BTreeMap::new();
    for name in ALIGNMENT_MODULES {
        let bytes = bundled_file(&format!("adapters/alignment/{name}"))
            .with_context(|| format!("alignment module {name} is not compiled in"))?;
        code.insert(name, hex::encode(Sha256::digest(bytes.as_bytes())));
    }
    crate::workflow::alignment_package_digest(&code)
}

pub fn runtime_is_complete(destination: &Path) -> Result<bool> {
    if !destination.is_dir() {
        return Ok(false);
    }
    if fs::symlink_metadata(destination)?.file_type().is_symlink()
        || !destination.join(".complete").is_file()
    {
        return Ok(false);
    }
    let root = destination.canonicalize()?;
    for (name, contents) in FILES {
        let path = destination.join(name);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("cannot verify runtime {}", path.display()));
            }
        };
        if bytes != contents.as_bytes() || !path.canonicalize()?.starts_with(&root) {
            return Ok(false);
        }
    }
    Ok(true)
}

pub fn publish_runtime(root: &Path) -> Result<PathBuf> {
    let destination = runtime_dir(root)?;
    if destination.exists() {
        ensure!(
            runtime_is_complete(&destination)?,
            "incomplete runtime at {}; repair it manually before proceeding",
            destination.display()
        );
        return Ok(destination);
    }
    if root.join("runtime").exists() {
        ensure!(
            !fs::symlink_metadata(root.join("runtime"))?
                .file_type()
                .is_symlink(),
            "runtime parent must be a real directory, not a symlink"
        );
    }
    fs::create_dir_all(root.join("runtime"))?;
    let staging = destination.with_extension(format!("staging-{}", std::process::id()));
    fs::create_dir(&staging).with_context(|| format!("cannot stage {}", staging.display()))?;
    let result = (|| -> Result<()> {
        for (name, contents) in FILES {
            let path = staging.join(name);
            fs::create_dir_all(path.parent().context("runtime file without parent")?)?;
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)?;
            file.write_all(contents.as_bytes())?;
            file.sync_all()?;
        }
        fs::write(staging.join(".complete"), env!("CARGO_PKG_VERSION"))?;
        fs::rename(&staging, &destination)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    result?;
    Ok(destination)
}

pub fn repair_runtime(root: &Path, consent: bool) -> Result<PathBuf> {
    ensure!(consent, "runtime repair requires explicit consent");
    if root.join("runtime").exists() {
        ensure!(
            !fs::symlink_metadata(root.join("runtime"))?
                .file_type()
                .is_symlink(),
            "runtime parent must be a real directory, not a symlink"
        );
    }
    let destination = runtime_dir(root)?;
    if !destination.exists() || runtime_is_complete(&destination)? {
        return publish_runtime(root);
    }
    let backup = repair_backup_path(&destination);
    ensure!(
        !backup.exists(),
        "runtime backup already exists: {}",
        backup.display()
    );
    fs::rename(&destination, &backup)?;
    match publish_runtime(root) {
        Ok(runtime) => Ok(runtime),
        Err(error) => {
            if !destination.exists() {
                fs::rename(&backup, &destination).with_context(|| {
                    format!(
                        "runtime repair failed ({error:#}) and cannot restore {}",
                        destination.display()
                    )
                })?;
            }

            Err(error).context("runtime repair failed; previous resources were preserved")
        }
    }
}

pub fn repair_backup_path(destination: &Path) -> PathBuf {
    destination.with_extension(format!("damaged-{}", std::process::id()))
}

pub fn environment_name<'a>(role: &'a str, script: &Path) -> &'a str {
    match script.file_name().and_then(|name| name.to_str()) {
        Some("primeline_onnx_worker.py") => "primeline-onnx",
        _ => role,
    }
}

pub fn asr_environment_name<'a>(role: &'a str, script: &Path, engine: &'a str) -> &'a str {
    if script.ends_with("adapters/asr/main.py") && !matches!(role, "primeline" | "flix" | "qwen") {
        engine
    } else {
        environment_name(role, script)
    }
}

pub fn prepare_environments(root: &Path, runtime: &Path, config: &Config) -> Result<()> {
    let asr = runtime.join("adapters/asr");
    let environments = root.join("runtime/environments");
    fs::create_dir_all(&environments)?;
    for role in config.asr_roles() {
        let adapter = config.asr(&role);
        let engine = config.asr_engine(&role)?;
        let venv = environments.join(asr_environment_name(&role, &adapter.script, engine));
        if adapter.script != asr.join("main.py") || adapter.program != venv.join("bin/python") {
            eprintln!(
                "{role}: custom/experimental adapter environment is not changed; prepare {} using the bundled adapter instructions",
                adapter.program.display()
            );
            continue;
        }
        let marker = venv.join(".shum-runtime");
        if !venv.join("bin/python").exists() {
            run_uv(
                [
                    "venv",
                    "--python",
                    config.runtime.python.as_str(),
                    venv.to_str().context("non-UTF8 environment path")?,
                ],
                None,
            )?;
        }
        if fs::read_to_string(&marker).ok().as_deref()
            != Some(runtime.to_str().context("non-UTF8 runtime path")?)
        {
            run_uv(
                [
                    "sync", "--frozen", "--no-dev", "--extra", engine, "--active",
                ],
                Some((&asr, &venv)),
            )?;
            fs::write(marker, runtime.to_str().context("non-UTF8 runtime path")?)?;
        }
    }
    if config.diarization_engine()? == "nemotron" {
        if config.diarization.script == runtime.join("adapters/diarization/nemotron_worker.py") {
            eprintln!(
                "Nemotron uses stdlib Python and a separately provisioned native runtime; \
                 run scripts/provision-nemotron.py with the pinned model before inference. \
                 No native source or weights are downloaded by environment setup."
            );
        } else {
            eprintln!("diarization: custom Nemotron adapter is preserved unchanged");
        }
        return Ok(());
    }
    let venv = environments.join("diarization");
    if config.diarization.script != runtime.join("adapters/diarization/main.py")
        || config.diarization.program != venv.join("bin/python")
    {
        eprintln!(
            "diarization: custom/experimental adapter environment is not changed; prepare {} using the bundled adapter instructions",
            config.diarization.program.display()
        );
        return Ok(());
    }
    let marker = venv.join(".shum-runtime");
    if !venv.join("bin/python").exists() {
        run_uv(
            [
                "venv",
                "--python",
                config.runtime.python.as_str(),
                venv.to_str().context("non-UTF8 environment path")?,
            ],
            None,
        )?;
    }
    if fs::read_to_string(&marker).ok().as_deref()
        != Some(runtime.to_str().context("non-UTF8 runtime path")?)
    {
        run_uv(
            [
                "pip",
                "install",
                "--torch-backend",
                "cpu",
                "--python",
                venv.join("bin/python")
                    .to_str()
                    .context("non-UTF8 python path")?,
                "-r",
                runtime
                    .join("adapters/diarization/requirements.txt")
                    .to_str()
                    .context("non-UTF8 requirements path")?,
            ],
            None,
        )?;
        fs::write(marker, runtime.to_str().context("non-UTF8 runtime path")?)?;
    }
    Ok(())
}

fn run_uv<const N: usize>(args: [&str; N], context: Option<(&Path, &Path)>) -> Result<()> {
    let mut cmd = Command::new("uv");
    cmd.args(args);
    if let Some((dir, venv)) = context {
        cmd.current_dir(dir).env("VIRTUAL_ENV", venv);
    }
    let status = cmd
        .status()
        .context("uv is required to prepare Python environments")?;
    ensure!(status.success(), "uv failed with status {status}");
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// The alignment package digest over a filtered file list: only the modules
    /// named by `ALIGNMENT_MODULES` enter it.
    fn files_digest(files: &[(&str, &[u8])]) -> String {
        let mut modules = BTreeMap::new();
        for (name, contents) in files {
            if ALIGNMENT_MODULES.contains(name) {
                modules.insert(*name, hex::encode(Sha256::digest(contents)));
            }
        }
        crate::workflow::alignment_package_digest(&modules).unwrap()
    }

    pub(crate) fn old_runtime(root: &Path) -> PathBuf {
        let staging = root.join("runtime/old");
        fs::create_dir_all(&staging).unwrap();
        let mut digest = Sha256::new();
        for (name, contents) in FILES {
            // Simulate older adapter implementations and a file added later.
            if *name == "adapters/asr/primeline_onnx_README.md"
                || name.starts_with("adapters/alignment/")
            {
                continue;
            }
            let contents = if matches!(
                *name,
                "adapters/asr/main.py" | "adapters/diarization/main.py"
            ) {
                "# original adapter from an older release\n"
            } else {
                contents
            };
            let path = staging.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, contents).unwrap();
            digest.update(name.as_bytes());
            digest.update(contents.as_bytes());
        }
        fs::write(staging.join(".complete"), "0.0.1").unwrap();
        let destination = root
            .join("runtime")
            .join(format!("0.0.1-{}", &hex::encode(digest.finalize())[..12]));
        fs::rename(staging, &destination).unwrap();
        destination
    }

    #[test]
    fn old_runtime_identity_rejects_local_changes() {
        let temp = tempfile::tempdir().unwrap();
        let runtime = old_runtime(temp.path());
        assert!(!runtime.join("adapters/alignment").exists());
        assert!(runtime_has_original_contents(&runtime).unwrap());
        fs::write(runtime.join("adapters/asr/main.py"), "# custom\n").unwrap();
        assert!(!runtime_has_original_contents(&runtime).unwrap());
    }

    #[test]
    fn published_runtime_identity_equals_embedded_bytes() {
        let temp = tempfile::tempdir().unwrap();
        let runtime = publish_runtime(temp.path()).unwrap();
        for (name, _) in FILES
            .iter()
            .filter(|(name, _)| name.starts_with("adapters/"))
        {
            let expected = hex::encode(Sha256::digest(bundled_file(name).unwrap().as_bytes()));
            assert_eq!(
                artifact_sha256(&runtime.join(name)).unwrap(),
                expected,
                "{name}"
            );
        }
    }

    #[test]
    fn edited_current_bundle_is_rejected_loudly() {
        let temp = tempfile::tempdir().unwrap();
        let runtime = publish_runtime(temp.path()).unwrap();
        let path = runtime.join("adapters/alignment/core.py");
        let compiled = bundled_file("adapters/alignment/core.py").unwrap();
        let mut edited = fs::read(&path).unwrap();
        edited.push(b'\n');
        fs::write(&path, &edited).unwrap();
        let message = format!("{:#}", artifact_sha256(&path).unwrap_err());
        assert!(message.contains(&path.display().to_string()), "{message}");
        assert!(
            message.contains(&hex::encode(Sha256::digest(&edited))),
            "{message}"
        );
        assert!(
            message.contains(&hex::encode(Sha256::digest(compiled.as_bytes()))),
            "{message}"
        );
        assert!(message.contains("repair_runtime"), "{message}");
        assert!(
            message.contains(&temp.path().display().to_string()),
            "{message}"
        );
    }

    #[test]
    fn older_bundle_bytes_come_from_disk() {
        let temp = tempfile::tempdir().unwrap();
        let runtime = old_runtime(temp.path());
        let bundle = build_bundle().unwrap();
        assert_ne!(
            runtime.file_name().and_then(|name| name.to_str()),
            Some(bundle.as_str())
        );
        let asr = runtime.join("adapters/asr/main.py");
        assert_eq!(
            artifact_sha256(&asr).unwrap(),
            hex::encode(Sha256::digest(
                b"# original adapter from an older release\n"
            ))
        );
        for name in ALIGNMENT_MODULES {
            let path = runtime.join("adapters/alignment").join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            let contents = format!("# frozen {name}");
            fs::write(&path, &contents).unwrap();
            assert_eq!(
                artifact_sha256(&path).unwrap(),
                hex::encode(Sha256::digest(contents.as_bytes())),
                "{name}"
            );
        }
    }

    #[test]
    fn identity_digest_is_content_only() {
        let base: [(&str, &[u8]); 4] = [
            ("__init__.py", b""),
            ("worker.py", b"worker"),
            ("core.py", b"core"),
            ("backends.py", b"backends"),
        ];
        assert_eq!(files_digest(&base), files_digest(&base));
        let mut changed = base;
        changed[2] = ("core.py", b"corE");
        assert_ne!(files_digest(&base), files_digest(&changed));
        let mut unrelated = base.to_vec();
        unrelated.push(("README.md", b"readme"));
        assert_eq!(files_digest(&base), files_digest(&unrelated));
    }

    #[test]
    fn alignment_package_is_complete_and_reference_bound() {
        // One list names the identity-bearing modules; `FILES` must provide every
        // module it names and no other `adapters/alignment/*.py` module.
        for name in ALIGNMENT_MODULES {
            assert!(
                bundled_file(&format!("adapters/alignment/{name}")).is_some(),
                "missing alignment runtime module: {name}"
            );
        }
        let packaged = FILES
            .iter()
            .filter_map(|(name, _)| name.strip_prefix("adapters/alignment/"))
            .filter(|name| name.ends_with(".py"))
            .collect::<Vec<_>>();
        assert_eq!(packaged, ALIGNMENT_MODULES);
        assert!(bundled_file("adapters/alignment/requirements-cpu.txt").is_some());
        let temp = tempfile::tempdir().unwrap();
        let runtime = publish_runtime(temp.path()).unwrap();
        assert!(runtime_has_original_contents(&runtime).unwrap());
        fs::write(runtime.join("adapters/alignment/core.py"), "# modified\n").unwrap();
        assert!(!runtime_has_original_contents(&runtime).unwrap());
    }

    #[test]
    fn bundled_assets_do_not_embed_private_build_paths() {
        let checkout = std::env::current_dir().unwrap();
        let mut paths = vec![checkout];
        if let Some(home) = std::env::var_os("HOME") {
            let home = PathBuf::from(home);
            if home.is_absolute() && home != Path::new("/") {
                paths.push(home);
            }
        }
        for (name, contents) in FILES {
            for path in &paths {
                assert!(
                    !contents.contains(path.to_str().unwrap()),
                    "bundled asset {name} embeds private path {}",
                    path.display()
                );
            }
        }
    }

    #[test]
    fn bundle_publishes_atomically_and_reuses_existing_runtime() {
        let temp = tempfile::Builder::new()
            .prefix(".shum-test-")
            .tempdir_in(std::env::current_dir().unwrap())
            .unwrap();
        let first = publish_runtime(temp.path()).unwrap();
        assert!(first.join("adapters/asr/uv.lock").is_file());
        assert!(
            first
                .join("adapters/diarization/nemotron_worker.py")
                .is_file()
        );
        assert!(first.join("adapters/alignment/worker.py").is_file());
        assert!(
            first
                .join("adapters/asr/primeline_onnx_worker.py")
                .is_file()
        );
        assert!(first.join("adapters/asr/main.py").is_file());
        assert!(
            first
                .join("adapters/asr/primeline_onnx_worker.py")
                .is_file()
        );
        assert!(first.join("adapters/asr/README.md").is_file());
        assert!(first.join("scripts/shum_headless.py").is_file());
        assert_eq!(publish_runtime(temp.path()).unwrap(), first);
        fs::remove_file(first.join(".complete")).unwrap();
        assert!(publish_runtime(temp.path()).is_err());
    }

    #[test]
    fn damaged_runtime_repair_preserves_previous_resources() {
        let temp = tempfile::tempdir().unwrap();
        let runtime = publish_runtime(temp.path()).unwrap();
        fs::write(runtime.join("adapters/asr/main.py"), "damaged").unwrap();
        assert!(!runtime_is_complete(&runtime).unwrap());
        assert!(repair_runtime(temp.path(), false).is_err());
        assert_eq!(repair_runtime(temp.path(), true).unwrap(), runtime);
        assert!(runtime_is_complete(&runtime).unwrap());
        let backup = runtime.with_extension(format!("damaged-{}", std::process::id()));
        assert_eq!(
            fs::read_to_string(backup.join("adapters/asr/main.py")).unwrap(),
            "damaged"
        );
    }

    #[cfg(unix)]
    #[test]
    fn runtime_repair_rejects_a_symlinked_parent() {
        let temp = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(outside.path(), temp.path().join("runtime")).unwrap();
        assert!(publish_runtime(temp.path()).is_err());
        assert!(repair_runtime(temp.path(), true).is_err());
        assert!(fs::read_dir(outside.path()).unwrap().next().is_none());
    }

    #[test]
    fn experimental_engines_keep_separate_environment_profiles() {
        assert_eq!(
            environment_name("primeline", Path::new("primeline_onnx_worker.py")),
            "primeline-onnx"
        );
        assert_eq!(environment_name("flix", Path::new("main.py")), "flix");
        assert_eq!(
            asr_environment_name("meeting", Path::new("adapters/asr/main.py"), "whisper"),
            "whisper"
        );
        assert_eq!(
            asr_environment_name("flix", Path::new("adapters/asr/main.py"), "whisper"),
            "flix"
        );
    }
}
