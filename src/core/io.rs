use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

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

pub(crate) fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T> {
    serde_json::from_reader(
        File::open(path).with_context(|| format!("missing {}", path.display()))?,
    )
    .with_context(|| format!("invalid JSON in {}", path.display()))
}

pub(crate) fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let temp = path.with_extension("partial");
    write_json_with_temporary(path, &temp, value)
}

pub(crate) fn export_partial_path(path: &Path) -> Result<PathBuf> {
    let mut name = path
        .file_name()
        .context("export has no filename")?
        .to_os_string();
    name.push(".partial");
    Ok(path.with_file_name(name))
}

pub(crate) fn write_json_with_temporary<T: Serialize>(
    path: &Path,
    temp: &Path,
    value: &T,
) -> Result<()> {
    let mut file = File::create(temp)?;
    serde_json::to_writer_pretty(&mut file, value)?;
    file.sync_all()?;
    fs::rename(temp, path)?;
    Ok(())
}
