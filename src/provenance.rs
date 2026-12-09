//! Where a number came from: the runtime's commit, the model's hash, the clock.

use sha2::{Digest, Sha256};
use std::path::Path;
use std::process::Command;

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The sha256 of a (large) file, cached in `<cache_dir>/sha256-cache.json` keyed by file name,
/// size and mtime, so a 32 GB model is hashed once.
pub fn file_sha256(path: &Path, cache_dir: &Path) -> anyhow::Result<String> {
    let meta = std::fs::metadata(path)?;
    let mtime = meta.modified()?.duration_since(std::time::UNIX_EPOCH)?.as_secs();
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let key = format!("{name}:{}:{mtime}", meta.len());
    let cache_path = cache_dir.join("sha256-cache.json");
    let mut cache: serde_json::Map<String, serde_json::Value> =
        std::fs::read_to_string(&cache_path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    if let Some(h) = cache.get(&key).and_then(|v| v.as_str()) {
        return Ok(h.to_string());
    }
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    std::io::copy(&mut f, &mut h)?;
    let digest = hex(&h.finalize());
    cache.insert(key, digest.clone().into());
    std::fs::create_dir_all(cache_dir)?;
    std::fs::write(&cache_path, serde_json::to_string_pretty(&cache)?)?;
    Ok(digest)
}

/// A model's sha256: the file's own, or for a model directory (safetensors, compressed-tensors) the
/// sha256 of its manifest — one "relative/path  sha256" line per file, sorted by path — so two
/// directories match exactly when every file in them matches.
pub fn model_sha256(path: &Path, cache_dir: &Path) -> anyhow::Result<String> {
    if !path.is_dir() {
        return file_sha256(path, cache_dir);
    }
    let mut files = Vec::new();
    let mut stack = vec![path.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d)? {
            let p = e?.path();
            if p.is_dir() { stack.push(p) } else { files.push(p) }
        }
    }
    let mut lines: Vec<String> = files
        .iter()
        .map(|f| Ok(format!("{}  {}\n", f.strip_prefix(path)?.to_string_lossy(), file_sha256(f, cache_dir)?)))
        .collect::<anyhow::Result<_>>()?;
    if lines.is_empty() {
        anyhow::bail!("{} holds no files", path.display());
    }
    lines.sort();
    Ok(sha256_hex(lines.concat().as_bytes()))
}

/// The commit of the git checkout holding `path`, with "-dirty" when tracked files are modified.
/// "unknown" outside a checkout.
pub fn git_commit(path: &Path) -> String {
    let dir = if path.is_dir() { path } else { path.parent().unwrap_or(Path::new(".")) };
    let git = |args: &[&str]| {
        Command::new("git").arg("-C").arg(dir).args(args).output().ok().filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    match git(&["rev-parse", "--short=12", "HEAD"]) {
        Some(c) if !c.is_empty() => {
            let dirty = git(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
            if dirty { format!("{c}-dirty") } else { c }
        }
        _ => "unknown".into(),
    }
}

/// The runtime's commit: the checkout's when there is one, else the one its own --version names
/// ("version: 1.1.1-dev (build 1, commit aa16847)", as llama.cpp prints it), else "unknown".
/// A commit read from --version cannot say whether the build was dirty.
pub fn runtime_commit(from_git: String, version: &str) -> String {
    if from_git != "unknown" {
        return from_git;
    }
    let mut words = version.split(|c: char| c.is_whitespace() || c == ',' || c == '(' || c == ')').filter(|w| !w.is_empty());
    while let Some(w) = words.next() {
        if w == "commit" {
            if let Some(c) = words.next().filter(|c| c.len() >= 7 && c.chars().all(|ch| ch.is_ascii_hexdigit())) {
                return c.to_string();
            }
        }
    }
    from_git
}

pub fn version_of(bin: &Path) -> String {
    version_from(Command::new(bin).arg("--version"))
}

/// A build that keeps its shared libraries beside it (llama.cpp's build/bin), asked with them.
pub fn version_with_libs(bin: &Path) -> String {
    let dir = bin.parent().unwrap_or(Path::new("."));
    let mut ld = dir.display().to_string();
    if let Ok(old) = std::env::var("LD_LIBRARY_PATH") {
        if !old.is_empty() {
            ld = format!("{ld}:{old}");
        }
    }
    version_from(Command::new(bin).arg("--version").env("LD_LIBRARY_PATH", ld))
}

fn version_from(cmd: &mut Command) -> String {
    cmd.output().ok()
        .map(|o| {
            let s = if o.stdout.is_empty() { o.stderr } else { o.stdout };
            String::from_utf8_lossy(&s).lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim().to_string()
        })
        .unwrap_or_default()
}

/// Now, UTC, ISO-8601 to the second, without a date crate (civil-from-days, Howard Hinnant).
pub fn utc_now() -> String {
    let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let (days, rem) = (s.div_euclid(86400), s.rem_euclid(86400));
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// (year, month, day) of a count of days since 1970-01-01 (Howard Hinnant's civil_from_days).
pub fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_build_that_needs_its_own_libraries_is_asked_its_version_with_them() {
        // A stand-in binary that, like llama-server, answers only when its directory is on the library path.
        let dir = std::env::temp_dir().join(format!("bp-version-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bin = dir.join("llama-server");
        let script = format!("#!/bin/sh\ncase \":$LD_LIBRARY_PATH:\" in *:{}:*) echo 'version: 1 (build 1, commit aa16847)';; *) echo 'missing library' >&2; exit 127;; esac\n", dir.display());
        std::fs::write(&bin, script).unwrap();
        std::fs::set_permissions(&bin, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        assert_eq!(version_with_libs(&bin), "version: 1 (build 1, commit aa16847)");
        assert_eq!(version_of(&bin), "missing library", "the control: without them it cannot answer");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_build_outside_a_checkout_is_named_by_the_commit_its_version_prints() {
        let llama = "version: 1.1.1-dev (build 1, commit aa16847)";
        assert_eq!(runtime_commit("unknown".into(), llama), "aa16847");
        // A checkout wins over the version line: it can see a dirty tree.
        assert_eq!(runtime_commit("dc628a7a1b2c-dirty".into(), llama), "dc628a7a1b2c-dirty");
        // A version line without a commit leaves it unknown.
        assert_eq!(runtime_commit("unknown".into(), "lemur 0.1.0"), "unknown");
        assert_eq!(runtime_commit("unknown".into(), ""), "unknown");
    }

    #[test]
    fn a_model_directory_is_named_by_every_file_in_it() {
        let root = std::env::temp_dir().join(format!("bp-dirsha-{}", std::process::id()));
        let (m, cache) = (root.join("model"), root.join("cache"));
        std::fs::create_dir_all(m.join("sub")).unwrap();
        std::fs::write(m.join("config.json"), "{}").unwrap();
        std::fs::write(m.join("sub/w.safetensors"), "weights").unwrap();
        let first = model_sha256(&m, &cache).unwrap();
        // The manifest it hashes, written out by hand: the oracle is not the code under test.
        let manifest = format!("config.json  {}\nsub/w.safetensors  {}\n", sha256_hex(b"{}"), sha256_hex(b"weights"));
        assert_eq!(first, sha256_hex(manifest.as_bytes()));
        // A file renamed with the same bytes is a different model, and so is a changed byte.
        std::fs::rename(m.join("sub/w.safetensors"), m.join("sub/v.safetensors")).unwrap();
        assert_ne!(model_sha256(&m, &cache).unwrap(), first);
        std::fs::write(m.join("sub/v.safetensors"), "weightz").unwrap();
        std::fs::rename(m.join("sub/v.safetensors"), m.join("sub/w.safetensors")).unwrap();
        let _ = std::fs::remove_file(cache.join("sha256-cache.json"));
        assert_ne!(model_sha256(&m, &cache).unwrap(), first);
        // A file is still its own sha256.
        assert_eq!(model_sha256(&m.join("config.json"), &cache).unwrap(), sha256_hex(b"{}"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn sha256_of_abc() {
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn utc_now_is_iso_shaped() {
        let t = utc_now();
        assert_eq!(t.len(), 20);
        assert!(t.starts_with("20") && t.ends_with('Z') && &t[10..11] == "T");
    }

    #[test]
    fn civil_dates_of_known_days() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        // 2024-11-25 = LiveBench's zebra-scorer switch: 20052 days after the epoch.
        assert_eq!(civil_from_days(20052), (2024, 11, 25));
        assert_eq!(civil_from_days(-1), (1969, 12, 31));
    }
}
