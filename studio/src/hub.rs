use crate::model::{GIB, digest, parts};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    fs,
    io::{Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::Duration,
};

pub const SMALL: &str = "Qwen/Qwen2.5-0.5B-Instruct-GGUF";
#[derive(Clone, Debug)]
pub struct Download {
    pub repo: String,
    pub revision: String,
    pub files: Vec<(String, u64, String)>,
}
fn safe(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('.')
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_-.".contains(&c))
}
fn parse(input: &str) -> Result<(String, Option<String>, String)> {
    let text = input.trim().split('?').next().unwrap_or("");
    let text = text
        .strip_prefix("https://huggingface.co/")
        .or_else(|| text.strip_prefix("huggingface.co/"))
        .unwrap_or(text);
    let split = text.trim_end_matches('/').split('/').collect::<Vec<_>>();
    ensure!(
        split.len() >= 2 && split.iter().all(|s| safe(s)),
        "Enter owner/model or a Hugging Face GGUF link."
    );
    let (file, rev) = match split.as_slice() {
        [_, _] => (None, "main"),
        [_, _, "tree", r] => (None, *r),
        [_, _, "blob" | "resolve", r, f] if f.ends_with(".gguf") => (Some(f.to_string()), *r),
        _ => anyhow::bail!("Use a repository or a top-level GGUF link."),
    };
    Ok((format!("{}/{}", split[0], split[1]), file, rev.into()))
}
fn client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .https_only(true)
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(60))
        .build()?)
}
pub async fn resolve(input: &str) -> Result<Vec<Download>> {
    let (repo, file, rev) = parse(input)?;
    let meta = client()?
        .get(format!(
            "https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"
        ))
        .send()
        .await?
        .error_for_status()?;
    let data: Value = meta.json().await?;
    let sha = data["sha"].as_str().context("Missing revision")?;
    ensure!(
        sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit()),
        "Invalid repository revision"
    );
    let files = data["siblings"].as_array().context("Missing file list")?;
    let mut options = vec![];
    for row in files {
        let name = row["rfilename"].as_str().unwrap_or_default();
        if !safe(name)
            || !name.ends_with(".gguf")
            || name.starts_with("mmproj-")
            || file.as_ref().is_some_and(|s| s != name)
        {
            continue;
        }
        let paths = parts(Path::new(name))?;
        if file.is_none() && paths[0] != Path::new(name) {
            continue;
        }
        let mut group = vec![];
        for p in paths {
            let n = p.to_str().unwrap();
            let Some(entry) = files.iter().find(|e| e["rfilename"] == n) else {
                group.clear();
                break;
            };
            let hash = entry["lfs"]["sha256"].as_str().unwrap_or_default();
            let bytes = entry["size"].as_u64().unwrap_or(0);
            if hash.len() != 64
                || !hash.bytes().all(|b| b.is_ascii_hexdigit())
                || !(1..=1024 * GIB).contains(&bytes)
            {
                group.clear();
                break;
            }
            group.push((n.to_owned(), bytes, hash.to_owned()));
        }
        if !group.is_empty() {
            options.push(Download {
                repo: repo.clone(),
                revision: sha.to_owned(),
                files: group,
            });
        }
    }
    ensure!(
        !options.is_empty(),
        "No complete top-level GGUF files with published SHA-256 hashes."
    );
    options.sort_by_key(Download::bytes);
    Ok(options)
}
// A revision and content hash identify an interrupted download. Never expose
// partial bytes as a GGUF, even when the last chunk arrived before a crash.
fn partial_len(path: &Path, bytes: u64) -> Result<u64> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e.into()),
    };
    ensure!(
        meta.is_file() && meta.len() <= bytes,
        "Invalid partial download"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        ensure!(meta.nlink() == 1, "Linked partial download");
    }
    Ok(meta.len())
}

async fn download_part(
    request: reqwest::RequestBuilder,
    dest: &Path,
    bytes: u64,
    hash: &str,
    mut progress: impl FnMut(u64) -> Result<()>,
) -> Result<()> {
    let path = dest.with_file_name(format!(".{hash}.part"));
    let mut written = partial_len(&path, bytes)?;
    let mut opts = fs::OpenOptions::new();
    // Windows append-only handles cannot truncate when a mirror ignores Range.
    opts.create(true).read(true).write(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(&path)?;
    file.try_lock()
        .context("A download for this file is already running")?;
    ensure!(
        file.metadata()?.len() == written,
        "Download changed. Retry."
    );
    progress(written)?;
    if written < bytes {
        let request = if written > 0 {
            request.header(reqwest::header::RANGE, format!("bytes={written}-"))
        } else {
            request
        };
        let mut response = request.send().await?.error_for_status()?;
        match response.status() {
            reqwest::StatusCode::PARTIAL_CONTENT => {
                let range = format!("bytes {written}-{}/{bytes}", bytes - 1);
                ensure!(
                    response
                        .headers()
                        .get(reqwest::header::CONTENT_RANGE)
                        .is_some_and(|header| header == range.as_str()),
                    "Server returned a different file range. Download paused."
                );
            }
            reqwest::StatusCode::OK => {
                // Some mirrors ignore Range. A full response must replace the prefix.
                if written > 0 {
                    file.set_len(0)?;
                    written = 0;
                }
            }
            _ => anyhow::bail!("Expected a full or partial file response"),
        }
        file.seek(SeekFrom::Start(written))?;
        while let Some(block) = response.chunk().await? {
            written += block.len() as u64;
            ensure!(written <= bytes, "File exceeds manifest size");
            file.write_all(&block)?;
            progress(written)?;
        }
        file.sync_all()?;
    }
    ensure!(
        written == bytes,
        "Download interrupted. Choose it again to resume."
    );
    // A second handle cannot read through our Windows byte-range lock.
    if crate::model::digest_file(&mut file, |_| progress(written))? != hash {
        drop(file);
        fs::remove_file(path)?;
        anyhow::bail!("SHA-256 mismatch. Removed the incomplete copy. Retry to download again.");
    }
    // Same-directory link is atomic and refuses to replace an existing model.
    fs::hard_link(&path, dest)?;
    drop(file);
    fs::remove_file(path)?;
    Ok(())
}

impl Download {
    pub fn matches(&self, m: &crate::model::Model) -> bool {
        self.bytes() == m.bytes && self.files.iter().map(|entry| &entry.2).eq(&m.hashes)
    }
    pub fn bytes(&self) -> u64 {
        self.files.iter().map(|f| f.1).sum()
    }
    pub async fn fetch(
        &self,
        base: &Path,
        mut progress: impl FnMut(u64, u64) -> Result<()>,
    ) -> Result<PathBuf> {
        let dir = base.join("models").join(&self.revision);
        fs::create_dir_all(&dir)?;
        let mut needed = 0;
        for (name, bytes, hash) in &self.files {
            if !dir.join(name).try_exists()? {
                needed += bytes - partial_len(&dir.join(format!(".{hash}.part")), *bytes)?;
            }
        }
        let disks = sysinfo::Disks::new_with_refreshed_list();
        if let Some(d) = disks
            .iter()
            .filter(|d| dir.starts_with(d.mount_point()))
            .max_by_key(|d| d.mount_point().as_os_str().len())
        {
            ensure!(
                needed == 0 || needed + GIB < d.available_space(),
                "Not enough disk space with 1 GiB left free."
            );
        }
        let mut done = 0;
        let total = self.bytes();
        let client = client()?;
        for (name, bytes, hash) in &self.files {
            let dest = dir.join(name);
            if dest.try_exists()? {
                ensure!(
                    digest(&dest, |_| progress(done, total))? == *hash,
                    "An existing file has a different hash. It has been left intact."
                );
            } else {
                let request = client.get(format!(
                    "https://huggingface.co/{}/resolve/{}/{name}",
                    self.repo, self.revision
                ));
                download_part(request, &dest, *bytes, hash, |n| progress(done + n, total)).await?;
            }
            done += bytes;
            progress(done, total)?;
        }
        Ok(dir.join(&self.files[0].0))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn mirror(reply: &'static str) -> reqwest::RequestBuilder {
        use std::io::{BufRead, BufReader};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/file", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let lines = BufReader::new(&mut socket)
                .lines()
                .map(|line| line.unwrap().to_ascii_lowercase())
                .take_while(|line| !line.is_empty());
            // Drain the request headers before closing the socket. Unread
            // bytes can reset the connection before the client sees the body.
            assert_eq!(lines.filter(|line| line == "range: bytes=3-").count(), 1);
            socket.write_all(reply.as_bytes()).unwrap();
        });
        reqwest::Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(url)
    }
    #[tokio::test]
    async fn resumes_or_restarts_without_appending_a_full_response() {
        use sha2::{Digest, Sha256};
        let hash = format!("{:x}", Sha256::digest(b"abcdef"));
        for reply in [
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 3-5/6\r\nContent-Length: 3\r\n\r\ndef",
            "HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\nabcdef",
        ] {
            let dir = tempfile::tempdir().unwrap();
            let dest = dir.path().join("file.gguf");
            let part = dir.path().join(format!(".{hash}.part"));
            fs::write(&part, b"abc").unwrap();
            download_part(mirror(reply), &dest, 6, &hash, |_| Ok(()))
                .await
                .unwrap();
            assert_eq!(fs::read(&dest).unwrap(), b"abcdef");
            assert!(!part.exists());
        }
    }
    #[tokio::test]
    async fn complete_partial_is_verified_without_redownloading() {
        use sha2::{Digest, Sha256};
        let hash = format!("{:x}", Sha256::digest(b"complete"));
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("file.gguf");
        let part = dir.path().join(format!(".{hash}.part"));
        fs::write(&part, b"complete").unwrap();
        let request = reqwest::Client::new().get("http://127.0.0.1:0");
        download_part(request, &dest, 8, &hash, |_| Ok(())).await.unwrap();
        assert_eq!(fs::read(dest).unwrap(), b"complete");
        assert!(!part.exists());
    }
    #[tokio::test]
    async fn rejects_bad_ranges_and_bad_digests_before_publishing() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("file.gguf");
        let part = dir.path().join(".bad.part");
        fs::write(&part, b"abc").unwrap();
        let wrong_range = "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-2/6\r\nContent-Length: 3\r\n\r\ndef";
        let error = download_part(mirror(wrong_range), &dest, 6, "bad", |_| Ok(()))
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("different file range"),
            "{error:#}"
        );
        assert_eq!(fs::read(&part).unwrap(), b"abc");
        assert!(!dest.exists());
        // Give the independent bad-hash case its own lock. A concurrent
        // subprocess test can inherit the previous lock until exec.
        let part = dir.path().join(".wrong.part");
        fs::write(&part, b"abc").unwrap();
        let wrong_hash = "HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\nabcdef";
        let error = download_part(mirror(wrong_hash), &dest, 6, "wrong", |_| Ok(()))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("SHA-256 mismatch"), "{error:#}");
        assert!(!part.exists());
        assert!(!dest.exists());
    }
    #[test]
    fn validates_urls() {
        assert!(
            parse("https://huggingface.co/abc/d/resolve/main/model.gguf?download=true").is_ok()
        );
        for bad in [
            "../path",
            "file:///etc/hosts",
            "https://huggingface.co.evil/a/b",
            "a/b/resolve/../bad.gguf",
        ] {
            assert!(parse(bad).is_err());
        }
    }
}
