//! Updates use the published Studio binary for this platform. Only release
//! metadata is requested automatically. No project or model paths leave Studio.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const RELEASES: &str = "https://github.com/fazin-ahamed/Mosaic/releases";
const API: &str = "https://api.github.com/repos/fazin-ahamed/Mosaic/releases/latest";
pub const DAY: u64 = 86400;

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Preferences {
    pub disabled: bool,
    pub reminder: u64,
    pub checked: u64,
}
impl Preferences {
    pub fn due(&self, time: u64) -> bool {
        if self.disabled {
            return false;
        }
        // Ignore implausible future timestamps after a clock correction.
        if self.reminder != 0 && self.reminder <= time.saturating_add(DAY) {
            return time >= self.reminder;
        }
        time < self.checked || time.saturating_sub(self.checked) >= DAY
    }
}

#[derive(Default)]
pub struct Updates {
    pub phase: Phase,
    pub release: Option<Release>,
    pub visible: bool,
    pub transition: u64,
}
#[derive(Default)]
pub enum Phase {
    #[default]
    Idle,
    Checking,
    Current,
    Available,
    Downloading(u8),
    Ready(PathBuf),
    Installing,
    Installed,
    Failed(String),
}
impl Updates {
    pub fn busy(&self) -> bool {
        matches!(
            self.phase,
            Phase::Checking | Phase::Downloading(_) | Phase::Installing | Phase::Installed
        )
    }
    pub fn show(&mut self) {
        if !self.visible {
            self.transition += 1;
        }
        self.visible = true;
    }
}

#[derive(Deserialize)]
struct Metadata {
    tag_name: String,
    draft: bool,
    prerelease: bool,
    assets: Vec<Asset>,
}
#[derive(Deserialize)]
struct Asset {
    name: String,
    state: String,
    size: u64,
    digest: Option<String>,
    browser_download_url: String,
}
#[derive(Clone, Debug)]
pub struct Release {
    pub tag: String,
    pub name: String,
    pub size: u64,
    digest: String,
}
fn version(s: &str) -> Option<[u32; 3]> {
    let mut fields = s.split('.');
    let mut numbers = [0; 3];
    for n in &mut numbers {
        let field = fields.next()?;
        if !field.bytes().all(|b| b.is_ascii_digit()) || field.len() > 1 && field.starts_with('0') {
            return None;
        }
        *n = field.parse().ok()?;
    }
    fields.next().is_none().then_some(numbers)
}
fn suffix() -> Result<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => Ok("windows-x86_64-Setup.exe"),
        ("macos", "aarch64") => Ok("macos-arm64.dmg"),
        ("linux", "x86_64") => {
            if std::env::current_exe()?.starts_with("/opt/mosaic-studio") {
                if Path::new("/var/lib/dpkg/info/mosaic-studio.list").exists() {
                    return Ok("linux-x86_64.deb");
                }
                if Path::new("/usr/bin/rpm").exists() {
                    return Ok("linux-x86_64.rpm");
                }
            }
            Ok("linux-x86_64.AppImage")
        }
        _ => anyhow::bail!("No Studio installer for this platform."),
    }
}

fn select(meta: Metadata, current: &str, suffix: &str) -> Result<Option<Release>> {
    let tag = meta.tag_name;
    if meta.draft || meta.prerelease {
        return Ok(None);
    }
    let number = tag.strip_prefix('v').context("Invalid release tag")?;
    if version(number).context("Invalid release version")?
        <= version(current).context("Invalid local version")?
    {
        return Ok(None);
    }
    let name = format!("Mosaic-Studio-{number}-{suffix}");
    let file = meta
        .assets
        .into_iter()
        .find(|f| f.name == name)
        .context("The installer is not available yet.")?;
    ensure!(
        file.state == "uploaded"
            && (1..=2_147_483_648).contains(&file.size)
            && file.browser_download_url == format!("{RELEASES}/download/{tag}/{name}"),
        "Unexpected installer source."
    );
    let digest = file
        .digest
        .as_deref()
        .and_then(|d| d.strip_prefix("sha256:"))
        .context("No release checksum.")?;
    ensure!(
        digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
        "Invalid release checksum."
    );
    Ok(Some(Release {
        tag,
        name,
        size: file.size,
        digest: digest.to_ascii_lowercase(),
    }))
}

fn client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .user_agent(concat!("Mosaic-Studio/", env!("CARGO_PKG_VERSION")))
        .https_only(true)
        .connect_timeout(Duration::from_secs(10))
        .read_timeout(Duration::from_secs(45))
        .redirect(reqwest::redirect::Policy::custom(|step| {
            let host = step.url().host_str().unwrap_or_default();
            if step.previous().len() < 5
                && step.url().scheme() == "https"
                && (host == "github.com" || host.ends_with(".githubusercontent.com"))
            {
                step.follow()
            } else {
                step.stop()
            }
        }))
        .build()?)
}
pub async fn check() -> Result<Option<Release>> {
    let mut res = client()?
        .get(API)
        .timeout(Duration::from_secs(20))
        .send()
        .await?
        .error_for_status()?;
    let mut data = Vec::new();
    while let Some(chunk) = res.chunk().await? {
        ensure!(
            data.len() + chunk.len() <= 1024 * 1024,
            "Release metadata too large."
        );
        data.extend_from_slice(&chunk);
    }
    select(serde_json::from_slice(&data)?, VERSION, suffix()?)
}

fn finish(
    mut tmp: tempfile::NamedTempFile,
    dir: &Path,
    release: &Release,
    hash: Sha256,
) -> Result<PathBuf> {
    ensure!(
        tmp.as_file().metadata()?.len() == release.size
            && format!("{:x}", hash.finalize()) == release.digest,
        "The installer failed verification. The download was discarded."
    );
    tmp.flush()?;
    #[cfg(target_os = "linux")]
    if release.name.ends_with(".AppImage") {
        use std::os::unix::fs::PermissionsExt;
        tmp.as_file()
            .set_permissions(fs::Permissions::from_mode(0o700))?;
    }
    tmp.as_file().sync_all()?;
    let path = dir.join(&release.name);
    tmp.persist(&path)?;
    Ok(path)
}
pub async fn download(
    home: PathBuf,
    release: Release,
    progress: async_channel::Sender<u8>,
) -> Result<PathBuf> {
    let dir = home.join("updates");
    fs::create_dir_all(&dir)?;
    let mut file = tempfile::NamedTempFile::new_in(&dir)?;
    let mut res = client()?
        .get(format!(
            "{RELEASES}/download/{}/{}",
            release.tag, release.name
        ))
        .send()
        .await?
        .error_for_status()?;
    let mut hash = Sha256::new();
    let mut received = 0;
    let mut last = 0;
    while let Some(data) = res.chunk().await? {
        ensure!(!progress.is_closed(), "Download cancelled.");
        received += data.len() as u64;
        ensure!(received <= release.size, "Unexpected installer size.");
        hash.update(&data);
        file.write_all(&data)?;
        let pct = (received * 100 / release.size) as u8;
        if pct != last {
            let _ = progress.try_send(pct);
            last = pct;
        }
    }
    finish(file, &dir, &release, hash)
}

// Only an AppImage launched from its own mount can update in place.
// A development checkout and a package manager's files must stay intact.
pub fn running_image() -> Option<PathBuf> {
    #[cfg(target_os = "linux")]
    {
        let dir = PathBuf::from(std::env::var_os("APPDIR")?);
        let image = PathBuf::from(std::env::var_os("APPIMAGE")?);
        if !dir.is_absolute()
            || !image.is_absolute()
            || std::env::current_exe().ok()? != dir.join("opt/mosaic-studio/studio/mosaic-studio")
            || !image.symlink_metadata().ok()?.is_file()
            || image.extension()? != "AppImage"
        {
            return None;
        }
        use std::io::Read;
        let mut header = [0; 11];
        fs::File::open(&image).ok()?.read_exact(&mut header).ok()?;
        return (header.starts_with(b"\x7fELF") && &header[8..] == b"AI\x02").then_some(image);
    }
    #[cfg(not(target_os = "linux"))]
    None
}

// Recheck on user confirmation, even if the panel was left open for hours.
// For AppImages, verify the exact bytes staged beside the old executable.
pub fn prepare(path: &Path, release: &Release, target: Option<&Path>) -> Result<()> {
    use std::io::Read;
    ensure!(
        path.file_name().and_then(|v| v.to_str()) == Some(release.name.as_str())
            && path.symlink_metadata()?.is_file(),
        "Unexpected installer path."
    );
    let mut input = fs::File::open(path)?;
    ensure!(
        input.metadata()?.len() == release.size,
        "Installer size changed."
    );
    let mut staged = target
        .map(|t| -> Result<_> {
            Ok(tempfile::NamedTempFile::new_in(
                t.parent().context("Missing AppImage folder")?,
            )?)
        })
        .transpose()?;
    let mut buf = vec![0; 1024 * 1024];
    let mut hash = Sha256::new();
    loop {
        let n = input.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
        if let Some(file) = &mut staged {
            file.write_all(&buf[..n])?;
        }
    }
    ensure!(
        format!("{:x}", hash.finalize()) == release.digest,
        "Installer changed since download."
    );
    if let (Some(file), Some(dest)) = (staged, target) {
        let current = dest.symlink_metadata()?;
        ensure!(current.is_file(), "AppImage path changed.");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.as_file().set_permissions(fs::Permissions::from_mode(
                current.permissions().mode() & 0o777,
            ))?;
        }
        file.as_file().sync_all()?;
        file.persist(dest)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Metadata {
        Metadata {
            tag_name: "v0.10.0".into(),
            draft: false,
            prerelease: false,
            assets: vec![Asset {
                name: "Mosaic-Studio-0.10.0-test".into(),
                state: "uploaded".into(),
                size: 3,
                digest: Some(format!("sha256:{:x}", Sha256::digest(b"abc"))),
                browser_download_url: format!(
                    "{RELEASES}/download/v0.10.0/Mosaic-Studio-0.10.0-test"
                ),
            }],
        }
    }
    #[test]
    fn stable_only_and_exact_platform() {
        for bad in ["v1.2.3", "0.1", "1.2.3-rc", "../x", "0.01.2", "1.0.0.3"] {
            assert_eq!(version(bad), None)
        }
        assert!(select(fixture(), "0.9.9", "test").unwrap().is_some());
        for current in ["0.10.0", "1.0.0"] {
            assert!(select(fixture(), current, "test").unwrap().is_none())
        }
        let mut bad = fixture();
        bad.prerelease = true;
        assert!(select(bad, "0.1.2", "test").unwrap().is_none());
        assert!(select(fixture(), "0.1.2", "wrong").is_err());
        let mut bad = fixture();
        bad.assets[0].browser_download_url = "https://other.invalid/install".into();
        assert!(select(bad, "0.1.2", "test").is_err());
        let mut bad = fixture();
        bad.assets[0].digest = None;
        assert!(select(bad, "0.1.2", "test").is_err());
    }
    #[test]
    fn later_survives_restart() {
        let mut p = Preferences {
            reminder: DAY * 4,
            checked: DAY * 3 + 1,
            ..Default::default()
        };
        p = serde_json::from_slice(&serde_json::to_vec(&p).unwrap()).unwrap();
        assert!(!p.due(DAY * 4 - 1));
        assert!(p.due(DAY * 4));
        p.disabled = true;
        assert!(!p.due(DAY * 5));
    }
    #[test]
    fn confirm_rechecks_and_replaces_only_verified_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let r = select(fixture(), "0.1.2", "test").unwrap().unwrap();
        let download = dir.path().join(&r.name);
        let running = dir.path().join("Studio.AppImage");
        fs::write(&running, b"old").unwrap();
        fs::write(&download, b"bad").unwrap();
        assert!(prepare(&download, &r, Some(&running)).is_err());
        assert_eq!(fs::read(&running).unwrap(), b"old");
        fs::write(&download, b"abc").unwrap();
        prepare(&download, &r, Some(&running)).unwrap();
        assert_eq!(fs::read(&running).unwrap(), b"abc");
    }
    #[test]
    fn bad_download_leaves_previous_file() {
        let d = tempfile::tempdir().unwrap();
        let r = select(fixture(), "0.1.2", "test").unwrap().unwrap();
        for bytes in [b"abc".as_slice(), b"wrong", b"abd"] {
            let mut f = tempfile::NamedTempFile::new_in(d.path()).unwrap();
            f.write_all(bytes).unwrap();
            let result = finish(f, d.path(), &r, Sha256::new_with_prefix(bytes));
            assert_eq!(result.is_ok(), bytes == b"abc");
            assert_eq!(fs::read(d.path().join(&r.name)).unwrap(), b"abc");
        }
    }
}
