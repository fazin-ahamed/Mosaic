use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    process::Command,
};

pub const GIB: u64 = 1 << 30;
pub fn size(n: u64) -> String {
    if n == 0 {
        "0 B".into()
    } else if n < GIB {
        format!("{:.1} MiB", n as f64 / 1048576.)
    } else {
        format!("{:.2} GiB", n as f64 / GIB as f64)
    }
}

#[derive(Clone, Default, Debug, Serialize, Deserialize, PartialEq)]
pub struct Model {
    pub name: String,
    pub path: PathBuf,
    pub bytes: u64,
    pub files: usize,
    pub arch: String,
    pub quant: String,
    pub limit: u32,
    pub kv_per_token: u64,
    pub hashes: Vec<String>,
    pub unified: bool,
}
#[derive(Clone, Default, Debug)]
pub struct Device {
    pub ram_limit_gib: u32,
    // Let the local DFlash2 worker use 8 GiB of GPU memory instead of 6.
    pub more_vram: bool,
    pub backend: crate::native::WindowsBackend,
    pub total: u64,
    pub free: u64,
    pub gpu: String,
    // Name reported by the packaged worker. Never used for admission.
    pub adapter: String,
    pub vram: u64,
    pub gpu_free: u64,
    pub driver: String,
    pub sm: String,
}
impl Device {
    pub fn with_limit(mut self, limit: u32) -> Self {
        self.ram_limit_gib = limit;
        self
    }
    pub fn with_more_vram(mut self, on: bool) -> Self {
        self.more_vram = on;
        self
    }
    pub fn ram_cap(&self) -> u64 {
        if !crate::native::ENABLED {
            return self.linux_ram_cap();
        }
        let available = self.free.saturating_sub(2 * GIB);
        match self.ram_limit_gib {
            0 => available,
            n => available.min(u64::from(n) * GIB),
        }
    }
    pub fn linux_ram_cap(&self) -> u64 {
        let limit = if self.ram_limit_gib == 0 {
            10
        } else {
            self.ram_limit_gib
        };
        self.free
            .saturating_sub(10 * GIB)
            .min(u64::from(limit) * GIB)
    }
    pub fn detect() -> Self {
        Self::detect_for(Default::default())
    }
    pub fn detect_for(request: crate::native::WindowsBackend) -> Self {
        let mut sys = sysinfo::System::new();
        sys.refresh_memory();
        let mut dev = Self {
            backend: request.resolve(),
            total: sys.total_memory(),
            free: sys.available_memory(),
            ..Default::default()
        };
        if crate::native::ENABLED {
            if dev.backend == crate::native::WindowsBackend::Cuda
                && !crate::native::cuda_available()
            {
                return dev;
            }
            dev.gpu = dev.backend.label().into();
            if dev.gpu != "CUDA" {
                dev.adapter = crate::native::adapter(dev.backend);
                return dev;
            }
        }
        let mut smi = Command::new("nvidia-smi");
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            smi.creation_flags(0x08000000);
        }
        if let Ok(out) = smi
            .args([
                "--query-gpu=name,memory.free,memory.total,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ])
            .output()
        {
            let line = String::from_utf8_lossy(&out.stdout);
            if let Some([name, free, total, driver, sm]) = line
                .lines()
                .next()
                .map(|l| l.split(',').map(str::trim).collect::<Vec<_>>())
                .as_deref()
            {
                dev.gpu = name.replace("NVIDIA GeForce ", "");
                dev.vram = total.parse::<u64>().unwrap_or_default() * 1048576;
                dev.gpu_free = free.parse::<u64>().unwrap_or_default() * 1048576;
                dev.driver = driver.to_string();
                dev.sm = sm.to_string();
            }
        }
        dev
    }
    pub fn budget(&self, gpu: bool) -> u64 {
        if crate::native::ENABLED {
            return if gpu && self.vram > 0 {
                self.gpu_free.saturating_sub(2 * GIB)
            } else {
                self.ram_cap()
            };
        }
        if gpu {
            self.gpu_free.saturating_sub(GIB * 3 / 2).min(6 * GIB)
        } else {
            self.ram_cap() * 4 / 5
        }
    }
}
impl Model {
    pub fn estimate(&self, ctx: u32) -> u64 {
        self.bytes
            .saturating_add(self.kv_per_token.saturating_mul(ctx as u64))
            .saturating_add(GIB * 3 / 4)
    }
    pub fn check(&self, dev: &Device, ctx: u32, gpu: bool) -> Result<()> {
        ensure!(
            ctx <= self.limit,
            "The model declares a {} token limit. Choose a shorter context.",
            self.limit
        );
        ensure!(
            !self.unified,
            "Select the Mosaic expert cache for these Unified files."
        );
        // Mirror the minimums in admit_local(profile="smoke"). The supervisor
        // rechecks both pools at launch even when the model runs on CPU.
        ensure!(
            dev.free >= 12 * GIB,
            "The launch guard needs 12 GiB of available RAM. Close other apps and try again."
        );
        ensure!(
            dev.gpu_free >= 15 * GIB / 2,
            "The Linux guard needs 7.5 GiB of free NVIDIA memory even in CPU mode. You can connect a local server instead."
        );
        ensure!(
            self.estimate(ctx) <= dev.budget(gpu),
            "The estimated working set exceeds this worker’s budget. Reduce context or use a smaller model."
        );
        Ok(())
    }
}

// Read only scalar metadata. Never allocate a model-sized tokenizer or tensor table.
struct Header(BufReader<File>, u64);
impl Header {
    fn num(&mut self, n: usize) -> Result<u64> {
        let mut b = [0; 8];
        self.0.read_exact(&mut b[..n])?;
        Ok(u64::from_le_bytes(b))
    }
    fn skip(&mut self, n: u64) -> Result<()> {
        let end = self
            .0
            .stream_position()?
            .checked_add(n)
            .context("Length overflow")?;
        ensure!(
            end <= self.1 && end <= 512 * 1024 * 1024,
            "Invalid or oversized GGUF metadata"
        );
        self.0.seek_relative(n as i64)?;
        Ok(())
    }
    fn string(&mut self, max: u64) -> Result<String> {
        let n = self.num(8)?;
        ensure!(n <= max, "Excessive string length in GGUF");
        let mut s = vec![0; n as usize];
        self.0.read_exact(&mut s)?;
        Ok(String::from_utf8(s)?)
    }
    fn width(t: u64) -> Result<usize> {
        Ok(match t {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            _ => bail!("Invalid GGUF type {t}"),
        })
    }
    fn parse(path: &Path) -> Result<(HashMap<String, String>, u64)> {
        let f = File::open(path)?;
        let len = f.metadata()?.len();
        let mut h = Self(BufReader::new(f), len);
        ensure!(
            h.num(4)? == 0x46554747 && matches!(h.num(4)?, 2 | 3),
            "Expected a GGUF v2 or v3 file"
        );
        let tensors = h.num(8)?;
        let pairs = h.num(8)?;
        ensure!(
            (1..=2_000_000).contains(&tensors) && pairs <= 100_000,
            "Missing tensors or invalid metadata count"
        );
        let mut values = HashMap::new();
        for _ in 0..pairs {
            let key = h.string(1024)?;
            let kind = h.num(4)?;
            let value = match kind {
                8 if matches!(key.as_str(), "general.architecture" | "general.name") => {
                    h.string(2048)?
                }
                8 => {
                    let n = h.num(8)?;
                    h.skip(n)?;
                    continue;
                }
                9 => {
                    let t = h.num(4)?;
                    let n = h.num(8)?;
                    ensure!(n <= 16_000_000, "Excessive GGUF array length");
                    if t == 8 {
                        for _ in 0..n {
                            let l = h.num(8)?;
                            h.skip(l)?;
                        }
                    } else {
                        h.skip(n * Self::width(t)? as u64)?
                    }
                    continue;
                }
                t => h.num(Self::width(t)?)?.to_string(),
            };
            values.insert(key, value);
        }
        let mut last = 0;
        for _ in 0..tensors {
            let n = h.num(8)?;
            ensure!(n <= 1024, "Invalid tensor name");
            h.skip(n)?;
            let dims = h.num(4)?;
            ensure!((1..=4).contains(&dims), "Invalid tensor shape");
            h.skip(dims * 8 + 4)?;
            last = last.max(h.num(8)?);
        }
        let align = values
            .get("general.alignment")
            .map_or(Ok(32), |s| s.parse::<u64>())?;
        ensure!(
            align.is_power_of_two() && align <= 65536,
            "Invalid tensor alignment"
        );
        let start = h.0.stream_position()?.next_multiple_of(align);
        ensure!(
            start.checked_add(last).is_some_and(|p| p < len),
            "Truncated tensor data"
        );
        h.0.seek(SeekFrom::Start(0))?;
        Ok((values, len))
    }
}

// Accept any part as input, but always load and hash in shard order.
pub fn parts(path: &Path) -> Result<Vec<PathBuf>> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .context("Invalid filename")?;
    let stem = name
        .strip_suffix(".gguf")
        .context("Choose a .gguf file or a folder containing one.")?;
    if let Some((left, total)) = stem.rsplit_once("-of-")
        && let Some((prefix, part)) = left.rsplit_once('-')
        && part.len() == 5
        && total.len() == 5
    {
        let count = total.parse::<usize>()?;
        ensure!(
            (1..=256).contains(&count) && (1..=count).contains(&part.parse::<usize>()?),
            "Invalid shard number"
        );
        return Ok((1..=count)
            .map(|i| path.with_file_name(format!("{prefix}-{i:05}-of-{count:05}.gguf")))
            .collect());
    }
    Ok(vec![path.into()])
}
pub fn digest(path: &Path, progress: impl FnMut(u64) -> Result<()>) -> Result<String> {
    digest_file(&mut File::open(path)?, progress)
}

pub fn digest_file(file: &mut File, mut progress: impl FnMut(u64) -> Result<()>) -> Result<String> {
    file.rewind()?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0; 1024 * 1024];
    let mut chunks = 0;
    let large = file.metadata()?.len() >= GIB;
    #[cfg(target_os = "linux")]
    let mut pressure = large.then(crate::mosaic::Pressure::read);
    loop {
        if chunks % 64 == 0 {
            // This runs before the worker supervisor starts. Pause the
            // next read burst when Linux is reclaiming desktop pages.
            #[cfg(target_os = "linux")]
            if let Some(prev) = &mut pressure {
                let start = std::time::Instant::now();
                loop {
                    let sample = crate::mosaic::Pressure::read();
                    let stalled = sample.stalled_since(*prev);
                    *prev = sample;
                    if !stalled {
                        break;
                    }
                    progress(0)?;
                    ensure!(
                        start.elapsed().as_secs() < 60,
                        "Memory pressure is still high. Retry verification when it settles."
                    );
                    std::thread::sleep(std::time::Duration::from_millis(500));
                }
            }
            // Pace large sequential reads before the hard thermal stop.
            if large && let Some(delay) = storage_pause() {
                // Some drives idle above the early threshold. Let each
                // chunk make progress while staying below the hard limit.
                progress(0)?;
                let start = std::time::Instant::now();
                while start.elapsed() < delay && pace_storage() && !too_hot() {
                    std::thread::sleep(std::time::Duration::from_millis(60));
                }
            }
            ensure!(
                !too_hot(),
                "Storage temperature limit reached. Let the disk cool before retrying."
            );
        }
        chunks += 1;
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        #[cfg(target_os = "linux")]
        if chunks % 32 == 0 || n < buf.len() {
            // Keep the verifier from filling the desktop page cache with both shards.
            let end = file.stream_position()?;
            let start = end.saturating_sub(32 << 20);
            let _ = rustix::fs::fadvise(
                &*file,
                start,
                std::num::NonZeroU64::new(end - start),
                rustix::fs::Advice::DontNeed,
            );
        }
        progress(n as u64)?;
    }
    Ok(format!("{:x}", hasher.finalize()))
}
// Never trust a saved library entry as verification. Within this process a
// verified large shard may be reused until its identity or change time differs.
#[cfg(target_os = "linux")]
fn shard_hash(path: &Path, mut progress: impl FnMut(u64) -> Result<()>) -> Result<String> {
    use std::{
        os::unix::fs::MetadataExt,
        sync::{LazyLock, Mutex},
    };
    type Stamp = (u64, u64, u64, i64, i64, i64, i64);
    static VERIFIED: LazyLock<Mutex<HashMap<Stamp, String>>> = LazyLock::new(Default::default);
    let stamp = || -> Result<Stamp> {
        let m = fs::metadata(path)?;
        Ok((
            m.dev(),
            m.ino(),
            m.len(),
            m.ctime(),
            m.ctime_nsec(),
            m.mtime(),
            m.mtime_nsec(),
        ))
    };
    let before = stamp()?;
    if before.2 < GIB {
        return digest(path, progress);
    }
    let cached = VERIFIED.lock().unwrap().get(&before).cloned();
    if let Some(hash) = cached {
        progress(before.2)?;
        return Ok(hash);
    }
    let hash = digest(path, progress)?;
    ensure!(
        before == stamp()?,
        "Model file changed during verification. Retry after the copy finishes."
    );
    VERIFIED.lock().unwrap().insert(before, hash.clone());
    Ok(hash)
}

#[cfg(not(target_os = "linux"))]
fn shard_hash(path: &Path, progress: impl FnMut(u64) -> Result<()>) -> Result<String> {
    digest(path, progress)
}

pub fn inspect_with_status(path: &Path, progress: impl Fn(&str) -> Result<()>) -> Result<Model> {
    let mut previous = 0;
    let mut last_percent = None;
    progress("Verifying")?;
    inspect(path, |n, total| {
        let percent = n * 100 / total;
        if previous == n {
            progress(&format!("Waiting to verify  {percent}%"))?;
            last_percent = None;
        } else if last_percent != Some(percent) {
            progress(&format!("Verifying  {percent}%"))?;
            last_percent = Some(percent);
        }
        previous = n;
        Ok(())
    })
}

pub fn inspect(path: &Path, mut progress: impl FnMut(u64, u64) -> Result<()>) -> Result<Model> {
    let mut path = path.to_owned();
    if path.is_dir() {
        let mut firsts = vec![];
        for f in fs::read_dir(&path)? {
            let file = f?.path();
            if file.extension().is_some_and(|e| e == "gguf")
                && !file
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("mmproj-")
            {
                firsts.push(parts(&file)?[0].clone());
            }
        }
        firsts.sort();
        firsts.dedup();
        ensure!(
            !firsts.is_empty(),
            "No GGUF weights here. Select a model file. MLX and safetensors need a different worker."
        );
        ensure!(
            firsts.len() == 1,
            "Found {} models. Choose one GGUF file to import.",
            firsts.len()
        );
        path = firsts.remove(0);
    }
    let paths = parts(&path)?;
    let mut headers = vec![];
    let mut bytes = 0;
    for p in &paths {
        ensure!(
            p.is_file(),
            "Missing {}. Put the original shards together, then retry.",
            p.file_name().unwrap().to_string_lossy()
        );
        let (h, n) = Header::parse(p).with_context(|| format!("Cannot inspect {}", p.display()))?;
        bytes += n;
        headers.push(h);
    }
    let h = &headers[0];
    let arch = h
        .get("general.architecture")
        .context("No GGUF architecture")?
        .clone();
    ensure!(
        arch != "clip",
        "This is a vision projector. Choose the language model instead."
    );
    for (i, meta) in headers.iter().enumerate() {
        if paths.len() > 1 || meta.contains_key("split.count") {
            ensure!(
                meta.get("split.count") == Some(&paths.len().to_string())
                    && meta.get("split.no") == Some(&i.to_string()),
                "Mismatch between shard names and GGUF split metadata."
            );
        }
        ensure!(
            meta.get("general.architecture").is_none_or(|a| a == &arch),
            "Mixed architectures in shard set"
        );
    }
    let number = |key: &str| {
        h.get(&format!("{arch}.{key}"))
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0)
    };
    let limit = number("context_length");
    ensure!(limit > 0, "No text context length declared");
    let width = number("embedding_length")
        .checked_div(number("attention.head_count"))
        .unwrap_or(0);
    let head = |kind: &str| match number(kind) {
        0 => width,
        x => x,
    };
    let kv = (head("attention.key_length") as u64 + head("attention.value_length") as u64)
        .saturating_mul(number("block_count") as u64)
        .saturating_mul(match number("attention.head_count_kv") {
            0 => number("attention.head_count"),
            v => v,
        } as u64)
        .saturating_mul(2);
    ensure!(
        kv > 0 && kv <= 64 * 1024 * 1024,
        "Cannot estimate this model’s attention layout."
    );
    let ft = h
        .get("general.file_type")
        .map(String::as_str)
        .unwrap_or("unknown");
    let quant = if paths[0].to_string_lossy().contains("MSC-Unified-") {
        "Unified"
    } else {
        match ft {
            "0" => "F32",
            "1" => "F16",
            "2" => "Q4_0",
            "3" => "Q4_1",
            "7" => "Q8_0",
            "8" => "Q5_0",
            "9" => "Q5_1",
            "10" => "Q2_K",
            "11" => "Q3_K_S",
            "12" => "Q3_K_M",
            "13" => "Q3_K_L",
            "14" => "Q4_K_S",
            "15" => "Q4_K_M",
            "16" => "Q5_K_S",
            "17" => "Q5_K_M",
            "18" => "Q6_K",
            "19" => "IQ2_XXS",
            "32" => "BF16",
            _ => ft,
        }
    }
    .to_string();
    let mut done = 0;
    let mut hashes = vec![];
    for p in &paths {
        hashes.push(shard_hash(p, |n| {
            done += n;
            progress(done, bytes)
        })?);
    }
    let unified = hashes
        == [
            "87cae82c67acc40c8445538827247fc6a501aba6b12b0e457d37af644eceb9e0",
            "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
        ];
    ensure!(
        !paths[0].to_string_lossy().contains("MSC-Unified-") || unified,
        "Unified SHA-256 check failed. Keep the originals and verify both shards."
    );
    let name = h
        .get("general.name")
        .cloned()
        .unwrap_or_else(|| paths[0].file_stem().unwrap().to_string_lossy().into_owned());
    Ok(Model {
        name,
        path: paths[0].clone(),
        bytes,
        files: paths.len(),
        arch,
        quant,
        limit,
        kv_per_token: kv,
        hashes,
        unified,
    })
}

pub fn too_hot() -> bool {
    storage_at_limit(70000, 85000)
}

// The same early threshold drives the warning, verification and GPU upload.
pub fn ready_to_load() -> bool {
    !pace_storage() || !storage_at_limit(64000, 82000)
}

// Increase the pause per read burst as thermal headroom shrinks. The
// supervisor and large-file verifier can both respond to a live opt-out.
pub fn storage_pause() -> Option<std::time::Duration> {
    if ready_to_load() {
        return None;
    }
    let ms = if storage_at_limit(68000, 84000) {
        5000
    } else if storage_at_limit(66000, 83000) {
        1250
    } else {
        180
    };
    Some(std::time::Duration::from_millis(ms))
}

// The UI and the guarded worker share this per-library preference. Never
// consult it for the hard thermal cutoff, including during verification.
static SKIP_EARLY: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
pub fn set_storage_home(home: &Path) {
    let _ = SKIP_EARLY.set(home.join("skip-early-cooling"));
}
pub fn pace_storage() -> bool {
    !SKIP_EARLY.get().is_some_and(|p| p.is_file())
}
pub fn toggle_storage_pacing() -> Result<()> {
    let marker = SKIP_EARLY.get().context("No local preferences directory")?;
    if pace_storage() {
        File::create_new(marker)?;
    } else {
        fs::remove_file(marker)?;
    }
    Ok(())
}

pub(crate) fn storage_at_limit(composite: u32, sensor: u32) -> bool {
    let Ok(hw) = fs::read_dir("/sys/class/hwmon") else {
        return false;
    };
    for entry in hw.flatten() {
        let dir = entry.path();
        if fs::read_to_string(dir.join("name"))
            .unwrap_or_default()
            .trim()
            != "nvme"
        {
            continue;
        }
        for i in 1..=8 {
            let label = fs::read_to_string(dir.join(format!("temp{i}_label"))).unwrap_or_default();
            let limit = match label.trim() {
                "Composite" => composite,
                "Sensor 1" => sensor,
                _ => continue,
            };
            if fs::read_to_string(dir.join(format!("temp{i}_input")))
                .unwrap_or_default()
                .trim()
                .parse::<u32>()
                .unwrap_or_default()
                >= limit
            {
                return true;
            }
        }
    }
    false
}

/// A lowercase identifier that is safe to show to other apps.
pub fn slug(source: &str) -> String {
    let mut id = String::new();
    for c in source.chars() {
        if c.is_ascii_alphanumeric() || c == '.' {
            id.push(c.to_ascii_lowercase());
        } else if !id.ends_with('-') {
            id.push('-');
        }
    }
    id.trim_matches('-').to_owned()
}
/// What the worker calls a model. Without it llama-server reports the full local path.
pub fn alias(path: &Path) -> String {
    slug(&path.file_stem().unwrap_or_default().to_string_lossy())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn identifies_order_and_missing_parts() {
        let paths = parts(Path::new("abc-00002-of-00002.gguf")).unwrap();
        assert_eq!(paths[0], Path::new("abc-00001-of-00002.gguf"));
        assert!(parts(Path::new("abc-00001-of-99999.gguf")).is_err());
        let root = tempfile::tempdir().unwrap();
        fs::write(root.path().join(&paths[1]), b"GGUF").unwrap();
        assert!(
            inspect(root.path(), |_, _| Ok(()))
                .unwrap_err()
                .to_string()
                .contains("Missing abc-00001")
        );
    }
    #[test]
    fn rejects_truncated_and_oversized_headers() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("bad.gguf");
        for bytes in [
            &b"GGUF"[..],
            &b"not a model"[..],
            &b"GGUF\x03\0\0\0\xff\xff\xff\xff\xff\xff\xff\xff\0\0\0\0\0\0\0\0"[..],
        ] {
            fs::write(&path, bytes).unwrap();
            assert!(Header::parse(&path).is_err());
        }
    }
    #[test]
    fn guard_minimums_apply_to_both_modes() {
        let m = Model {
            limit: 4096,
            ..Default::default()
        };
        for gpu in [false, true] {
            let mut dev = Device {
                free: 12 * GIB,
                gpu_free: 15 * GIB / 2,
                ..Default::default()
            };
            assert!(m.check(&dev, 4096, gpu).is_ok());
            dev.gpu_free -= 1;
            assert!(m.check(&dev, 4096, gpu).is_err());
            dev.gpu_free += 1;
            dev.free -= 1;
            assert!(m.check(&dev, 4096, gpu).is_err());
        }
    }
    #[test]
    fn ram_limit_keeps_system_headroom_and_does_not_change_installed_ram() {
        let d = Device {
            total: 32 * GIB,
            free: 14 * GIB,
            ..Device::default()
        };
        let capped = d.clone().with_limit(3);
        assert_eq!(capped.total, d.total);
        assert_eq!(capped.ram_cap(), 3 * GIB);
        if crate::native::ENABLED {
            assert_eq!(capped.budget(false), 3 * GIB);
            assert_eq!(d.with_limit(24).ram_cap(), 12 * GIB);
        } else {
            assert_eq!(capped.budget(false), 3 * GIB * 4 / 5);
            assert_eq!(d.with_limit(16).ram_cap(), 4 * GIB);
            let screen = Device {
                free: 13 * GIB + GIB / 2,
                ..Device::default()
            };
            assert_eq!(screen.budget(false), 28 * GIB / 10);
        }
    }
    #[test]
    fn admission_keeps_headroom() {
        let dev = Device {
            free: 15 * GIB,
            gpu_free: 10 * GIB,
            ..Device::default()
        };
        if crate::native::ENABLED {
            assert_eq!(dev.budget(false), 13 * GIB);
            assert_eq!(dev.budget(true), 13 * GIB);
            let discrete = Device {
                vram: 12 * GIB,
                ..dev
            };
            assert_eq!(discrete.budget(true), 8 * GIB);
            assert_eq!(Device::default().budget(true), 0);
            return;
        }
        assert_eq!(dev.budget(false), 4 * GIB);
        assert_eq!(dev.budget(true), 6 * GIB);
        let m = Model {
            bytes: 3 * GIB,
            limit: 16384,
            kv_per_token: 32768,
            ..Model::default()
        };
        assert!(m.check(&dev, 4096, false).is_ok());
        assert!(m.check(&dev, 16384, false).is_err());
        assert!(m.check(&dev, 32768, true).is_err());
    }
}
