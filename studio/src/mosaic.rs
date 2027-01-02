//! Shared admission estimates for the serial cache and opt-in DFlash2 worker.
use crate::model::{self, Device, GIB};
use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};
#[cfg(target_os = "linux")]
use std::process::Command;

const MIB: u64 = 1 << 20;
// At 8K, 19 is the largest mirror that lets one more full expert layer
// stay on the device within the original 8 GiB budget.
pub const BALANCED: u64 = 19;
pub const SPEED: u64 = 83;
// Mean across the 40 nonuniform Ora layers. Outside the serial slot range.
pub const DFLASH: u64 = 148;
// Non-serial profile ID. The worker computes the per-layer slots at admission.
pub const PAGED: u64 = 149;
// Separate from the Linux research profiles. This code runs inside each
// platform's bundled Unified server and never loads the development overlay.
pub const BUNDLED: u64 = 150;
// Serial Unified with file-backed CPU experts and the smaller GPU profile.
pub const LOW_MEMORY: u64 = 151;
pub fn file_backed(slots: u64) -> bool {
    matches!(slots, BUNDLED | LOW_MEMORY)
}
pub const DRAFT_FILE: &str = "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf";
const DRAFT_SHA256: &str = "a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac";

pub fn draft_path() -> PathBuf {
    crate::studio_dir().join("runtime/dflash2").join(DRAFT_FILE)
}

pub fn draft_window(ctx: u32) -> bool {
    matches!(ctx, 8192 | 16384 | 32768 | 65536 | LONG)
}

pub fn draft_bytes(ctx: u32) -> u64 {
    // GGUF, temporary buffers and five layers of FP16 draft keys and values.
    512 * MIB + u64::from(ctx) * 5 * 2 * 256 * 2
}

pub fn verify_draft(path: &Path) -> Result<()> {
    ensure!(
        path.metadata().is_ok_and(|m| m.len() == 240_356_608)
            && model::digest(path, |_| Ok(()))? == DRAFT_SHA256,
        "DFlash2 is missing or damaged. Reinstall the full Studio package or choose Balanced."
    );
    Ok(())
}

// Only the proposer can change placement here. Leave unified-memory and
// unreported devices on their existing backend policy. Budget the entire
// draft on the host even though only the first two layers move.
pub fn draft_on_host(dev: &Device, host_budget: u64, base: u64, draft: u64) -> bool {
    dev.vram > 0
        && dev.gpu_free > 0
        && dev.gpu_free < 10 * GIB
        && host_budget >= base + draft + 512 * MIB
}

pub fn configure_draft(cmd: &mut std::process::Command, split: bool) {
    cmd.arg("--spec-draft-model").arg(draft_path()).args([
        "--spec-type",
        "draft-dflash2",
        "--spec-draft-n-max",
        "3",
        "--spec-draft-ngl",
        if split { "3" } else { "99" },
        "--temp",
        "0",
    ]);
}

pub fn draft_confirmed(log: &str) -> bool {
    log.contains("adding speculative implementation 'draft-dflash2'")
        && log.contains("DFlash target features via")
        && !log.contains("failed to initialize speculative decoding")
        && !log.contains("speculative decoding not supported")
}
const CACHE_MIN: u64 = 768 * MIB;
// The native table contains 8,880 MiB of expert weights. At 128K the
// full profile holds 3,503.44 MiB on the GPU, with the rest mapped.
const CACHE_MAX: u64 = 5377 * MIB;
const CACHE_OVERHEAD: u64 = 1360 * MIB;
pub fn speculative(slots: u64) -> bool {
    matches!(slots, DFLASH | PAGED | BUNDLED)
}
const DFLASH_BANK: u64 = 3_928_227_840;
pub const LONG: u32 = 131072;
// The local verifier is qualified at 8K and 128K. Sizes in between load its 128K window.
pub fn window(ctx: u32, slots: u64) -> u32 {
    if slots == PAGED && ctx > 8192 && draft_window(ctx) {
        LONG
    } else {
        ctx
    }
}
const BASE: u64 = 10991 + 7 * 206 - 990 - 285;
const MANIFEST: &str = include_str!("../msc.sha256");
const DIST_MANIFEST: &str = include_str!("../msc-dist.sha256");

// Serial MSC "edges" layout. The indexer stores two 128-wide key rows
// per position, even when selection only visits a subset of the cache.
pub struct ContextBytes {
    pub attention: u64,
    pub index: u64,
}

impl ContextBytes {
    pub fn for_window(ctx: u32) -> Self {
        let positions = u64::from(ctx);
        let q4 = 18;
        let q8 = 34;
        // K and V each have two 256-wide heads. Layers 3 and 39 use Q8.
        Self {
            attention: positions * (2 * 2 * 256 / 32) * (8 * q4 + 2 * q8),
            index: positions * 10 * (2 * 128 / 32) * q8,
        }
    }

    pub fn payload(&self) -> u64 {
        self.attention + self.index
    }
}

pub fn runtime() -> PathBuf {
    let root = crate::studio_dir().join("runtime");
    let dist = root.join("linux-sm86-dist");
    if dist.is_dir() {
        return dist;
    }
    root.join("linux-sm86-zup-v2")
}

#[derive(Clone, Copy, Debug)]
pub struct Ring {
    pub layers: u64,
    pub slots: u64,
    pub kv: u64,
    pub gpu_base: u64,
    pub host: u64,
}
impl Ring {
    // Minimize pinned layers under 8 GiB, except for the opt-in 24x83
    // speed profile from the serial study. Cap its mirror at longer contexts.
    pub fn new(ctx: u32, slots: u64) -> Self {
        let ctx = window(ctx, slots);
        let kv = ContextBytes::for_window(ctx).payload().div_ceil(MIB);
        if file_backed(slots) && draft_window(ctx) {
            // Keep cold experts file-backed and reserve draft and recurrent scratch
            // before choosing the number of layers to keep on the host.
            let reserve = if slots == BUNDLED {
                draft_bytes(ctx).div_ceil(MIB) + 448
            } else {
                320
            };
            let budget = if slots == LOW_MEMORY { 6144 } else { 8192 };
            let layers = (BASE + kv + reserve - budget).div_ceil(206);
            return Self {
                layers,
                slots,
                kv: kv * MIB,
                gpu_base: (BASE - 206 * layers + reserve) * MIB,
                host: 2304 * MIB,
            };
        }
        if slots == PAGED && matches!(ctx, 8192 | LONG) {
            return Self {
                layers: 40,
                slots,
                kv: kv * MIB,
                gpu_base: (7808 - kv) * MIB,
                host: CACHE_MIN + CACHE_OVERHEAD + 1,
            };
        }
        if slots == DFLASH && ctx == 8192 {
            return Self {
                layers: 40,
                slots,
                kv: kv * MIB,
                // Reserve the complete device envelope for target plus draft.
                gpu_base: 8 * GIB - kv * MIB,
                host: DFLASH_BANK + 1361 * MIB,
            };
        }
        let max_slots = 8192u64.saturating_sub(BASE - 24 * 206 + kv) * 256 / (24 * 206);
        // The populated 128K run qualified one placement, 22 × 19.
        let slots = if ctx == LONG {
            BALANCED
        } else {
            slots.clamp(16, SPEED).min(max_slots.max(16))
        };
        let device = |n: u64| BASE - 206 * n + (206 * n * slots).div_ceil(256);
        let layers = if slots > 64 {
            24
        } else {
            (1..=24).find(|&n| device(n) + kv <= 8192).unwrap_or(24)
        };
        // Count 128 MiB of the 272.81 MiB lazy embedding saving. The two
        // measured Balanced runs charged 885 and 1,022 MiB beyond the bank.
        let overhead = if slots <= BALANCED { 1152 } else { 1280 };
        Self {
            layers,
            slots,
            kv: kv * MIB,
            gpu_base: device(layers) * MIB,
            host: (206 * layers + overhead) * MIB,
        }
    }
    pub fn pinned(self) -> u64 {
        if file_backed(self.slots) {
            return 0;
        }
        if self.slots == PAGED {
            return CACHE_MIN;
        }
        if self.slots == DFLASH {
            return DFLASH_BANK;
        }
        206 * self.layers * MIB
    }
    pub fn confirmed(self, log: &str) -> bool {
        if self.slots == PAGED {
            return log.contains("Mosaic DFlash2 ready")
                && log.lines().any(|line| {
                    let Some((bytes, detail)) = line
                        .strip_prefix("mapped expert bytes: ")
                        .and_then(|r| r.split_once(", device: "))
                    else {
                        return false;
                    };
                    bytes.parse::<u64>().is_ok_and(|n| n > 0 && n <= CACHE_MAX)
                        && detail.contains(", spill: ")
                });
        }
        if self.slots == DFLASH {
            return log.contains(&format!("mapped expert bytes: {},", self.pinned()))
                && log.contains("Mosaic DFlash2 ready");
        }
        log.contains(&format!(
            "Mosaic staged registration {} bytes",
            self.pinned()
        )) && log.contains("MosaicMapped0 model buffer size")
            && log.contains("CPU_Mapped model buffer size")
            && log.contains("tensor token_embd.weight (size = 272 MiB) lazy read enabled")
            && log.contains(&format!(
                "Mosaic hot blk.{}.ffn_up_exps.weight {} slots",
                self.layers - 1,
                self.slots
            ))
    }
    pub fn gpu_budget(dev: &Device) -> u64 {
        dev.gpu_free.saturating_sub(1920 * MIB).min(8 * GIB)
    }
    pub fn compact(self, dev: &Device) -> bool {
        self.slots == LOW_MEMORY
            || self.slots == PAGED && (!dev.more_vram || dev.gpu_free < 19 * GIB / 2)
    }
    pub fn estimated_device(self, dev: &Device) -> u64 {
        if self.slots == PAGED && self.compact(dev) {
            5824 * MIB
        } else {
            self.gpu_base + self.kv
        }
    }
    pub fn host_budget(dev: &Device) -> u64 {
        dev.linux_ram_cap() * 4 / 5
    }
    pub fn estimated_host(self, dev: &Device) -> u64 {
        if self.slots == PAGED {
            let bank = if self.compact(dev) {
                3840 * MIB
            } else if self.kv == ContextBytes::for_window(LONG).payload() {
                CACHE_MAX
            } else {
                4128 * MIB
            };
            Self::host_budget(dev).clamp(self.host, bank + CACHE_OVERHEAD)
        } else {
            self.host
        }
    }
    pub fn min_host(self) -> u64 {
        10 * GIB + self.host * 5 / 4
    }
    pub fn min_gpu(self) -> u64 {
        if self.slots == LOW_MEMORY {
            return self.gpu_base + self.kv + 1920 * MIB;
        }
        if self.slots == PAGED {
            // 6 GiB supervisor profile, 320 MiB worker margin, 1920 MiB reserve.
            return (5824 + 1920) * MIB;
        }
        (self.gpu_base + self.kv + 1920 * MIB).max(19 * GIB / 2)
    }
    pub fn check(self, dev: &Device, ctx: u32) -> Result<()> {
        ensure!(
            matches!(ctx, 8192 | 16384 | 32768 | 65536 | LONG),
            "Choose 8K, 16K, 32K, 64K or 128K for Mosaic."
        );
        ensure!(
            cfg!(all(target_os = "linux", target_arch = "x86_64")) && dev.sm == "8.6",
            "This Mosaic build needs Linux and an NVIDIA sm_86 GPU such as the RTX 3060."
        );
        ensure!(
            dev.gpu_free >= self.min_gpu() && self.estimated_device(dev) <= Self::gpu_budget(dev),
            "Free some GPU memory and retry. Mosaic needs at least {:.1} GiB available for this setting.",
            self.min_gpu() as f64 / GIB as f64
        );
        ensure!(
            Self::host_budget(dev) >= self.host,
            "Free some system memory and retry. Mosaic needs {:.1} GiB available including desktop headroom.",
            self.min_host() as f64 / GIB as f64
        );
        Ok(())
    }
}

// A leading signal for startup and idle release. The external supervisor
// independently enforces its existing hard limits, including during inference.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pressure {
    pub available: u64,
    free: u64,
    full: f32,
    swap_pages: u64,
}
impl Pressure {
    pub fn read() -> Self {
        let value = |path, key: &str| {
            std::fs::read_to_string(path).ok().and_then(|s| {
                s.lines().find_map(|l| {
                    l.strip_prefix(key)?
                        .split_whitespace()
                        .next()?
                        .parse::<u64>()
                        .ok()
                })
            })
        };
        Self {
            available: value("/proc/meminfo", "MemAvailable:").unwrap_or_default() * 1024,
            free: value("/proc/meminfo", "MemFree:").unwrap_or_default() * 1024,
            full: std::fs::read_to_string("/proc/pressure/memory")
                .ok()
                .and_then(|s| {
                    s.lines().find_map(|l| {
                        l.strip_prefix("full avg10=")?
                            .split_whitespace()
                            .next()?
                            .parse()
                            .ok()
                    })
                })
                .unwrap_or_default(),
            swap_pages: value("/proc/vmstat", "pswpout ").unwrap_or_default(),
        }
    }
    pub fn slow_upload(self, ctx: u32) -> bool {
        ctx == LONG && self.free < 1536 * MIB
    }
    pub fn should_sleep(self, prev: Option<Self>, idle: std::time::Duration) -> bool {
        // Reloading takes a minute, so only the last GiB above the supervisor's
        // 8 GiB floor is worth a quick release. Ordinary pressure waits longer.
        match idle.as_secs() {
            900.. => true,
            60.. => self.busy(prev.unwrap_or(self)),
            5.. => self.available < 9 * GIB,
            _ => false,
        }
    }
    pub fn busy(self, prev: Self) -> bool {
        self.available < 11 * GIB || self.stalled_since(prev)
    }
    // Streaming a checksum needs only a small buffer. A small machine
    // can still verify files when the desktop is making steady progress.
    pub fn stalled_since(self, prev: Self) -> bool {
        self.full >= 0.5 || self.swap_pages.saturating_sub(prev.swap_pages) >= 2048
    }
}

// Package the local incremental build into one private directory. Resolve
// all of its dependencies by SONAME instead of preloading into the UI.
pub fn prepare_runtime() -> Result<()> {
    let dst = runtime();
    if dst.exists() {
        return verify(&dst);
    }
    let base = dirs::home_dir()
        .context("Missing home directory")?
        .join("Documents/Mosaic-Test/Qwen4-35B-A3B-RTX3060-MSC/build-msc/build/bin");
    let tuned =
        crate::studio_dir().join("../artifacts/goal_loop/run-20270101-zup/studioNative2/work");
    let parent = dst.parent().unwrap();
    std::fs::create_dir_all(parent)?;
    let bundle = tempfile::tempdir_in(parent)?;
    for (_, name) in MANIFEST.lines().filter_map(|line| line.split_once("  ")) {
        let source = match name {
            "libllama.so.1" | "libggml-cuda.so.1" => tuned.join(name),
            _ => base.join(name),
        };
        std::fs::copy(&source,bundle.path().join(name))
           .with_context(|| format!("Missing Mosaic CUDA runtime component {name}. Install the matching Studio runtime bundle."))?;
    }
    verify(bundle.path())?;
    std::fs::rename(bundle.path(), dst)?;
    Ok(())
}

fn verify(dir: &Path) -> Result<()> {
    let manifest = if dir.ends_with("linux-sm86-dist") {
        DIST_MANIFEST
    } else {
        MANIFEST
    };
    for line in manifest.lines() {
        let (hash, name) = line
            .split_once("  ")
            .expect("invalid embedded Mosaic manifest");
        ensure!(
            model::digest(&dir.join(name), |_| Ok(()))? == hash,
            "Mosaic runtime file {name} changed. Restore the original runtime."
        );
    }
    Ok(())
}

#[cfg(target_os = "linux")]
pub fn configure(cmd: &mut Command, ring: Ring, split_draft: bool) {
    // Keep inherited tuning flags from silently changing this profile.
    for (key, _) in std::env::vars_os() {
        if key.to_str().is_some_and(|k| {
            ["MOSAIC_", "MSC_", "GGML_", "QWEN4_", "LLAMA_ARG_"]
                .iter()
                .any(|p| k.starts_with(p))
        }) {
            cmd.env_remove(key);
        }
    }
    cmd.env_remove("LD_PRELOAD")
        .env("LD_LIBRARY_PATH", runtime())
        .env("CUDA_VISIBLE_DEVICES", "0")
        .env("GGML_NO_BACKTRACE", "1")
        .env("MOSAIC_PLE", "read")
        .env("MSC_DIRECT", "0")
        .env("MOSAIC_PLE_CACHE", "segmented8")
        .env("MOSAIC_PLE_AHEAD", "1")
        .env("MOSAIC_ROOT_TILE", "1")
        .env("MOSAIC_ROOT_KEEP", "1")
        .env("MOSAIC_ROOT_OVERLAP", "1")
        .env("MOSAIC_ROOT_BATCH_LOAD", "1")
        .env("MOSAIC_DENSE", "1")
        .env("MOSAIC_FUSED_PREP", "1")
        .env("MOSAIC_Q8_ROWS", "1")
        .env("MOSAIC_HC_PREP", "1")
        .env("MOSAIC_HC_POST", "1")
        .env("MOSAIC_SINGLE_ROWS", "1")
        .env("MOSAIC_POOL_RESERVE", "128")
        .env("MOSAIC_POOL_ROWS", "1")
        .env("MOSAIC_PACKED_POOL", "ring")
        .env("MOSAIC_DIRECT_INDEX", "1")
        .env("MOSAIC_KV", "edges");
    if file_backed(ring.slots) {
        if ring.slots == BUNDLED {
            configure_draft(cmd, split_draft);
        }
        cmd.args([
            "--alias",
            "Qwen4-35B-A3B",
            "-ngl",
            "99",
            "-fa",
            "on",
            "--jinja",
            "-b",
            "128",
            "-ub",
            "32",
            "--cache-ram",
            "0",
            "--ctx-checkpoints",
            "0",
            "--fit",
            "off",
            "--load-mode",
            "mmap",
            "--lazy-mode",
            "on",
            "--no-repack",
            "-ctk",
            "q4_0",
            "-ctv",
            "q4_0",
            "--no-warmup",
            "-ncmoe",
        ])
        .arg(ring.layers.to_string());
        return;
    }
    cmd.env("MOSAIC_MAPPED", ring.layers.to_string())
        .env("MOSAIC_MULTICAST", "4")
        .env("MOSAIC_HOT", ring.slots.to_string())
        .env("MOSAIC_ROLLING", "1")
        .env("MOSAIC_PRIORITY", "1")
        .env("MOSAIC_ROOT_CACHE", "1")
        .env("MOSAIC_PREFILL", "1")
        .args([
            "--alias",
            "Qwen4-35B-A3B",
            "-ngl",
            "99",
            "-fa",
            "on",
            "--jinja",
            "-ub",
            "128",
            "-b",
            "512",
            "-bs",
            "--cache-ram",
            "0",
            "--ctx-checkpoints",
            "0",
            "--fit",
            "off",
            "--load-mode",
            "none",
            "--lazy-mode",
            "on",
            "-ctk",
            "q4_0",
            "-ctv",
            "q4_0",
            "-ncmoe",
            "0",
            "--no-warmup",
        ]);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn idle_and_pressure_triggers_are_independent() {
        use std::time::Duration;
        let ok = Pressure {
            available: 12 * GIB,
            ..Pressure::default()
        };
        let sleep = |p: Pressure, secs| p.should_sleep(Some(ok), Duration::from_secs(secs));
        assert!(!Pressure::default().stalled_since(ok));
        assert!(Pressure { full: 0.5, ..ok }.stalled_since(ok));
        let swapped = Pressure {
            swap_pages: 2048,
            ..ok
        };
        assert!(swapped.stalled_since(ok));
        assert!(!swapped.stalled_since(swapped));
        assert!(!sleep(ok, 899));
        assert!(sleep(ok, 900));
        for (available, secs) in [(10 * GIB, 60), (8 * GIB, 5)] {
            let tight = Pressure { available, ..ok };
            assert!(sleep(tight, secs));
            assert!(!sleep(tight, secs - 1));
        }
        assert!(sleep(swapped, 60));
        assert!(!sleep(swapped, 59));
        assert!(sleep(Pressure { full: 0.5, ..ok }, 60));
        assert!(!sleep(Pressure { full: 0.8, ..ok }, 59));
    }

    #[test]
    fn serial_cache_matches_logged_buffers() {
        let cache = ContextBytes::for_window(8192);
        assert_eq!(cache.attention, 53 * MIB);
        assert_eq!(cache.index, 21 * MIB + MIB / 4);
        for k in [8, 16, 32, 64, 128, 256] {
            let ctx = k * 1024;
            let bytes = ContextBytes::for_window(ctx).payload();
            assert_eq!(bytes, 9504 * u64::from(ctx));
            assert_eq!(Ring::new(ctx, BALANCED).kv, bytes.div_ceil(MIB) * MIB);
        }
    }

    #[test]
    fn serial_cache_matches_ring_planner() {
        let r = Ring::new(8192, BALANCED);
        assert_eq!(
            (r.slots, r.kv / MIB, r.gpu_base / MIB, r.host / MIB),
            (19, 75, 8107, 4448)
        );
        assert_eq!(r.layers, 16);
        assert_eq!(Ring::new(8192, BALANCED + 1).layers, 17);
        let fast = Ring::new(8192, SPEED);
        assert_eq!(
            (fast.layers, fast.slots, fast.pinned() / MIB),
            (24, 83, 4944)
        );
        for ctx in [8192, 16384, 32768, 65536] {
            let speed = Ring::new(ctx, SPEED);
            assert!(speed.gpu_base + speed.kv <= 8 * GIB);
            assert_eq!(Ring::new(ctx, speed.slots).layers, speed.layers);
            for target in [16, BALANCED, 48, 64] {
                let r = Ring::new(ctx, target);
                assert!(r.gpu_base + r.kv <= 8 * GIB);
                assert_eq!(r.slots, target);
                assert!(r.layers <= 24);
                let fewer = 206 * (r.layers - 1);
                assert!(BASE - fewer + (fewer * target).div_ceil(256) + r.kv / MIB > 8192);
            }
        }
    }

    #[test]
    fn restored_window_uses_the_measured_cache_and_reserves_headroom() {
        for slots in [16, BALANCED, SPEED] {
            let r = Ring::new(LONG, slots);
            assert_eq!((r.layers, r.slots, r.kv / MIB), (22, 19, 1188));
            assert_eq!((r.gpu_base + r.kv) / MIB, 8151);
            assert_eq!(r.host / MIB, 5684);
            let mut dev = Device {
                sm: "8.6".into(),
                gpu_free: r.min_gpu(),
                free: r.min_host(),
                ..Device::default()
            };
            if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
                assert!(r.check(&dev, LONG).is_ok());
            }
            dev.free -= 1;
            assert!(r.check(&dev, LONG).is_err());
        }
        let tight = Pressure {
            free: GIB,
            ..Pressure::default()
        };
        assert!(tight.slow_upload(LONG));
        assert!(!tight.slow_upload(8192));
    }

    #[test]
    fn placement_requires_file_backed_input_embeddings() {
        let ring = Ring::new(8192, BALANCED);
        let log = "Mosaic staged registration 3456106496 bytes
MosaicMapped0 model buffer size = 3296.00 MiB
Mosaic hot blk.15.ffn_up_exps.weight 19 slots
CPU_Mapped model buffer size = 272.81 MiB";
        assert!(!ring.confirmed(log));
        let log = format!("{log}\ntensor token_embd.weight (size = 272 MiB) lazy read enabled");
        assert!(ring.confirmed(&log));
        assert!(!Ring::new(8192, SPEED).confirmed(&log));
    }

    #[test]
    fn bounded_cache_admission_covers_both_windows() {
        for ctx in [8192, LONG] {
            let ring = Ring::new(ctx, PAGED);
            assert_eq!(ring.slots, PAGED);
            assert!(ring.min_host() < 13 * GIB);
            assert_eq!(ring.min_gpu(), 7744 * MIB);
            let mut dev = Device {
                gpu_free: ring.min_gpu(),
                free: 14 * GIB,
                sm: "8.6".into(),
                ..Device::default()
            };
            assert!(ring.compact(&dev));
            assert_eq!(ring.estimated_device(&dev), 5824 * MIB);
            assert_eq!(
                ring.check(&dev, ctx).is_ok(),
                cfg!(all(target_os = "linux", target_arch = "x86_64"))
            );
            dev.gpu_free -= 1;
            assert!(ring.check(&dev, ctx).is_err());
            dev.gpu_free = 19 * GIB / 2;
            assert!(ring.compact(&dev));
            dev.more_vram = true;
            assert!(!ring.compact(&dev));
            assert_eq!(ring.estimated_device(&dev), 7808 * MIB);
            dev.free = 21 * GIB;
            assert_eq!(
                ring.estimated_host(&dev),
                CACHE_OVERHEAD + if ctx == LONG { CACHE_MAX } else { 4128 * MIB }
            );
            assert!(ring.confirmed("mapped expert bytes: 5637734400, device: 3673620480, spill: 0\nMosaic DFlash2 ready"));
            assert!(ring.confirmed("mapped expert bytes: 3346276352, device: 5092147200, spill: 34594816\nMosaic DFlash2 ready"));
            assert!(
                !ring.confirmed("mapped expert bytes: 3928227840, reuse: 0\nMosaic DFlash2 ready")
            );
            assert!(
                !ring.confirmed(
                    "mapped expert bytes: 3346276352, device: 5092147200, spill: 34594816"
                )
            );
        }
        for ctx in [16384, 32768, 65536] {
            assert_eq!(window(ctx, PAGED), LONG);
            assert_eq!(window(ctx, BUNDLED), ctx);
            assert_eq!(Ring::new(ctx, PAGED).kv, Ring::new(LONG, PAGED).kv);
        }
        assert_eq!(window(8192, PAGED), 8192);
        assert_eq!(window(4096, PAGED), 4096);
    }

    #[test]
    fn dflash_uses_an_independent_8k_budget() {
        let plan = Ring::new(8192, DFLASH);
        assert_eq!(plan.slots, DFLASH);
        assert_eq!(plan.gpu_base + plan.kv, 8 * GIB);
        assert!(plan.host > plan.pinned() + 1360 * MIB);
        assert_ne!(Ring::new(16384, DFLASH).slots, DFLASH);
        assert!(!plan.confirmed("mapped expert bytes: 3928227840, reuse: 0"));
        assert!(plan.confirmed("mapped expert bytes: 3928227840, reuse: 0\nMosaic DFlash2 ready"));
    }

    #[test]
    fn sm86_and_budget_are_mandatory() {
        let mut dev = Device {
            sm: "8.6".into(),
            gpu_free: 10 * GIB,
            free: 17 * GIB,
            ..Device::default()
        };
        let ring = Ring::new(8192, BALANCED);
        if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            assert!(ring.check(&dev, 8192).is_ok());
        }
        assert!(ring.check(&dev, 4096).is_err());
        dev.sm = "8.9".into();
        assert!(ring.check(&dev, 8192).is_err());
        dev.sm = "8.6".into();
        dev.gpu_free = 9 * GIB;
        assert!(ring.check(&dev, 8192).is_err());
        dev.gpu_free = 10 * GIB;
        dev.free = 15 * GIB;
        assert!(ring.check(&dev, 8192).is_err());
    }

    #[test]
    fn only_offload_the_draft_when_host_and_device_budgets_allow() {
        let mut dev = Device {
            vram: 12 * GIB,
            gpu_free: 9 * GIB,
            ..Device::default()
        };
        let check = |d: &Device, budget| draft_on_host(d, budget, 3 * GIB, draft_bytes(8192));
        assert!(check(&dev, 5 * GIB));
        assert!(!check(&dev, 4 * GIB));
        dev.gpu_free = 11 * GIB;
        assert!(!check(&dev, 5 * GIB));
        assert!(!check(&Device::default(), 5 * GIB));
        let mut cmd = std::process::Command::new("server");
        configure_draft(&mut cmd, true);
        let args: Vec<_> = cmd.get_args().collect();
        assert!(args.windows(2).any(|a| a == ["--spec-draft-ngl", "3"]));
    }

    #[test]
    fn bundled_draft_requires_a_valid_file_and_live_target_features() {
        let bad = tempfile::NamedTempFile::new().unwrap();
        assert!(verify_draft(bad.path()).is_err());
        let log = "adding speculative implementation 'draft-dflash2'";
        assert!(!draft_confirmed(log));
        let ready = format!("{log}\nDFlash target features via host copies");
        assert!(draft_confirmed(&ready));
        assert!(!draft_confirmed(&format!(
            "{ready}\nspeculative decoding not supported"
        )));
        assert_ne!(Ring::new(4096, BUNDLED).slots, BUNDLED);
        for ctx in [8192, 16384, 32768, 65536, LONG] {
            let ring = Ring::new(ctx, BUNDLED);
            assert_eq!(ring.slots, BUNDLED);
            assert_eq!(ring.pinned(), 0);
            assert!(ring.gpu_base + ring.kv <= 8 * GIB);
            assert!(ring.layers <= 40);
            let compact = Ring::new(ctx, LOW_MEMORY);
            assert!(compact.layers <= 40);
            assert_eq!(compact.pinned(), 0);
            assert!(compact.gpu_base + compact.kv <= 6 * GIB);
            assert!(compact.host < Ring::new(ctx, BALANCED).host);
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn worker_enables_real_serial_cache_without_drafting() {
        let mut cmd = Command::new(runtime().join("llama-server"));
        configure(&mut cmd, Ring::new(8192, BALANCED), false);
        let env: std::collections::HashMap<_, _> = cmd
            .get_envs()
            .filter_map(|(k, v)| Some((k.to_str()?, v?.to_str()?)))
            .collect();
        for (key, value) in [
            ("MOSAIC_PLE", "read"),
            ("MOSAIC_MAPPED", "16"),
            ("MOSAIC_HOT", "19"),
            ("MOSAIC_DIRECT_INDEX", "1"),
            ("MOSAIC_PLE_CACHE", "segmented8"),
            ("MOSAIC_ROOT_TILE", "1"),
            ("MOSAIC_DENSE", "1"),
            ("MOSAIC_HC_POST", "1"),
            ("MOSAIC_ROOT_CACHE", "1"),
            ("MOSAIC_MULTICAST", "4"),
            ("MOSAIC_PACKED_POOL", "ring"),
        ] {
            assert_eq!(env[key], value);
        }
        let args: Vec<_> = cmd.get_args().collect();
        assert!(args.windows(2).any(|a| a == ["--lazy-mode", "on"]));
        assert!(
            cmd.get_args()
                .all(|v| v != "--spec-type" && v != "draft-mtp")
        );
        let mut cmd = Command::new(runtime().join("llama-server"));
        configure(&mut cmd, Ring::new(8192, BUNDLED), false);
        let args: Vec<_> = cmd.get_args().collect();
        assert!(
            args.windows(2)
                .any(|a| a == ["--spec-type", "draft-dflash2"])
        );
        assert!(args.windows(2).any(|a| a == ["--spec-draft-n-max", "3"]));
        assert!(
            !cmd.get_envs()
                .any(|(k, v)| k == "MOSAIC_MAPPED" && v.is_some())
        );
    }
}
