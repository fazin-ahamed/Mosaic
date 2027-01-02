//! Native, in-process supervision for the Metal and Windows builds.
//! Linux always uses the separate, resource-limited systemd supervisor.
use crate::{
    model::{Device, GIB, Model},
    mosaic,
};
use anyhow::{Result, ensure};
#[cfg(any(windows, target_os = "macos", test))]
use std::path::Path;
use std::path::PathBuf;

pub const ENABLED: bool = cfg!(any(windows, target_os = "macos"));

#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WindowsBackend {
    #[default]
    Auto,
    Cuda,
    Vulkan,
    Hip,
}

impl WindowsBackend {
    fn parse(value: &str) -> Result<Self> {
        Ok(match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Self::Auto,
            "cuda" => Self::Cuda,
            "vulkan" => Self::Vulkan,
            "hip" => Self::Hip,
            _ => anyhow::bail!("Use auto, cuda, vulkan or hip for MOSAIC_BACKEND."),
        })
    }

    pub fn label(self) -> &'static str {
        match std::env::consts::OS {
            "windows" => match self {
                Self::Auto => "Auto",
                Self::Cuda => "CUDA",
                Self::Vulkan => "Vulkan",
                Self::Hip => "HIP",
            },
            "macos" if std::env::var("MOSAIC_BACKEND").as_deref() == Ok("metal-direct") => {
                "Metal-direct"
            }
            "macos" => "Metal",
            _ => "CUDA",
        }
    }

    fn choose(self, cuda: impl FnOnce() -> bool) -> Self {
        match self {
            Self::Auto if cuda() => Self::Cuda,
            Self::Auto => Self::Vulkan,
            explicit => explicit,
        }
    }

    pub fn resolve(self) -> Self {
        if cfg!(windows) {
            self.choose(cuda_available)
        } else {
            Self::Auto
        }
    }
}

pub fn override_backend() -> Result<Option<WindowsBackend>> {
    if !cfg!(windows) {
        return Ok(None);
    }
    std::env::var_os("MOSAIC_BACKEND")
        .map(|s| WindowsBackend::parse(&s.to_string_lossy()))
        .transpose()
}

fn server(backend: &str) -> PathBuf {
    crate::studio_dir()
        .join("runtime")
        .join(std::env::consts::OS)
        .join(format!("build-unified-{}", backend.to_ascii_lowercase()))
        .join("bin")
        .join(format!("llama-server{}", std::env::consts::EXE_SUFFIX))
}

fn lists_cuda(output: &str) -> bool {
    output.lines().any(|line| {
        line.trim_start()
            .strip_prefix("CUDA")
            .and_then(|s| s.split_once(':'))
            .is_some_and(|(id, name)| id.parse::<u32>().is_ok() && !name.trim().is_empty())
    })
}

// Check the actual packaged DLLs and driver together, once, off the UI thread.
pub fn cuda_available() -> bool {
    static DEVICE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DEVICE.get_or_init(|| list_devices("CUDA").is_ok_and(|text| lists_cuda(&text)))
}

// Display only. Admission still relies on the backend's own budget rules.
fn adapter_name(output: &str) -> Option<String> {
    output.lines().find_map(|line| {
        let (id, rest) = line.trim().split_once(": ")?;
        let kind = id.trim_end_matches(|c: char| c.is_ascii_digit());
        if kind == id || !matches!(kind, "Vulkan" | "MTL" | "ROCm" | "HIP") {
            return None;
        }
        // The worker appends its memory report in a trailing parenthesis.
        let name = rest.rsplit_once(" (").map_or(rest, |(name, _)| name).trim();
        (!name.is_empty()).then(|| name.to_owned())
    })
}

pub fn adapter(backend: WindowsBackend) -> String {
    use std::{collections::HashMap, sync::Mutex};
    static NAMES: Mutex<Option<HashMap<&str, String>>> = Mutex::new(None);
    let label = backend.label();
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    names
        .get_or_insert_default()
        .entry(label)
        .or_insert_with(|| {
            list_devices(label)
                .ok()
                .and_then(|text| adapter_name(&text))
                .unwrap_or_default()
        })
        .clone()
}

fn list_devices(backend: &str) -> std::io::Result<String> {
    use std::{
        io::{Read, Seek},
        process::{Command, Stdio},
        time::{Duration, Instant},
    };
    let mut output = tempfile::tempfile()?;
    let mut cmd = Command::new(server(backend));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    let mut child = cmd
        .arg("--list-devices")
        .stdin(Stdio::null())
        .stdout(output.try_clone()?)
        .stderr(Stdio::null())
        .spawn()?;
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait()? {
            if !status.success() {
                return Ok(String::new());
            }
            output.rewind()?;
            let mut data = Vec::new();
            output.take(65536).read_to_end(&mut data)?;
            return Ok(String::from_utf8_lossy(&data).into_owned());
        }
        if start.elapsed() >= Duration::from_secs(15) {
            let _ = child.kill();
            child.wait()?;
            return Ok(String::new());
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

// Demand-paged weights. This is a launch floor, not a bound on resident pages.
pub fn launch_floor(ctx: u32) -> u64 {
    3 * GIB + mosaic::ContextBytes::for_window(ctx).payload()
}

pub fn check(m: &Model, dev: &Device, ctx: u32, gpu: bool, slots: u64) -> Result<()> {
    ensure!(
        ENABLED && server(dev.backend.label()).is_file(),
        "Missing {} worker. Extract the full Studio archive or build the worker.",
        dev.backend.label()
    );
    ensure!(
        !gpu || dev.backend != WindowsBackend::Cuda || !dev.gpu.is_empty(),
        "CUDA could not find a GPU. Check the NVIDIA driver or choose Vulkan in Preferences."
    );
    ensure!((1..=m.limit).contains(&ctx), "Unsupported context window");
    let need = if m.unified {
        ensure!(
            gpu && matches!(slots, mosaic::BALANCED | mosaic::BUNDLED) && mosaic::draft_window(ctx),
            "Use Balanced or DFlash2 for this native Unified worker."
        );
        launch_floor(ctx)
            + if slots == mosaic::BUNDLED {
                mosaic::draft_bytes(ctx)
            } else {
                0
            }
    } else {
        m.estimate(ctx)
    };
    ensure!(
        need <= dev.budget(gpu && !m.unified),
        "Insufficient available memory for this context."
    );
    Ok(())
}

pub fn gpu_confirmed(log: &str, backend: &str) -> bool {
    let prefixes: &[&str] = match backend {
        "Metal" | "Metal-direct" => &["MTL"],
        "Vulkan" => &["Vulkan"],
        "HIP" => &["ROCm", "HIP"],
        "CUDA" => &["CUDA"],
        _ => return false,
    };
    log.lines().any(|line| {
        let Some((left, size)) = line.split_once("model buffer size =") else {
            return false;
        };
        let device = left.split_whitespace().next_back().unwrap_or("");
        prefixes.iter().any(|p| {
            device
                .strip_prefix(p)
                .is_some_and(|id| id.starts_with(|c: char| c.is_ascii_digit()))
        }) && size
            .split_whitespace()
            .next()
            .and_then(|x| x.parse::<f64>().ok())
            .is_some_and(|n| n > 0.)
    }) && log.lines().any(|line| {
        line.contains("layers to GPU")
            && line
                .split_once("offloaded ")
                .and_then(|(_, v)| v.split('/').next()?.parse::<u32>().ok())
                .is_some_and(|n| n > 0)
    })
}

#[cfg(any(windows, target_os = "macos", test))]
fn command(
    path: &Path,
    lease: &Path,
    port: u16,
    ctx: u32,
    mode: &str,
    dev: &Device,
) -> Result<std::process::Command> {
    let backend = override_backend()?.unwrap_or_default().resolve().label();
    let mut cmd = std::process::Command::new(server(backend));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    for key in std::env::vars_os().map(|(k, _)| k) {
        if ["GGML_", "MSC_", "MOSAIC_", "QWEN4_", "LLAMA_ARG_"]
            .iter()
            .any(|p| key.to_string_lossy().to_ascii_uppercase().starts_with(p))
        {
            cmd.env_remove(key);
        }
    }
    cmd.args([
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "--api-key-file",
    ])
    .arg(lease)
    .args([
        "--no-webui",
        "--parallel",
        "1",
        "-lv",
        "4",
        "--no-context-shift",
        "--ctx-size",
        &ctx.to_string(),
        "-t",
        "2",
        "-tb",
        "2",
        "--jinja",
        "-m",
    ])
    .arg(path);
    let drafting = mode == format!("msc-{}", mosaic::BUNDLED);
    if drafting || mode == format!("msc-{}", mosaic::BALANCED) {
        ensure!(mosaic::draft_window(ctx), "Unsupported Unified window");
        let mut reserve_mib = 2048;
        if drafting {
            mosaic::configure_draft(
                &mut cmd,
                mosaic::draft_on_host(
                    dev,
                    dev.ram_cap(),
                    launch_floor(ctx),
                    mosaic::draft_bytes(ctx),
                ),
            );
            reserve_mib += mosaic::draft_bytes(ctx).div_ceil(1 << 20);
        }
        cmd.env("MOSAIC_PLE", "read")
            .env("MSC_DEMAND", "1")
            .env("MOSAIC_DESKTOP", "1")
            .env("MOSAIC_PLE_CACHE", "segmented8")
            .env("MOSAIC_KV", "edges")
            .args([
                "--lazy-mode",
                "on",
                "--load-mode",
                "mmap",
                "--cache-ram",
                "0",
                "--ctx-checkpoints",
                "0",
                "--alias",
                "Qwen4-35B-A3B-MSC-Unified",
                "--no-warmup",
                "--no-repack",
                "-fa",
                "on",
                "--timeout",
                "3600",
                "-ctk",
                "q4_0",
                "-ctv",
                "q4_0",
                "-b",
                "128",
                "-ub",
                "32",
                "--poll",
                "0",
                "--poll-batch",
                "0",
                "--fit",
                "on",
                "--fit-ctx",
                &ctx.to_string(),
                "--fit-target",
                &reserve_mib.to_string(),
            ]);
        if backend == "Metal-direct" {
            cmd.env("MOSAIC_PLE_AHEAD", "1");
        }
    } else {
        ensure!(matches!(mode, "gpu" | "cpu"), "Invalid worker profile");
        cmd.args(["-ngl", if mode == "gpu" { "999" } else { "0" }]);
        cmd.args(["-b", "256", "-ub", "64", "--alias", &crate::model::alias(path)]);
    }
    Ok(cmd)
}

#[cfg(any(windows, target_os = "macos", test))]
pub fn worker(args: &[String]) -> Result<()> {
    use std::{fs, process::Stdio, time::Duration};
    use sysinfo::{Pid, ProcessesToUpdate, System};
    ensure!(ENABLED && args.len() == 8, "Invalid native worker request");
    let lease = Path::new(&args[2]);
    let parent = Pid::from_u32(args[3].parse()?);
    let mut sys = System::new();
    let alive = |sys: &mut System| {
        sys.refresh_processes(ProcessesToUpdate::Some(&[parent]), true);
        lease.is_file() && sys.process(parent).is_some()
    };
    ensure!(alive(&mut sys), "Expired session");
    // Read before spawning. The child command strips Studio's environment.
    let limit = std::env::var("MOSAIC_RAM_LIMIT_GIB")
        .unwrap_or_else(|_| "0".into())
        .parse::<u32>()?;
    let mut child = command(
        Path::new(&args[7]),
        lease,
        args[4].parse()?,
        args[5].parse()?,
        &args[6],
        &Device::detect().with_limit(limit),
    )?
    .stdin(Stdio::null())
    .spawn()?;
    let mut low = 0;
    let mut peak = 0;
    let pid = Pid::from_u32(child.id());
    let stopped = loop {
        if let Some(status) = child.try_wait()? {
            break Some(format!("server exit {status}"));
        }
        if !alive(&mut sys) {
            break None;
        }
        sys.refresh_memory();
        sys.refresh_processes(ProcessesToUpdate::Some(&[pid]), true);
        if let Some(proc) = sys.process(pid) {
            peak = peak.max(proc.memory());
            if limit > 0 && proc.memory() > u64::from(limit) * GIB {
                break Some("worker_ram_limit".to_owned());
            }
        }
        low = if sys.available_memory() < 2 * GIB {
            low + 1
        } else {
            0
        };
        if low >= 4 {
            break Some("mem_available_below_reserve".to_owned());
        }
        std::thread::sleep(Duration::from_millis(250));
    };
    if child.try_wait()?.is_none() {
        child.kill()?;
        child.wait()?;
    }
    fs::write(
        "supervisor.json",
        serde_json::to_vec(&serde_json::json!({
            "stopped_reason":stopped,"sampled_rss_bytes":peak,"backend":override_backend()?.unwrap_or_default().resolve().label()
        }))?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn windows_auto_requires_a_real_device_and_respects_manual_picks() {
        use WindowsBackend::*;
        for response in [
            "Available devices:\n  (none)",
            "CPU: Host",
            "CUDA error: no device",
            "Vulkan0: GPU",
        ] {
            assert_eq!(Auto.choose(|| lists_cuda(response)), Vulkan);
        }
        assert_eq!(
            Auto.choose(|| lists_cuda("Available devices:\r\n  CUDA0: GTX 1060 (6144 MiB)\r\n")),
            Cuda
        );
        for (name, value) in [("CUDA", Cuda), ("vulkan", Vulkan), ("hip", Hip)] {
            assert_eq!(
                WindowsBackend::parse(name).unwrap().choose(|| panic!()),
                value
            );
        }
        assert!(WindowsBackend::parse("cdua").is_err());
        assert_ne!(server("CUDA"), server("Vulkan"));
    }
    #[test]
    fn names_the_graphics_adapter_without_its_memory_report() {
        let text = "Available devices:\r\n  Vulkan0: AMD Radeon(TM) Graphics (8176 MiB, 7800 MiB free)\r\n";
        assert_eq!(
            adapter_name(text).as_deref(),
            Some("AMD Radeon(TM) Graphics")
        );
        assert_eq!(adapter_name("Available devices:\n  (none)"), None);
        assert_eq!(adapter_name("CPU: Host"), None);
    }
    #[test]
    fn evidence_requires_device_memory_and_layer_offload() {
        for (label, id) in [
            ("Metal", "MTL0_Mapped"),
            ("Metal-direct", "MTL0"),
            ("Vulkan", "Vulkan0"),
            ("HIP", "ROCm0"),
            ("CUDA", "CUDA0"),
        ] {
            let log = format!(
                "load: {id} model buffer size = 212.50 MiB\nload: offloaded 3/41 layers to GPU"
            );
            assert!(gpu_confirmed(&log, label));
            assert!(!gpu_confirmed(&log.replace("3/", "0/"), label));
            assert!(!gpu_confirmed(&log.replace("212.50", "0.00"), label));
        }
        assert!(!gpu_confirmed(
            "CPU model buffer size = 20 MiB\noffloaded 2/41 layers to GPU",
            "Metal"
        ));
    }
    #[test]
    fn native_unified_preserves_precision_and_authentication() {
        let cmd = |mode: &str| {
            command(
                Path::new("model file.gguf"),
                Path::new("lease file"),
                5987,
                131072,
                mode,
                &Device::default(),
            )
        };
        let c = cmd(&format!("msc-{}", mosaic::BALANCED)).unwrap();
        let args: Vec<_> = c.get_args().map(|s| s.to_str().unwrap()).collect();
        for pair in [
            ["--api-key-file", "lease file"],
            ["--host", "127.0.0.1"],
            ["--ctx-size", "131072"],
            ["-ctk", "q4_0"],
            ["-ctv", "q4_0"],
            ["-m", "model file.gguf"],
        ] {
            assert!(args.windows(2).any(|a| a == pair));
        }
        assert!(
            c.get_envs()
                .any(|(k, v)| k == "MOSAIC_KV" && v.unwrap() == "edges")
        );
        assert!(!args.contains(&"--spec-type"));
        let plain = cmd("gpu").unwrap();
        let args: Vec<_> = plain.get_args().collect();
        assert!(args.windows(2).any(|a| a == ["--alias", "model-file"]));
        let draft = cmd(&format!("msc-{}", mosaic::BUNDLED)).unwrap();
        let args: Vec<_> = draft.get_args().collect();
        assert!(
            args.windows(2)
                .any(|a| a == ["--spec-type", "draft-dflash2"])
        );
        assert!(
            args.windows(2)
                .any(|a| a[0] == "--spec-draft-model" && a[1] == mosaic::draft_path().as_os_str())
        );
        assert!(cmd("msc-149").is_err());
        assert!(!cmd("cpu").unwrap().get_args().any(|s| s == "--lazy-mode"));
        if !ENABLED {
            assert!(worker(&[]).is_err());
        }
    }
}
