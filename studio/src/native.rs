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

pub fn label() -> &'static str {
    match (
        std::env::consts::OS,
        std::env::var("MOSAIC_BACKEND").as_deref(),
    ) {
        ("macos", Ok("metal-direct")) => "Metal-direct",
        ("macos", _) => "Metal",
        ("windows", Ok("hip")) => "HIP",
        ("windows", Ok("vulkan")) => "Vulkan",
        ("windows", Err(_)) => "Vulkan",
        _ => "CUDA",
    }
}

fn server() -> PathBuf {
    crate::studio_dir()
        .join("runtime")
        .join(std::env::consts::OS)
        .join(format!("build-unified-{}", label().to_ascii_lowercase()))
        .join("bin")
        .join(format!("llama-server{}", std::env::consts::EXE_SUFFIX))
}

// Demand-paged weights. This is a launch floor, not a bound on resident pages.
pub fn launch_floor(ctx: u32) -> u64 {
    3 * GIB + mosaic::ContextBytes::for_window(ctx).payload()
}

pub fn check(m: &Model, dev: &Device, ctx: u32, gpu: bool, slots: u64) -> Result<()> {
    ensure!(
        ENABLED && server().is_file(),
        "Open the native Mosaic launcher to build the {} worker.",
        label()
    );
    ensure!((1..=m.limit).contains(&ctx), "Unsupported context window");
    let need = if m.unified {
        ensure!(
            gpu && slots == mosaic::BALANCED && (8192..=mosaic::LONG).contains(&ctx),
            "Use Balanced for this native Unified worker."
        );
        launch_floor(ctx)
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
) -> Result<std::process::Command> {
    let mut cmd = std::process::Command::new(server());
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
    if mode == format!("msc-{}", mosaic::BALANCED) {
        ensure!(
            (8192..=mosaic::LONG).contains(&ctx),
            "Unsupported Unified window"
        );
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
                "2048",
            ]);
        if label() == "Metal-direct" {
            cmd.env("MOSAIC_PLE_AHEAD", "1");
        }
    } else {
        ensure!(matches!(mode, "gpu" | "cpu"), "Invalid worker profile");
        cmd.args(["-ngl", if mode == "gpu" { "999" } else { "0" }]);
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
    let mut child = command(
        Path::new(&args[7]),
        lease,
        args[4].parse()?,
        args[5].parse()?,
        &args[6],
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
            "stopped_reason":stopped,"sampled_rss_bytes":peak,"backend":label()
        }))?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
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
        assert!(cmd("msc-149").is_err());
        assert!(!cmd("cpu").unwrap().get_args().any(|s| s == "--lazy-mode"));
        if !ENABLED {
            assert!(worker(&[]).is_err());
        }
    }
}
